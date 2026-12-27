//! A language server for Marmelade.
//!
//! The server checks open buffers with the compiler's front end. Checks run on a
//! worker that reuses prior elaboration and coalesces bursts of edits.

mod check;
mod index;
mod position;
mod uri;
mod workspace;

use std::{
    collections::HashMap,
    error::Error,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use lsp_server::{Connection, Message, RequestId, Response};
use lsp_types::{
    CallHierarchyIncomingCall, CallHierarchyIncomingCallsParams, CallHierarchyItem,
    CallHierarchyOutgoingCall, CallHierarchyOutgoingCallsParams, CallHierarchyPrepareParams,
    CallHierarchyServerCapability, CancelParams, CodeAction, CodeActionKind, CodeActionOrCommand,
    CodeActionParams, CodeActionProviderCapability, CompletionItem, CompletionItemKind,
    CompletionList, CompletionOptions, CompletionParams, CompletionResponse,
    DidChangeTextDocumentParams, DidCloseTextDocumentParams, DidOpenTextDocumentParams,
    DidSaveTextDocumentParams, DocumentHighlight, DocumentHighlightKind, DocumentHighlightParams,
    DocumentSymbol, DocumentSymbolParams, DocumentSymbolResponse, GotoDefinitionParams,
    GotoDefinitionResponse, Hover, HoverContents, HoverParams, HoverProviderCapability,
    ImplementationProviderCapability, InlayHint, InlayHintKind, InlayHintLabel, InlayHintParams,
    Location, MarkupContent, MarkupKind, NumberOrString, OneOf, ParameterInformation,
    ParameterLabel, Position, PrepareRenameResponse, Range, ReferenceParams, RenameOptions,
    RenameParams, SelectionRange, SelectionRangeParams, SelectionRangeProviderCapability,
    SemanticToken, SemanticTokenType, SemanticTokens, SemanticTokensFullOptions,
    SemanticTokensLegend, SemanticTokensOptions, SemanticTokensParams,
    SemanticTokensServerCapabilities, ServerCapabilities, SignatureHelp, SignatureHelpOptions,
    SignatureHelpParams, SignatureInformation, SymbolInformation, SymbolKind,
    TextDocumentPositionParams, TextDocumentSyncCapability, TextDocumentSyncKind,
    TextDocumentSyncOptions, TextDocumentSyncSaveOptions, TextEdit,
    TypeDefinitionProviderCapability, WorkDoneProgressOptions, WorkspaceEdit,
    WorkspaceSymbolParams,
    notification::{
        Cancel, DidChangeTextDocument, DidCloseTextDocument, DidOpenTextDocument,
        DidSaveTextDocument, Notification as _,
    },
    request::{
        CallHierarchyIncomingCalls, CallHierarchyOutgoingCalls, CallHierarchyPrepare,
        CodeActionRequest, Completion, DocumentHighlightRequest, DocumentSymbolRequest,
        GotoDefinition, GotoImplementation, GotoImplementationParams, GotoImplementationResponse,
        GotoTypeDefinition, GotoTypeDefinitionParams, GotoTypeDefinitionResponse, HoverRequest,
        InlayHintRequest, PrepareRenameRequest, References, Rename, Request as _,
        SelectionRangeRequest, SemanticTokensFullRequest, SignatureHelpRequest,
        WorkspaceSymbolRequest,
    },
};

/// How many names a workspace-wide search answers with. The client filters further;
/// this is only to keep one keystroke from serialising the whole standard library.
const WORKSPACE_SYMBOL_LIMIT: usize = 500;
const EDIT_DEBOUNCE: Duration = Duration::from_millis(120);
/// Give the editor time to open a file before starting a speculative check.
const WARM_UP_GRACE: Duration = Duration::from_millis(300);

use check::{Checker, Query, Request, SharedIndex, imported_module_members, speculate};
use index::{Index, Kind, Matchable, Occurrence, Place, Sort};
use marmelade_compiler::{
    ast::namer::QualifiedName,
    lexer::{BindingOperator, Keyword, SourceLocation},
    parser::ParseInfo,
    render,
    typer::Type,
};
use position::{dotted_name_start, name_start, range_at};
use workspace::Workspace;

/// Serve one editor over standard input and output, until it says to exit.
pub fn run() -> Result<(), Box<dyn Error + Sync + Send>> {
    let (connection, io_threads) = Connection::stdio();
    let initialize = connection.initialize(serde_json::to_value(capabilities())?)?;

    // `serve` takes the connection by value: the writer thread runs until every
    // sender is dropped, so one still in scope here would hang the join below.
    serve(connection, &initialize)?;
    io_threads.join()?;
    Ok(())
}

fn serve(
    connection: Connection,
    initialize: &serde_json::Value,
) -> Result<(), Box<dyn Error + Sync + Send>> {
    let trace = Trace::new(initialize);
    let mut workspace = Workspace::new(initialize);
    let index: SharedIndex = Arc::new(Mutex::new(Index::default()));
    let sender = connection.sender.clone();
    let checker = Checker::spawn(index.clone(), move |message| {
        let _ = sender.send(message);
    });

    // The first check of a session costs seconds, nearly all of it elaborating the
    // library -- which every later check reuses. Start it now, while the editor is
    // still opening, so the cost is not paid at the first keystroke instead.
    warm_up(&mut workspace, &checker);

    for message in &connection.receiver {
        match message {
            Message::Request(request) => {
                if connection.handle_shutdown(&request)? {
                    break;
                }
                let reply = match request.method.as_str() {
                    Completion::METHOD => completion(&request, &workspace, &index),
                    CodeActionRequest::METHOD => code_actions(&request, &workspace, &index),
                    _ => answer(&request, &workspace, &index).map(Reply::Now),
                };
                let answered = match reply {
                    Some(Reply::Now(answer)) => answer,
                    Some(Reply::Later(query)) => {
                        trace.note(&format!("request  {} -> queued", request.method));
                        if checker.query(request.id.clone(), query) {
                            continue;
                        }
                        serde_json::Value::Null
                    }
                    None => serde_json::Value::Null,
                };
                trace.note(&format!(
                    "request  {} -> {}",
                    request.method,
                    summarise(&answered)
                ));
                connection
                    .sender
                    .send(Message::Response(Response::new_ok(request.id, answered)))?;
            }

            Message::Notification(notification) => {
                trace.note(&format!("notify   {}", notification.method));
                handle(&notification, &mut workspace, &checker);
            }

            Message::Response(_) => {}
        }
    }

    // The worker holds the other clone of the sender. Dropping the checker closes
    // its request channel, which is what tells the worker to finish and let go.
    drop(checker);
    Ok(())
}

fn capabilities() -> ServerCapabilities {
    ServerCapabilities {
        // Whole-document sync: the compiler reads a module as one string anyway, so
        // incremental updates would be bookkeeping with nothing on the other end.
        text_document_sync: Some(TextDocumentSyncCapability::Options(
            TextDocumentSyncOptions {
                open_close: Some(true),
                change: Some(TextDocumentSyncKind::FULL),
                save: Some(TextDocumentSyncSaveOptions::Supported(true)),
                ..TextDocumentSyncOptions::default()
            },
        )),
        hover_provider: Some(HoverProviderCapability::Simple(true)),
        definition_provider: Some(OneOf::Left(true)),
        references_provider: Some(OneOf::Left(true)),
        document_symbol_provider: Some(OneOf::Left(true)),
        // A dot has to be declared, or the editor never asks: an editor requests
        // completion as *word* characters are typed, and `.` is punctuation. It is
        // what makes `point.` offer the record's fields and `Console.` the module's
        // members -- both of which this server could already answer, and was never
        // asked. (`signature_help_provider` below declares its own trigger for the
        // same reason: application is written with a space.)
        completion_provider: Some(CompletionOptions {
            trigger_characters: Some(vec![".".to_owned()]),
            ..CompletionOptions::default()
        }),
        workspace_symbol_provider: Some(OneOf::Left(true)),
        document_highlight_provider: Some(OneOf::Left(true)),
        selection_range_provider: Some(SelectionRangeProviderCapability::Simple(true)),
        // The type of the thing under the cursor, and -- for a `signature` -- the
        // witnesses of it, which is what an implementation is here.
        type_definition_provider: Some(TypeDefinitionProviderCapability::Simple(true)),
        implementation_provider: Some(ImplementationProviderCapability::Simple(true)),
        call_hierarchy_provider: Some(CallHierarchyServerCapability::Simple(true)),
        code_action_provider: Some(CodeActionProviderCapability::Simple(true)),
        inlay_hint_provider: Some(OneOf::Left(true)),
        semantic_tokens_provider: Some(SemanticTokensServerCapabilities::SemanticTokensOptions(
            SemanticTokensOptions {
                legend: SemanticTokensLegend {
                    token_types: TOKEN_TYPES.to_vec(),
                    token_modifiers: Vec::new(),
                },
                full: Some(SemanticTokensFullOptions::Bool(true)),
                range: None,
                work_done_progress_options: WorkDoneProgressOptions::default(),
            },
        )),
        signature_help_provider: Some(SignatureHelpOptions {
            // The parameters of a call are separated by spaces, so every keystroke
            // inside one is a chance to re-read the signature.
            trigger_characters: Some(vec![" ".to_owned()]),
            retrigger_characters: None,
            work_done_progress_options: WorkDoneProgressOptions::default(),
        }),
        rename_provider: Some(OneOf::Right(RenameOptions {
            // The client asks first, so a name that cannot be renamed says so before
            // anything is typed rather than after.
            prepare_provider: Some(true),
            work_done_progress_options: WorkDoneProgressOptions::default(),
        })),
        ..ServerCapabilities::default()
    }
}

fn handle(
    notification: &lsp_server::Notification,
    workspace: &mut Workspace,
    checker: &Checker,
) -> Option<()> {
    match notification.method.as_str() {
        DidOpenTextDocument::METHOD => {
            let params: DidOpenTextDocumentParams = extract(notification)?;
            let path = uri::to_path(&params.text_document.uri)?;
            workspace.open(
                path.clone(),
                params.text_document.text,
                Some(params.text_document.version),
            );
            request_check(&path, workspace, checker, Duration::ZERO);
        }

        DidChangeTextDocument::METHOD => {
            let params: DidChangeTextDocumentParams = extract(notification)?;
            let path = uri::to_path(&params.text_document.uri)?;
            // Full sync: the last change carries the whole document.
            let text = params.content_changes.into_iter().last()?.text;
            workspace.open(path.clone(), text, Some(params.text_document.version));

            request_check(&path, workspace, checker, EDIT_DEBOUNCE);
        }

        DidSaveTextDocument::METHOD => {
            let params: DidSaveTextDocumentParams = extract(notification)?;
            let path = uri::to_path(&params.text_document.uri)?;
            if let Some(text) = params.text {
                workspace.open(path.clone(), text, None);
            }
            request_check(&path, workspace, checker, Duration::ZERO);
        }

        DidCloseTextDocument::METHOD => {
            let params: DidCloseTextDocumentParams = extract(notification)?;
            let path = uri::to_path(&params.text_document.uri)?;
            workspace.close(&path);
        }

        Cancel::METHOD => {
            let params: CancelParams = extract(notification)?;
            let id = match params.id {
                NumberOrString::Number(id) => RequestId::from(id),
                NumberOrString::String(id) => RequestId::from(id),
            };
            checker.cancel(&id);
        }

        _ => {}
    }

    Some(())
}

fn extract<P: serde::de::DeserializeOwned>(notification: &lsp_server::Notification) -> Option<P> {
    serde_json::from_value(notification.params.clone()).ok()
}

/// Check a program of the workspace's own choosing, for the library elaboration it
/// leaves behind. Says nothing to the editor: see `Request::warm_up`.
fn warm_up(workspace: &mut Workspace, checker: &Checker) {
    let Some(program) = workspace.a_program_to_warm_up_on() else {
        return;
    };

    checker.request(
        Request {
            program,
            buffers: HashMap::new(),
            versions: HashMap::new(),
            open: Vec::new(),
            warm_up: true,
        },
        WARM_UP_GRACE,
    );
}

fn request_check(path: &Path, workspace: &mut Workspace, checker: &Checker, delay: Duration) {
    // A file that belongs to no program -- no `Root.lady` above it, and nothing
    // checked yet this session -- has nothing to be checked against.
    let Some(program) = workspace.program_for(path) else {
        return;
    };

    checker.request(
        Request {
            program,
            buffers: workspace.buffers(),
            versions: workspace.versions(),
            open: workspace.open_paths(),
            warm_up: false,
        },
        delay,
    );
}

enum Reply {
    Now(serde_json::Value),
    Later(Query),
}

/// Answer a request from the index the last check left behind.
fn answer(
    request: &lsp_server::Request,
    workspace: &Workspace,
    index: &SharedIndex,
) -> Option<serde_json::Value> {
    let index = index.lock().ok()?;

    match request.method.as_str() {
        HoverRequest::METHOD => {
            let params: HoverParams = extract_request(request)?;
            let at = cursor(&params.text_document_position_params, workspace)?;
            // `let` reads as a name and is not one. Without this, hovering the
            // keyword answers with the type of whatever it binds, under the name
            // `let`.
            if Keyword::try_from_identifier(&at.name).is_some() {
                return None;
            }
            let binder = || {
                // A binder's own name: `λself.` records a position for the `λ`, not
                // for `self`.
                let (type_of, structure, _) = at.binder(&index, workspace)?;
                let structure = structure
                    .and_then(|structure| index.visible_structure(structure, &at.exact.file));
                Some(card(&at.name, type_of, None, &[], structure))
            };

            let hovered = match at.resolve(&index) {
                Some(occurrence) => hover_text(&at.name, occurrence, &index, &at.exact.file),
                None => match binder() {
                    Some(hovered) => hovered,
                    // Not a name and not a binder: say what expression the cursor is
                    // inside of, which is what its extent is for.
                    None => {
                        let occurrence = at.containing(&index)?;
                        hover_text("this", occurrence, &index, &at.exact.file)
                    }
                },
            };

            serde_json::to_value(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: hovered,
                }),
                range: None,
            })
            .ok()
        }

        GotoDefinition::METHOD => {
            let params: GotoDefinitionParams = extract_request(request)?;
            let at = cursor(&params.text_document_position_params, workspace)?;
            // A local has no name to look up: the walk that found it recorded the
            // binder it came from.
            let definition = match index.local(&at.exact) {
                Some(binder) => binder,
                None => {
                    let target = at.resolve(&index)?.target.clone()?;

                    // `Console.prompt` is one name: its last segment names the
                    // member, and the ones before it name the module it lives in.
                    if at.on_member {
                        index.definition(&target)?
                    } else {
                        index.module(&target.module)?
                    }
                }
            };

            serde_json::to_value(GotoDefinitionResponse::Scalar(location_of(
                definition, workspace,
            )?))
            .ok()
        }

        References::METHOD => {
            let params: ReferenceParams = extract_request(request)?;
            let at = cursor(&params.text_document_position, workspace)?;
            // A cursor on the definition itself has no occurrence; fall back to the
            // declaration the outline knows about at that position.
            let target = match at.resolve(&index) {
                Some(occurrence) => occurrence.target.clone()?,
                None => index.declared_name(&at.exact)?,
            };

            let locations = index
                .uses(&target)
                .iter()
                .filter_map(|place| location_of(place, workspace))
                .collect::<Vec<_>>();

            serde_json::to_value(locations).ok()
        }

        DocumentHighlightRequest::METHOD => {
            let params: DocumentHighlightParams = extract_request(request)?;
            let at = cursor(&params.text_document_position_params, workspace)?;
            let text = workspace.text(&at.exact.file)?;

            let target = at
                .resolve(&index)
                .and_then(|occurrence| occurrence.target.clone())
                .or_else(|| index.declared_name(&at.exact));

            let highlights = index
                .occurrences_of(&at.exact, target.as_ref())
                .iter()
                .map(|place| DocumentHighlight {
                    range: span_of(place, &text),
                    kind: Some(DocumentHighlightKind::TEXT),
                })
                .collect::<Vec<_>>();

            serde_json::to_value(highlights).ok()
        }

        SelectionRangeRequest::METHOD => {
            let params: SelectionRangeParams = extract_request(request)?;
            let path = uri::to_path(&params.text_document.uri)?;
            let text = workspace.text(&path)?;

            // One chain per position: each node containing it, narrowest first, each
            // the parent of the one before.
            let ranges = params
                .positions
                .iter()
                .filter_map(|position| {
                    let here = position::location_at(&text, *position)?;
                    let mut chain: Option<SelectionRange> = None;
                    for span in index.enclosing(&path, here.row, here.column).iter().rev() {
                        chain = Some(SelectionRange {
                            range: range_at(Some(&text), span.location, span.end),
                            parent: chain.map(Box::new),
                        });
                    }
                    chain
                })
                .collect::<Vec<_>>();

            serde_json::to_value(ranges).ok()
        }

        GotoTypeDefinition::METHOD => {
            let params: GotoTypeDefinitionParams = extract_request(request)?;
            let at = cursor(&params.text_document_position_params, workspace)?;
            // What the thing under the cursor is *of*: the card already knows, since
            // that is the declaration shown beneath its type.
            let structure = at.structure(&index, workspace)?;

            serde_json::to_value(GotoTypeDefinitionResponse::Scalar(location_of(
                index.definition(&structure)?,
                workspace,
            )?))
            .ok()
        }

        GotoImplementation::METHOD => {
            let params: GotoImplementationParams = extract_request(request)?;
            let at = cursor(&params.text_document_position_params, workspace)?;
            // A `signature`'s implementations are its witnesses. Asking from a method
            // or from a value of the signature's type means the same question.
            // Asking from the signature's own name, from one of its methods, or
            // from a value of its type all mean the same question.
            let named = at
                .resolve(&index)
                .and_then(|occurrence| occurrence.target.clone())
                .filter(|target| !index.implementations(target).is_empty());
            let signature = named.or_else(|| at.structure(&index, workspace))?;

            let locations = index
                .implementations(&signature)
                .iter()
                .filter_map(|place| location_of(place, workspace))
                .collect::<Vec<_>>();

            serde_json::to_value(GotoImplementationResponse::Array(locations)).ok()
        }

        CallHierarchyPrepare::METHOD => {
            let params: CallHierarchyPrepareParams = extract_request(request)?;
            let at = cursor(&params.text_document_position_params, workspace)?;
            let name = at
                .resolve(&index)
                .and_then(|occurrence| occurrence.target.clone())
                .or_else(|| index.declared_name(&at.exact))?;

            serde_json::to_value(vec![hierarchy_item(&name, &index, workspace)?]).ok()
        }

        CallHierarchyIncomingCalls::METHOD => {
            let params: CallHierarchyIncomingCallsParams = extract_request(request)?;
            let name = named(&params.item, &index)?;

            // One entry per caller, carrying every place it calls from.
            let mut callers: HashMap<QualifiedName, Vec<Range>> = HashMap::new();
            for (caller, place) in index.callers(&name) {
                let Some(text) = workspace.text(&place.file) else {
                    continue;
                };
                callers
                    .entry(caller.clone())
                    .or_default()
                    .push(span_of(place, &text));
            }

            let calls = callers
                .into_iter()
                .filter_map(|(caller, from_ranges)| {
                    Some(CallHierarchyIncomingCall {
                        from: hierarchy_item(&caller, &index, workspace)?,
                        from_ranges,
                    })
                })
                .collect::<Vec<_>>();

            serde_json::to_value(calls).ok()
        }

        CallHierarchyOutgoingCalls::METHOD => {
            let params: CallHierarchyOutgoingCallsParams = extract_request(request)?;
            let name = named(&params.item, &index)?;

            let mut callees: HashMap<QualifiedName, Vec<Range>> = HashMap::new();
            for (callee, place) in index.callees(&name) {
                let Some(text) = workspace.text(&place.file) else {
                    continue;
                };
                callees
                    .entry(callee)
                    .or_default()
                    .push(span_of(&place, &text));
            }

            let calls = callees
                .into_iter()
                .filter_map(|(callee, from_ranges)| {
                    Some(CallHierarchyOutgoingCall {
                        to: hierarchy_item(&callee, &index, workspace)?,
                        from_ranges,
                    })
                })
                .collect::<Vec<_>>();

            serde_json::to_value(calls).ok()
        }

        SemanticTokensFullRequest::METHOD => {
            let params: SemanticTokensParams = extract_request(request)?;
            let path = uri::to_path(&params.text_document.uri)?;
            let text = workspace.text(&path)?;

            // Deltas, as the protocol wants them: each token is described relative to
            // the one before it.
            let (mut row, mut column) = (0, 0);
            let data = index
                .kinds_in(&path)
                .into_iter()
                .filter_map(|(place, kind)| {
                    let line = text.lines().nth(place.row as usize - 1)?;
                    let (name, end) = position::word_at(line, place.column)?;
                    let start = line[..end].chars().count() - name.chars().count();

                    let (line_delta, start_delta) = match place.row - 1 == row {
                        true => (0, start as u32 - column),
                        false => (place.row - 1 - row, start as u32),
                    };
                    (row, column) = (place.row - 1, start as u32);

                    Some(SemanticToken {
                        delta_line: line_delta,
                        delta_start: start_delta,
                        length: name.chars().count() as u32,
                        token_type: token_type(kind),
                        token_modifiers_bitset: 0,
                    })
                })
                .collect::<Vec<_>>();

            serde_json::to_value(SemanticTokens {
                result_id: None,
                data,
            })
            .ok()
        }

        SignatureHelpRequest::METHOD => {
            let params: SignatureHelpParams = extract_request(request)?;
            let at = cursor(&params.text_document_position_params, workspace)?;
            let (callee, argument) = index.call_at(&at.raw.file, at.raw.row, at.raw.column)?;

            let signature = index
                .signature(callee)
                .map(str::to_owned)
                .or_else(|| Some(index.at(index.definition(callee)?)?.type_of.clone()))?;
            let label = format!("{} :: {signature}", callee.member.as_str());

            // The parameters are what the arrows separate, at the top level of the
            // type -- `(α -> β) -> List α -> List β` takes two, not four.
            let parameters = arrow_parts(&label)
                .into_iter()
                .map(|part| ParameterInformation {
                    label: ParameterLabel::Simple(part),
                    documentation: None,
                })
                .collect::<Vec<_>>();

            let active = u32::try_from(argument)
                .ok()
                .filter(|_| !parameters.is_empty());
            serde_json::to_value(SignatureHelp {
                signatures: vec![SignatureInformation {
                    label,
                    documentation: None,
                    parameters: Some(parameters),
                    active_parameter: active,
                }],
                active_signature: Some(0),
                active_parameter: active,
            })
            .ok()
        }

        InlayHintRequest::METHOD => {
            let params: InlayHintParams = extract_request(request)?;
            let path = uri::to_path(&params.text_document.uri)?;
            let text = workspace.text(&path)?;

            let rows = params.range.start.line + 1..params.range.end.line + 2;
            let hints = index
                .binders_in(&path, rows)
                .into_iter()
                .filter_map(|(row, column, type_of)| {
                    let line = text.lines().nth(row as usize - 1)?;
                    let (name, end) = position::bound_name(line, column)?;

                    // Nobody wants to be told the type of what they threw away.
                    if name == "_" {
                        return None;
                    }

                    // A name that is already followed by `::` or `:=` says its own
                    // type, or is a declaration rather than a binding. Neither wants
                    // to be told what it is.
                    if line[end..].trim_start().starts_with("::")
                        || line[end..].trim_start().starts_with(":=")
                    {
                        return None;
                    }

                    Some(InlayHint {
                        position: Position::new(row - 1, line[..end].chars().count() as u32),
                        label: InlayHintLabel::String(format!(" :: {}", elided(type_of))),
                        kind: Some(InlayHintKind::TYPE),
                        text_edits: None,
                        tooltip: None,
                        padding_left: None,
                        padding_right: None,
                        data: None,
                    })
                })
                .collect::<Vec<_>>();

            serde_json::to_value(hints).ok()
        }

        PrepareRenameRequest::METHOD => {
            let params: TextDocumentPositionParams = extract_request(request)?;
            let at = cursor(&params, workspace)?;
            let text = workspace.text(&at.exact.file)?;
            let (_, _, _, range) = renameable(&at, &index, workspace, &text)?;

            serde_json::to_value(PrepareRenameResponse::Range(range)).ok()
        }

        Rename::METHOD => {
            let params: RenameParams = extract_request(request)?;
            let at = cursor(&params.text_document_position, workspace)?;
            let text = workspace.text(&at.exact.file)?;
            // The same: renaming from a stale index edits the wrong places.
            if !index.describes(&at.exact.file, &text) {
                return None;
            }
            let (name, target, anchor, _) = renameable(&at, &index, workspace, &text)?;

            // A name that is not a name would make the program unparseable, and one
            // whose case does not match changes what it *is*: capitalised names are
            // constructors and types.
            let new_name = params.new_name.trim();
            if !is_a_name(new_name) || starts_upper(new_name) != starts_upper(&name) {
                return None;
            }

            let mut changes: HashMap<lsp_types::Uri, Vec<TextEdit>> = HashMap::new();
            for place in index.everywhere(&anchor, target.as_ref()) {
                let Some(text) = workspace
                    .text(&place.file)
                    .or_else(|| std::fs::read_to_string(&place.file).ok())
                else {
                    continue;
                };
                let at = marmelade_compiler::lexer::SourceLocation {
                    row: place.row,
                    column: place.column,
                };
                let (Some(range), Some(uri)) = (
                    position::word_named(&text, at, &name),
                    uri::from_path(&place.file),
                ) else {
                    continue;
                };

                let edits = changes.entry(uri).or_default();
                if !edits.iter().any(|edit| edit.range == range) {
                    edits.push(TextEdit {
                        range,
                        new_text: new_name.to_owned(),
                    });
                }
            }

            serde_json::to_value(WorkspaceEdit {
                changes: Some(changes),
                ..WorkspaceEdit::default()
            })
            .ok()
        }

        WorkspaceSymbolRequest::METHOD => {
            let params: WorkspaceSymbolParams = extract_request(request)?;
            let query = params.query.to_lowercase();

            #[allow(deprecated)] // `SymbolInformation::deprecated`, which we do not set.
            let symbols = index
                .everything_declared()
                .filter(|(name, _)| query.is_empty() || name.to_lowercase().contains(&query))
                .filter_map(|(name, place)| {
                    Some(SymbolInformation {
                        name: name.to_owned(),
                        kind: SymbolKind::FUNCTION,
                        tags: None,
                        deprecated: None,
                        location: location_of(place, workspace)?,
                        container_name: None,
                    })
                })
                .take(WORKSPACE_SYMBOL_LIMIT)
                .collect::<Vec<_>>();

            serde_json::to_value(symbols).ok()
        }

        DocumentSymbolRequest::METHOD => {
            let params: DocumentSymbolParams = extract_request(request)?;
            let path = uri::to_path(&params.text_document.uri)?;
            let text = workspace.text(&path)?;

            #[allow(deprecated)] // `DocumentSymbol::deprecated`, which we do not set.
            let symbols = index
                .declarations(&path)
                .iter()
                .map(|(name, place)| {
                    let range = span_of(place, &text);
                    DocumentSymbol {
                        name: name.clone(),
                        detail: None,
                        kind: SymbolKind::FUNCTION,
                        tags: None,
                        deprecated: None,
                        range,
                        selection_range: range,
                        children: None,
                    }
                })
                .collect::<Vec<_>>();

            serde_json::to_value(DocumentSymbolResponse::Nested(symbols)).ok()
        }

        _ => None,
    }
}

fn code_actions(
    request: &lsp_server::Request,
    workspace: &Workspace,
    shared: &SharedIndex,
) -> Option<Reply> {
    let params: CodeActionParams = extract_request(request)?;
    let path = uri::to_path(&params.text_document.uri)?;
    let text = workspace.text(&path)?;
    {
        let index = shared.lock().ok()?;
        if let Some(actions) = current_code_actions(&params, &path, &text, &index, workspace) {
            return Some(Reply::Now(actions));
        }
    }

    // A check for this exact buffer can still be in flight. Let the worker
    // finish it before deciding whether speculative deconstruction is needed.
    let index = shared.clone();
    let workspace = workspace.clone();
    Some(Reply::Later(Box::new(move |previous, is_current| {
        {
            let index = index.lock().ok()?;
            if let Some(actions) = current_code_actions(&params, &path, &text, &index, &workspace) {
                return Some(actions);
            }
        }

        if !is_current() {
            return None;
        }
        let speculative = speculative_deconstruction(&text, params.range.start)?;
        let program = workspace.program_for_query(&path)?;
        let buffers = deconstruction_buffers(&workspace, &program, &path, speculative);
        let transient = speculate(&program, &buffers, previous)?;
        let actions =
            deconstruct_actions(&params, &transient, &workspace, &params.text_document.uri);
        serde_json::to_value(actions).ok()
    })))
}

fn current_code_actions(
    params: &CodeActionParams,
    path: &Path,
    text: &str,
    index: &Index,
    workspace: &Workspace,
) -> Option<serde_json::Value> {
    if !index.describes(path, text) {
        return None;
    }
    let actions = indexed_code_actions(params, path, text, index, workspace)?;
    // If the target's body failed to type-check, a temporary hole can still
    // give deconstruction the scrutinee's type.
    if index.partial && actions.as_array().is_some_and(Vec::is_empty) {
        return None;
    }
    Some(actions)
}

/// Edits from the authoritative index require a match with the current buffer.
fn indexed_code_actions(
    params: &CodeActionParams,
    path: &Path,
    text: &str,
    index: &Index,
    workspace: &Workspace,
) -> Option<serde_json::Value> {
    let uri = &params.text_document.uri;
    let mut actions = Vec::new();

    // A name the file cannot see is usually one it has not opened. Every
    // module that declares that name is a way to fix it.
    for diagnostic in &params.context.diagnostics {
        let Some(unknown) = diagnostic
            .message
            .split_once("Unknown name `")
            .and_then(|(_, rest)| rest.split_once('`'))
            .map(|(name, _)| name)
        else {
            continue;
        };

        // `List.map` is unknown as a whole; what has to be opened is what
        // declares its *last* segment.
        let member = unknown.rsplit('.').next().unwrap_or(unknown);
        for module in index.declaring_modules(member) {
            let written = module.to_string();
            let written = written.strip_prefix("Root.").unwrap_or(&written);
            actions.push(CodeActionOrCommand::CodeAction(CodeAction {
                title: format!("use {written}."),
                kind: Some(CodeActionKind::QUICKFIX),
                diagnostics: Some(vec![diagnostic.clone()]),
                edit: Some(one_edit(uri, use_line(text, module))),
                ..CodeAction::default()
            }));
        }
    }

    // A declaration with no signature has one anyway -- the one that was
    // inferred. Writing it down is the author's job, but not the typing.
    if let Some(action) = signature_action(params, index, workspace, uri) {
        actions.push(CodeActionOrCommand::CodeAction(action));
    }

    if let Some(hole) = hole_at(params, text) {
        actions.extend(
            hole_actions(path, uri, text, hole, index)
                .into_iter()
                .map(CodeActionOrCommand::CodeAction),
        );
    } else if let Some(unknown) = unknown_at(params, text) {
        actions.extend(
            unknown_name_actions(path, uri, text, unknown, index)
                .into_iter()
                .map(CodeActionOrCommand::CodeAction),
        );
    } else {
        actions.extend(
            deconstruct_actions(params, index, workspace, uri)
                .into_iter()
                .map(CodeActionOrCommand::CodeAction),
        );
    }

    if let Some(action) = inline_binding_action(params, index, workspace, uri) {
        actions.push(CodeActionOrCommand::CodeAction(action));
    }

    serde_json::to_value(actions).ok()
}

fn completion(
    request: &lsp_server::Request,
    workspace: &Workspace,
    shared: &SharedIndex,
) -> Option<Reply> {
    let params: CompletionParams = extract_request(request)?;
    let path = uri::to_path(&params.text_document_position.text_document.uri)?;
    let text = workspace.text(&path)?;
    let position = params.text_document_position.position;
    let before = position::before_cursor(&text, position).unwrap_or_default();
    let fragment = before
        .rsplit(|character| !position::is_name_character(character))
        .next()
        .unwrap_or_default();

    // A backslash starts an editor snippet such as `\a` -> `α`; it cannot start a
    // Marmelade name. Returning every program name here makes the very short
    // snippet compete with strong LSP matches such as `append`, and which one the
    // editor selects then depends on its current completion ranking. Leave this
    // query entirely to the editor's snippet source.
    if before
        .strip_suffix(fragment)
        .is_some_and(|head| head.ends_with('\\'))
    {
        return Some(Reply::Now(serde_json::Value::Array(Vec::new())));
    }

    let written_path = path_before_dot(&text, position).map(|(_, written)| written);

    {
        let index = shared.lock().ok()?;
        if let Some(items) = completion_after_dot(&text, &path, position, &index) {
            return completion_response(items, fragment).map(Reply::Now);
        }

        if written_path.is_none() {
            return completion_response(
                ordinary_completion(&text, &path, position, &index),
                fragment,
            )
            .map(Reply::Now);
        }
    }

    let fragment = fragment.to_owned();
    let written = written_path?;

    // A dangling projection cannot be parsed, so a server opened on `p.` may have
    // no typed index at all. Keep its receiver in a sequence and let a hole stand
    // for the surrounding expression: `p.` becomes `p; ???`, while
    // `p.Computed.` becomes `p.Computed; ???`. The receiver retains its source
    // position and acquires its real inferred type. This index is used once and
    // discarded; its inserted text must never back navigation or source edits.
    let speculative = speculative_projection(&text, position)?;
    let program = workspace.program_for_query(&path)?;
    let mut buffers = workspace.buffers();
    buffers.insert(path.clone(), speculative);
    Some(Reply::Later(Box::new(move |previous, is_current| {
        let lookup_imports = || {
            let buffers = module_completion_buffers(&program, &path, &text, &buffers);
            imported_module_members(&program, buffers, &written)
        };
        // A capitalized name cannot be a local binder. Try imported modules
        // first so opening a buffer already on `List.` needs no typed index.
        let imports_first = written[0].starts_with(char::is_uppercase);
        if imports_first {
            let members = lookup_imports();
            if !members.is_empty() {
                return completion_response(module_completion_items(members), &fragment);
            }
        }

        if !is_current() {
            return None;
        }
        if let Some(index) = speculate(&program, &buffers, previous)
            && let Some(items) = completion_after_dot(&text, &path, position, &index)
        {
            return completion_response(items, &fragment);
        }

        // Module members can be found from the imports even when another
        // declaration in the buffer has an unrelated error.
        if !is_current() {
            return None;
        }
        let members = if imports_first {
            Vec::new()
        } else {
            lookup_imports()
        };
        let items = module_completion_items(members);
        completion_response(items, &fragment)
    })))
}

/// A small program that loads the same imported modules without asking unrelated,
/// unfinished declarations in the real root to type-check.
fn module_completion_buffers(
    program: &workspace::Program,
    path: &Path,
    text: &str,
    open: &HashMap<PathBuf, String>,
) -> HashMap<PathBuf, String> {
    let root = program.source.join("Root.lady");
    let mut imports = text
        .lines()
        .map(str::trim)
        .filter(|line| valid_import(line))
        .map(str::to_owned)
        .collect::<Vec<_>>();

    // When completion is requested inside a non-root module, load that module as
    // well as the imports written inside it. Its disk version may be usable even
    // though the open buffer currently ends in a dot.
    if path != root {
        let base = path
            .strip_prefix(&program.library)
            .ok()
            .or_else(|| path.strip_prefix(&program.source).ok());
        if let Some(module) = base
            .and_then(Path::to_str)
            .and_then(|relative| relative.strip_suffix(".lady"))
        {
            let module = module.replace(std::path::MAIN_SEPARATOR, ".");
            imports.push(format!("use {module}."));
        }
    }

    imports.sort();
    imports.dedup();
    let mut source = imports.join("\n");
    source.push_str("\n\nstart := λ_. ()\n");
    let mut buffers = open.clone();
    buffers.remove(path);
    buffers.insert(root, source);
    buffers
}

fn valid_import(line: &str) -> bool {
    let Some(module) = line
        .strip_prefix("use ")
        .and_then(|line| line.strip_suffix('.'))
    else {
        return false;
    };
    !module.is_empty()
        && module
            .split('.')
            .all(|segment| !segment.is_empty() && segment.chars().all(position::is_name_character))
}

/// Completion after a dot. `None` means that the text is dotted but this index
/// cannot establish whether its head is a record or a module.
fn completion_after_dot(
    text: &str,
    path: &Path,
    position: Position,
    index: &Index,
) -> Option<Vec<CompletionItem>> {
    if let Some(record) = record_before_dot(text, path, position, index) {
        return Some(
            index
                .fields_of(&record)
                .into_iter()
                .map(|(field, type_of)| CompletionItem {
                    label: field,
                    kind: Some(CompletionItemKind::FIELD),
                    detail: Some(type_of),
                    ..CompletionItem::default()
                })
                .collect(),
        );
    }

    let (_, written) = path_before_dot(text, position)?;
    let members = index.module_members(&written);
    (!members.is_empty()).then(|| module_completion_items(members))
}

fn module_completion_items(members: Vec<(String, Kind, String)>) -> Vec<CompletionItem> {
    members
        .into_iter()
        .map(|(member, kind, type_of)| CompletionItem {
            label: member,
            kind: Some(match kind {
                Kind::Type => CompletionItemKind::CLASS,
                _ => CompletionItemKind::FUNCTION,
            }),
            detail: (!type_of.is_empty()).then_some(type_of),
            ..CompletionItem::default()
        })
        .collect()
}

fn ordinary_completion(
    text: &str,
    path: &Path,
    position: Position,
    index: &Index,
) -> Vec<CompletionItem> {
    // What is bound around here first, then every global and language keyword.
    // Names sort before keywords because they are what an expression being written
    // is most likely about. The client can rank the filtered candidates further.
    let mut items = Vec::new();
    for (row, column, type_of) in index.locals_above(path, position.line + 1) {
        let Some(line) = text.lines().nth(row as usize - 1) else {
            continue;
        };
        let Some((name, _)) = position::bound_name(line, column) else {
            continue;
        };
        if name == "_" || items.iter().any(|item: &CompletionItem| item.label == name) {
            continue;
        }

        items.push(CompletionItem {
            label: name,
            kind: Some(CompletionItemKind::VARIABLE),
            detail: Some(type_of.to_owned()),
            sort_text: Some(format!("0{}", items.len())),
            ..CompletionItem::default()
        });
    }

    items.extend(index.names().iter().map(|(name, type_of)| CompletionItem {
        label: name.clone(),
        kind: Some(CompletionItemKind::FUNCTION),
        detail: Some(type_of.clone()),
        sort_text: Some(format!("1{name}")),
        ..CompletionItem::default()
    }));

    items.extend(Keyword::COMPLETIONS.iter().map(|keyword| CompletionItem {
        label: (*keyword).to_owned(),
        kind: Some(CompletionItemKind::KEYWORD),
        sort_text: Some(format!("2{keyword}")),
        ..CompletionItem::default()
    }));

    items
}

fn completion_response(
    mut items: Vec<CompletionItem>,
    fragment: &str,
) -> Option<serde_json::Value> {
    if fragment.is_empty() {
        return serde_json::to_value(CompletionResponse::Array(items)).ok();
    }

    // Keep case-insensitive subsequence matches so the client can still rank
    // fuzzy matches. Ask for a new list when the fragment changes.
    let fragment = fragment
        .chars()
        .flat_map(char::to_lowercase)
        .collect::<Vec<_>>();
    items.retain(|item| {
        let mut label = item.label.chars().flat_map(char::to_lowercase);
        fragment
            .iter()
            .all(|wanted| label.any(|character| character == *wanted))
    });
    serde_json::to_value(CompletionResponse::List(CompletionList {
        is_incomplete: true,
        items,
    }))
    .ok()
}

fn extract_request<P: serde::de::DeserializeOwned>(request: &lsp_server::Request) -> Option<P> {
    serde_json::from_value(request.params.clone()).ok()
}

/// Replace a single-use identity `let` with its body and substitute its bound
/// expression at that use. Restricting this to one use avoids duplicating work;
/// monadic/applicative bindings and recursive values are not substitutions.
fn inline_binding_action(
    params: &CodeActionParams,
    index: &Index,
    workspace: &Workspace,
    uri: &lsp_types::Uri,
) -> Option<CodeAction> {
    let at = cursor(
        &TextDocumentPositionParams {
            text_document: params.text_document.clone(),
            position: params.range.start,
        },
        workspace,
    )?;
    let text = workspace.text(&at.exact.file)?;
    let binder = at
        .binder(index, workspace)
        .map(|(_, _, place)| place)
        .or_else(|| index.local(&at.exact).cloned())?;
    let binding = *index.local_binding(&binder)?;
    if binding.operator != BindingOperator::Identity {
        return None;
    }

    let binder_line = text.lines().nth(binder.row as usize - 1)?;
    let (name, _) = position::bound_name(binder_line, binder.column)?;
    let uses = index
        .local_uses(&binder)
        .into_iter()
        .filter(|place| {
            binding.body.contains(SourceLocation {
                row: place.row,
                column: place.column,
            })
        })
        .collect::<Vec<_>>();
    let [use_site] = uses.as_slice() else {
        return None;
    };

    // A locally bound lambda is represented as recursive whether or not it calls
    // itself. Its self-name and parameter share the lambda's source anchor, so the
    // spelling distinguishes an actual recursive call from parameter uses.
    let bound_anchor = Place {
        file: binder.file.clone(),
        row: binding.bound.location.row,
        column: binding.bound.location.column,
    };
    let recursive = index.local_uses(&bound_anchor).into_iter().any(|place| {
        binding.bound.contains(SourceLocation {
            row: place.row,
            column: place.column,
        }) && text
            .lines()
            .nth(place.row as usize - 1)
            .and_then(|line| position::word_at(line, place.column))
            .is_some_and(|(written, _)| written == name)
    });
    if recursive {
        return None;
    }

    let mut body = source_span(&text, binding.body)?;
    let body_at = byte_offset(&text, binding.body.location)?;
    let use_at = byte_offset(
        &text,
        SourceLocation {
            row: use_site.row,
            column: use_site.column,
        },
    )?;
    let relative = use_at.checked_sub(body_at)?;
    let line = text.lines().nth(use_site.row as usize - 1)?;
    let (written, _) = position::word_at(line, use_site.column)?;
    if written != name || relative + written.len() > body.len() {
        return None;
    }

    let bound = source_span(&text, binding.bound)?;
    let bound = reindent(&bound, binding.bound.location.column - 1, use_site.column);
    body.replace_range(relative..relative + written.len(), &format!("({bound})"));
    let body = reindent(
        &body,
        binding.body.location.column - 1,
        binding.whole.location.column - 1,
    );

    Some(CodeAction {
        title: format!("inline `{name}`"),
        kind: Some(CodeActionKind::REFACTOR_INLINE),
        edit: Some(one_edit(
            uri,
            TextEdit {
                range: exact_span_range(&text, binding.whole),
                new_text: body,
            },
        )),
        ..CodeAction::default()
    })
}

fn source_span(text: &str, span: ParseInfo) -> Option<String> {
    let start = byte_offset(text, span.location)?;
    let end = byte_offset(text, span.end)?;
    text.get(start..end).map(str::to_owned)
}

fn byte_offset(text: &str, location: SourceLocation) -> Option<usize> {
    let mut offset = 0;
    for (row, line) in text.split_inclusive('\n').enumerate() {
        if row + 1 == location.row as usize {
            let line = line.strip_suffix('\n').unwrap_or(line);
            let column = location.column.saturating_sub(1) as usize;
            return Some(
                offset
                    + line
                        .char_indices()
                        .nth(column)
                        .map_or(line.len(), |(byte, _)| byte),
            );
        }
        offset += line.len();
    }
    (location.row as usize == text.lines().count() + 1 && location.column == 1)
        .then_some(text.len())
}

fn exact_span_range(text: &str, span: ParseInfo) -> Range {
    let start = range_at(Some(text), span.location, span.location).start;
    let end = range_at(Some(text), span.end, span.end).start;
    Range::new(start, end)
}

/// Move a snippet from one source column to another while keeping its internal
/// layout. The first line is inserted after indentation already present at the edit
/// site; subsequent lines have to carry that indentation themselves.
fn reindent(source: &str, from: u32, to: u32) -> String {
    let mut lines = source.split('\n');
    let Some(first) = lines.next() else {
        return String::new();
    };
    let mut shifted = first.to_owned();
    for line in lines {
        shifted.push('\n');
        if line.is_empty() {
            continue;
        }
        let indentation = line
            .chars()
            .take_while(|character| *character == ' ')
            .count();
        let relative = indentation.saturating_sub(from as usize);
        shifted.push_str(&" ".repeat(to as usize + relative));
        shifted.push_str(&line[indentation..]);
    }
    shifted
}

/// Where a cursor points: the name it sits in, and the head of the dotted path that
/// name belongs to. They differ only for `A.b`, where the whole path is one node
/// annotated at `A`.
struct Cursor {
    exact: Place,
    head: Place,
    /// Where the cursor actually is, name or no name. Everything else here is a
    /// name's *start*, walked back to from the buffer; this is what a span contains.
    raw: Place,
    /// Whether the cursor is on anything at all. Indentation is inside the extent of
    /// whatever follows it, and answering there would put a popup over blank space.
    on_text: bool,
    /// The text of the name the cursor is in -- which field of `point.X` was asked
    /// about, since the whole projection is one node at `point`.
    name: String,
    on_member: bool,
}

impl Cursor {
    /// The binder whose name the cursor is on, if any: a `λ` or `let` standing just
    /// before it with nothing but its own keyword in between.
    fn binder<'a>(
        &self,
        index: &'a Index,
        workspace: &Workspace,
    ) -> Option<(&'a str, Option<&'a QualifiedName>, Place)> {
        let text = workspace.text(&self.exact.file)?;
        let line = text.lines().nth(self.exact.row as usize - 1)?;
        index.binder_before(&self.exact.file, self.exact.row, self.exact.column, line)
    }

    /// The occurrence the cursor means. The name it sits in comes first; the head of
    /// the path is a fallback, and only when that node stands for the whole path --
    /// `Console.prompt` resolves through its head, `self.Body` must not, or a field
    /// access would report the type of the record it is read from.
    fn resolve<'a>(&self, index: &'a Index) -> Option<&'a Occurrence> {
        index
            .at(&self.exact)
            .or_else(|| index.projection(&self.head, &self.name))
            .or_else(|| {
                index
                    .at(&self.head)
                    .filter(|occurrence| occurrence.target.is_some())
            })
    }

    /// The type of whatever is under the cursor, as a name to go to. A binder is
    /// not an occurrence -- `λself.` records a position for the `λ`, not for `self`
    /// -- so it is asked separately, exactly as hovering it does.
    fn structure(&self, index: &Index, workspace: &Workspace) -> Option<QualifiedName> {
        match self.resolve(index) {
            Some(occurrence) => occurrence.structure.clone(),
            None => {
                let (_, structure, binder) = self.binder(index, workspace)?;
                structure
                    .cloned()
                    .or_else(|| index.contextual_parameter_structure(&binder))
            }
        }
    }

    /// The narrowest node whose extent contains the cursor. This is the last thing
    /// to try, not the first: a name resolves to what it *means*, and a binder is
    /// known by the keyword beside it -- both of which say more than "you are inside
    /// this expression".
    fn containing<'a>(&self, index: &'a Index) -> Option<&'a Occurrence> {
        self.on_text
            .then(|| index.node_at(&self.raw.file, self.raw.row, self.raw.column))
            .flatten()
    }
}

/// What the overlay says about a name, shaped like the signature you would write
/// for it. A term reads `name :: type`; the name of a *type* has no type of its own
/// to report, so it answers with where it comes from.
///
/// A name declared with a signature is shown with that signature -- the author's own
/// type-parameter names and all -- and, when this particular use is more specific
/// than the declaration, what it was instantiated to here.
fn hover_text(name: &str, occurrence: &Occurrence, index: &Index, viewer: &Path) -> String {
    // The name a global resolved to beats the one under the cursor: a qualified name
    // is one node at its first segment, so a cursor on the `Perhaps` of
    // `Perhaps.empty` is asking about `empty`.
    let name = occurrence
        .target
        .as_ref()
        .map_or(name, |target| target.member.as_str());

    if occurrence.sort == Sort::TypeName {
        let declaration = occurrence
            .target
            .as_ref()
            .and_then(|target| index.type_declaration(target, viewer));
        return fenced(declaration.unwrap_or(&occurrence.type_of));
    }

    let declared = occurrence
        .target
        .as_ref()
        .and_then(|target| index.signature(target));

    // What it is, and -- beneath it -- what the type it is *of* is made of. Reading
    // `self :: Character` leaves you wanting `Character`'s fields.
    let structure = occurrence
        .structure
        .as_ref()
        .and_then(|structure| index.visible_structure(structure, viewer));

    // A polymorphic name is instantiated afresh at every use. Say what it was
    // instantiated to here -- but only when that is news, and only when the
    // instantiation settled every variable. A partly-open type is an artefact of
    // where elaboration had got to, not a fact about this use.
    let (signature, at_this_use) = match declared {
        Some(declared)
            if occurrence.instantiated
                && without_quantifier(declared) != without_quantifier(&occurrence.type_of) =>
        {
            (declared, Some(occurrence.type_of.as_str()))
        }
        Some(declared) => (declared, None),
        None => (occurrence.type_of.as_str(), None),
    };

    // What each of the declared parameters became here. Only worth saying beside an
    // instantiation, which is the thing it explains.
    let parameters = match (at_this_use, &occurrence.target) {
        (Some(_), Some(target)) => index.instantiations(target, occurrence),
        _ => Vec::new(),
    };

    card(name, signature, at_this_use, &parameters, structure)
}

/// The whole answer: what the name is, what this use of it came to, what each of
/// its type parameters became, and what the type it is of is made of.
///
/// Sections, not one block. A use of a polymorphic name has three different things
/// to say and they answer different questions -- what may I pass it, what did I
/// pass it, and what is inside what came back -- so each gets its own signature to
/// read rather than a comment hung off the end of the one above.
fn card(
    name: &str,
    type_of: &str,
    at_this_use: Option<&str>,
    parameters: &[(String, String)],
    structure: Option<&str>,
) -> String {
    let mut card = fenced(&format!("{name} :: {type_of}"));

    if let Some(instantiation) = at_this_use {
        card.push_str("\n\nat this use\n\n");
        card.push_str(&fenced(&format!("{name} :: {instantiation}")));

        if !parameters.is_empty() {
            let bound = parameters
                .iter()
                .map(|(parameter, became)| format!("{parameter} = {became}"))
                .collect::<Vec<_>>()
                .join("\n");
            card.push_str("\n\nwhere\n\n");
            card.push_str(&fenced(&bound));
        }
    }

    if let Some(structure) = structure {
        card.push_str("\n\n");
        card.push_str(&fenced(structure));
    }

    card
}

/// A signature without its `∀`, which is what a *use* of it renders as.
fn without_quantifier(signature: &str) -> &str {
    signature
        .strip_prefix('\u{2200}')
        .and_then(|rest| rest.split_once(". "))
        .map_or(signature, |(_, body)| body)
}

fn fenced(lady: &str) -> String {
    format!("```lady\n{lady}\n```")
}

fn cursor(position: &TextDocumentPositionParams, workspace: &Workspace) -> Option<Cursor> {
    let path = uri::to_path(&position.text_document.uri)?;
    let text = workspace.text(&path)?;
    let here = position::location_at(&text, position.position)?;

    // A cursor on a name answers as that name; one that is not still has a position,
    // and a node's extent can contain it.
    let exact = name_start(&text, position.position).unwrap_or(here);
    let (head, on_member) = dotted_name_start(&text, position.position).unwrap_or((exact, true));

    let on_text = text
        .lines()
        .nth(here.row as usize - 1)
        .and_then(|line| line.chars().nth(here.column as usize - 1))
        .is_some_and(|character| !character.is_whitespace());

    let name = text
        .lines()
        .nth(exact.row as usize - 1)
        .map(|line| {
            line.chars()
                .skip(exact.column as usize - 1)
                .take_while(|character| position::is_name_character(*character))
                .collect::<String>()
        })
        .unwrap_or_default();

    Some(Cursor {
        exact: Place {
            file: path.clone(),
            row: exact.row,
            column: exact.column,
        },
        head: Place {
            file: path.clone(),
            row: head.row,
            column: head.column,
        },
        raw: Place {
            file: path,
            row: here.row,
            column: here.column,
        },
        on_text,
        name,
        on_member,
    })
}

fn location_of(place: &Place, workspace: &Workspace) -> Option<Location> {
    let text = workspace
        .text(&place.file)
        .or_else(|| std::fs::read_to_string(&place.file).ok())?;

    Some(Location {
        uri: uri::from_path(&place.file)?,
        range: span_of(place, &text),
    })
}

#[derive(Clone, Copy)]
struct HoleSite {
    row: u32,
    from: usize,
    to: usize,
}

/// The `???` touched by a code-action request. Editors ask with either a caret on
/// one of the question marks or a range covering the token; a caret immediately
/// after it is useful too, because that is where typing leaves the cursor.
fn hole_at(params: &CodeActionParams, text: &str) -> Option<HoleSite> {
    let row = params.range.start.line;
    let line = text.lines().nth(row as usize)?;
    let characters = line.chars().collect::<Vec<_>>();
    let at = position::location_at(text, params.range.start)?.column as usize - 1;

    (at.saturating_sub(3)..=at.min(characters.len()))
        .find(|from| {
            from + 3 <= characters.len()
                && characters[*from..*from + 3] == ['?', '?', '?']
                && at <= from + 3
        })
        .map(|from| HoleSite {
            row,
            from,
            to: from + 3,
        })
}

/// Fill a typed hole with a lambda skeleton, or move it to a new declaration. Every
/// result retains a `???`, so it remains compilable while exposing the next piece
/// of the implementation to write.
fn hole_actions(
    path: &Path,
    uri: &lsp_types::Uri,
    text: &str,
    hole: HoleSite,
    index: &Index,
) -> Vec<CodeAction> {
    placeholder_actions(path, uri, text, hole, index, None, None)
}

/// The unresolved term selected by this code-action request. Name diagnostics for
/// types and qualified paths are retained too, so their diagnostics suppress
/// refactors which would otherwise mistake the recovery expression for real code.
struct UnknownSite {
    site: HoleSite,
    name: String,
    diagnostic: lsp_types::Diagnostic,
}

fn unknown_at(params: &CodeActionParams, text: &str) -> Option<UnknownSite> {
    params.context.diagnostics.iter().find_map(|diagnostic| {
        let name = diagnostic
            .message
            .split_once("Unknown name `")?
            .1
            .split_once('`')?
            .0;
        let requested = params.range.start;
        if requested.line != diagnostic.range.start.line
            || requested.character < diagnostic.range.start.character
            || requested.character > diagnostic.range.end.character
        {
            return None;
        }

        let start = position::location_at(text, diagnostic.range.start)?;
        let end = position::location_at(text, diagnostic.range.end)?;
        if start.row != end.row {
            return None;
        }
        let from = start.column.saturating_sub(1) as usize;
        let to = end.column.saturating_sub(1) as usize;
        let line = text.lines().nth(start.row as usize - 1)?;
        let characters = line.chars().collect::<Vec<_>>();
        if characters.get(from..to)?.iter().collect::<String>() != name {
            return None;
        }

        Some(UnknownSite {
            site: HoleSite {
                row: start.row - 1,
                from,
                to,
            },
            name: name.to_owned(),
            diagnostic: diagnostic.clone(),
        })
    })
}

fn unknown_name_actions(
    path: &Path,
    uri: &lsp_types::Uri,
    text: &str,
    unknown: UnknownSite,
    index: &Index,
) -> Vec<CodeAction> {
    let mut actions = spelling_actions(path, uri, text, &unknown, index);

    // A qualified path cannot be introduced as one binding. A simple capitalised
    // name is normally a constructor; use a fresh lower-case binding for the three
    // typed-hole fallbacks so every generated edit remains valid Marmelade.
    if !unknown.name.contains('.') && is_a_name(&unknown.name) {
        let preferred = (!starts_upper(&unknown.name)).then_some(unknown.name.as_str());
        actions.extend(placeholder_actions(
            path,
            uri,
            text,
            unknown.site,
            index,
            preferred,
            Some(&unknown.diagnostic),
        ));
    }

    actions
}

/// A conservative correction for a one-character misspelling. Matching the number
/// of arguments filters out nearby names of a different shape; the edited program
/// is still checked normally after the action is applied.
fn spelling_actions(
    path: &Path,
    uri: &lsp_types::Uri,
    text: &str,
    unknown: &UnknownSite,
    index: &Index,
) -> Vec<CodeAction> {
    if unknown.name.contains('.') || !is_a_name(&unknown.name) {
        return Vec::new();
    }
    let Some(required) = index
        .node_at(path, unknown.site.row + 1, unknown.site.from as u32 + 1)
        .and_then(|occurrence| occurrence.inferred.as_ref())
    else {
        return Vec::new();
    };
    let arity = lambda_parameters(required).map_or(0, |parameters| parameters.len());
    let range = site_range(text, unknown.site);

    let mut candidates = index
        .names()
        .iter()
        .filter(|(name, signature)| {
            name != &unknown.name
                && starts_upper(name) == starts_upper(&unknown.name)
                && edit_distance(name, &unknown.name) == 1
                && arrow_parts(signature).len() == arity
        })
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.dedup();
    candidates.truncate(3);

    candidates
        .into_iter()
        .map(|candidate| CodeAction {
            title: format!("change to `{candidate}`"),
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: Some(vec![unknown.diagnostic.clone()]),
            edit: Some(one_edit(
                uri,
                TextEdit {
                    range,
                    new_text: candidate,
                },
            )),
            ..CodeAction::default()
        })
        .collect()
}

fn edit_distance(left: &str, right: &str) -> usize {
    let right = right.chars().collect::<Vec<_>>();
    let mut previous = (0..=right.len()).collect::<Vec<_>>();
    for (row, left) in left.chars().enumerate() {
        let mut current = vec![row + 1];
        for (column, right) in right.iter().enumerate() {
            current
                .push((previous[column + 1] + 1).min(
                    (current[column] + 1).min(previous[column] + usize::from(left != *right)),
                ));
        }
        previous = current;
    }
    previous[right.len()]
}

/// Actions shared by an explicit `???` and an unresolved term which the editor
/// check inferred as though it were one. For an unresolved name, declarations use
/// the spelling already in the source and therefore need only the insertion edit.
fn placeholder_actions(
    path: &Path,
    uri: &lsp_types::Uri,
    text: &str,
    hole: HoleSite,
    index: &Index,
    preferred_name: Option<&str>,
    diagnostic: Option<&lsp_types::Diagnostic>,
) -> Vec<CodeAction> {
    // Ask inside the placeholder rather than at its start, where the synthetic
    // `omg_wtf_bbq` occurrence is recorded. The containing node is the placeholder
    // expression itself and therefore has the type needed here.
    let Some(inferred) = index
        .node_at(path, hole.row + 1, hole.from as u32 + 2)
        .and_then(|occurrence| occurrence.inferred.as_ref())
    else {
        return Vec::new();
    };
    // A bare hole on the right of a polymorphic `let` starts out as `∀α. α`.
    // Its later uses may nevertheless force one concrete type; that is the useful
    // expected type for introducing either the expression or a declaration.
    let contextual = matches!(inferred, Type::Variable(..))
        .then(|| index.sole_local_instantiation(path, hole.row + 1, hole.from as u32 + 1))
        .flatten();
    let ty = contextual.as_ref().unwrap_or(inferred);

    let hole_range = site_range(text, hole);

    let mut actions = Vec::new();
    let diagnostic = diagnostic.map(|diagnostic| vec![diagnostic.clone()]);
    if let Some(value) = expected_value(ty, index, hole.from) {
        actions.push(CodeAction {
            title: "introduce value of expected type".to_owned(),
            kind: Some(CodeActionKind::REFACTOR),
            diagnostics: diagnostic.clone(),
            edit: Some(one_edit(
                uri,
                TextEdit {
                    range: hole_range,
                    new_text: value,
                },
            )),
            ..CodeAction::default()
        });
    }

    if let Some(parameters) = lambda_parameters(ty) {
        actions.push(CodeAction {
            title: "introduce lambda".to_owned(),
            kind: Some(CodeActionKind::REFACTOR),
            diagnostics: diagnostic.clone(),
            edit: Some(one_edit(
                uri,
                TextEdit {
                    range: hole_range,
                    // Parentheses make this one expression in every context,
                    // including the argument position in `traverse ??? xs`.
                    new_text: format!("(λ{}. ???)", parameters.join(" ")),
                },
            )),
            ..CodeAction::default()
        });
    }

    let name = preferred_name
        .map(str::to_owned)
        .unwrap_or_else(|| fresh_hole_name(text));
    if let Some(insertion) = top_level_hole(path, text, hole, ty, index, &name) {
        let mut edits = vec![TextEdit {
            range: insertion.0,
            new_text: insertion.1,
        }];
        if preferred_name.is_none() {
            edits.push(TextEdit {
                range: hole_range,
                new_text: name.clone(),
            });
        }
        actions.push(CodeAction {
            title: format!("introduce top-level `{name}`"),
            kind: Some(CodeActionKind::REFACTOR),
            diagnostics: diagnostic.clone(),
            edit: Some(many_edits(uri, edits)),
            ..CodeAction::default()
        });
    }

    if let Some(insertion) = local_hole(path, text, hole, ty, index, &name) {
        let mut edits = vec![insertion];
        if preferred_name.is_none() {
            edits.push(TextEdit {
                range: hole_range,
                new_text: name.clone(),
            });
        }
        actions.push(CodeAction {
            title: format!("introduce local binding `{name}`"),
            kind: Some(CodeActionKind::REFACTOR),
            diagnostics: diagnostic,
            edit: Some(many_edits(uri, edits)),
            ..CodeAction::default()
        });
    }

    actions
}

/// A value skeleton when the required type has one unambiguous product shape.
/// Keeping a hole in every field makes the result immediately type-correct while
/// exposing the complete work left to do.
fn expected_value(ty: &Type, index: &Index, column: usize) -> Option<String> {
    let mut head = ty;
    while let Type::Apply { constructor, .. } = head {
        head = constructor;
    }
    let Type::Constructor(name) = head else {
        return None;
    };
    let Matchable::Record(fields) = index.matchable(name)? else {
        return None;
    };
    let (first, rest) = fields.split_first()?;
    let indent = " ".repeat(column);
    let mut value = format!("{{ {first} := ???");
    for field in rest {
        value.push_str(&format!("\n{indent}  {field} := ???"));
    }
    value.push_str(&format!("\n{indent}}}"));
    Some(value)
}

fn site_range(text: &str, site: HoleSite) -> Range {
    let line = text
        .lines()
        .nth(site.row as usize)
        .map(|line| line.chars().collect::<Vec<_>>())
        .unwrap_or_default();
    Range::new(
        Position::new(site.row, utf16_of(&line[..site.from])),
        Position::new(site.row, utf16_of(&line[..site.to])),
    )
}

fn lambda_parameters(ty: &Type) -> Option<Vec<String>> {
    let mut ty = ty;
    let mut parameters = Vec::new();
    while let Type::Arrow {
        domain, codomain, ..
    } = ty
    {
        let stem = parameter_name(domain);
        let mut name = stem.clone();
        let mut suffix = 2;
        while parameters.contains(&name) {
            name = format!("{stem}_{suffix}");
            suffix += 1;
        }
        parameters.push(name);
        ty = codomain;
    }
    (!parameters.is_empty()).then_some(parameters)
}

fn parameter_name(ty: &Type) -> String {
    let stem = match ty {
        Type::Base(base) => base.to_string().to_lowercase(),
        Type::Constructor(name) => name.member.as_str().to_lowercase(),
        Type::Apply { constructor, .. } => parameter_name(constructor),
        Type::Arrow { .. } => "function".to_owned(),
        Type::Tuple(..) => "tuple".to_owned(),
        Type::Record(..) => "record".to_owned(),
        Type::Coproduct(..) => "value".to_owned(),
        Type::Array(..) => "array".to_owned(),
        Type::Variable(..) => "value".to_owned(),
    };
    if Keyword::try_from_identifier(&stem).is_some() {
        format!("{stem}_value")
    } else {
        stem
    }
}

/// The implementation placed inside a newly introduced binding. A declaration
/// should expose structure already forced by its inferred type instead of hiding
/// that information behind another undifferentiated hole.
fn expected_binding_value(ty: &Type, index: &Index, column: usize) -> String {
    if let Some(parameters) = lambda_parameters(ty) {
        format!("λ{}. ???", parameters.join(" "))
    } else {
        expected_value(ty, index, column).unwrap_or_else(|| "???".to_owned())
    }
}

/// A declaration inserted immediately before the declaration containing the hole.
/// This keeps it in the same module and at the same indentation in a nested module.
fn top_level_hole(
    path: &Path,
    text: &str,
    hole: HoleSite,
    ty: &Type,
    index: &Index,
    name: &str,
) -> Option<(Range, String)> {
    let owner = enclosing_declaration(path, hole, index)?;
    let owner_line = text.lines().nth(owner.row as usize - 1)?;
    let indent = owner_line
        .chars()
        .take_while(|character| character.is_whitespace())
        .collect::<String>();
    let at = Position::new(owner.row - 1, 0);
    let prefix = format!("{indent}{name} :: {} := ", render::quantified(ty));
    let value = expected_binding_value(ty, index, prefix.chars().count());
    let declaration = format!("{prefix}{value}\n\n");
    Some((Range::new(at, at), declaration))
}

/// Introduce the hole immediately before the expression line that uses it. The
/// enclosing declaration must begin above that line; when the hole is on the
/// declaration line itself there is no local layout position to insert into.
fn local_hole(
    path: &Path,
    text: &str,
    hole: HoleSite,
    ty: &Type,
    index: &Index,
    name: &str,
) -> Option<TextEdit> {
    let owner = enclosing_declaration(path, hole, index)?;
    if owner.row >= hole.row + 1 {
        return None;
    }

    let line = text.lines().nth(hole.row as usize)?;
    let indent = line
        .chars()
        .take_while(|character| character.is_whitespace())
        .collect::<String>();
    let at = Position::new(hole.row, 0);
    let prefix = format!("{indent}let {name} = ");
    let value = expected_binding_value(ty, index, prefix.chars().count());
    let value = if lambda_parameters(ty).is_some() {
        // A local lambda is otherwise generalized before its later uses are
        // checked. Retain the expected type recovered at the original hole so
        // projections in the generated body know their parameter structures.
        format!("({value}) :: {}", render::quantified(ty))
    } else {
        value
    };

    Some(TextEdit {
        range: Range::new(at, at),
        new_text: format!("{prefix}{value} in\n"),
    })
}

fn enclosing_declaration<'a>(path: &Path, hole: HoleSite, index: &'a Index) -> Option<&'a Place> {
    index
        .declarations(path)
        .iter()
        .map(|(_, place)| place)
        .filter(|place| place.row <= hole.row + 1)
        .max_by_key(|place| (place.row, place.column))
}

fn fresh_hole_name(text: &str) -> String {
    let occupied = |candidate: &str| {
        text.split(|character: char| !position::is_name_character(character))
            .any(|word| word == candidate)
    };
    let mut name = "hole".to_owned();
    let mut suffix = 2;
    while occupied(&name) {
        name = format!("hole_{suffix}");
        suffix += 1;
    }
    name
}

/// Where to point at a *place*: a definition, or one of a name's uses. An index
/// place is a start with no extent, so this is still the name that begins there.
/// The name under the cursor and where it is written, when renaming it is something
/// this server can actually carry out: it has to be a name (not a keyword), it has
/// to be the *member* of a path rather than the module part, and it has to be
/// something with a declaration to rename -- a builtin has none.
fn renameable(
    at: &Cursor,
    index: &Index,
    workspace: &Workspace,
    text: &str,
) -> Option<(String, Option<QualifiedName>, Place, Range)> {
    if at.name.is_empty() || Keyword::try_from_identifier(&at.name).is_some() {
        return None;
    }

    let target = at
        .resolve(index)
        .and_then(|occurrence| occurrence.target.clone())
        .or_else(|| index.declared_name(&at.exact));

    // The cursor has to be on the name being renamed, not on something that merely
    // leads to it. `Console.prompt` is one node at the `C`, so a cursor on `Console`
    // resolves to `prompt` -- renaming there would rename the module's member while
    // editing the module's name. A local has no name to compare and is always its
    // own (`here.X` is a projection, and `here` is the thing under the cursor).
    if target
        .as_ref()
        .is_some_and(|target| target.member.as_str() != at.name)
    {
        return None;
    }

    // A global must be one this program declares, or there is nothing to edit. A
    // local is known by the binder it resolves to -- which, at the binding site
    // itself, stands at the keyword rather than at the name.
    let anchor = match &target {
        Some(target) => index.definition(target).map(|_| at.exact.clone()),
        None => index
            .local(&at.exact)
            .cloned()
            .or_else(|| Some(at.binder(index, workspace)?.2)),
    }?;

    let here = marmelade_compiler::lexer::SourceLocation {
        row: at.exact.row,
        column: at.exact.column,
    };
    Some((
        at.name.clone(),
        target,
        anchor,
        position::word_named(text, here, &at.name)?,
    ))
}

/// A type, kept short enough to sit inside a line of code. A hint that wraps the
/// line is worse than no hint.
fn elided(type_of: &str) -> String {
    const WIDEST: usize = 40;
    match type_of.char_indices().nth(WIDEST) {
        Some((cut, _)) => format!("{}…", &type_of[..cut]),
        None => type_of.to_owned(),
    }
}

/// A record of what the client asked and what it was told, for when the two ends
/// disagree about what is happening. Off unless the client passes a path in
/// `initializationOptions.log` -- which is the only way to see, from in here, which
/// binary is answering and what it is being asked.
struct Trace(Option<PathBuf>);

impl Trace {
    fn new(initialize: &serde_json::Value) -> Self {
        let path = initialize
            .get("initializationOptions")
            .and_then(|options| options.get("log"))
            .and_then(serde_json::Value::as_str)
            .map(PathBuf::from);

        let trace = Self(path);
        trace.note(&format!(
            "--- lady-lsp started: {} (built {})",
            std::env::current_exe()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|_| "?".to_owned()),
            std::env::current_exe()
                .and_then(|path| path.metadata())
                .and_then(|meta| meta.modified())
                .map(|time| format!("{time:?}"))
                .unwrap_or_else(|_| "?".to_owned()),
        ));
        trace.note(&format!(
            "--- answers: {}",
            serde_json::to_string(&capabilities())
                .unwrap_or_default()
                .replace('"', "")
        ));
        trace
    }

    fn note(&self, line: &str) {
        let Some(path) = &self.0 else {
            return;
        };
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            use std::io::Write as _;
            let _ = writeln!(file, "{line}");
        }
    }
}

/// What came back, in one line: enough to tell "nothing to say" from "here it is".
fn summarise(answered: &serde_json::Value) -> String {
    match answered {
        serde_json::Value::Null => "null".to_owned(),
        serde_json::Value::Array(items) if items.is_empty() => "[] (empty)".to_owned(),
        serde_json::Value::Array(items) => format!("[{} items]", items.len()),
        other => {
            let rendered = other.to_string();
            match rendered.char_indices().nth(120) {
                Some((cut, _)) => format!("{}…", &rendered[..cut]),
                None => rendered,
            }
        }
    }
}

/// The record type whose field is being completed: what stands before the dot the
/// cursor is typing after. `None` when the cursor is not after a dot, or when what
/// precedes it is not a record.
///
/// The path can be as long as it likes -- `player.` is one name, `player.Stats.` is
/// a name and a field -- and the left of the dot has to be resolved *whole*, or it
/// fails on the first thing that is not a plain variable.
///
/// Two ways, in order, because they fail in opposite places. Elaboration already
/// worked out the type of every written node, and a projection's occurrence carries
/// it: if `player.Stats` appears in the text the last check succeeded on, that is
/// the answer, whatever the field's type turned out to be. But a path being written
/// for the *first* time appears in no checked text -- the buffer says
/// `player.Stats.` and the last good check never saw `player.Stats` -- and for that
/// the only thing to go on is what each field was *declared* as, walked a step at a
/// time from the head.
///
/// What neither reaches is a left-hand side that is not a dotted path of names:
/// `(brawl fighter).Stats.` resolves nothing, because there is no name to start
/// from. The caller answers nothing rather than guessing.
fn record_before_dot(
    text: &str,
    path: &Path,
    position: Position,
    index: &Index,
) -> Option<QualifiedName> {
    let (head_at, segments) = path_before_dot(text, position)?;
    // Only the head's *position* matters; its text is whatever it is.
    let (_, fields) = segments.split_first()?;

    // Every projection of a path is annotated at that path's head, so this one
    // place is the key to all of them.
    let before = Position::new(position.line, head_at);
    let start = position::name_start(text, before)?;
    let place = Place {
        file: path.to_path_buf(),
        row: start.row,
        column: start.column,
    };

    // What elaboration inferred for the whole left-hand side, when it saw it.
    if let Some(structure) = fields
        .last()
        .and_then(|field| index.projection(&place, field))
        .and_then(|occurrence| occurrence.structure.clone())
    {
        return Some(structure);
    }

    // Otherwise the head's own type, and then one declared field type at a time. A
    // step that names no field of the record it is applied to means this was never
    // a record path -- a module path, most likely, which the caller tries next.
    let mut record = index
        .at(&place)
        .and_then(|occurrence| occurrence.structure.clone())
        .or_else(|| {
            let line = text.lines().nth(start.row as usize - 1)?;
            let (_, structure, _) = index.binder_before(path, place.row, place.column, line)?;
            structure.cloned()
        })?;

    for field in fields {
        record = index.field_record(&record, field)?;
    }

    Some(record)
}

/// The dotted path written immediately before the dot the cursor is completing
/// after, with the column its head starts at. `player.Stats.` gives
/// `(column of "player", ["player", "Stats"])`.
///
/// `None` when the cursor is not after a dot, or when what precedes the dot is not
/// a path of plain names -- a closing bracket, an operator, a literal.
fn path_before_dot(text: &str, position: Position) -> Option<(u32, Vec<String>)> {
    let before = position::before_cursor(text, position)?;
    let characters = before.chars().collect::<Vec<_>>();

    // Back over what has been typed since the dot, and then over the dot itself.
    let mut at = characters.len();
    while at > 0 && position::is_name_character(characters[at - 1]) {
        at -= 1;
    }
    if at == 0 || characters[at - 1] != '.' {
        return None;
    }
    at -= 1;

    // Then back over `segment.` pairs to the head of the path.
    let mut segments = Vec::new();
    loop {
        let end = at;
        while at > 0 && position::is_name_character(characters[at - 1]) {
            at -= 1;
        }
        if at == end {
            return None;
        }
        segments.push(characters[at..end].iter().collect::<String>());

        if at > 0 && characters[at - 1] == '.' {
            at -= 1;
        } else {
            break;
        }
    }

    segments.reverse();
    Some((position::utf16_units(&characters[..at]), segments))
}

/// Make an unfinished projection typeable without changing the receiver's source
/// position. The segment currently being completed is replaced whole: at the
/// cursor in `player.Com` this produces `player |> (λ_. ???)`, and at the second
/// dot in `player.Computed.` it produces `player.Computed |> (λ_. ???)`. Passing
/// the receiver to an ignored parameter preserves its inferred type while leaving
/// a hole to satisfy the surrounding expression. Unlike a sequence, this remains
/// an expression inside a record field.
fn speculative_projection(text: &str, position: Position) -> Option<String> {
    let cursor = position::before_cursor(text, position)?.chars().count();
    let mut lines = text.split('\n').map(str::to_owned).collect::<Vec<_>>();
    let line = lines.get_mut(position.line as usize)?;
    let mut characters = line.chars().collect::<Vec<_>>();

    let mut dot = cursor;
    while dot > 0 && position::is_name_character(characters[dot - 1]) {
        dot -= 1;
    }
    if dot == 0 || characters[dot - 1] != '.' {
        return None;
    }

    let mut end = cursor;
    while end < characters.len() && position::is_name_character(characters[end]) {
        end += 1;
    }
    characters.splice(dot - 1..end, " |> (λ_. ???)".chars());
    *line = characters.into_iter().collect();
    Some(lines.join("\n"))
}

/// Preserve the name under the cursor as a typed expression while allowing a hole
/// to satisfy whatever the surrounding declaration expects. At `xs` this changes
/// only the transient source to `xs; ???`; every source position through `xs`
/// remains valid for the edit ultimately made against the real buffer.
fn speculative_deconstruction(text: &str, position: Position) -> Option<String> {
    let location = position::name_start(text, position)?;
    let mut lines = text.split('\n').map(str::to_owned).collect::<Vec<_>>();
    let line = lines.get_mut(position.line as usize)?;
    let (_, end) = position::word_at(line, location.column)?;
    line.insert_str(end, "; ???");
    Some(lines.join("\n"))
}

/// Buffers for a speculative deconstruction check. A library module belongs to
/// whichever program was used most recently, which may itself be half-written.
/// Give it a small clean root that imports only this module; its own dependencies
/// still resolve normally from the library.
fn deconstruction_buffers(
    workspace: &Workspace,
    program: &workspace::Program,
    path: &Path,
    speculative: String,
) -> HashMap<PathBuf, String> {
    let Ok(relative) = path.strip_prefix(&program.library) else {
        let mut buffers = workspace.buffers();
        buffers.insert(path.to_owned(), speculative);
        return buffers;
    };
    let Some(module) = relative
        .to_str()
        .and_then(|relative| relative.strip_suffix(".lady"))
    else {
        return HashMap::from([(path.to_owned(), speculative)]);
    };
    let module = module.replace(std::path::MAIN_SEPARATOR, ".");
    let root = program.source.join("Root.lady");
    let source =
        format!("use {module}.\n\nstart :: Int -> Unit := λ_.\n  print_endline \"speculation\"\n");

    HashMap::from([(path.to_owned(), speculative), (root, source)])
}

/// A name as the call hierarchy shows it: what it is called, what it is, and where
/// it is written.
fn hierarchy_item(
    name: &QualifiedName,
    index: &Index,
    workspace: &Workspace,
) -> Option<CallHierarchyItem> {
    let place = index.definition(name)?;
    let text = workspace
        .text(&place.file)
        .or_else(|| std::fs::read_to_string(&place.file).ok())?;
    let range = span_of(place, &text);

    #[allow(deprecated)] // `CallHierarchyItem::tags`, which we do not set.
    Some(CallHierarchyItem {
        name: name.member.as_str().to_owned(),
        kind: SymbolKind::FUNCTION,
        tags: None,
        detail: index.signature(name).map(str::to_owned),
        uri: uri::from_path(&place.file)?,
        range,
        selection_range: range,
        data: Some(serde_json::json!(name.to_string())),
    })
}

/// The name an item stands for, carried through the client as its `data`.
fn named(item: &CallHierarchyItem, index: &Index) -> Option<QualifiedName> {
    let full = item.data.as_ref()?.as_str()?;
    let place = uri::to_path(&item.uri).map(|file| Place {
        file,
        row: item.selection_range.start.line + 1,
        column: item.selection_range.start.character + 1,
    })?;

    // The declaration at that position is the authority; `data` is what identifies
    // it when several names share a position.
    index
        .declared_name(&place)
        .filter(|name| name.to_string() == full)
        .or_else(|| index.declared_name(&place))
}

/// Offer to take apart whatever the cursor is inside of: replace the *expression*
/// with an exhaustive `deconstruct` of it, using patterns for the scrutinee's type
/// and right-hand sides that fit whatever type is expected.
///
/// One offer per enclosing expression, narrowest first: a cursor on the `Class` of
/// `player.Character.Class` is inside three of them, and replacing only the name it
/// happens to sit on writes `player.Character.deconstruct Class into` -- which is not
/// a program.
///
/// `omg_wtf_bbq :: ∀α. Text -> α` is the right-hand side: it is in the prelude, and
/// being `∀α` it satisfies the type each clause has to have without anyone working
/// out what that type is.
fn deconstruct_actions(
    params: &CodeActionParams,
    index: &Index,
    workspace: &Workspace,
    uri: &lsp_types::Uri,
) -> Vec<CodeAction> {
    let Some(at) = cursor(
        &TextDocumentPositionParams {
            text_document: params.text_document.clone(),
            position: params.range.start,
        },
        workspace,
    ) else {
        return Vec::new();
    };
    let Some(text) = workspace.text(&at.exact.file) else {
        return Vec::new();
    };

    // Every expression the cursor is inside of, smallest first. A path is one name
    // written across segments -- the namer splits `p.X.Y` into projections that all
    // carry the *whole* path's extent -- so several nodes share one span, and only
    // the outermost of them is what that text means. Taking an inner one would pair
    // the text `p.X.Y` with the type of `p.X`.
    let candidates = |column: u32| {
        let mut found = Vec::new();
        let mut previous = None;
        for (span, occurrence) in index.enclosing_nodes(&at.raw.file, at.raw.row, column) {
            // One line only: a `deconstruct` of something spanning lines does not
            // belong inline, and the text would not read as what was written.
            let extent = (span.location.row, span.location.column, span.end.column);
            if span.location.row != span.end.row || previous == Some(extent) {
                continue;
            }

            // A node whose type is still open says nothing about what the text *is*,
            // so it does not get to speak for it -- and the group is not closed until
            // one that does has been seen.
            if !occurrence.instantiated {
                continue;
            }
            previous = Some(extent);

            if let Some(matchable) = index.matchable_expression(occurrence) {
                found.push((
                    span.location.row,
                    span.location.column,
                    span.end.column,
                    matchable,
                ));
            }
        }
        found
    };

    // A cursor just past the end of a word is on that word -- which is where it sits
    // the moment you finish typing one, and where the caret is when you reach for
    // this. An extent ends *before* the position after it, so ask again from there.
    let mut scrutinees = candidates(at.raw.column);
    if scrutinees.is_empty() && at.raw.column > 1 {
        scrutinees = candidates(at.raw.column - 1);
    }

    // A binder is not an expression at all -- `λself.` records a position for the
    // `λ`, not for `self` -- so when nothing encloses the cursor, the name it is on
    // stands for itself.
    if scrutinees.is_empty()
        && let Some(structure) = at.structure(index, workspace)
        && let Some(matchable) = index.matchable(&structure)
    {
        let line = text.lines().nth(at.exact.row as usize - 1);
        if let Some((name, _)) = line.and_then(|line| position::word_at(line, at.exact.column)) {
            let start = at.exact.column;
            let end = start + u32::try_from(name.chars().count()).unwrap_or_default();

            // On a *binder*, taking the value apart means taking it apart where it
            // is bound: a pattern in place of the name. Replacing the name with a
            // `deconstruct` would write `λdeconstruct point into …`, which is not a
            // program -- and there is nowhere else for the expression to go, because
            // a binder has no expression around it to replace.
            if let (Some(position), Some((_, _, binder))) = (
                line.and_then(|line| binder_position(line, start)),
                at.binder(index, workspace),
            ) {
                return binder_pattern_action(
                    uri,
                    (at.exact.row, start, end),
                    &name,
                    matchable,
                    position,
                    &binder,
                    index,
                    &text,
                )
                .into_iter()
                .collect();
            }

            scrutinees.push((at.exact.row, start, end, matchable));
        }
    }

    let mut offered = Vec::new();
    let mut seen = Vec::new();
    for (row, from, to, matchable) in scrutinees {
        let Some(line) = text.lines().nth(row as usize - 1) else {
            continue;
        };
        let characters = line.chars().collect::<Vec<_>>();
        let (from, to) = (from as usize - 1, (to as usize - 1).min(characters.len()));
        if from >= to {
            continue;
        }

        let scrutinee = characters[from..to].iter().collect::<String>();
        let scrutinee = scrutinee.trim_end().to_owned();
        if scrutinee.is_empty() || seen.contains(&scrutinee) {
            continue;
        }
        seen.push(scrutinee.clone());

        let Some(mut written) = deconstruction(&scrutinee, matchable, from) else {
            continue;
        };
        if matches!(matchable, Matchable::Literal(_)) && line.trim() != scrutinee {
            // Keep any surrounding application or operator outside the last arm.
            written = format!("({written})");
        }

        offered.push(CodeAction {
            title: format!("deconstruct `{scrutinee}`"),
            kind: Some(CodeActionKind::REFACTOR),
            edit: Some(one_edit(
                uri,
                TextEdit {
                    range: Range::new(
                        Position::new(row - 1, utf16_of(&characters[..from])),
                        Position::new(
                            row - 1,
                            utf16_of(&characters[..from + scrutinee.chars().count()]),
                        ),
                    ),
                    new_text: written,
                },
            )),
            ..CodeAction::default()
        });
    }

    offered
}

/// Take a value apart where it is *bound*: replace the binder's name with a pattern.
///
/// `λpoint. point.X + point.Y` becomes `λ({ X: x; Y: y }). x + y`. Uses are
/// resolved through the index, so a shadowing binder with the same spelling is not
/// touched. A longer projection keeps the part after the field selected by the
/// pattern: `point.Stats.Health` becomes `stats.Health`.
///
/// Nothing is offered when the type has no total pattern: a binder binds, it does
/// not choose, so a coproduct with two constructors cannot be taken apart here at
/// all. That is the honest answer -- the alternative is writing something the typer
/// then rejects as inexhaustive.
#[allow(clippy::too_many_arguments)]
fn binder_pattern_action(
    uri: &lsp_types::Uri,
    (row, from, to): (u32, u32, u32),
    name: &str,
    matchable: &Matchable,
    position: BinderPosition,
    binder: &Place,
    index: &Index,
    text: &str,
) -> Option<CodeAction> {
    let pattern = position.wrap(&inline_pattern(matchable)?);

    let characters = text
        .lines()
        .nth(row as usize - 1)?
        .chars()
        .collect::<Vec<_>>();
    let (from, to) = (from as usize - 1, (to as usize - 1).min(characters.len()));

    let mut edits = vec![TextEdit {
        range: Range::new(
            Position::new(row - 1, utf16_of(&characters[..from])),
            Position::new(row - 1, utf16_of(&characters[..to])),
        ),
        new_text: pattern,
    }];
    edits.extend(binder_projection_edits(
        name, binder, matchable, index, text,
    )?);

    Some(CodeAction {
        title: format!("deconstruct `{name}` where it is bound"),
        kind: Some(CodeActionKind::REFACTOR),
        edit: Some(many_edits(uri, edits)),
        ..CodeAction::default()
    })
}

/// Replace every use of this binder that selects a field bound by the new pattern.
/// Returning `None` for a bare use suppresses the action: once the binder itself is
/// replaced by a pattern there is no whole record left for that use to name.
fn binder_projection_edits(
    name: &str,
    binder: &Place,
    matchable: &Matchable,
    index: &Index,
    text: &str,
) -> Option<Vec<TextEdit>> {
    let Matchable::Record(fields) = matchable else {
        // Constructor patterns have no named projections to rewrite. They are safe
        // only when the old binder was not used in the body.
        return index
            .occurrences_of(binder, None)
            .into_iter()
            .all(|place| place == *binder)
            .then(Vec::new);
    };

    let bindings = fields
        .iter()
        .map(|field| (field.as_str(), field.to_lowercase()))
        .collect::<HashMap<_, _>>();
    let mut edits = Vec::new();

    for place in index.occurrences_of(binder, None) {
        if place == *binder {
            continue;
        }

        let line = text.lines().nth(place.row as usize - 1)?;
        let characters = line.chars().collect::<Vec<_>>();
        let start = place.column.checked_sub(1)? as usize;
        let name_end = start.checked_add(name.chars().count())?;
        if characters.get(start..name_end)?.iter().collect::<String>() != name
            || characters.get(name_end) != Some(&'.')
        {
            return None;
        }

        let field_start = name_end + 1;
        let field_end = characters[field_start..]
            .iter()
            .position(|character| !position::is_name_character(*character))
            .map_or(characters.len(), |length| field_start + length);
        if field_start == field_end {
            return None;
        }

        let field = characters[field_start..field_end]
            .iter()
            .collect::<String>();
        let binding = bindings.get(field.as_str())?;
        // The source looks like a projection, and the typed index agrees. This
        // avoids treating unrelated punctuation as a field access.
        index.projection(&place, &field)?;

        edits.push(TextEdit {
            range: Range::new(
                Position::new(place.row - 1, utf16_of(&characters[..start])),
                Position::new(place.row - 1, utf16_of(&characters[..field_end])),
            ),
            new_text: binding.clone(),
        });
    }

    edits.sort_by_key(|edit| (edit.range.start.line, edit.range.start.character));
    edits.dedup_by(|left, right| left.range == right.range);
    Some(edits)
}

/// The `deconstruct` itself, laid out as this language lays one out: the clauses
/// indented under it, and the `|` of each one after the first back at the column the
/// expression being replaced started at.
fn deconstruction(scrutinee: &str, matchable: &Matchable, column: usize) -> Option<String> {
    let clauses = match matchable {
        Matchable::Coproduct(constructors) => constructors
            .iter()
            .map(|(constructor, binders)| {
                let pattern = constructor_pattern(constructor, binders);
                format!("{pattern} -> omg_wtf_bbq \"{constructor}\"")
            })
            .collect::<Vec<_>>(),

        // One shape, so one clause -- and it is still exhaustive.
        Matchable::Record(fields) => {
            vec![format!(
                "{} -> omg_wtf_bbq \"{scrutinee}\"",
                record_pattern(fields)
            )]
        }
        Matchable::Literal(example) => vec![format!("{example} -> ???"), "otherwise -> ???".into()],
    };

    if clauses.is_empty() {
        return None;
    }

    let margin = " ".repeat(column);
    let mut written = format!("deconstruct {scrutinee} into");
    for (index, clause) in clauses.iter().enumerate() {
        let lead = if index == 0 { "  " } else { "| " };
        written.push_str(&format!("\n{margin}{lead}{clause}"));
    }
    Some(written)
}

/// `{ X: x; Y: y }`. Semicolons, because a record pattern written on one line is
/// separated by them -- the layout that separates a multi-line one is not available
/// inside a lambda's parentheses.
fn record_pattern(fields: &[String]) -> String {
    let bound = fields
        .iter()
        .map(|field| format!("{field}: {}", field.to_lowercase()))
        .collect::<Vec<_>>()
        .join("; ");
    format!("{{ {bound} }}")
}

/// `Wrap n`, `Cons head tail`.
fn constructor_pattern(constructor: &str, binders: &[String]) -> String {
    let bound = binders
        .iter()
        .map(|binder| format!(" {binder}"))
        .collect::<String>();
    format!("{constructor}{bound}")
}

/// A pattern that may stand where a *name* stands, taking the value apart as it is
/// bound rather than after it.
///
/// Only a pattern that matches every value of its type may: a binder binds, it does
/// not choose. A record has one shape and a coproduct with one constructor has one
/// shape, so both are total. A coproduct with more than one does not, and writing
/// one here is exactly what the typer rejects as "this deconstruction is not
/// exhaustive" -- so nothing is offered for it.
fn inline_pattern(matchable: &Matchable) -> Option<String> {
    match matchable {
        Matchable::Record(fields) if !fields.is_empty() => Some(record_pattern(fields)),
        Matchable::Coproduct(constructors) => match constructors.as_slice() {
            [(constructor, binders)] => Some(constructor_pattern(constructor, binders)),
            _ => None,
        },
        Matchable::Record(_) | Matchable::Literal(_) => None,
    }
}

/// Where a binder stands, which decides how a pattern may be written there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinderPosition {
    /// `λpoint.` -- a parameter that is not a plain name has to be parenthesised.
    LambdaParameter,
    /// `let point = …` -- the pattern stands as it is.
    LetBinding,
}

impl BinderPosition {
    /// The pattern as it has to be written in this position.
    fn wrap(self, pattern: &str) -> String {
        match self {
            Self::LambdaParameter => format!("({pattern})"),
            Self::LetBinding => pattern.to_owned(),
        }
    }
}

/// Whether the name starting at `start` (a 1-based character column) is a binder,
/// and if so what kind -- read from what stands before it on the line.
///
/// A `let` says so directly. A lambda may not: `λa b c.` binds three names and only
/// the first has the `λ` beside it, so the scan walks back over any parameters
/// already written. Anything else -- a `|` of a match clause, the start of a line --
/// is not a binder this action has anything to say about.
fn binder_position(line: &str, start: u32) -> Option<BinderPosition> {
    let characters = line.chars().collect::<Vec<_>>();
    let mut at = (start as usize).saturating_sub(1).min(characters.len());

    loop {
        while at > 0 && characters[at - 1].is_whitespace() {
            at -= 1;
        }

        let end = at;
        while at > 0 && position::is_name_character(characters[at - 1]) {
            at -= 1;
        }
        let word = characters[at..end].iter().collect::<String>();

        match word.as_str() {
            "let" | "let*" | "let+" => return Some(BinderPosition::LetBinding),
            "lambda" => return Some(BinderPosition::LambdaParameter),
            // A parameter already written: keep walking back to whatever introduced
            // it. Nothing else can stand between a `λ` and its parameters.
            _ if !word.is_empty() => continue,
            // Not a word: the only thing that may stand here is the lambda itself.
            _ => {
                return (at > 0 && characters[at - 1] == 'λ')
                    .then_some(BinderPosition::LambdaParameter);
            }
        }
    }
}

fn utf16_of(characters: &[char]) -> u32 {
    characters.iter().map(|c| c.len_utf16() as u32).sum()
}

/// Offer to write down the type a declaration already has. Only for a term declared
/// without a signature: one that has a signature has nothing to add.
///
/// Anywhere on the declaration's line counts. A code action is asked for wherever the
/// cursor happens to be, and "on the name itself" is a rule nobody knows they are
/// following.
fn signature_action(
    params: &CodeActionParams,
    index: &Index,
    workspace: &Workspace,
    uri: &lsp_types::Uri,
) -> Option<CodeAction> {
    let path = uri::to_path(&params.text_document.uri)?;
    let text = workspace.text(&path)?;
    let rows = params.range.start.line + 1..=params.range.end.line + 1;

    let (name, place) = index
        .declarations(&path)
        .iter()
        .filter(|(_, place)| rows.contains(&place.row))
        .find_map(|(_, place)| Some((index.declared_name(place)?, place.clone())))
        .filter(|(name, _)| !index.has_signature(name))?;

    let type_of = &index.at(&place)?.type_of;

    // A signature is part of its declaration -- `f :: T := …` -- not a line of its
    // own: a bare `f :: T` above the definition does not parse. So the edit goes
    // between the name and the `:=`.
    let line = text.lines().nth(place.row as usize - 1)?;
    let (_, after_name) = position::word_at(line, place.column)?;
    let column = line[..after_name].chars().count() as u32;

    Some(CodeAction {
        title: format!("add signature `{} :: {type_of}`", name.member.as_str()),
        kind: Some(CodeActionKind::REFACTOR),
        edit: Some(one_edit(
            uri,
            TextEdit {
                range: Range::new(
                    Position::new(place.row - 1, column),
                    Position::new(place.row - 1, column),
                ),
                new_text: format!(" :: {type_of}"),
            },
        )),
        ..CodeAction::default()
    })
}

/// Where a `use` belongs: under the last one, or at the top of the file.
fn use_line(text: &str, module: &marmelade_compiler::parser::IdentifierPath) -> TextEdit {
    let row = text
        .lines()
        .enumerate()
        .filter(|(_, line)| line.trim_start().starts_with("use "))
        .map(|(row, _)| row as u32 + 1)
        .last()
        .unwrap_or(0);

    // Every module hangs under `Root` internally; nobody writes that.
    let module = module.to_string();
    let module = module.strip_prefix("Root.").unwrap_or(&module);

    TextEdit {
        range: Range::new(Position::new(row, 0), Position::new(row, 0)),
        new_text: format!("use {module}.\n"),
    }
}

fn one_edit(uri: &lsp_types::Uri, edit: TextEdit) -> WorkspaceEdit {
    many_edits(uri, vec![edit])
}

fn many_edits(uri: &lsp_types::Uri, edits: Vec<TextEdit>) -> WorkspaceEdit {
    WorkspaceEdit {
        changes: Some(HashMap::from([(uri.clone(), edits)])),
        ..WorkspaceEdit::default()
    }
}

/// What the editor is told a name is. The order is the legend: a token's type is an
/// index into this.
const TOKEN_TYPES: [SemanticTokenType; 5] = [
    SemanticTokenType::TYPE,
    SemanticTokenType::ENUM_MEMBER,
    SemanticTokenType::PROPERTY,
    SemanticTokenType::FUNCTION,
    SemanticTokenType::VARIABLE,
];

const fn token_type(kind: Kind) -> u32 {
    match kind {
        Kind::Type => 0,
        Kind::Constructor => 1,
        Kind::Field => 2,
        Kind::Global => 3,
        Kind::Local => 4,
    }
}

/// The arguments a signature takes: what its arrows separate, at the top level.
/// Everything inside brackets belongs to one of them, and a `∀`/`|-` prefix belongs
/// to none.
fn arrow_parts(signature: &str) -> Vec<String> {
    let body = signature
        .rsplit_once("|- ")
        .map_or(signature, |(_, body)| body);
    let body = body.rsplit_once(":: ").map_or(body, |(_, body)| body);
    let body = match body.strip_prefix('\u{2200}') {
        Some(rest) => rest.split_once(". ").map_or(body, |(_, body)| body),
        None => body,
    };

    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut part = String::new();
    let mut characters = body.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            '-' if depth == 0 && characters.peek() == Some(&'>') => {
                characters.next();
                parts.push(part.trim().to_owned());
                part = String::new();
                continue;
            }
            _ => {}
        }
        part.push(character);
    }

    // Whatever is left in `part` is what the call *returns* -- deliberately not
    // pushed: a return is not a parameter.
    parts.retain(|part| !part.is_empty());
    parts
}

fn is_a_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().all(position::is_name_character)
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && Keyword::try_from_identifier(name).is_none()
}

fn starts_upper(name: &str) -> bool {
    name.starts_with(char::is_uppercase)
}

fn span_of(place: &Place, text: &str) -> Range {
    let at = marmelade_compiler::lexer::SourceLocation {
        row: place.row,
        column: place.column,
    };
    range_at(Some(text), at, at)
}
