//! The Zed side of Marmelade support.
//!
//! Highlighting needs no code -- it is the grammar and the queries. This exists to
//! point Zed at the `lady-lsp` binary and to tell that server where the standard
//! library lives, which is the one thing it cannot work out on its own.

use zed_extension_api::{
    self as zed,
    lsp::{Completion, CompletionKind},
    serde_json,
    settings::LspSettings,
    CodeLabel, CodeLabelSpan, LanguageServerId, Result, Worktree,
};

struct Marmelade;

/// The server binary, as named in `extension.toml`.
const SERVER: &str = "lady-lsp";

/// Where `--library` points when nothing says otherwise: the layout of the
/// Marmelade repository itself.
const DEFAULT_LIBRARY: &str = "ladies/stdlib";

impl zed::Extension for Marmelade {
    fn new() -> Self {
        Self
    }

    fn language_server_command(
        &mut self,
        id: &LanguageServerId,
        worktree: &Worktree,
    ) -> Result<zed::Command> {
        let configured = settings(id, worktree)
            .and_then(|settings| settings.binary)
            .and_then(|binary| binary.path)
            .or_else(|| worktree.which(SERVER));

        let command = match configured {
            Some(command) => command,
            // Building the compiler leaves the server here, so a checkout of the
            // Marmelade repository needs neither a PATH entry nor configuration.
            // Only a directory has a `target/` under it: opening a lone file makes
            // the file itself the worktree root, and guessing from that would fail
            // as a spawn error rather than as advice.
            None if !worktree.root_path().ends_with(".lady") => {
                format!("{}/target/release/{SERVER}", worktree.root_path())
            }
            None => {
                return Err(format!(
                    "`{SERVER}` was not found. Put it on PATH (`cargo install --path lsp` \
                     in the Marmelade repository), open that repository as a folder, or set \
                     `\"lsp\": {{ \"{SERVER}\": {{ \"binary\": {{ \"path\": \"…\" }} }} }}` \
                     in your Zed settings."
                ));
            }
        };

        Ok(zed::Command {
            command,
            args: Vec::new(),
            env: Vec::new(),
        })
    }

    fn language_server_initialization_options(
        &mut self,
        id: &LanguageServerId,
        worktree: &Worktree,
    ) -> Result<Option<serde_json::Value>> {
        // Anything the user configured wins outright: they may be pointing at a
        // library outside the worktree entirely.
        if let Some(options) =
            settings(id, worktree).and_then(|settings| settings.initialization_options)
        {
            return Ok(Some(options));
        }

        Ok(Some(serde_json::json!({
            "library": format!("{}/{DEFAULT_LIBRARY}", worktree.root_path()),
        })))
    }

    fn label_for_completion(
        &self,
        _language_server_id: &LanguageServerId,
        completion: Completion,
    ) -> Option<CodeLabel> {
        completion_label(completion)
    }
}

fn settings(id: &LanguageServerId, worktree: &Worktree) -> Option<LspSettings> {
    LspSettings::for_worktree(id.as_ref(), worktree).ok()
}

/// Present completions like Zed's Rust support: the name and its type form one
/// syntax-highlighted row, while filtering still considers only the name.
fn completion_label(completion: Completion) -> Option<CodeLabel> {
    let Completion {
        label,
        label_details,
        kind,
        detail,
        ..
    } = completion;
    let detail = label_details
        .as_ref()
        .and_then(|details| details.description.as_deref())
        .or(detail.as_deref())
        .map(str::trim)
        .filter(|detail| !detail.is_empty())
        .map(|detail| detail.replace('\n', " "));

    match (kind, detail) {
        (Some(CompletionKind::Field | CompletionKind::Property), Some(detail)) => {
            // A declaration inside braces is a record field to the Marmelade
            // grammar, so the name receives the property colour and the rest is
            // highlighted as a type annotation.
            typed_code_label(&label, &detail, "{ ", " }")
        }
        (Some(CompletionKind::Function | CompletionKind::Method), Some(detail)) => {
            typed_code_label(&label, &detail, "", " := ???")
        }
        (
            Some(CompletionKind::Variable | CompletionKind::Constant | CompletionKind::Value),
            Some(detail),
        ) => Some(variable_code_label(&label, &detail, kind?)),
        (kind, _) => {
            let highlight = match kind? {
                CompletionKind::Class | CompletionKind::Interface => "type",
                CompletionKind::Constructor => "type",
                CompletionKind::Field | CompletionKind::Property => "property",
                CompletionKind::Function | CompletionKind::Method => "function",
                CompletionKind::Variable => "variable",
                CompletionKind::Constant | CompletionKind::Value => "constant",
                CompletionKind::Keyword => "keyword",
                _ => return None,
            };
            let length = label.len();
            Some(CodeLabel {
                code: String::new(),
                spans: vec![CodeLabelSpan::literal(label, Some(highlight.to_owned()))],
                filter_range: (0..length).into(),
            })
        }
    }
}

/// Put `name :: type` inside enough source for Tree-sitter to identify every
/// token, but display only the declaration head.
fn typed_code_label(name: &str, detail: &str, prefix: &str, suffix: &str) -> Option<CodeLabel> {
    let shown = format!("{name} :: {detail}");
    let start = prefix.len();
    let end = start + shown.len();
    Some(CodeLabel {
        code: format!("{prefix}{shown}{suffix}"),
        spans: vec![CodeLabelSpan::code_range(start..end)],
        filter_range: (0..name.len()).into(),
    })
}

/// Local values need an explicit name span: a declaration at the top level would
/// otherwise colour their name as a function. Its type still comes from parsed
/// Marmelade source.
fn variable_code_label(name: &str, detail: &str, kind: CompletionKind) -> CodeLabel {
    let type_prefix = "value :: ";
    let code = format!("{type_prefix}{detail} := ???");
    let type_start = type_prefix.len();
    let type_end = type_start + detail.len();
    let highlight = match kind {
        CompletionKind::Constant | CompletionKind::Value => "constant",
        _ => "variable",
    };

    CodeLabel {
        code,
        spans: vec![
            CodeLabelSpan::literal(name, Some(highlight.to_owned())),
            CodeLabelSpan::literal(" :: ", None),
            CodeLabelSpan::code_range(type_start..type_end),
        ],
        filter_range: (0..name.len()).into(),
    }
}

zed::register_extension!(Marmelade);
