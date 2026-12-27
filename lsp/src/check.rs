//! Running the compiler's front end and turning its verdict into diagnostics.
//!
//! One check covers a whole program, so the file a diagnostic lands on is not
//! necessarily the file that was edited: break a library module and the error
//! surfaces wherever it is first used.

use std::{
    collections::HashMap,
    panic::{self, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use lsp_server::{ErrorCode, Message, Notification, RequestId, Response};
use lsp_types::{
    Diagnostic, DiagnosticSeverity, PublishDiagnosticsParams, Range,
    notification::{Notification as _, PublishDiagnostics},
};
use marmelade_compiler::{
    compiler::{Backend, CompilationError, Compiler, ExecutionProfile},
    lexer::SourceLocation,
    parser::{ParseError, Parsed},
    phase::SymbolTable,
    source_map,
    typer::{EditorElaboration, Elaborated},
};

use crate::{
    index::{Index, Kind, declared_module_members},
    position::range_at,
    uri,
    workspace::Program,
};

pub struct Request {
    pub program: Program,
    pub buffers: HashMap<PathBuf, String>,
    pub versions: HashMap<PathBuf, i32>,
    /// Every file the editor has open, so a fixed error's squiggle is withdrawn
    /// from wherever it used to be.
    pub open: Vec<PathBuf>,
    /// A check nobody asked for: run to fill the library cache, and keep its
    /// results to itself. The user has not opened this program -- diagnostics
    /// about it would be noise, and an index of it would answer questions about
    /// the wrong program until the first real check lands.
    pub warm_up: bool,
}

pub type Query =
    Box<dyn FnOnce(&Elaborated, &dyn Fn() -> bool) -> Option<serde_json::Value> + Send>;

enum Work {
    Check {
        revision: u64,
        request: Request,
        ready_at: Instant,
    },
    Query {
        revision: u64,
        id: RequestId,
        run: Query,
        canceled: Arc<AtomicBool>,
    },
}

/// A single worker running checks off the message loop. One at a time, latest
/// wins: a check is seconds of work, and the answer to input that arrived while
/// it ran is the one worth computing.
pub struct Checker {
    requests: mpsc::Sender<Work>,
    /// Incremented before every requested check. The worker uses this to discard
    /// a result computed from text that changed while the compiler was running.
    latest_check: Arc<AtomicU64>,
    queries: Arc<Mutex<HashMap<RequestId, Arc<AtomicBool>>>>,
}

/// What the editor's questions are answered from, replaced wholesale by each
/// successful check. Shared with the message loop, which reads it to serve hover,
/// go-to-definition and the rest without doing any work of its own.
pub type SharedIndex = Arc<Mutex<Index>>;

impl Checker {
    pub fn spawn(index: SharedIndex, publish: impl Fn(Message) + Send + 'static) -> Self {
        let (sender, receiver) = mpsc::channel::<Work>();
        let latest_check = Arc::new(AtomicU64::new(0));
        let worker_latest_check = latest_check.clone();
        let queries = Arc::new(Mutex::new(HashMap::new()));
        let worker_queries = queries.clone();

        thread::spawn(move || {
            // The last check's result, carried into the next one. This is the
            // difference between a check costing half a second and costing a
            // twentieth of one: what a keystroke changed is one declaration, and
            // everything else is taken over as it stands. See
            // `notes/incremental-checking.md`.
            let mut previous = Elaborated::default();
            let mut pending = None;

            loop {
                let work = match pending.take() {
                    Some(work) => work,
                    None => match receiver.recv() {
                        Ok(work) => work,
                        Err(_) => break,
                    },
                };

                let (mut revision, mut request, mut ready_at) = match work {
                    Work::Check {
                        revision,
                        request,
                        ready_at,
                    } => (revision, request, ready_at),
                    Work::Query {
                        revision,
                        id,
                        run,
                        canceled,
                    } => {
                        let is_current = || {
                            !canceled.load(Ordering::Acquire)
                                && revision == worker_latest_check.load(Ordering::Acquire)
                        };
                        let result = is_current().then(|| run(&previous, &is_current)).flatten();
                        worker_queries.lock().unwrap().remove(&id);
                        // Code actions may include edits. Only send them while
                        // the snapshot used to compute them is still current.
                        let response = if canceled.load(Ordering::Acquire) {
                            Response::new_err(
                                id,
                                ErrorCode::RequestCanceled as i32,
                                "Request canceled".into(),
                            )
                        } else {
                            Response::new_ok(id, if is_current() { result } else { None })
                        };
                        publish(Message::Response(response));
                        continue;
                    }
                };

                // Edits extend the wait until typing pauses. A query that needs
                // the fresh index can bring its check forward.
                while let Ok(newer) =
                    receiver.recv_timeout(ready_at.saturating_duration_since(Instant::now()))
                {
                    match newer {
                        Work::Check {
                            revision: newer_revision,
                            request: newer,
                            ready_at: newer_ready_at,
                        } => {
                            revision = newer_revision;
                            request = newer;
                            ready_at = newer_ready_at;
                        }
                        query @ Work::Query { .. } => {
                            pending = Some(query);
                            break;
                        }
                    }
                }

                if revision != worker_latest_check.load(Ordering::Acquire) {
                    continue;
                }

                let messages = run(
                    request,
                    &mut previous,
                    &index,
                    revision,
                    &worker_latest_check,
                );
                for message in messages {
                    // A result for an older editor buffer is worse than silence:
                    // without this guard, a parse error from a half-written form
                    // can arrive after the form has become valid and remain visible
                    // until the newer, potentially expensive check finishes.
                    if revision != worker_latest_check.load(Ordering::Acquire) {
                        break;
                    }
                    publish(message);
                }
            }
        });

        Self {
            requests: sender,
            latest_check,
            queries,
        }
    }

    pub fn request(&self, request: Request, delay: Duration) {
        let revision = self.latest_check.fetch_add(1, Ordering::AcqRel) + 1;
        let ready_at = Instant::now() + delay;
        let _ = self.requests.send(Work::Check {
            revision,
            request,
            ready_at,
        });
    }

    pub fn query(&self, id: RequestId, run: Query) -> bool {
        let revision = self.latest_check.load(Ordering::Acquire);
        let canceled = Arc::new(AtomicBool::new(false));
        let mut queries = self.queries.lock().unwrap();
        queries.insert(id.clone(), canceled.clone());
        if self
            .requests
            .send(Work::Query {
                revision,
                id: id.clone(),
                run,
                canceled,
            })
            .is_err()
        {
            queries.remove(&id);
            return false;
        }
        true
    }

    pub fn cancel(&self, id: &RequestId) {
        if let Some(canceled) = self.queries.lock().unwrap().get(id) {
            canceled.store(true, Ordering::Release);
        }
    }
}

/// Check a temporary buffer using the warm context on the checker thread.
/// The temporary program's index and elaboration belong only to this query.
pub fn speculate(
    program: &Program,
    buffers: &HashMap<PathBuf, String>,
    previous: &Elaborated,
) -> Option<Index> {
    let compiler = editor_compiler(program);

    panic::catch_unwind(AssertUnwindSafe(|| {
        source_map::reset();
        source_map::with_overlay(buffers.clone(), || {
            let parsed = compiler.parse_compilation_unit().ok()?;
            let (EditorElaboration { symbols, .. }, name_errors) =
                compiler.check_for_editor(parsed, previous).ok()?;

            let mut index = Index::build(&symbols);
            index.mark_unknown_names(&name_errors);
            index.built_from(buffers);
            Some(index)
        })
    }))
    .ok()
    .flatten()
}

/// Load module declarations for completion even when the real buffer is too
/// incomplete to check. Member names and written signatures are in the parsed
/// table, so there is no need to elaborate any of the imported bodies.
pub fn imported_module_members(
    program: &Program,
    buffers: HashMap<PathBuf, String>,
    written: &[String],
) -> Vec<(String, Kind, String)> {
    let compiler = editor_compiler(program);
    panic::catch_unwind(AssertUnwindSafe(|| {
        source_map::reset();
        source_map::with_overlay(buffers, || {
            let parsed = compiler.parse_compilation_unit().ok()?;
            let symbols = SymbolTable::<Parsed>::import_compilation_unit(parsed).ok()?;
            Some(declared_module_members(&symbols, written))
        })
    }))
    .ok()
    .flatten()
    .unwrap_or_default()
}

fn editor_compiler(program: &Program) -> Compiler {
    Compiler {
        library_path: program.library.clone(),
        source_path: program.source.clone(),
        backend: Backend::Scheme,
        profile: ExecutionProfile::Host,
        capability_config: None,
        provider_plan: None,
        requirements_report: None,
        output_file: None,
    }
}

fn run(
    request: Request,
    previous: &mut Elaborated,
    index: &SharedIndex,
    revision: u64,
    latest_check: &AtomicU64,
) -> Vec<Message> {
    let Request {
        program,
        buffers,
        versions,
        open,
        warm_up,
    } = request;

    let compiler = editor_compiler(&program);

    // The front end still panics in places (the typer's remaining `unreachable!`s
    // and friends). A panic must not take the server down with it, and which one
    // fired is worth knowing -- the default hook still logs it to stderr.
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        // The source map only grows, so a long-lived server has to clear it between
        // checks; the previous run's diagnostics were built before this point.
        source_map::reset();
        source_map::with_overlay(buffers.clone(), || {
            let parsed = match compiler.parse_compilation_unit() {
                Ok(parsed) => parsed,
                Err(error) => return located_diagnostics(&error, &program, &buffers),
            };

            // What the last check left behind, whatever it was about: every
            // declaration in it carries a digest of the text it was elaborated
            // from, so this check works out for itself what is still true --
            // including when the edit was to a library module, or to another
            // program entirely.
            match compiler.check_for_editor(parsed, previous) {
                Ok((
                    EditorElaboration {
                        symbols,
                        reusable,
                        errors,
                    },
                    name_errors,
                )) => {
                    if let Some(reusable) = reusable {
                        *previous = reusable;
                    }
                    // Built here, on the worker: `FileId`s resolve to paths through
                    // the source map, which is thread-local and is about to be
                    // cleared by the next check.
                    if !warm_up && revision == latest_check.load(Ordering::Acquire) {
                        let mut next = Index::build(&symbols);
                        next.mark_unknown_names(&name_errors);
                        next.partial = !errors.0.is_empty();
                        // What it was built from, so a question asked after an edit
                        // can tell that the answer would be about the old text.
                        next.built_from(&buffers);
                        if let Ok(mut published) = index.lock()
                            && revision == latest_check.load(Ordering::Acquire)
                        {
                            std::mem::swap(&mut *published, &mut next);
                        }
                    }
                    let mut diagnostics = located_diagnostics(
                        &CompilationError::NameErrors(name_errors),
                        &program,
                        &buffers,
                    );
                    diagnostics.extend(located_diagnostics(
                        &CompilationError::TypeErrors(errors),
                        &program,
                        &buffers,
                    ));
                    diagnostics
                }
                Err(error) => located_diagnostics(&error, &program, &buffers),
            }
        })
    }));

    // A warm-up says nothing: whatever it found -- an error, a panic, a clean bill
    // of health -- is about a program the user has not opened. What it came for is
    // the elaborated library, and that is already in `library`.
    if warm_up {
        return Vec::new();
    }

    let faults = match outcome {
        Ok(faults) => faults,
        Err(payload) => vec![internal_error(&program, &payload)],
    };

    publish(faults, &open, &program, &versions)
}

/// Where a diagnostic goes and what it says.
struct Located {
    file: PathBuf,
    diagnostic: Diagnostic,
}

/// Everything wrong with the program, as diagnostics. Elaboration reports every
/// term that failed, not just the first, so this is a list.
fn located_diagnostics(
    error: &CompilationError,
    program: &Program,
    buffers: &HashMap<PathBuf, String>,
) -> Vec<Located> {
    match error {
        CompilationError::ParseErrors { path, errors } => errors
            .iter()
            .map(|error| {
                diagnostic_at(
                    path.clone(),
                    parse_error_span(error),
                    &format!("parse error: {error}"),
                    buffers,
                )
            })
            .collect(),

        CompilationError::NameErrors(errors) => errors
            .iter()
            .map(|error| {
                let file =
                    source_map::path_of(error.parse_info.file).unwrap_or_else(|| root_of(program));
                let span = (error.parse_info.location, error.parse_info.end);
                diagnostic_at(file, Some(span), &format!("name error: {error}"), buffers)
            })
            .collect(),

        CompilationError::TypeErrors(errors) => errors
            .0
            .iter()
            .map(|error| {
                let file =
                    source_map::path_of(error.parse_info.file).unwrap_or_else(|| root_of(program));
                let span = (error.parse_info.location, error.parse_info.end);
                diagnostic_at(file, Some(span), &format!("type error: {error}"), buffers)
            })
            .collect(),
        other => vec![located_diagnostic(other, program, buffers)],
    }
}

fn located_diagnostic(
    error: &CompilationError,
    program: &Program,
    buffers: &HashMap<PathBuf, String>,
) -> Located {
    let (file, span) = match error {
        CompilationError::ParseError { path, error } => (path.clone(), parse_error_span(error)),

        CompilationError::NameError(error) => (
            source_map::path_of(error.parse_info.file).unwrap_or_else(|| root_of(program)),
            Some((error.parse_info.location, error.parse_info.end)),
        ),

        CompilationError::TypeError(error) => (
            source_map::path_of(error.parse_info.file).unwrap_or_else(|| root_of(program)),
            Some((error.parse_info.location, error.parse_info.end)),
        ),

        // A missing `start`, an unsatisfiable dependency, an unreadable file: real,
        // and about the program rather than about a place in it.
        _ => (root_of(program), None),
    };

    diagnostic_at(file, span, &error.to_string(), buffers)
}

/// One diagnostic, wherever it came from.
fn diagnostic_at(
    file: PathBuf,
    span: Option<(SourceLocation, SourceLocation)>,
    message: &str,
    buffers: &HashMap<PathBuf, String>,
) -> Located {
    let text = source_text(&file, buffers);
    let (location, end) = span.unwrap_or_else(|| {
        let start = SourceLocation { row: 1, column: 1 };
        (start, start)
    });

    Located {
        diagnostic: Diagnostic {
            range: range_at(text.as_deref(), location, end),
            severity: Some(DiagnosticSeverity::ERROR),
            source: Some("lady".to_owned()),
            message: readable(message, &file, location),
            ..Diagnostic::default()
        },
        file,
    }
}

/// Where a parse error goes, and how far it reaches: a fault knows the token it
/// tripped on, so its squiggle covers that token rather than one character of it.
fn parse_error_span(error: &ParseError) -> Option<(SourceLocation, SourceLocation)> {
    match error {
        ParseError::Fault { at, .. } => Some((at.location, at.end)),
        ParseError::ExpectedIdentifier(token) => Some((token.position, token.end)),
        other => parse_error_location(other).map(|at| (at, at)),
    }
}

fn parse_error_location(error: &ParseError) -> Option<SourceLocation> {
    match error {
        ParseError::Fault { at, .. } => Some(at.location),
        ParseError::Expected { position, .. } => Some(*position),
        ParseError::ExpectedIdentifier(token) => Some(token.position),
        ParseError::UnconsumedInput { position, .. } => Some(*position),
        ParseError::ConfinementModifierOnForeignTerm { position } => Some(*position),
        ParseError::EmptyRequirementSet { position }
        | ParseError::DuplicateRequirement { position, .. }
        | ParseError::RequirementSetOnForeignType { position } => Some(*position),
        _ => None,
    }
}

fn internal_error(program: &Program, payload: &Box<dyn std::any::Any + Send>) -> Located {
    let what = payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown".to_owned());

    Located {
        file: root_of(program),
        diagnostic: Diagnostic {
            range: Range::default(),
            severity: Some(DiagnosticSeverity::ERROR),
            source: Some("lady".to_owned()),
            message: format!(
                "internal error: the compiler panicked while checking this program.\n{what}"
            ),
            ..Diagnostic::default()
        },
    }
}

/// One diagnostic, published to its file; every other open file gets an empty list,
/// which is how a diagnostic is withdrawn once it is fixed.
fn publish(
    faults: Vec<Located>,
    open: &[PathBuf],
    program: &Program,
    versions: &HashMap<PathBuf, i32>,
) -> Vec<Message> {
    let mut files = open.to_vec();
    for fault in &faults {
        if !files.contains(&fault.file) {
            files.push(fault.file.clone());
        }
    }
    if files.is_empty() {
        files.push(root_of(program));
    }

    files
        .into_iter()
        .filter_map(|file| {
            let diagnostics = faults
                .iter()
                .filter(|fault| fault.file == file)
                .map(|fault| fault.diagnostic.clone())
                .collect::<Vec<_>>();
            let uri = uri::from_path(&file)?;
            Some(Message::Notification(Notification::new(
                PublishDiagnostics::METHOD.to_owned(),
                PublishDiagnosticsParams {
                    uri,
                    diagnostics,
                    version: versions.get(&file).copied(),
                },
            )))
        })
        .collect()
}

fn root_of(program: &Program) -> PathBuf {
    program.source.join("Root.lady")
}

fn source_text(file: &Path, buffers: &HashMap<PathBuf, String>) -> Option<String> {
    buffers
        .get(file)
        .cloned()
        .or_else(|| std::fs::read_to_string(file).ok())
}

/// The compiler writes for a terminal: it names the file, the line and the column,
/// and quotes the source with a caret under it. An editor supplies all of that
/// itself, and a diagnostic that repeats it is unreadable in a hover. Strip both,
/// by exact match on what the compiler emitted for this file and position.
fn readable(message: &str, file: &Path, location: SourceLocation) -> String {
    let path = file.display();
    let SourceLocation { row, column } = location;

    let message = message
        // `Located`: `<path>:<row>:<col>: <message>`.
        .replace(&format!("{path}:{row}:{column}: "), "")
        // `CompilationError::ParseError`: `parse error in <path>: <message>`.
        .replace(&format!("in {path}: "), ": ")
        // `ParseError::Fault`, whose own `Display` leads with the position.
        .replace(&format!("{row}:{column}: "), "");

    without_quoted_source(&message, row)
}

/// Drop the quoted source line and caret the compiler appends to a message.
/// Matched on the exact gutter the source map emits for this row, so a message
/// that merely contains a `|` is left alone.
fn without_quoted_source(message: &str, row: u32) -> String {
    let gutter = format!("{row:>6} | ");
    message
        .lines()
        .take_while(|line| !line.starts_with(&gutter))
        .collect::<Vec<_>>()
        .join("\n")
        .trim_end()
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use lsp_types::Position;

    #[test]
    fn cancel_skips_queued_queries_and_discards_in_flight_results() {
        let (responses, received) = mpsc::channel();
        let checker = Checker::spawn(Arc::new(Mutex::new(Index::default())), move |message| {
            responses.send(message).unwrap();
        });
        let (started, running) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        let in_flight = RequestId::from(1);
        let queued = RequestId::from("queued".to_owned());
        let timeout = Duration::from_secs(5);

        assert!(checker.query(
            in_flight.clone(),
            Box::new(move |_, is_current| {
                started.send(()).unwrap();
                paused.recv_timeout(timeout).unwrap();
                assert!(!is_current());
                Some(serde_json::Value::Bool(true))
            }),
        ));
        running.recv_timeout(timeout).unwrap();
        assert!(checker.query(
            queued.clone(),
            Box::new(|_, _| { panic!("a canceled query should never start") })
        ));
        checker.cancel(&in_flight);
        checker.cancel(&queued);
        resume.send(()).unwrap();

        for id in [in_flight, queued] {
            let Message::Response(response) = received.recv_timeout(timeout).unwrap() else {
                panic!("expected a cancellation response");
            };
            assert_eq!(response.id, id);
            assert_eq!(
                response.response_result.unwrap_err().code,
                ErrorCode::RequestCanceled as i32
            );
        }
    }

    /// A node with no recorded extent -- `end == location` -- still underlines the
    /// name that starts there, which is what every position used to mean.
    #[test]
    fn a_range_covers_the_name_at_the_position() {
        let source = "mag2 :: Point -> Int := λp. p.X\n";
        // 1-based column 9 is `Point`.
        let at = SourceLocation { row: 1, column: 9 };
        let range = range_at(Some(source), at, at);
        assert_eq!(range.start, Position::new(0, 8));
        assert_eq!(range.end, Position::new(0, 13));
    }

    #[test]
    fn a_range_is_counted_in_utf16_units() {
        // `λ` is one UTF-16 unit, so the columns agree; an astral character is two.
        let source = "f := λx. \"🌍\" ++ name\n";
        let characters = source.chars().position(|c| c == 'n').expect("name") + 1;
        let at = SourceLocation {
            row: 1,
            column: characters as u32,
        };
        let range = range_at(Some(source), at, at);
        assert_eq!(range.end.character - range.start.character, 4);
        assert!(range.start.character > characters as u32 - 1);
    }

    /// A node that knows its extent underlines exactly that, name or not.
    #[test]
    fn a_range_covers_a_recorded_extent_exactly() {
        let source = "total :: Int := add 1 (add 2 3)\n";
        let call = source.find("add 1").expect("the call") as u32 + 1;
        let range = range_at(
            Some(source),
            SourceLocation {
                row: 1,
                column: call,
            },
            SourceLocation {
                row: 1,
                column: source.trim_end().chars().count() as u32 + 1,
            },
        );
        assert_eq!(range.start, Position::new(0, call - 1));
        assert_eq!(
            range.end,
            Position::new(0, source.trim_end().chars().count() as u32)
        );
    }

    #[test]
    fn the_quoted_source_is_stripped_but_a_pipe_in_a_message_is_not() {
        let message = "3:5: cannot unify\n       left:  A | B\n       right: C\n     3 | foo := bar\n         ^";
        assert_eq!(
            without_quoted_source(message, 3),
            "3:5: cannot unify\n       left:  A | B\n       right: C"
        );
    }
}
