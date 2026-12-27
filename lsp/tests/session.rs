//! Drives the server the way an editor does: over stdio, in LSP framing.
//!
//! The unit tests cover the pieces; this covers the wiring -- that a broken
//! program produces a diagnostic on the right line and that fixing it withdraws
//! the diagnostic again.

use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

struct Server {
    process: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    id: i64,
}

impl Server {
    fn start(repository: &Path) -> Self {
        Self::launch(Command::new(env!("CARGO_BIN_EXE_lady-lsp")).current_dir(repository))
    }

    fn launch(command: &mut Command) -> Self {
        let mut process = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the server binary should start");

        let stdin = process.stdin.take().expect("stdin");
        let stdout = BufReader::new(process.stdout.take().expect("stdout"));

        Self {
            process,
            stdin,
            stdout,
            id: 0,
        }
    }

    fn send(&mut self, message: serde_json::Value) {
        let body = serde_json::to_vec(&message).expect("serialisable");
        write!(self.stdin, "Content-Length: {}\r\n\r\n", body.len()).expect("write header");
        self.stdin.write_all(&body).expect("write body");
        self.stdin.flush().expect("flush");
    }

    fn request(&mut self, method: &str, params: serde_json::Value) -> serde_json::Value {
        self.id += 1;
        let id = self.id;
        self.send(serde_json::json!({
            "jsonrpc": "2.0", "id": id, "method": method, "params": params
        }));
        loop {
            let message = self.receive();
            if message.get("id").and_then(serde_json::Value::as_i64) == Some(id) {
                return message;
            }
        }
    }

    fn notify(&mut self, method: &str, params: serde_json::Value) {
        self.send(serde_json::json!({
            "jsonrpc": "2.0", "method": method, "params": params
        }));
    }

    fn receive(&mut self) -> serde_json::Value {
        let mut length = None;
        loop {
            let mut line = String::new();
            self.stdout.read_line(&mut line).expect("a header line");
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            if let Some(value) = line.strip_prefix("Content-Length: ") {
                length = Some(value.parse::<usize>().expect("a length"));
            }
        }

        let mut body = vec![0; length.expect("a Content-Length header")];
        self.stdout.read_exact(&mut body).expect("a body");
        serde_json::from_slice(&body).expect("valid JSON")
    }

    /// The diagnostics published for `file`, ignoring the ones published for other
    /// files (a check reports on the whole program, and clears the rest).
    fn diagnostics_for(&mut self, file: &Path) -> Vec<serde_json::Value> {
        let wanted = format!("file://{}", file.display());
        loop {
            let message = self.receive();
            if message.get("method").and_then(serde_json::Value::as_str)
                == Some("textDocument/publishDiagnostics")
                && message["params"]["uri"] == serde_json::Value::String(wanted.clone())
            {
                return message["params"]["diagnostics"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
            }
        }
    }

    fn shutdown(mut self) {
        self.request("shutdown", serde_json::Value::Null);
        self.notify("exit", serde_json::Value::Null);
        let status = self.process.wait().expect("the server should exit");
        assert!(status.success(), "the server exited with {status}");
    }
}

/// A program directory of this test's own. Tests that share a fixed path in the
/// temp directory collide when run in parallel.
fn program_directory(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!("marmelade_lsp_{name}_{}", std::process::id()));
    fs::create_dir_all(&directory).expect("a program directory");
    directory
}

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace root")
        .to_path_buf()
}

#[test]
fn a_broken_program_gets_a_diagnostic_and_a_fixed_one_withdraws_it() {
    let repository = repository();
    let directory = program_directory("session");
    let root = directory.join("Root.lady");
    let broken = "start :: Int -> Unit := λ_.\n  print_endline (1 + \"x\")\n";
    fs::write(&root, broken).expect("write the program");

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "workspaceFolders": [{ "uri": format!("file://{}", repository.display()), "name": "lukas" }],
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));

    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": format!("file://{}", root.display()),
            "languageId": "marmelade", "version": 1, "text": broken,
        }}),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert_eq!(
        diagnostics.len(),
        1,
        "expected one diagnostic: {diagnostics:?}"
    );
    let diagnostic = &diagnostics[0];
    assert_eq!(diagnostic["range"]["start"]["line"], 1, "the erroring line");
    assert!(
        diagnostic["message"]
            .as_str()
            .expect("a message")
            .contains("cannot unify"),
        "unexpected message: {diagnostic}"
    );
    // The location belongs to the range, not to the prose the editor shows.
    assert!(
        !diagnostic["message"]
            .as_str()
            .expect("a message")
            .contains("Root.lady"),
        "the message repeats the file name: {diagnostic}"
    );

    // Fixing it in the editor -- unsaved, so only the buffer changes -- and saving.
    let fixed = "start :: Int -> Unit := λ_.\n  print_endline \"ok\"\n";
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": format!("file://{}", root.display()), "version": 2 },
            "contentChanges": [{ "text": fixed }],
        }),
    );
    server.notify(
        "textDocument/didSave",
        serde_json::json!({ "textDocument": { "uri": format!("file://{}", root.display()) }}),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.is_empty(),
        "the diagnostic should be withdrawn: {diagnostics:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn a_superseded_check_does_not_publish_diagnostics_for_old_text() {
    let repository = repository();
    let directory = program_directory("superseded");
    let root = directory.join("Root.lady");
    let broken = concat!(
        "use Stdlib.\n",
        "\n",
        "start :: Int -> Unit := λ_.\n",
        "  print_endline (1 + \"broken\")\n",
    );
    let fixed = concat!(
        "use Stdlib.\n",
        "\n",
        "start :: Int -> Unit := λ_.\n",
        "  print_endline \"fixed\"\n",
    );
    fs::write(&root, broken).expect("write");

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": format!("file://{}", root.display()),
            "languageId": "marmelade", "version": 1, "text": broken,
        }}),
    );

    // Let the cold, whole-stdlib check start, then replace its buffer while the
    // compiler is still working. Its result must never reach the editor.
    std::thread::sleep(std::time::Duration::from_millis(100));
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": format!("file://{}", root.display()), "version": 2 },
            "contentChanges": [{ "text": fixed }],
        }),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.is_empty(),
        "a superseded check published errors for old text: {diagnostics:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn an_unsaved_buffer_is_what_gets_checked() {
    let repository = repository();
    let directory = program_directory("overlay");
    let root = directory.join("Root.lady");
    // On disk: fine. In the editor: broken, and never saved.
    fs::write(&root, "start :: Int -> Unit := λ_. print_endline \"ok\"\n").expect("write");

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": format!("file://{}", root.display()),
            "languageId": "marmelade", "version": 1,
            "text": "start :: Int -> Unit := λ_. print_endline (1 + 1)\n",
        }}),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert_eq!(
        diagnostics.len(),
        1,
        "the buffer, not the file on disk, is what was checked: {diagnostics:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn a_pipeline_is_valid_syntax_in_an_open_editor_buffer() {
    let repository = repository();
    let directory = program_directory("pipeline");
    let root = directory.join("Root.lady");
    let source = "increment :: Int -> Int := λx. x + 1\n\nstart :: Int -> Int := λx.\n     x\n  |> increment\n  |> increment\n";
    fs::write(&root, source).expect("write");

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "workspaceFolders": [{ "uri": format!("file://{}", repository.display()), "name": "lukas" }],
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": format!("file://{}", root.display()),
            "languageId": "marmelade", "version": 1, "text": source,
        }}),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.is_empty(),
        "the language server should accept `|>` in an editor buffer: {diagnostics:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn capability_requirements_on_foreign_values_are_valid_in_an_editor_buffer() {
    let repository = repository();
    let directory = program_directory("foreign_requirements");
    let root = directory.join("Root.lady");
    let source = concat!(
        "foreign [ Dom ] document_title :: Unit -> Text\n",
        "\n",
        "start :: Int -> Unit := λ_. ()\n",
    );
    fs::write(&root, source).expect("write");

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": format!("file://{}", root.display()),
            "languageId": "marmelade", "version": 1, "text": source,
        }}),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.is_empty(),
        "the LSP must use the compiler's current foreign syntax: {diagnostics:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn the_second_check_of_a_program_reuses_what_the_edit_did_not_touch() {
    // A program that pulls in the whole standard library: the first check pays for
    // elaborating it, and every check after that pays only for the declaration the
    // edit landed in. Measured the way an editor experiences it.
    let repository = repository();
    let directory = program_directory("warm");
    let root = directory.join("Root.lady");
    let program = |body: &str| {
        format!("use Stdlib.\n\nstart :: Int -> Unit := λ_.\n  print_endline {body}\n")
    };
    fs::write(&root, program("\"one\"")).expect("write");

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));

    let opened = std::time::Instant::now();
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": format!("file://{}", root.display()),
            "languageId": "marmelade", "version": 1, "text": program("\"one\""),
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the program is well-formed"
    );
    let cold = opened.elapsed();

    let saved = std::time::Instant::now();
    server.notify(
        "textDocument/didSave",
        serde_json::json!({
            "textDocument": { "uri": format!("file://{}", root.display()) },
            "text": program("\"two\""),
        }),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "still well-formed"
    );
    let warm = saved.elapsed();

    eprintln!("cold {:?} -> warm {:?}", cold, warm);
    assert!(
        warm * 3 < cold,
        "the second check should reuse the library: cold {cold:?}, warm {warm:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A program with a definition and a use of it, and the position of each.
const INDEXED: &str = "double :: Int -> Int := \u{3bb}n. n + n\n\nstart :: Int -> Unit := \u{3bb}_.\n  print_endline \"`double 21`\"\n";

fn character_of(text: &str, line: usize, needle: &str) -> u32 {
    let line = text.lines().nth(line).expect("a line");
    line.find(needle).expect("the name") as u32
}

#[test]
fn the_index_answers_hover_definition_references_symbols_and_completion() {
    let repository = repository();
    let directory = program_directory("index");
    let root = directory.join("Root.lady");
    fs::write(&root, INDEXED).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": INDEXED,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture should be well-formed"
    );

    // The use of `double`, inside the interpolated splice on the last line.
    let use_line = 3;
    let use_character = character_of(INDEXED, use_line, "double");
    let at_use = serde_json::json!({
        "textDocument": { "uri": uri },
        "position": { "line": use_line, "character": use_character + 2 },
    });

    let hover = server.request("textDocument/hover", at_use.clone());
    let hovered = hover["result"]["contents"]["value"]
        .as_str()
        .expect("hover text");
    assert!(
        hovered.contains("Int"),
        "hover should report the type, got {hovered}"
    );

    let definition = server.request("textDocument/definition", at_use.clone());
    assert_eq!(
        definition["result"]["range"]["start"]["line"], 0,
        "definition should land on the declaration: {definition}"
    );
    assert_eq!(
        definition["result"]["range"]["start"]["character"], 0,
        "and on the name itself: {definition}"
    );

    let references = server.request(
        "textDocument/references",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": use_line, "character": use_character + 2 },
            "context": { "includeDeclaration": false },
        }),
    );
    let found = references["result"].as_array().expect("references");
    assert!(
        found
            .iter()
            .any(|location| location["range"]["start"]["line"] == 3),
        "the use should be among the references: {references}"
    );

    let symbols = server.request(
        "textDocument/documentSymbol",
        serde_json::json!({ "textDocument": { "uri": uri } }),
    );
    let names = symbols["result"]
        .as_array()
        .expect("symbols")
        .iter()
        .map(|symbol| symbol["name"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    assert!(
        names.contains(&"double".to_owned()) && names.contains(&"start".to_owned()),
        "outline should list both declarations, got {names:?}"
    );

    let completion = server.request(
        "textDocument/completion",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": use_line, "character": use_character },
        }),
    );
    let labels = completion["result"]
        .as_array()
        .expect("completions")
        .iter()
        .map(|item| item["label"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    assert!(
        labels.contains(&"double".to_owned()),
        "completion should offer names from the program, got {} items",
        labels.len()
    );
    for keyword in ["if", "deconstruct", "signature", "let*"] {
        assert!(
            labels.contains(&keyword.to_owned()),
            "completion should offer the language keyword `{keyword}`"
        );
    }
    let keyword = completion["result"]
        .as_array()
        .expect("completions")
        .iter()
        .find(|item| item["label"] == "deconstruct")
        .expect("deconstruct completion");
    assert_eq!(
        keyword["kind"], 14,
        "keywords should carry the LSP keyword kind so the editor can style them"
    );

    let filtered = server.request("textDocument/completion", at_use);
    let result = &filtered["result"];
    assert_eq!(result["isIncomplete"], true);
    let items = result["items"].as_array().expect("filtered completions");
    assert!(items.iter().any(|item| item["label"] == "double"));
    assert!(
        items.iter().all(|item| item["label"] != "if"),
        "unrelated candidates should be filtered before sending: {items:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Backslash-prefixed fragments belong to Zed's Unicode snippets (`\a` -> `α`,
/// `\forall` -> `∀`). They are not Marmelade names, so ordinary LSP candidates
/// must not compete with the snippet -- especially for the highly ambiguous `a`.
#[test]
fn a_unicode_snippet_does_not_compete_with_lsp_completion() {
    let repository = repository();
    let directory = program_directory("unicode_snippet");
    let root = directory.join("Root.lady");
    fs::write(&root, INDEXED).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": INDEXED,
        }}),
    );
    assert!(server.diagnostics_for(&root).is_empty());

    // Keep the last good index populated while a lambda abbreviation is typed.
    let edited = format!("{INDEXED}\nfind_first := \\l");
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": edited }],
        }),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic["message"].as_str().is_some_and(|message| {
                message.starts_with("parse error:") && message.contains("invalid character")
            })
        }),
        "the unfinished shortcut should yield a syntax diagnostic: {diagnostics:?}"
    );

    let line = edited.lines().count() as u32 - 1;
    let character = edited.lines().last().unwrap().encode_utf16().count() as u32;
    let completion = server.request(
        "textDocument/completion",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": character },
        }),
    );
    assert_eq!(
        completion["result"],
        serde_json::json!([]),
        "the editor's snippet should be the only completion source: {completion}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn a_single_use_local_binding_can_be_inlined() {
    const PROGRAM: &str = "use Stdlib.\n\
\n\
increment :: Int -> Int := λn. n + 1\n\
\n\
start :: Int -> Unit := λ_.\n\
\x20 let operation = compose increment increment in\n\
\x20 print_endline \"`operation 40`\"\n";
    const INLINED: &str = "use Stdlib.\n\
\n\
increment :: Int -> Int := λn. n + 1\n\
\n\
start :: Int -> Unit := λ_.\n\
\x20 print_endline \"`(compose increment increment) 40`\"\n";

    let repository = repository();
    let directory = program_directory("inline_binding");
    let root = directory.join("Root.lady");
    fs::write(&root, PROGRAM).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": PROGRAM,
        }}),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.is_empty(),
        "the fixture should type-check: {diagnostics:#?}"
    );

    let line = PROGRAM
        .lines()
        .position(|line| line.contains("`operation"))
        .expect("the use");
    let column = character_of(PROGRAM, line, "operation");
    let response = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": line, "character": column },
                "end": { "line": line, "character": column + "operation".len() as u32 },
            },
            "context": { "diagnostics": [] },
        }),
    );
    let action = response["result"]
        .as_array()
        .expect("actions")
        .iter()
        .find(|action| action["title"] == "inline `operation`")
        .expect("inline action");
    assert_eq!(action["kind"], "refactor.inline");
    let edit = &action["edit"]["changes"][&uri][0];
    assert_eq!(
        edit["newText"],
        "print_endline \"`(compose increment increment) 40`\""
    );
    assert_eq!(
        edit["range"]["start"],
        serde_json::json!({ "line": 5, "character": 2 })
    );

    let binder_line = PROGRAM
        .lines()
        .position(|line| line.contains("let operation"))
        .expect("the binder");
    let binder_column = character_of(PROGRAM, binder_line, "operation");
    let from_binder = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": binder_line, "character": binder_column },
                "end": { "line": binder_line, "character": binder_column + "operation".len() as u32 },
            },
            "context": { "diagnostics": [] },
        }),
    );
    assert!(
        from_binder["result"]
            .as_array()
            .expect("actions at binder")
            .iter()
            .any(|action| action["title"] == "inline `operation`"),
        "the action should be available from the declaration as well as its use"
    );

    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": INLINED }],
        }),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the text produced by the refactor should still type-check"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A result expression often has the wrong type precisely because it is waiting
/// to be replaced by a deconstruction. Keep the scrutinee typed in a transient
/// `xs; ???` sequence so the action remains available while the real file fails.
#[test]
fn a_mistyped_scrutinee_can_still_be_deconstructed() {
    let repository = repository();
    let directory = program_directory("speculative_deconstruct");
    let root = directory.join("Root.lady");
    let good = concat!(
        "List1 ::= ∀α. Nil1 | Cons1 α (List1 α)\n",
        "Perhaps1 ::= ∀α. Nope1 | This1 α\n\n",
        "find_first :: ∀α. (α -> Bool) -> List1 α -> Perhaps1 α := λp xs.\n",
        "  Nope1\n\n",
        "start :: Int -> Unit := λ_. print_endline \"ok\"\n",
    );
    let bad = good.replace("  Nope1\n\n", "  xs\n\n");
    fs::write(&root, good).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": good,
        }}),
    );
    assert!(server.diagnostics_for(&root).is_empty());

    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": bad }],
        }),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert!(
        !diagnostics.is_empty(),
        "the real expression has the wrong type"
    );

    let line = bad.lines().position(|text| text.trim() == "xs").unwrap() as u32;
    let column = bad.lines().nth(line as usize).unwrap().find("xs").unwrap() as u32;
    let response = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": line, "character": column },
                "end": { "line": line, "character": column + 2 },
            },
            "context": { "diagnostics": diagnostics },
        }),
    );
    let action = response["result"]
        .as_array()
        .expect("actions")
        .iter()
        .find(|action| action["title"] == "deconstruct `xs`")
        .expect("a deconstruction of the mistyped value");
    let written = action["edit"]["changes"][&uri][0]["newText"]
        .as_str()
        .expect("replacement");
    assert!(
        written.contains("Nil1") && written.contains("Cons1"),
        "{written}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn a_mistyped_character_can_be_matched_with_a_literal_and_catch_all() {
    let repository = repository();
    let directory = program_directory("character_deconstruct");
    let root = directory.join("Root.lady");
    let program = concat!(
        "module Character_Probe:\n",
        "  is_whitespace :: Char -> Bool := λc.\n",
        "    c\n\n",
        "start :: Int -> Unit := λ_. ()\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert_eq!(diagnostics.len(), 1, "{diagnostics:#?}");
    assert_eq!(diagnostics[0]["range"]["start"]["line"], 2);

    let range = serde_json::json!({
        "start": { "line": 2, "character": 4 },
        "end": { "line": 2, "character": 5 },
    });
    let response = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": range,
            "context": { "diagnostics": diagnostics },
        }),
    );
    let action = response["result"]
        .as_array()
        .expect("actions")
        .iter()
        .find(|action| action["title"] == "deconstruct `c`")
        .expect("a deconstruction of the mistyped character");
    let edit = &action["edit"]["changes"][&uri][0];
    assert_eq!(edit["range"], range);
    let written = edit["newText"].as_str().expect("replacement");
    assert_eq!(
        written,
        "deconstruct c into\n      'a' -> ???\n    | otherwise -> ???"
    );

    let edited = program.replacen("    c\n", &format!("    {written}\n"), 1);
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": edited }],
        }),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.is_empty(),
        "the edit must type-check: {diagnostics:#?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// `Console.prompt` is one node in the tree, annotated at the `C`. Pressing
/// go-to-definition on the member half used to find nothing at all, and on the
/// module half it jumped to the member.
#[test]
fn both_halves_of_a_qualified_name_go_somewhere_sensible() {
    let repository = repository();
    let directory = program_directory("qualified");
    let root = directory.join("Root.lady");
    let program = "use Stdlib.\n\nsize :: Int := List.length (Cons 1 Nil)\n\nstart :: Int -> Unit := \u{3bb}_.\n  print_endline \"`size`\"\n";
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let line = 2;
    let uses = program.lines().nth(line).expect("the line");
    let definition_at = |server: &mut Server, needle: &str, offset: u32| {
        let character = uses.find(needle).expect("the name") as u32 + offset;
        let answer = server.request(
            "textDocument/definition",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "position": { "line": line, "character": character },
            }),
        );
        answer["result"].clone()
    };

    // The module half lands in the module; the member half lands on the member,
    // which is much further down the same file.
    let module = definition_at(&mut server, "List", 1);
    let member = definition_at(&mut server, "length", 2);
    let constructor = definition_at(&mut server, "Cons", 1);

    for (what, answer) in [
        ("module", &module),
        ("member", &member),
        ("constructor", &constructor),
    ] {
        assert!(
            !answer.is_null(),
            "go-to-definition on the {what} found nothing"
        );
        assert!(
            answer["uri"]
                .as_str()
                .expect("a uri")
                .ends_with("List.lady"),
            "the {what} should resolve into the list module: {answer}"
        );
    }

    let module_line = module["range"]["start"]["line"].as_i64().expect("a line");
    let member_line = member["range"]["start"]["line"].as_i64().expect("a line");
    assert!(
        member_line > module_line,
        "the member is defined below the module's first declaration: {member_line} vs {module_line}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A local has no name to look up -- `Bound(n)` is a de Bruijn level -- so it is
/// resolved by carrying the binders in scope down the tree as the namer pushed them.
/// Getting that order wrong sends the jump somewhere confidently wrong, so the shape
/// under test has three nested binders and asks for the innermost.
#[test]
fn a_local_resolves_to_the_binder_that_introduced_it() {
    let repository = repository();
    let directory = program_directory("locals");
    let root = directory.join("Root.lady");
    let program = concat!(
        "outer :: Int -> Int -> Int := \u{3bb}first second.\n",
        "  let sum = first + second in\n",
        "  sum + second\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"`outer 1 2`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let definition_line = |server: &mut Server, line: u32, character: u32| {
        let answer = server.request(
            "textDocument/definition",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "position": { "line": line, "character": character },
            }),
        );
        answer["result"]["range"]["start"]["line"].as_i64()
    };

    // `sum` on line 2 was bound by the `let` on line 1.
    let sum = program
        .lines()
        .nth(2)
        .expect("a line")
        .find("sum")
        .expect("sum") as u32;
    assert_eq!(
        definition_line(&mut server, 2, sum + 1),
        Some(1),
        "`sum` should resolve to its `let`"
    );

    // `second` on line 2 was bound by the lambda on line 0 -- past the `let`, which
    // is what a mis-ordered binder stack would land on.
    let second = program
        .lines()
        .nth(2)
        .expect("a line")
        .find("second")
        .expect("second") as u32;
    assert_eq!(
        definition_line(&mut server, 2, second + 1),
        Some(0),
        "`second` should resolve to the lambda that binds it"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// `point.X` is one node annotated at `point`, and by the time it is typed the field
/// has become an *ordinal* -- so answering about `X` means mapping the cursor's name
/// back through the record's fields, which the type stores in name order rather than
/// declaration order.
#[test]
fn a_field_projection_reports_the_field_not_the_record() {
    let repository = repository();
    let directory = program_directory("projection");
    let root = directory.join("Root.lady");
    // Declared out of alphabetical order on purpose: sorted, `Width` comes last.
    let program = concat!(
        "Box ::=\n",
        "  { Width  :: Int\n",
        "    Depth  :: Int\n",
        "  }\n",
        "\n",
        "wide :: Box -> Int := \u{3bb}box. box.Width\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"`wide { Width := 1; Depth := 2 }`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    // The `Width` of `box.Width`, on the `wide` line.
    let line = 5;
    let character = program
        .lines()
        .nth(line as usize)
        .expect("a line")
        .rfind("Width")
        .expect("the field") as u32
        + 1;
    let at = serde_json::json!({
        "textDocument": { "uri": uri },
        "position": { "line": line, "character": character },
    });

    let hover = server.request("textDocument/hover", at.clone());
    let hovered = hover["result"]["contents"]["value"]
        .as_str()
        .expect("hover text");
    assert!(
        hovered.contains("Int"),
        "the field's type, not the record's: {hovered}"
    );

    let definition = server.request("textDocument/definition", at);
    assert_eq!(
        definition["result"]["range"]["start"]["line"], 1,
        "`Width` is declared on the second line: {definition}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Writing a field is as navigable as reading one: the `Width` of
/// `{ Width := 1 }` is the same field as the `Width` of `box.Width`.
#[test]
fn a_record_literal_label_resolves_to_the_field_it_writes() {
    let repository = repository();
    let directory = program_directory("literal_label");
    let root = directory.join("Root.lady");
    // Declared out of alphabetical order on purpose: sorted, `Width` comes last, so
    // a label resolved by position rather than by name lands on `Depth`.
    let program = concat!(
        "Box ::=\n",
        "  { Width  :: Int\n",
        "    Depth  :: Text\n",
        "  }\n",
        "\n",
        "box :: Box :=\n",
        "  { Width := 1\n",
        "    Depth := \"deep\"\n",
        "  }\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_. print_endline \"`box.Depth`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    // The `Width` written in the literal, on the seventh line.
    let at = serde_json::json!({
        "textDocument": { "uri": uri },
        "position": { "line": 6, "character": 5 },
    });

    let hover = server.request("textDocument/hover", at.clone());
    let hovered = hover["result"]["contents"]["value"]
        .as_str()
        .expect("hover text");
    assert!(
        hovered.contains("Int"),
        "the field's own type, not the record's: {hovered}"
    );

    let definition = server.request("textDocument/definition", at);
    assert_eq!(
        definition["result"]["range"]["start"]["line"], 1,
        "`Width` is declared on the second line: {definition}"
    );

    // And the label counts as a use of the field, alongside the projection.
    let references = server.request(
        "textDocument/references",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": 7, "character": 5 },
            "context": { "includeDeclaration": false },
        }),
    );
    let lines = references["result"]
        .as_array()
        .expect("references")
        .iter()
        .map(|reference| {
            reference["range"]["start"]["line"]
                .as_u64()
                .expect("a line")
        })
        .collect::<Vec<_>>();
    assert!(
        lines.contains(&7) && lines.contains(&10),
        "`Depth` is written on line 8 and read on line 11: {lines:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A constructor written in a pattern is a use of it, in `deconstruct` and in the
/// inline patterns that desugar into one -- and a record pattern's label names the
/// same field a literal writes.
#[test]
fn patterns_resolve_their_constructors_and_labels() {
    let repository = repository();
    let directory = program_directory("patterns");
    let root = directory.join("Root.lady");
    let program = concat!(
        "Shape ::=\n",
        "  Round Int\n",
        "| Square Int\n",
        "\n",
        "Box ::=\n",
        "  { Width  :: Int\n",
        "    Depth  :: Int\n",
        "  }\n",
        "\n",
        "size :: Shape -> Int := \u{3bb}shape.\n",
        "  deconstruct shape into\n",
        "    Round r  -> r\n",
        "  | Square s -> s\n",
        "\n",
        "widen :: Box -> Int := \u{3bb}({ Width: w; Depth: d }). w\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"`size (Round 1)` `widen { Width := 2; Depth := 3 }`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    // A cursor just inside a name, counted in characters: `\u{3bb}` is two bytes, so
    // `str::find`'s byte offset is not the column.
    let at = |line: u32, name: &str| {
        let text = program.lines().nth(line as usize).expect("a line");
        let byte = text.find(name).expect("the name on that line");
        let character = text[..byte].chars().count() as u32 + 1;
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": character },
        })
    };

    // `Square`, matched in a `deconstruct` clause, resolves to where it is declared.
    let definition = server.request("textDocument/definition", at(12, "Square"));
    assert_eq!(
        definition["result"]["range"]["start"]["line"], 2,
        "`Square` is declared on the third line: {definition}"
    );

    // `Width`, written in an inline record pattern, is the field -- not the record.
    let hover = server.request("textDocument/hover", at(14, "Width"));
    let hovered = hover["result"]["contents"]["value"]
        .as_str()
        .expect("hover text");
    assert!(hovered.contains("Int"), "the field's own type: {hovered}");
    let definition = server.request("textDocument/definition", at(14, "Width"));
    assert_eq!(
        definition["result"]["range"]["start"]["line"], 5,
        "`Width` is declared on the sixth line: {definition}"
    );

    // A constructor's references cover the pattern that matches it as well as the
    // expression that builds it.
    let mut references = at(11, "Round");
    references["context"] = serde_json::json!({ "includeDeclaration": false });
    let references = server.request("textDocument/references", references);
    let lines = references["result"]
        .as_array()
        .expect("references")
        .iter()
        .map(|reference| {
            reference["range"]["start"]["line"]
                .as_u64()
                .expect("a line")
        })
        .collect::<Vec<_>>();
    assert!(
        lines.contains(&11) && lines.contains(&17),
        "`Round` is matched on line 12 and built on line 18: {lines:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// The overlay says what a signature would say: the author's own type-parameter
/// names, the language's own syntax, and -- for a use of a polymorphic name -- what
/// it was instantiated to here.
#[test]
fn hover_reads_like_a_signature() {
    let repository = repository();
    let directory = program_directory("rendering");
    let root = directory.join("Root.lady");
    let program = concat!(
        "Box ::= \u{2200}thing. Wrap thing\n",
        "\n",
        "Crate ::=\n",
        "  { Label   :: Text\n",
        "    Content :: Box Int\n",
        "  }\n",
        "\n",
        "confined opaque Ledger ::= Entries Int\n",
        "\n",
        "Suit ::=\n",
        "  Clubs\n",
        "| Diamonds\n",
        "| Hearts\n",
        "| Spades\n",
        "| Major_Arcana\n",
        "| Minor_Arcana\n",
        "\n",
        "open :: \u{2200}thing. Box thing -> thing := \u{3bb}(Wrap it). it\n",
        "\n",
        "describe :: \u{2200}thing. Display thing |- thing -> Text := ",
        "\u{3bb}thing. \"value: `thing`\"\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"`open (Wrap 42)`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    // Lines are found by what is on them, so the fixture can grow without renumbering.
    let line_of = |needle: &str| {
        program
            .lines()
            .position(|line| line.contains(needle))
            .expect("a line holding it") as u32
    };
    let mut hover = |line: u32, name: &str| {
        let text = program.lines().nth(line as usize).expect("a line");
        let byte = text.find(name).expect("the name on that line");
        let character = text[..byte].chars().count() as u32 + 1;
        let answer = server.request(
            "textDocument/hover",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "position": { "line": line, "character": character },
            }),
        );
        answer["result"]["contents"]["value"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };

    let declared = line_of("open ::");
    let used = line_of("print_endline");

    // A declared signature is shown as declared -- `thing` is the author's name for
    // it, and elaboration keeps no note of that, so this can only come from the
    // signature as written.
    assert_eq!(
        hover(declared, "open"),
        "```lady\nopen :: \u{2200}thing. Box thing -> thing\n```"
    );

    // A use of it says what it became here as well -- as its own signature, under
    // its own heading, and then what each declared parameter became. `thing` is the
    // author's name for it; elaboration keeps no note of that, so the breakdown can
    // only come from walking the *written* signature against the inferred type.
    assert_eq!(
        hover(used, "open"),
        concat!(
            "```lady\nopen :: \u{2200}thing. Box thing -> thing\n```\n\n",
            "at this use\n\n",
            "```lady\nopen :: Box Int -> Int\n```\n\n",
            "where\n\n",
            "```lady\nthing = Int\n```"
        )
    );

    // A constraint is a use of the signature it names, just like `Box thing` in
    // the body is a use of `Box`. Hovering it shows the class declaration.
    assert_eq!(
        hover(line_of("describe ::"), "Display"),
        "```lady\nsignature Display ::= ∀α.\n  { display :: α -> Text\n  }\n```"
    );

    // A constructor reads as the function it is, at its declaration and in a pattern
    // -- and says what it builds, which is the thing you are about to take apart.
    assert_eq!(
        hover(0, "Wrap"),
        concat!(
            "```lady\nWrap :: \u{2200}thing. thing -> Box thing\n```\n\n",
            "```lady\nBox ::= \u{2200}thing. Wrap thing\n```"
        )
    );
    assert_eq!(
        hover(declared, "(Wrap").replace("(", ""),
        concat!(
            "```lady\nWrap :: \u{2200}thing. thing -> Box thing\n```\n\n",
            "```lady\nBox ::= \u{2200}thing. Wrap thing\n```"
        )
        .replace("(", ""),
        "a pattern names the constructor, not the type it matches"
    );

    // The name of a type answers with its declaration, laid out as it is written --
    // one field per line, the `::` in a column.
    assert_eq!(
        hover(line_of("Crate"), "Crate"),
        "```lady\nCrate ::=\n  { Label   :: Text\n    Content :: Box Int\n  }\n```"
    );
    assert_eq!(
        hover(0, "Box"),
        "```lady\nBox ::= \u{2200}thing. Wrap thing\n```"
    );

    // A coproduct too long for one line breaks the way it would be written, with the
    // `|` leading each constructor.
    assert_eq!(
        hover(line_of("Suit"), "Suit"),
        concat!(
            "```lady\nSuit ::=\n",
            "  Clubs\n| Diamonds\n| Hearts\n| Spades\n| Major_Arcana\n| Minor_Arcana\n```"
        )
    );

    // An `opaque` type keeps its structure to the module that declared it. `Text` is
    // `opaque Text ::= MkText Bytes` in the prelude, and this is not the prelude --
    // so the `::=` stays and a note takes the place of the right of it, saying both
    // that there is a structure and where it can be read.
    assert_eq!(
        hover(line_of("Label"), "Text"),
        "```lady\nopaque Text ::= << structure hidden outside Root.Prelude >>\n```"
    );

    // This file *is* the module that declared `Ledger`, so it may look inside -- and
    // the words the declaration carries are part of what it says.
    assert_eq!(
        hover(line_of("Ledger"), "Ledger"),
        "```lady\nconfined opaque Ledger ::= Entries Int\n```"
    );

    // A builtin is not written anywhere, so its name is all there is to say -- and
    // it is said unqualified, not as `__builtin__.Int`.
    assert_eq!(hover(line_of("start ::"), "Int"), "```lady\nInt\n```");

    // A keyword is not a name, however much it looks like one.
    assert_eq!(
        hover(used, "print_endline"),
        "```lady\nprint_endline :: Text -> Unit\n```"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Dictionaries are not reachable from source. Elaboration abstracts them, passes
/// them, and projects methods out of them, and every node it builds to do so borrows
/// the position of something that *is* written -- so the index must answer with what
/// was written there, never with the machinery standing on it.
#[test]
fn dictionaries_are_not_reachable_from_source() {
    let repository = repository();
    let directory = program_directory("dictionaries");
    let root = directory.join("Root.lady");
    let program = concat!(
        "signature Renders ::= \u{2200}\u{3b1}.\n",
        "  { render :: \u{3b1} -> Text\n",
        "  }\n",
        "\n",
        "Coin ::= Heads | Tails\n",
        "\n",
        "witness Renders Coin :=\n",
        "  { render := \u{3bb}self.\n",
        "      deconstruct self into\n",
        "        Heads -> \"heads\"\n",
        "      | Tails -> \"tails\"\n",
        "  }\n",
        "\n",
        "shout :: \u{2200}\u{3b1}. Renders \u{3b1} |- \u{3b1} -> Text := \u{3bb}value.\n",
        "  \"`render value`!\"\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline (shout Heads)\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let position = |line: u32, name: &str| {
        let text = program.lines().nth(line as usize).expect("a line");
        let byte = text.find(name).expect("the name on that line");
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": text[..byte].chars().count() as u32 + 1 },
        })
    };
    let mut hover = |line: u32, name: &str| {
        let answer = server.request("textDocument/hover", position(line, name));
        answer["result"]["contents"]["value"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };

    // A written call of a signature method elaborates to `Renders$render dict value`
    // -- a name nobody wrote, standing exactly where `render` is written.
    assert_eq!(
        hover(14, "render"),
        concat!(
            // Each piece of Lady its own block: a hover panel is narrow, and the
            // type's declaration is a different thing to read from the signature
            // above it.
            "```lady\nrender :: \u{3b1} -> Text\n```\n\n",
            "```lady\nsignature Renders ::= \u{2200}\u{3b1}.\n  { render :: \u{3b1} -> Text\n  }\n```"
        ),
        "a method call is the method, not the accessor elaboration made for it"
    );

    // The constrained function's parameter is its own, not the dictionary lambda's
    // that elaboration wrapped around it.
    assert_eq!(hover(13, "value."), "```lady\nvalue :: \u{3b1}\n```");

    // A constructor's term is synthesized whole -- body and signature both annotated
    // inside `Coin ::= Heads | Tails` -- and used to overwrite its neighbour.
    assert_eq!(
        hover(4, "Heads"),
        "```lady\nHeads :: Coin\n```\n\n```lady\nCoin ::= Heads | Tails\n```"
    );
    assert_eq!(
        hover(4, "Tails"),
        "```lady\nTails :: Coin\n```\n\n```lady\nCoin ::= Heads | Tails\n```"
    );

    // And the method call goes where the method is declared.
    let definition = server.request("textDocument/definition", position(14, "render"));
    assert_eq!(
        definition["result"]["range"]["start"]["line"], 1,
        "`render` is declared on the second line: {definition}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Spans: a node knows how far it reaches, so a diagnostic underlines what failed
/// and a cursor inside an expression is answered by that expression.
#[test]
fn a_diagnostic_underlines_what_failed_and_a_cursor_inside_it_answers() {
    let repository = repository();
    let directory = program_directory("spans");
    let root = directory.join("Root.lady");
    let program = concat!(
        "add :: Int -> Int -> Int := \u{3bb}a b. a + b\n",
        "\n",
        "total :: Int := add 1 (add 2 3)\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"`total`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let hover = |server: &mut Server, line: u32, character: u32| {
        let answer = server.request(
            "textDocument/hover",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "position": { "line": line, "character": character },
            }),
        );
        answer["result"]["contents"]["value"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };

    // A literal is not a name, and until nodes had extents nothing answered here.
    let total = program.lines().nth(2).expect("the total");
    let literal = total.find(" 3)").expect("the last argument") as u32 + 1;
    assert_eq!(hover(&mut server, 2, literal), "```lady\nthis :: Int\n```");

    // A top-level function's parameter is bound by a *recursive* lambda, which is
    // where `f := λx. …` binds x -- and it answers with what it binds, not with the
    // lambda's own type.
    let declaration = program.lines().nth(4).expect("the declaration");
    let underscore = declaration
        .chars()
        .position(|character| character == '_')
        .expect("the binder") as u32;
    assert_eq!(hover(&mut server, 4, underscore), "```lady\n_ :: Int\n```");

    // Now break it: the squiggle covers the call that failed, not the name at the
    // front of it.
    let broken = program.replace("add 2 3", "add 2 \"three\"");
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [ { "text": broken } ],
        }),
    );
    fs::write(&root, &broken).expect("write");
    server.notify(
        "textDocument/didSave",
        serde_json::json!({ "textDocument": { "uri": uri } }),
    );

    let diagnostics = server.diagnostics_for(&root);
    let range = &diagnostics.first().expect("a type error")["range"];
    let line = broken.lines().nth(2).expect("the total");
    let call = line.find("add 2").expect("the inner call");
    let underlined = &line[call..call + "add 2 \"three\"".len()];
    assert_eq!(
        (
            range["start"]["line"].as_u64().expect("a line"),
            range["start"]["character"].as_u64().expect("a column") as usize,
            range["end"]["character"].as_u64().expect("a column") as usize,
        ),
        (2, call, call + underlined.chars().count()),
        "the whole failing call is underlined: {diagnostics:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Every error, not the first: terms are typed independently and the parser picks up
/// at the next declaration, so a file with several mistakes reports several.
#[test]
fn a_file_with_several_mistakes_reports_them_all() {
    let repository = repository();
    let directory = program_directory("many_errors");
    let root = directory.join("Root.lady");
    let program = concat!(
        "add :: Int -> Int -> Int := \u{3bb}a b. a + b\n",
        "\n",
        "first :: Int := add 1 \"one\"\n",
        "\n",
        "second :: Text := add 2 3\n",
        "\n",
        "fine :: Int := add 4 4\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"`fine`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );

    // Two bad terms, two diagnostics -- and `fine` in between them is not one.
    let diagnostics = server.diagnostics_for(&root);
    let lines = diagnostics
        .iter()
        .map(|diagnostic| {
            diagnostic["range"]["start"]["line"]
                .as_u64()
                .expect("a line")
        })
        .collect::<Vec<_>>();
    assert_eq!(lines, vec![2, 4], "one per failing term: {diagnostics:?}");

    // The same for syntax: the parser resynchronises at the next declaration.
    let broken = concat!(
        "first :: Int := 1 +\n",
        "\n",
        "second :: Int := 2\n",
        "\n",
        "third :: Text := \"ok\" ++\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_. print_endline \"hi\"\n",
    );
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [ { "text": broken } ],
        }),
    );
    fs::write(&root, broken).expect("write");
    server.notify(
        "textDocument/didSave",
        serde_json::json!({ "textDocument": { "uri": uri } }),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert_eq!(
        diagnostics.len(),
        2,
        "one per broken declaration: {diagnostics:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// The four the index could already answer: every occurrence of a name in a file,
/// the expressions a selection grows through, the type of a thing, and -- since a
/// `witness` is how this language spells an instance -- the implementations of a
/// signature.
#[test]
fn highlights_selections_type_definitions_and_implementations() {
    let repository = repository();
    let directory = program_directory("capabilities");
    let root = directory.join("Root.lady");
    let program = concat!(
        "signature Renders ::= \u{2200}\u{3b1}.\n",
        "  { render :: \u{3b1} -> Text\n",
        "  }\n",
        "\n",
        "Coin ::= Heads | Tails\n",
        "\n",
        "witness Renders Coin :=\n",
        "  { render := \u{3bb}self. \"coin\"\n",
        "  }\n",
        "\n",
        "witness Renders Int :=\n",
        "  { render := \u{3bb}self. \"int\"\n",
        "  }\n",
        "\n",
        "coin :: Coin := Heads\n",
        "\n",
        "add :: Int -> Int -> Int := \u{3bb}a b. a + b\n",
        "\n",
        "total :: Int := add 1 (add 2 3)\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"`total` `render coin`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    let initialized = server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );

    // A client only sends what the server says it can answer.
    let capabilities = &initialized["result"]["capabilities"];
    for provider in [
        "documentHighlightProvider",
        "selectionRangeProvider",
        "typeDefinitionProvider",
        "implementationProvider",
        "workspaceSymbolProvider",
    ] {
        assert!(
            !capabilities[provider].is_null(),
            "{provider} is not declared: {capabilities}"
        );
    }

    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let line_of = |needle: &str| {
        program
            .lines()
            .position(|line| line.contains(needle))
            .expect("a line holding it") as u32
    };
    let at = |line: u32, name: &str| {
        let text = program.lines().nth(line as usize).expect("a line");
        let byte = text.find(name).expect("the name on that line");
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": text[..byte].chars().count() as u32 + 1 },
        })
    };

    // Every occurrence of `total`: where it is declared and where it is read.
    let highlights = server.request(
        "textDocument/documentHighlight",
        at(line_of("total ::"), "total"),
    );
    let mut lines = highlights["result"]
        .as_array()
        .expect("highlights")
        .iter()
        .map(|highlight| {
            highlight["range"]["start"]["line"]
                .as_u64()
                .expect("a line")
        })
        .collect::<Vec<_>>();
    lines.sort_unstable();
    assert_eq!(
        lines,
        vec![
            u64::from(line_of("total ::")),
            u64::from(line_of("print_endline"))
        ],
        "declared once, read once: {highlights}"
    );

    // A selection grows outwards through the expressions it is inside of.
    let total = line_of("total ::");
    let mut selection = at(total, "add 2");
    selection["positions"] = serde_json::json!([selection["position"]]);
    let selection = server.request("textDocument/selectionRange", selection);
    let text = program.lines().nth(total as usize).expect("a line");
    let mut node = selection["result"][0].clone();
    let mut covered = Vec::new();
    while node.is_object() {
        let start = node["range"]["start"]["character"]
            .as_u64()
            .expect("a column") as usize;
        let end = node["range"]["end"]["character"]
            .as_u64()
            .expect("a column") as usize;
        covered.push(text[start..end].to_owned());
        node = node["parent"].clone();
    }
    assert_eq!(
        covered,
        vec!["add", "add 2", "add 2 3", "add 1 (add 2 3)"],
        "each range is the parent of the one before"
    );

    // What `coin` is *of*, rather than where `coin` is.
    let type_definition = server.request(
        "textDocument/typeDefinition",
        at(line_of("coin ::"), "coin"),
    );
    assert_eq!(
        type_definition["result"]["range"]["start"]["line"],
        u64::from(line_of("Coin ::=")),
        "the type, not the value: {type_definition}"
    );

    // The same from a *binder*, which is not an occurrence at all -- `λself.`
    // records a position for the `λ`, so its type has to be asked of the binder.
    let binder = line_of("{ render := \u{3bb}self. \"coin\"");
    let type_definition = server.request("textDocument/typeDefinition", at(binder, "self"));
    assert_eq!(
        type_definition["result"]["range"]["start"]["line"],
        u64::from(line_of("Coin ::=")),
        "a binder knows what it binds: {type_definition}"
    );

    // A signature's implementations are its witnesses -- which are declared with no
    // name of their own, so this is the only way to find them.
    let implementations = server.request("textDocument/implementation", at(0, "Renders"));
    let mut lines = implementations["result"]
        .as_array()
        .expect("implementations")
        .iter()
        .map(|location| location["range"]["start"]["line"].as_u64().expect("a line"))
        .collect::<Vec<_>>();
    lines.sort_unstable();
    assert_eq!(
        lines,
        vec![
            u64::from(line_of("{ render := \u{3bb}self. \"coin\"")),
            u64::from(line_of("{ render := \u{3bb}self. \"int\""))
        ],
        "both witnesses: {implementations}"
    );

    // And a search across the workspace finds a name by part of it.
    let symbols = server.request("workspace/symbol", serde_json::json!({ "query": "rende" }));
    let names = symbols["result"]
        .as_array()
        .expect("symbols")
        .iter()
        .map(|symbol| symbol["name"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    assert!(
        names.iter().any(|name| name == "Renders"),
        "the signature is findable by name: {names:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Renaming edits every occurrence and nothing else: a local through its binder, a
/// global across a qualified use, and a field through the three different ways one is
/// written -- declared, projected, and assigned in a literal or an update.
#[test]
fn renaming_edits_every_way_a_name_is_written() {
    let repository = repository();
    let directory = program_directory("rename");
    let root = directory.join("Root.lady");
    let program = concat!(
        "module Geometry:\n",
        "  Point ::=\n",
        "    { X :: Int\n",
        "      Y :: Int\n",
        "    }\n",
        "\n",
        "  origin :: Point := { X := 0; Y := 0 }\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  let here = Geometry.origin in\n",
        "  let there = { here: X := 5 } in\n",
        "  print_endline \"`here.X` `there.X`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    let initialized = server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    assert!(
        !initialized["result"]["capabilities"]["renameProvider"].is_null(),
        "rename is not declared"
    );

    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let position = |needle: &str, word: &str| {
        let line = program
            .lines()
            .position(|line| line.contains(needle))
            .expect("a line holding it");
        let text = program.lines().nth(line).expect("a line");
        let column = text[text.find(needle).expect("the needle")..]
            .find(word)
            .expect("the word")
            + text.find(needle).expect("the needle");
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": line as u32, "character": text[..column].chars().count() as u32 + 1 },
        })
    };

    // Apply a rename to the fixture and read back what the file would say.
    let mut renamed = |needle: &str, word: &str, new_name: &str| {
        let mut params = position(needle, word);
        params["newName"] = serde_json::json!(new_name);
        let answer = server.request("textDocument/rename", params);
        let mut lines = program.lines().map(str::to_owned).collect::<Vec<_>>();
        let Some(changes) = answer["result"]["changes"].as_object() else {
            return Vec::new();
        };

        let mut touched = Vec::new();
        for (_, edits) in changes {
            let mut edits = edits.as_array().expect("edits").clone();
            // Right to left, so earlier edits do not move later ones.
            edits.sort_by_key(|edit| {
                std::cmp::Reverse((
                    edit["range"]["start"]["line"].as_u64().expect("a line"),
                    edit["range"]["start"]["character"]
                        .as_u64()
                        .expect("a column"),
                ))
            });
            for edit in edits {
                let line = edit["range"]["start"]["line"].as_u64().expect("a line") as usize;
                let start = edit["range"]["start"]["character"]
                    .as_u64()
                    .expect("a column") as usize;
                let end = edit["range"]["end"]["character"]
                    .as_u64()
                    .expect("a column") as usize;
                let text = &lines[line];
                lines[line] = format!("{}{new_name}{}", &text[..start], &text[end..]);
                touched.push(line);
            }
        }
        touched.sort_unstable();
        touched.dedup();
        touched
            .into_iter()
            .map(|line| lines[line].clone())
            .collect()
    };

    // A local: its binder, and every use -- including one inside an interpolation and
    // one as the base of a record update.
    assert_eq!(
        renamed("let here", "here", "spot"),
        vec![
            "  let spot = Geometry.origin in".to_owned(),
            "  let there = { spot: X := 5 } in".to_owned(),
            "  print_endline \"`spot.X` `there.X`\"".to_owned(),
        ]
    );

    // A field, written four ways: declared, assigned in a literal, assigned through
    // an update, and projected.
    assert_eq!(
        renamed("{ X :: Int", "X", "Across"),
        vec![
            "    { Across :: Int".to_owned(),
            "  origin :: Point := { Across := 0; Y := 0 }".to_owned(),
            "  let there = { here: Across := 5 } in".to_owned(),
            "  print_endline \"`here.Across` `there.Across`\"".to_owned(),
        ]
    );

    // A qualified use edits the member, not the module it is reached through.
    assert_eq!(
        renamed("origin ::", "origin", "centre"),
        vec![
            "  centre :: Point := { X := 0; Y := 0 }".to_owned(),
            "  let here = Geometry.centre in".to_owned(),
        ]
    );

    // And what must not happen: renaming the module segment of a path (which would
    // edit the module while renaming its member), a keyword, or a name whose case
    // does not match -- capitalisation is what makes a constructor a constructor.
    for (needle, word, new_name) in [
        ("Geometry.origin", "Geometry", "Shapes"),
        ("let here", "let", "binding"),
        ("origin ::", "origin", "Centre"),
    ] {
        assert!(
            renamed(needle, word, new_name).is_empty(),
            "renaming `{word}` to `{new_name}` should have been refused"
        );
    }

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A record update answers for every part of itself: the record being updated (the
/// `self` of `{ self: Field := … }`), each label along the path -- against the type
/// the step before it selected -- and the update as a whole.
#[test]
fn a_record_update_reports_its_base_its_labels_and_itself() {
    let repository = repository();
    let directory = program_directory("updates");
    let root = directory.join("Root.lady");
    let program = concat!(
        "Stats ::=\n",
        "  { Strength :: Int\n",
        "    Health   :: Int\n",
        "  }\n",
        "\n",
        "Player ::=\n",
        "  { Name  :: Text\n",
        "    Stats :: Stats\n",
        "  }\n",
        "\n",
        "heal :: Player -> Int -> Player := \u{3bb}self amount.\n",
        "  { self: Stats.Health := self.Stats.Health + amount }\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_. print_endline \"updates\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let update = program
        .lines()
        .position(|line| line.contains("{ self:"))
        .expect("the update") as u32;
    let text = program.lines().nth(update as usize).expect("a line");
    let mut hover = |column: usize| {
        let answer = server.request(
            "textDocument/hover",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "position": { "line": update, "character": column as u32 },
            }),
        );
        answer["result"]["contents"]["value"]
            .as_str()
            .unwrap_or_default()
            .lines()
            .nth(1)
            .unwrap_or_default()
            .to_owned()
    };

    // The record being updated.
    assert_eq!(
        hover(text.find("self:").expect("the base") + 1),
        "self :: Player"
    );

    // The path, a step at a time: `Stats` is a field of `Player`, and `Health` is a
    // field of what `Stats` selected.
    assert_eq!(
        hover(text.find("Stats.").expect("the first step") + 1),
        "Stats :: Stats"
    );
    assert_eq!(
        hover(text.find("Health :=").expect("the second") + 1),
        "Health :: Int"
    );

    // And the update itself, from its own brace -- which is where it starts, not
    // where its first word does.
    assert_eq!(hover(text.find('{').expect("the brace")), "this :: Player");

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// The five that read the index rather than the buffer: what a binder binds, what a
/// call takes, what each name *is*, what to do about a mistake, and who calls whom --
/// plus completion that knows where the cursor is.
#[test]
fn hints_signatures_tokens_actions_and_hierarchy() {
    let repository = repository();
    let directory = program_directory("more_capabilities");
    let root = directory.join("Root.lady");
    let program = concat!(
        "Point ::=\n",
        "  { X :: Int\n",
        "    Y :: Int\n",
        "  }\n",
        "\n",
        "add :: Int -> Int -> Int := \u{3bb}a b. a + b\n",
        "\n",
        "doubled := \u{3bb}n. add n n\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  let p = { X := add 1 2; Y := 4 } in\n",
        "  print_endline \"`p.X`\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    let initialized = server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    let capabilities = &initialized["result"]["capabilities"];
    for provider in [
        "inlayHintProvider",
        "signatureHelpProvider",
        "semanticTokensProvider",
        "codeActionProvider",
        "callHierarchyProvider",
    ] {
        assert!(
            !capabilities[provider].is_null(),
            "{provider} is not declared: {capabilities}"
        );
    }

    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let line_of = |needle: &str| {
        program
            .lines()
            .position(|line| line.contains(needle))
            .expect("a line holding it") as u32
    };
    let column_of = |line: u32, needle: &str| {
        let text = program.lines().nth(line as usize).expect("a line");
        text[..text.find(needle).expect("the needle")]
            .chars()
            .count() as u32
    };

    // 1. Inlay hints: the types nobody had to write.
    let hints = server.request(
        "textDocument/inlayHint",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": 0, "character": 0 },
                "end": { "line": program.lines().count(), "character": 0 },
            },
        }),
    );
    let labels = hints["result"]
        .as_array()
        .expect("hints")
        .iter()
        .map(|hint| hint["label"].as_str().unwrap_or_default().trim().to_owned())
        .collect::<Vec<_>>();
    assert!(
        labels.iter().filter(|label| *label == ":: Int").count() >= 3,
        "a, b and n are all Int: {labels:?}"
    );
    assert!(
        labels.iter().any(|label| label == ":: Point"),
        "`let p` is a Point: {labels:?}"
    );

    // 2. Signature help: what this call takes, and which argument is being written.
    let call = line_of("let p =");
    let help = server.request(
        "textDocument/signatureHelp",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": call, "character": column_of(call, "2;") },
        }),
    );
    let signature = &help["result"]["signatures"][0];
    assert_eq!(signature["label"], "add :: Int -> Int -> Int");
    assert_eq!(
        signature["parameters"]
            .as_array()
            .expect("parameters")
            .len(),
        2,
        "two parameters, not three: a return is not one"
    );
    assert_eq!(
        signature["activeParameter"], 1,
        "the cursor is in the second"
    );

    // 3. Semantic tokens: a type, a field, a global and a local are four things.
    let tokens = server.request(
        "textDocument/semanticTokens/full",
        serde_json::json!({ "textDocument": { "uri": uri } }),
    );
    let data = tokens["result"]["data"].as_array().expect("tokens");
    assert!(
        !data.is_empty() && data.len() % 5 == 0,
        "five numbers per token"
    );
    let legend = capabilities["semanticTokensProvider"]["legend"]["tokenTypes"]
        .as_array()
        .expect("a legend")
        .iter()
        .map(|kind| kind.as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    let kinds = data
        .chunks(5)
        .map(|token| legend[token[3].as_u64().expect("a type") as usize].clone())
        .collect::<Vec<_>>();
    for kind in ["type", "property", "function", "variable"] {
        assert!(
            kinds.iter().any(|it| it == kind),
            "no {kind} token: {kinds:?}"
        );
    }

    // 4. Code actions: `doubled` has no signature, but it does have a type.
    let declaration = line_of("doubled :=");
    let actions = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": declaration, "character": 1 },
                "end": { "line": declaration, "character": 1 },
            },
            "context": { "diagnostics": [] },
        }),
    );
    let titles = actions["result"]
        .as_array()
        .expect("actions")
        .iter()
        .map(|action| action["title"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        titles,
        vec!["add signature `doubled :: Int -> Int`".to_owned()],
        "the inferred type, offered as the signature it already is"
    );

    // And the edit has to be a signature the language accepts: part of the same
    // declaration (a bare `f :: T` on its own line does not parse), and quantified
    // when the type has variables left in it.
    let edit = &actions["result"][0]["edit"]["changes"]
        .as_object()
        .expect("changes")
        .values()
        .next()
        .expect("a file")[0];
    let line = program.lines().nth(declaration as usize).expect("a line");
    let column = edit["range"]["start"]["character"]
        .as_u64()
        .expect("a column") as usize;
    let inserted = edit["newText"].as_str().expect("text");
    assert_eq!(
        format!("{}{inserted}{}", &line[..column], &line[column..]),
        "doubled :: Int -> Int := \u{3bb}n. add n n",
        "the signature joins the declaration it belongs to"
    );

    // 5. Call hierarchy: `add` is called by `doubled` and by `start`.
    let position = serde_json::json!({
        "textDocument": { "uri": uri },
        "position": { "line": line_of("add ::"), "character": 1 },
    });
    let prepared = server.request("textDocument/prepareCallHierarchy", position);
    let item = prepared["result"][0].clone();
    assert_eq!(item["name"], "add");
    assert_eq!(item["detail"], "Int -> Int -> Int");

    let incoming = server.request(
        "callHierarchy/incomingCalls",
        serde_json::json!({ "item": item }),
    );
    let mut callers = incoming["result"]
        .as_array()
        .expect("calls")
        .iter()
        .map(|call| call["from"]["name"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    callers.sort();
    assert_eq!(callers, vec!["doubled".to_owned(), "start".to_owned()]);

    // And completion after a dot offers that record's fields, and nothing else.
    let read = line_of("print_endline");
    let completion = server.request(
        "textDocument/completion",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": read, "character": column_of(read, "X`") },
            "context": { "triggerKind": 1 },
        }),
    );
    let fields = completion["result"]
        .as_array()
        .expect("items")
        .iter()
        .map(|item| item["label"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(fields, vec!["X".to_owned(), "Y".to_owned()]);

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A generated signature has to be one the language accepts. Elaboration turns a
/// constraint into a dictionary *parameter*, so the type a constrained term ends up
/// with is not the signature it was written with -- and writing that down produces a
/// program that does not compile.
#[test]
fn a_generated_signature_puts_constraints_back_where_they_were_written() {
    let repository = repository();
    let directory = program_directory("constrained_signature");
    let root = directory.join("Root.lady");
    let program = concat!(
        "describe := \u{3bb}x. \"value: `x`\"\n",
        "\n",
        "both := \u{3bb}a b. \"`a` and `b`\"\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline (describe 3)\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let mut signed = |line: u32| {
        let actions = server.request(
            "textDocument/codeAction",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "range": {
                    "start": { "line": line, "character": 2 },
                    "end": { "line": line, "character": 2 },
                },
                "context": { "diagnostics": [] },
            }),
        );
        let edit = &actions["result"][0]["edit"]["changes"]
            .as_object()
            .expect("changes")
            .values()
            .next()
            .expect("a file")[0];
        let text = program.lines().nth(line as usize).expect("a line");
        let column = edit["range"]["start"]["character"]
            .as_u64()
            .expect("a column") as usize;
        format!(
            "{}{}{}",
            &text[..column],
            edit["newText"].as_str().expect("text"),
            &text[column..]
        )
    };

    // One premise, and two -- which the language joins with `+`.
    assert_eq!(
        signed(0),
        "describe :: \u{2200}\u{3b1}. Display \u{3b1} |- \u{3b1} -> Text := \u{3bb}x. \"value: `x`\""
    );
    assert_eq!(
        signed(2),
        concat!(
            "both :: \u{2200}\u{3b1} \u{3b2}. Display \u{3b1} + Display \u{3b2} |- ",
            "\u{3b1} -> \u{3b2} -> Text := \u{3bb}a b. \"`a` and `b`\""
        )
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// "Pattern match on this": stand on a name and get a `deconstruct` of it, with a
/// clause for every constructor -- which is what makes it exhaustive -- and a
/// right-hand side that satisfies whatever type each clause has to have.
#[test]
fn deconstructing_a_name_covers_every_constructor() {
    let repository = repository();
    let directory = program_directory("deconstruct");
    let root = directory.join("Root.lady");
    let program = concat!(
        "Shape ::=\n",
        "  Round Int\n",
        "| Square Int Int\n",
        "| Blob\n",
        "\n",
        "Point ::=\n",
        "  { X :: Int\n",
        "    Y :: Int\n",
        "  }\n",
        "\n",
        "Inner ::= Yes | No\n",
        "\n",
        "Middle ::=\n",
        "  { Inner :: Inner\n",
        "  }\n",
        "\n",
        "Outer ::=\n",
        "  { Middle :: Middle\n",
        "  }\n",
        "\n",
        "describe :: Shape -> Shape := \u{3bb}shape.\n",
        "  shape\n",
        "\n",
        "locate :: Point -> Point := \u{3bb}point.\n",
        "  point\n",
        "\n",
        "inner :: Outer -> Inner := \u{3bb}here.\n",
        "  here.Middle.Inner\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"ok\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    /// Where in the file `whole` is written, and where `at` starts inside it.
    let at_segment = |whole: &str, at: &str| {
        let line = program
            .lines()
            .position(|line| line.trim() == whole)
            .expect("a line that is just that expression") as u32;
        let text = program.lines().nth(line as usize).expect("a line");
        (line, text.find(at).expect("the segment") as u32)
    };
    let past_end = |whole: &str| {
        let (line, column) = at_segment(whole, whole);
        (line, column + whole.len() as u32)
    };

    fn deconstruct_at(
        server: &mut Server,
        uri: &str,
        program: &str,
        line: u32,
        column: u32,
    ) -> String {
        let text = program.lines().nth(line as usize).expect("a line");
        let actions = server.request(
            "textDocument/codeAction",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "range": {
                    "start": { "line": line, "character": column },
                    "end": { "line": line, "character": column },
                },
                "context": { "diagnostics": [] },
            }),
        );
        let action = actions["result"]
            .as_array()
            .expect("actions")
            .iter()
            .find(|action| {
                action["title"]
                    .as_str()
                    .is_some_and(|title| title.starts_with("deconstruct"))
            })
            .expect("a deconstruct action")
            .clone();

        let edit = &action["edit"]["changes"]
            .as_object()
            .expect("changes")
            .values()
            .next()
            .expect("a file")[0];
        let start = edit["range"]["start"]["character"]
            .as_u64()
            .expect("a column") as usize;
        let end = edit["range"]["end"]["character"]
            .as_u64()
            .expect("a column") as usize;
        format!(
            "{}{}{}",
            &text[..start],
            edit["newText"].as_str().expect("text"),
            &text[end..]
        )
    };

    // Every constructor, each argument named after its own type, and each clause
    // answered by `omg_wtf_bbq` -- which is `∀α. Text -> α`, so it is whatever the
    // clause has to be.
    let (line, column) = at_segment("shape", "shape");
    assert_eq!(
        deconstruct_at(&mut server, &uri, program, line, column),
        concat!(
            "  deconstruct shape into\n",
            "    Round int -> omg_wtf_bbq \"Round\"\n",
            "  | Square int int2 -> omg_wtf_bbq \"Square\"\n",
            "  | Blob -> omg_wtf_bbq \"Blob\""
        )
    );

    // A record has one shape, so one clause -- still exhaustive.
    let (line, column) = at_segment("point", "point");
    assert_eq!(
        deconstruct_at(&mut server, &uri, program, line, column),
        "  deconstruct point into\n    { X: x; Y: y } -> omg_wtf_bbq \"point\""
    );

    // And it takes the *expression*, not the word under the cursor: standing on any
    // segment of `here.Middle.Inner` deconstructs the whole of it. Replacing only the
    // segment writes `here.Middle.deconstruct Inner into`, which is not a program.
    for segment in ["here", "Middle", "Inner"] {
        let (line, column) = at_segment("here.Middle.Inner", segment);
        assert_eq!(
            deconstruct_at(&mut server, &uri, program, line, column),
            concat!(
                "  deconstruct here.Middle.Inner into\n",
                "    Yes -> omg_wtf_bbq \"Yes\"\n",
                "  | No -> omg_wtf_bbq \"No\""
            ),
            "from the `{segment}` of a path"
        );
    }

    // And from the position a caret is in the moment the word is finished: one past
    // its last character, which no extent contains -- an end is exclusive.
    let (line, column) = past_end("here.Middle.Inner");
    assert_eq!(
        deconstruct_at(&mut server, &uri, program, line, column),
        concat!(
            "  deconstruct here.Middle.Inner into\n",
            "    Yes -> omg_wtf_bbq \"Yes\"\n",
            "  | No -> omg_wtf_bbq \"No\""
        )
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn code_actions_requested_during_the_first_check_use_its_index() {
    let repository = repository();
    let directory = program_directory("cold_code_actions");
    let root = directory.join("Root.lady");
    let program = "use Stdlib.\n\nanswer := 42\nstart :: Int -> Unit := λ_. ()\n";
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );

    let position = serde_json::json!({ "line": 2, "character": 1 });
    let reply = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": { "start": position, "end": position },
            "context": { "diagnostics": [], "only": ["refactor"] },
        }),
    );
    let actions = reply["result"].as_array().expect("code actions");
    assert!(
        actions.iter().any(|action| action["title"] == "add signature `answer :: Int`"),
        "{reply}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn an_unrelated_type_error_keeps_code_actions_available() {
    let repository = repository();
    let directory = program_directory("code_actions_with_type_error");
    let root = directory.join("Root.lady");
    let program = concat!(
        "use Stdlib.\n",
        "\n",
        "answer := 42\n",
        "broken :: Int := \"text\"\n",
        "start :: Int -> Unit := λ_. ()\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());
    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic["range"]["start"]["line"] == 3
                && diagnostic["message"]
                    .as_str()
                    .is_some_and(|message| message.starts_with("type error:"))
        }),
        "{diagnostics:?}"
    );

    let position = serde_json::json!({ "line": 2, "character": 1 });
    let reply = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": { "start": position, "end": position },
            "context": { "diagnostics": [], "only": ["refactor"], "triggerKind": 1 },
        }),
    );
    let actions = reply["result"].as_array().expect("code actions");
    assert!(
        actions.iter().any(|action| {
            action["title"] == "add signature `answer :: Int`"
                && action["edit"]["changes"][&uri][0]["newText"] == " :: Int"
        }),
        "{reply}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// An index describes the text it was built from. A buffer edited since is described
/// by nothing -- and writing code from types worked out for the *previous* text is
/// wrong in a way the author cannot see: delete the `.State` from `player.State` and
/// the index still calls what is left a `State`.
#[test]
fn a_stale_index_is_rechecked_before_code_is_written() {
    let repository = repository();
    let directory = program_directory("stale");
    let root = directory.join("Root.lady");
    let program = concat!(
        "State ::= Idle | Busy Int\n",
        "\n",
        "Player ::=\n",
        "  { Name  :: Text\n",
        "    State :: State\n",
        "  }\n",
        "\n",
        "step :: Player -> State := \u{3bb}player.\n",
        "  player.State\n",
        "\n",
        "start :: Int -> Unit := \u{3bb}_.\n",
        "  print_endline \"ok\"\n",
    );
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the fixture is well-formed"
    );

    let body = program
        .lines()
        .position(|line| line.trim() == "player.State")
        .expect("the body") as u32;
    let deconstructs = |server: &mut Server| {
        let actions = server.request(
            "textDocument/codeAction",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "range": {
                    "start": { "line": body, "character": 3 },
                    "end": { "line": body, "character": 3 },
                },
                "context": { "diagnostics": [] },
            }),
        );
        actions["result"]
            .as_array()
            .map(|actions| {
                actions
                    .iter()
                    .filter_map(|action| action["title"].as_str().map(str::to_owned))
                    .filter(|title| title.starts_with("deconstruct"))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    };

    assert_eq!(
        deconstructs(&mut server),
        vec!["deconstruct `player.State`".to_owned()]
    );

    // Take the `.State` away. What is left does not typecheck -- `player` is not a
    // `State` -- so the ordinary index cannot refresh. A transient `player; ???`
    // check must recover Player from the current text, rather than reuse the old
    // expression's State type.
    let edited = program.replace("  player.State\n", "  player\n");
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [ { "text": edited } ],
        }),
    );

    assert_eq!(
        deconstructs(&mut server),
        vec!["deconstruct `player`".to_owned()],
        "the action must use the current expression's type rather than the stale index"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A program with every kind of dot: after a record value, after a *field* that
/// holds another record, and after a module.
const DOTTED: &str = "use Stdlib.\n\
\n\
Stats ::=\n\
\x20 { Strength :: Int\n\
\x20   Vitality :: Int\n\
\x20 }\n\
\n\
Point ::=\n\
\x20 { X :: Int\n\
\x20   Power :: Stats\n\
\x20   Gear :: Stats\n\
\x20 }\n\
\n\
vigour :: Stats :=\n\
\x20 { Strength := 7\n\
\x20   Vitality := 9\n\
\x20 }\n\
\n\
origin :: Point :=\n\
\x20 { X := 2\n\
\x20   Power := vigour\n\
\x20   Gear := vigour\n\
\x20 }\n\
\n\
start :: Int -> Unit := \u{3bb}_.\n\
\x20 print_endline \"`origin.Power.Strength` and `List.length (Cons 1 Nil)`\"\n";

/// Completion on a dot, the way an editor actually asks for it.
///
/// The server has to *declare* `.` as a trigger character or no editor ever sends
/// the request -- completion is offered as word characters are typed, and a dot is
/// punctuation. Both answers were already implemented and neither was reachable.
/// `triggerKind: 2` is what the client sends when a trigger character fired.
#[test]
fn a_dot_completes_a_record_s_fields_and_a_module_s_members() {
    let repository = repository();
    let directory = program_directory("dotted");
    let root = directory.join("Root.lady");
    fs::write(&root, DOTTED).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    let initialized = server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );

    // Declared, or nothing below ever happens in a real editor.
    assert_eq!(
        initialized["result"]["capabilities"]["completionProvider"]["triggerCharacters"],
        serde_json::json!(["."]),
        "the server must ask to be called on a dot"
    );

    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": DOTTED,
        }}),
    );
    let complaints = server.diagnostics_for(&root);
    assert!(
        complaints.is_empty(),
        "the program is well-formed: {complaints:#?}"
    );

    let dotted_line = DOTTED
        .lines()
        .position(|line| line.contains("origin.Power"))
        .expect("the line");

    let labels = |server: &mut Server, character: u32| -> Vec<String> {
        let completion = server.request(
            "textDocument/completion",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "position": { "line": dotted_line, "character": character },
                "context": { "triggerKind": 2, "triggerCharacter": "." },
            }),
        );
        completion["result"]
            .as_array()
            .expect("items")
            .iter()
            .map(|item| item["label"].as_str().unwrap_or_default().to_owned())
            .collect()
    };

    // The cursor sits between the dot and what follows it -- the moment the dot was
    // typed. A record offers its fields, and nothing else.
    let after_record_dot =
        character_of(DOTTED, dotted_line, "origin.Power") + "origin.".len() as u32;
    assert_eq!(
        labels(&mut server, after_record_dot),
        vec!["Gear".to_owned(), "Power".to_owned(), "X".to_owned()]
    );

    // And a dot after a *field* that holds a record offers that record's fields.
    // `origin.Power` is one node in the tree, annotated at `origin`, so there is
    // nothing written at `Power` to look the answer up by: the path has to be
    // walked from its head, a field at a time.
    let after_field_dot =
        character_of(DOTTED, dotted_line, "origin.Power") + "origin.Power.".len() as u32;
    assert_eq!(
        labels(&mut server, after_field_dot),
        vec!["Strength".to_owned(), "Vitality".to_owned()]
    );

    // A module offers what it declares. `List` is written as one segment of the
    // path the compiler knows as `Root.Stdlib.Data.List`.
    let after_module_dot = character_of(DOTTED, dotted_line, "List.length") + "List.".len() as u32;
    let members = labels(&mut server, after_module_dot);
    assert!(
        members.contains(&"length".to_owned()) && members.contains(&"fold_right".to_owned()),
        "a module dot should offer that module's members, got {members:?}"
    );
    assert!(
        !members.contains(&"print_endline".to_owned()),
        "and nothing that is not one of them, got {members:?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// The case the editor is actually in: a path being written for the *first* time.
///
/// `origin.Gear` appears nowhere in the last text that checked, so elaboration
/// inferred no type for it and there is no projection to look up -- and the buffer
/// holding `origin.Gear.` does not check either, so no later index will have one.
/// The answer has to come from what `Gear` was *declared* as, walked from the head
/// of the path. Getting this wrong is what makes completion work in finished code
/// and fail in code being written, which is the only place it is wanted.
#[test]
fn a_dot_completes_a_path_that_has_never_been_checked() {
    let repository = repository();
    let directory = program_directory("typing");
    let root = directory.join("Root.lady");
    fs::write(&root, DOTTED).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": DOTTED,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the program is well-formed"
    );

    // Now type `origin.Gear.` where the checked text had `origin.Power.Strength`.
    // The buffer no longer checks -- a dangling dot -- so the index still describes
    // the text above, which never mentioned `Gear`.
    let typing = DOTTED.replace("origin.Power.Strength", "origin.Gear.");
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": typing }],
        }),
    );

    let line = typing
        .lines()
        .position(|line| line.contains("origin.Gear."))
        .expect("the line");
    let completion = server.request(
        "textDocument/completion",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line,
                "character": character_of(&typing, line, "origin.Gear.")
                    + "origin.Gear.".len() as u32,
            },
            "context": { "triggerKind": 2, "triggerCharacter": "." },
        }),
    );
    let fields = completion["result"]
        .as_array()
        .expect("items")
        .iter()
        .map(|item| item["label"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        fields,
        vec!["Strength".to_owned(), "Vitality".to_owned()],
        "a path never checked still completes from what its fields were declared as"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A server may first see a file while the cursor is already after a dot. There is
/// then no last good index to consult: the incomplete projection does not parse.
/// Completion speculatively checks the receiver as the first half of a sequence,
/// whose result is supplied by a hole.
#[test]
fn a_dot_completes_from_a_signature_even_when_the_file_never_checked() {
    const INCOMPLETE: &str = "Player ::=\n\
\x20 { Character :: Int\n\
\x20   State :: Bool\n\
\x20   Computed :: Computed_Stats\n\
\x20 }\n\
\n\
Computed_Stats ::=\n\
\x20 { Attack :: Int\n\
\x20   Defense :: Int\n\
\x20   Hit_Points :: Int\n\
\x20 }\n\
\n\
is_dead :: Player -> Bool := \u{3bb}p. p.\n\
\n\
start :: Int -> Unit := \u{3bb}_. ???\n";

    let repository = repository();
    let directory = program_directory("speculative_dot");
    let root = directory.join("Root.lady");
    fs::write(&root, INCOMPLETE).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": INCOMPLETE,
        }}),
    );
    assert!(
        !server.diagnostics_for(&root).is_empty(),
        "the initial buffer really is unparseable"
    );

    let labels = |server: &mut Server, source: &str, needle: &str| {
        let line = source
            .lines()
            .position(|line| line.contains(needle))
            .expect("the incomplete projection");
        let column = source
            .lines()
            .nth(line)
            .expect("the line")
            .rfind(needle)
            .expect("the projection") as u32
            + needle.len() as u32;
        let completion = server.request(
            "textDocument/completion",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "position": { "line": line, "character": column },
                "context": { "triggerKind": 2, "triggerCharacter": "." },
            }),
        );
        completion["result"]
            .as_array()
            .expect("items")
            .iter()
            .map(|item| item["label"].as_str().unwrap_or_default().to_owned())
            .collect::<Vec<_>>()
    };

    assert_eq!(
        labels(&mut server, INCOMPLETE, "p."),
        vec![
            "Character".to_owned(),
            "Computed".to_owned(),
            "State".to_owned(),
        ],
        "the parameter type comes from the explicit function signature"
    );

    // Preserve a complete projection chain as the receiver of the synthetic
    // sequence, so completion can use the type of its final field as well.
    let chained = INCOMPLETE.replace("\u{3bb}p. p.", "\u{3bb}p. p.Computed.");
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": chained }],
        }),
    );
    assert!(
        !server.diagnostics_for(&root).is_empty(),
        "the chained buffer is incomplete too"
    );
    assert_eq!(
        labels(&mut server, &chained, "p.Computed."),
        vec![
            "Attack".to_owned(),
            "Defense".to_owned(),
            "Hit_Points".to_owned(),
        ],
        "the whole completed receiver path is elaborated"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A semicolon in a record literal separates fields, so the speculative completion
/// expression must not use a sequence to preserve the receiver's type.
#[test]
fn a_dot_completes_inside_a_record_field_expression() {
    const INCOMPLETE: &str = "Character ::=\n\
\x20 { Class :: Int\n\
\x20   Equipment :: Int\n\
\x20   Experience :: Int\n\
\x20   Inventory :: Int\n\
\x20   Stats :: Int\n\
\x20 }\n\
\n\
Computed_Stats ::=\n\
\x20 { Attack :: Int\n\
\x20 }\n\
\n\
from_character :: Character -> Computed_Stats := \u{3bb}c.\n\
\x20 { Attack := c.\n\
\x20 }\n\
\n\
start :: Int -> Unit := \u{3bb}_. ???\n";

    let repository = repository();
    let directory = program_directory("record_field_dot");
    let root = directory.join("Root.lady");
    fs::write(&root, INCOMPLETE).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": INCOMPLETE,
        }}),
    );
    assert!(
        !server.diagnostics_for(&root).is_empty(),
        "the initial buffer really is unparseable"
    );

    let line = INCOMPLETE
        .lines()
        .position(|line| line.contains("Attack := c."))
        .expect("the record field");
    let completion = server.request(
        "textDocument/completion",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line,
                "character": character_of(INCOMPLETE, line, "c.") + "c.".len() as u32,
            },
            "context": { "triggerKind": 2, "triggerCharacter": "." },
        }),
    );
    let labels = completion["result"]
        .as_array()
        .expect("items")
        .iter()
        .map(|item| item["label"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        labels,
        vec![
            "Class".to_owned(),
            "Equipment".to_owned(),
            "Experience".to_owned(),
            "Inventory".to_owned(),
            "Stats".to_owned(),
        ]
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Resolving a module name does not depend on the types of declarations in the
/// importing file. A broken declaration must therefore not make an imported
/// module's completion disappear.
#[test]
fn a_module_dot_completes_despite_an_unrelated_type_error() {
    const BROKEN: &str = "use Stdlib.\n\
\n\
Bad ::= List List\n\
\n\
start :: Int -> Unit := λ_. List.\n";

    let repository = repository();
    let directory = program_directory("broken_module_completion");
    let root = directory.join("Root.lady");
    fs::write(&root, BROKEN).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": BROKEN,
        }}),
    );
    assert!(
        !server.diagnostics_for(&root).is_empty(),
        "the fixture must not produce a usable ordinary index"
    );

    let line = BROKEN
        .lines()
        .position(|line| line.contains("List."))
        .expect("the module projection");
    let completion = server.request(
        "textDocument/completion",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line,
                "character": character_of(BROKEN, line, "List.") + "List.".len() as u32,
            },
            "context": { "triggerKind": 2, "triggerCharacter": "." },
        }),
    );
    let labels = completion["result"]
        .as_array()
        .expect("module completion items")
        .iter()
        .map(|item| item["label"].as_str().unwrap_or_default().to_owned())
        .collect::<Vec<_>>();
    assert!(
        labels.contains(&"length".to_owned()) && labels.contains(&"fold_right".to_owned()),
        "List completion should survive the unrelated error: {labels:?}"
    );
    let length = completion["result"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["label"] == "length")
        .unwrap();
    assert_eq!(length["detail"], "∀α. List α -> Int");

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Binders of every shape a pattern may or may not stand in.
const BOUND: &str = "use Stdlib.\n\
\n\
Point ::=\n\
\x20 { X :: Int\n\
\x20   Y :: Int\n\
\x20 }\n\
\n\
Line ::=\n\
\x20 { From :: Point\n\
\x20   To   :: Point\n\
\x20 }\n\
\n\
Wrapped ::= Wrap Int\n\
\n\
sum :: Point -> Int := \u{3bb}point. point.X + point.Y\n\
\n\
diagonal :: Line -> Int := \u{3bb}line. line.From.X + line.To.Y\n\
\n\
total :: Point -> Int := \u{3bb}p.\n\
\x20 let inner = p\n\
\x20 in inner.X\n\
\n\
whole :: Point -> Point := \u{3bb}point. point\n\
\n\
unwrap :: Wrapped -> Int := \u{3bb}wrapped. 0\n\
\n\
choose :: Perhaps Int -> Int := \u{3bb}maybe. 0\n\
\n\
pair :: Point -> Point -> Int := \u{3bb}first second. first.X + second.Y\n\
\n\
start :: Int -> Unit := \u{3bb}_. print_endline \"hello\"\n";

/// Taking a value apart *where it is bound* is a different edit from taking apart
/// an expression: the name is replaced by a pattern, and there is nowhere for a
/// `deconstruct` to go. Writing one anyway produced `λdeconstruct point into …`,
/// which is not a program.
///
/// A lambda's parameter has to be parenthesised and a `let`'s does not, and neither
/// may hold a pattern that fails to match -- a binder binds, it does not choose.
#[test]
fn deconstructing_a_binder_writes_an_inline_pattern() {
    let repository = repository();
    let directory = program_directory("binders");
    let root = directory.join("Root.lady");
    fs::write(&root, BOUND).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": BOUND,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the program is well-formed"
    );

    // The line holding `marker`, and the column of `binder` on it.
    let cursor = |marker: &str, binder: &str| -> (usize, u32) {
        let row = BOUND
            .lines()
            .position(|line| line.contains(marker))
            .expect("the line");
        let line = BOUND.lines().nth(row).expect("the line");
        let at = line[line.find(marker).expect("the marker")..]
            .find(binder)
            .expect("the binder")
            + line.find(marker).expect("the marker");
        (row, line[..at].chars().count() as u32 + 1)
    };

    // What the one offered action would write on every line it touches.
    let written =
        |server: &mut Server, (row, column): (usize, u32)| -> Option<(String, Vec<String>)> {
            let answer = server.request(
                "textDocument/codeAction",
                serde_json::json!({
                    "textDocument": { "uri": uri },
                    "range": {
                        "start": { "line": row, "character": column },
                        "end": { "line": row, "character": column },
                    },
                    "context": { "diagnostics": [] },
                }),
            );
            let action = answer["result"].as_array()?.first()?.clone();
            let mut edits = action["edit"]["changes"][&uri]
                .as_array()?
                .iter()
                .map(|edit| {
                    Some((
                        edit["range"]["start"]["line"].as_u64()? as usize,
                        edit["range"]["start"]["character"].as_u64()? as usize,
                        edit["range"]["end"]["character"].as_u64()? as usize,
                        edit["newText"].as_str()?.to_owned(),
                    ))
                })
                .collect::<Option<Vec<_>>>()?;
            // Apply from the bottom-right so every range still addresses the original
            // document. Marmelade's syntax characters here occupy one UTF-16 unit, so
            // these protocol columns are also character indices.
            edits.sort_by_key(|(line, from, _, _)| (*line, *from));
            edits.reverse();
            let mut lines = BOUND.lines().map(str::to_owned).collect::<Vec<_>>();
            let mut touched = Vec::new();
            for (line, from, to, replacement) in edits {
                let characters = lines.get(line)?.chars().collect::<Vec<_>>();
                lines[line] = format!(
                    "{}{}{}",
                    characters[..from].iter().collect::<String>(),
                    replacement,
                    characters[to..].iter().collect::<String>()
                );
                touched.push(line);
            }
            touched.sort_unstable();
            touched.dedup();
            Some((
                action["title"].as_str()?.to_owned(),
                touched
                    .into_iter()
                    .map(|line| lines[line].clone())
                    .collect(),
            ))
        };

    // A lambda's parameter: parenthesised, because a parameter that is not a plain
    // name has to be.
    let (title, applied) = written(&mut server, cursor("λpoint.", "point")).expect("an action");
    assert!(title.contains("where it is bound"), "got {title}");
    assert_eq!(
        applied,
        vec!["sum :: Point -> Int := λ({ X: x; Y: y }). x + y"]
    );

    // A chained projection retains the path beneath the field selected by the new
    // pattern.
    let (_, applied) = written(&mut server, cursor("λline.", "line")).expect("an action");
    assert_eq!(
        applied,
        vec!["diagonal :: Line -> Int := λ({ From: from; To: to }). from.X + to.Y"]
    );

    // A `let`'s binder: the pattern stands as it is.
    let (_, applied) = written(&mut server, cursor("let inner", "inner")).expect("an action");
    assert_eq!(applied, vec!["  let { X: x; Y: y } = p", "  in x"]);

    // A use of the whole value cannot survive removing its name. In that case the
    // action is withheld instead of producing a broken program.
    assert_eq!(
        written(
            &mut server,
            cursor("whole :: Point -> Point := λpoint. point", "point")
        ),
        None
    );

    // One constructor is still one shape, so it may stand in a binder.
    let (_, applied) = written(&mut server, cursor("λwrapped.", "wrapped")).expect("an action");
    assert_eq!(applied, vec!["unwrap :: Wrapped -> Int := λ(Wrap int). 0"]);

    // Two constructors are two shapes: nothing may stand here, and nothing is
    // offered. Writing `This x` would be rejected as inexhaustive.
    assert_eq!(written(&mut server, cursor("λmaybe.", "maybe")), None);

    // Only the first parameter has the `λ` beside it, so finding what introduced a
    // later one means walking back over the ones already written.
    let (_, applied) = written(&mut server, cursor("λfirst second.", "second")).expect("an action");
    assert_eq!(
        applied,
        vec!["pair :: Point -> Point -> Int := λfirst ({ X: x; Y: y }). first.X + y"]
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A typed hole in function position can expose the next implementation step as a
/// lambda, or move that work to a named declaration. These are workspace edits,
/// so check the complete edited buffers rather than only their displayed labels.
#[test]
fn a_function_hole_can_introduce_a_lambda_or_a_top_level() {
    let repository = repository();
    let directory = program_directory("hole_actions");
    let root = directory.join("Root.lady");
    let program = "use Stdlib.\n\
\n\
probe :: Int -> Unit := λ_.\n\
\x20\x20let x = traverse ??? (Cons 1 Nil) in\n\
\x20\x20print_endline \"ok\"\n\
\n\
start :: Int -> Unit := λ_. print_endline \"start\"\n";
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.is_empty(),
        "the hole fixture must type: {diagnostics:#?}"
    );

    let row = program
        .lines()
        .position(|line| line.contains("traverse ???"))
        .expect("the hole") as u32;
    let column = program
        .lines()
        .nth(row as usize)
        .and_then(|line| line.find("???"))
        .expect("the hole") as u32;
    let response = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": row, "character": column },
                "end": { "line": row, "character": column },
            },
            "context": { "diagnostics": [] },
        }),
    );
    let actions = response["result"].as_array().expect("actions");
    assert_eq!(
        actions
            .iter()
            .filter_map(|action| action["title"].as_str())
            .collect::<Vec<_>>(),
        vec![
            "introduce lambda",
            "introduce top-level `hole`",
            "introduce local binding `hole`"
        ]
    );

    let apply = |action: &serde_json::Value| {
        let mut edits = action["edit"]["changes"][&uri]
            .as_array()
            .expect("edits")
            .iter()
            .map(|edit| {
                (
                    edit["range"]["start"]["line"].as_u64().unwrap() as usize,
                    edit["range"]["start"]["character"].as_u64().unwrap() as usize,
                    edit["range"]["end"]["character"].as_u64().unwrap() as usize,
                    edit["newText"].as_str().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        edits.sort_by_key(|(row, from, _, _)| (*row, *from));
        edits.reverse();

        let mut lines = program.lines().map(str::to_owned).collect::<Vec<_>>();
        for (row, from, to, replacement) in edits {
            let line = lines[row].chars().collect::<Vec<_>>();
            lines[row] = format!(
                "{}{}{}",
                line[..from].iter().collect::<String>(),
                replacement,
                line[to..].iter().collect::<String>()
            );
        }
        format!("{}\n", lines.join("\n"))
    };

    let lambda = apply(&actions[0]);
    assert!(lambda.contains("traverse (λint. ???) (Cons 1 Nil)"));
    let top_level = apply(&actions[1]);
    assert!(top_level.contains("hole :: ∀α : * -> * β. Int -> α β := λint. ???"));
    assert!(top_level.contains("traverse hole (Cons 1 Nil)"));
    let local = apply(&actions[2]);
    assert!(local.contains(
        "  let hole = (λint. ???) :: ∀α : * -> * β. Int -> α β in\n  let x = traverse hole (Cons 1 Nil) in"
    ));

    for (version, edited) in [(2, lambda), (3, top_level), (4, local)] {
        server.notify(
            "textDocument/didChange",
            serde_json::json!({
                "textDocument": { "uri": uri, "version": version },
                "contentChanges": [{ "text": edited }],
            }),
        );
        let diagnostics = server.diagnostics_for(&root);
        assert!(
            diagnostics.is_empty(),
            "the introduced code must still type: {diagnostics:#?}"
        );
    }

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A declaration introduced for a multi-argument function must expose every
/// parameter forced by the inferred type. This is the shape used by
/// `Battle.foes_attack` in the usurper program.
#[test]
fn introduced_bindings_expose_the_expected_function_arity() {
    let repository = repository();
    let directory = program_directory("introduced_function_arity");
    let root = directory.join("Root.lady");
    let program = "use Stdlib.\n\
\n\
Monster ::= { Defense :: Int }\n\
Player ::= { Hit_Points :: Int }\n\
Battle ::= { Remaining :: List Monster }\n\
\n\
module Battle:\n\
\x20\x20foes_attack :: Battle -> Player -> Player := λbattle player.\n\
\x20\x20\x20\x20let single_foe_attack = ??? in\n\
\x20\x20\x20\x20fold_left single_foe_attack player battle.Remaining\n\
\n\
start :: Int -> Unit := λ_. ()\n";
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the usurper-shaped fixture must type"
    );

    let row = program
        .lines()
        .position(|line| line.contains("???"))
        .expect("the hole") as u32;
    let response = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": row, "character": 28 },
                "end": { "line": row, "character": 28 },
            },
            "context": { "diagnostics": [] },
        }),
    );
    let actions = response["result"].as_array().expect("actions");
    let inserted = |title: &str| {
        actions
            .iter()
            .find(|action| action["title"] == title)
            .and_then(|action| action["edit"]["changes"][&uri].as_array())
            .and_then(|edits| edits.first())
            .and_then(|edit| edit["newText"].as_str())
            .expect("the declaration insertion")
    };
    assert_eq!(
        inserted("introduce top-level `hole`"),
        "  hole :: Player -> Monster -> Player := λplayer monster. ???\n\n"
    );
    assert_eq!(
        inserted("introduce local binding `hole`"),
        "    let hole = (λplayer monster. ???) :: Player -> Monster -> Player in\n"
    );

    // Once that shape is in the buffer, each parameter retains the concrete type
    // supplied by `fold_left`, even though the unfinished local lambda itself is
    // generalized before its use is checked.
    let with_lambda = program
        .replace(
            "let single_foe_attack = ??? in",
            "let foe_attack = (λplayer monster. ???) :: Player -> Monster -> Player in",
        )
        .replace("fold_left single_foe_attack", "fold_left foe_attack");
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": with_lambda }],
        }),
    );
    assert!(server.diagnostics_for(&root).is_empty());

    let lambda_row = with_lambda
        .lines()
        .position(|line| line.contains("let foe_attack"))
        .expect("the local lambda");
    let lambda_line = with_lambda
        .lines()
        .nth(lambda_row)
        .expect("the lambda line");
    let action_titles = |server: &mut Server, parameter: &str| {
        let marker = "λplayer monster";
        let within = marker
            .find(parameter)
            .expect("the parameter within the lambda");
        let marker_at = lambda_line.find(marker).expect("the lambda parameters");
        let column = lambda_line[..marker_at + within].chars().count() as u32 + 1;
        let answer = server.request(
            "textDocument/codeAction",
            serde_json::json!({
                "textDocument": { "uri": uri },
                "range": {
                    "start": { "line": lambda_row, "character": column },
                    "end": { "line": lambda_row, "character": column },
                },
                "context": { "diagnostics": [] },
            }),
        );
        answer["result"]
            .as_array()
            .expect("actions")
            .iter()
            .filter_map(|action| action["title"].as_str().map(str::to_owned))
            .collect::<Vec<_>>()
    };
    let player_actions = action_titles(&mut server, "player");
    assert!(
        player_actions.contains(&"deconstruct `player` where it is bound".to_owned()),
        "player actions: {player_actions:#?}"
    );
    let monster_actions = action_titles(&mut server, "monster");
    assert!(
        monster_actions.contains(&"deconstruct `monster` where it is bound".to_owned()),
        "monster actions: {monster_actions:#?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A hole whose expected type is a record can become the complete record shape.
/// Its fields remain holes, so applying the action preserves a successful check and
/// turns one opaque task into the concrete values the implementation must compute.
#[test]
fn a_record_hole_can_introduce_a_value_of_its_expected_type() {
    let repository = repository();
    let directory = program_directory("record_hole_action");
    let root = directory.join("Root.lady");
    let program = "Character ::= { Base_Attack :: Int }\n\
\n\
Computed_Stats ::= { Attack :: Int; Defense :: Int; Hit_Points :: Int }\n\
\n\
module Computed_Stats:\n\
\x20\x20from_character :: Character -> Computed_Stats := λc.\n\
\x20\x20\x20\x20???\n\
\n\
start :: Int -> Unit := λ_. ()\n";
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "an explicit hole is a well-typed placeholder"
    );

    let row = program
        .lines()
        .position(|line| line.contains("???"))
        .expect("the hole") as u32;
    let response = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": row, "character": 4 },
                "end": { "line": row, "character": 4 },
            },
            "context": { "diagnostics": [] },
        }),
    );
    let action = response["result"]
        .as_array()
        .expect("actions")
        .iter()
        .find(|action| action["title"] == "introduce value of expected type")
        .expect("the record-value action");
    let replacement = action["edit"]["changes"][&uri][0]["newText"]
        .as_str()
        .expect("replacement");
    assert_eq!(
        replacement,
        concat!(
            "{ Attack := ???\n",
            "      Defense := ???\n",
            "      Hit_Points := ???\n",
            "    }"
        )
    );

    let edited = program.replacen("???", replacement, 1);
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": edited }],
        }),
    );
    assert!(
        server.diagnostics_for(&root).is_empty(),
        "the introduced record and its field holes must still type-check"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// An unresolved term is still an error, but the editor types through it as a
/// placeholder so it can offer the same useful ways to fill it as an explicit
/// `???`. Named declarations keep the spelling the author already wrote.
#[test]
fn an_unknown_term_has_typed_hole_actions() {
    let repository = repository();
    let directory = program_directory("unknown_actions");
    let root = directory.join("Root.lady");
    let program = "use Stdlib.\n\
\n\
probe :: Int -> Unit := λ_.\n\
\x20\x20let x = traverse a_name (Cons 1 Nil) in\n\
\x20\x20print_endline \"ok\"\n\
\n\
start :: Int -> Unit := λ_. print_endline \"start\"\n";
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert_eq!(
        diagnostics.len(),
        1,
        "expected the unknown name: {diagnostics:#?}"
    );
    assert!(
        diagnostics[0]["message"]
            .as_str()
            .is_some_and(|message| message.contains("a_name"))
    );

    let row = program
        .lines()
        .position(|line| line.contains("a_name"))
        .expect("the unknown name") as u32;
    let column = program
        .lines()
        .nth(row as usize)
        .and_then(|line| line.find("a_name"))
        .expect("the unknown name") as u32;

    let hover = server.request(
        "textDocument/hover",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "position": { "line": row, "character": column },
        }),
    );
    let hover = hover["result"]["contents"]["value"]
        .as_str()
        .expect("typed hover");
    assert!(
        hover.contains("a_name :: ∀α : * -> * β. Int -> α β"),
        "got {hover}"
    );

    let response = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": row, "character": column },
                "end": { "line": row, "character": column },
            },
            "context": { "diagnostics": diagnostics },
        }),
    );
    let actions = response["result"].as_array().expect("actions");
    assert_eq!(
        actions
            .iter()
            .filter_map(|action| action["title"].as_str())
            .collect::<Vec<_>>(),
        vec![
            "introduce lambda",
            "introduce top-level `a_name`",
            "introduce local binding `a_name`"
        ]
    );

    let edits = |action: &serde_json::Value| {
        action["edit"]["changes"][&uri]
            .as_array()
            .expect("edits")
            .iter()
            .map(|edit| edit["newText"].as_str().unwrap_or_default().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(edits(&actions[0]), vec!["(λint. ???)".to_owned()]);
    assert_eq!(
        edits(&actions[1]),
        vec!["a_name :: ∀α : * -> * β. Int -> α β := λint. ???\n\n".to_owned()]
    );
    assert_eq!(
        edits(&actions[2]),
        vec!["  let a_name = (λint. ???) :: ∀α : * -> * β. Int -> α β in\n".to_owned()]
    );

    let apply = |action: &serde_json::Value| {
        let mut edits = action["edit"]["changes"][&uri]
            .as_array()
            .expect("edits")
            .iter()
            .map(|edit| {
                (
                    edit["range"]["start"]["line"].as_u64().unwrap() as usize,
                    edit["range"]["start"]["character"].as_u64().unwrap() as usize,
                    edit["range"]["end"]["character"].as_u64().unwrap() as usize,
                    edit["newText"].as_str().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        edits.sort_by_key(|(row, from, _, _)| (*row, *from));
        edits.reverse();

        let mut lines = program.lines().map(str::to_owned).collect::<Vec<_>>();
        for (row, from, to, replacement) in edits {
            let line = lines[row].chars().collect::<Vec<_>>();
            lines[row] = format!(
                "{}{}{}",
                line[..from].iter().collect::<String>(),
                replacement,
                line[to..].iter().collect::<String>()
            );
        }
        format!("{}\n", lines.join("\n"))
    };

    for (version, edited) in actions.iter().take(3).map(apply).enumerate() {
        server.notify(
            "textDocument/didChange",
            serde_json::json!({
                "textDocument": { "uri": uri, "version": version + 2 },
                "contentChanges": [{ "text": edited }],
            }),
        );
        let diagnostics = server.diagnostics_for(&root);
        assert!(
            diagnostics.is_empty(),
            "the introduced code must still type: {diagnostics:#?}"
        );
    }

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Recovery must not make an unknown constructor application look like a valid
/// value to the generic deconstruct refactor. A nearby constructor with the same
/// arity is the useful repair for `Cons1`.
#[test]
fn a_misspelt_constructor_offers_a_correction_instead_of_deconstruct() {
    let repository = repository();
    let directory = program_directory("constructor_typo");
    let root = directory.join("Root.lady");
    let program = "use Stdlib.\n\
\n\
probe :: Int -> Unit := λ_.\n\
\x20\x20let x = traverse (λint. ???) (Cons1 1 Nil) in\n\
\x20\x20print_endline \"ok\"\n\
\n\
start :: Int -> Unit := λ_. print_endline \"start\"\n";
    fs::write(&root, program).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );

    let diagnostics = server.diagnostics_for(&root);
    assert_eq!(diagnostics.len(), 1, "expected the typo: {diagnostics:#?}");
    let row = program
        .lines()
        .position(|line| line.contains("Cons1"))
        .expect("the typo") as u32;
    let column = program
        .lines()
        .nth(row as usize)
        .and_then(|line| line.find("Cons1"))
        .expect("the typo") as u32;
    let response = server.request(
        "textDocument/codeAction",
        serde_json::json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": row, "character": column },
                "end": { "line": row, "character": column },
            },
            "context": { "diagnostics": diagnostics },
        }),
    );
    let actions = response["result"].as_array().expect("actions");
    let titles = actions
        .iter()
        .filter_map(|action| action["title"].as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        titles,
        vec![
            "change to `Cons`",
            "introduce lambda",
            "introduce top-level `hole`",
            "introduce local binding `hole`"
        ]
    );
    assert!(!titles.iter().any(|title| title.contains("deconstruct")));

    let correction = &actions[0]["edit"]["changes"][&uri][0];
    assert_eq!(correction["newText"], "Cons");
    let corrected = program.replacen("Cons1", "Cons", 1);
    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": corrected }],
        }),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert!(
        diagnostics.is_empty(),
        "the suggested correction must type: {diagnostics:#?}"
    );

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// Several unresolved names in one file, and a name error in a *signature*.
const MISSPELT: &str = "use Stdlib.\n\
\n\
first :: Int := missing_one 1\n\
\n\
second :: Int := missing_two 2\n\
\n\
third :: Missing_Type := 3\n\
\n\
fine :: Int := 4\n\
\n\
start :: Int -> Unit := \u{3bb}_. print_endline \"hi\"\n";

/// Every declaration that does not resolve, not the first one the symbol map
/// happened to iterate to.
///
/// Declarations are independent, so stopping at the first hid every other mistake
/// -- and *which* one you were told about was arbitrary. Resolution within one
/// declaration still stops at its first bad name, which is what keeps this to one
/// diagnostic per thing broken rather than one per mention.
#[test]
fn every_declaration_that_does_not_resolve_is_reported() {
    let repository = repository();
    let directory = program_directory("misspelt");
    let root = directory.join("Root.lady");
    fs::write(&root, MISSPELT).expect("write");
    let uri = format!("file://{}", root.display());

    let mut server = Server::start(&repository);
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "initializationOptions": { "library": repository.join("ladies/stdlib").to_str() },
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": uri, "languageId": "marmelade", "version": 1, "text": MISSPELT,
        }}),
    );

    let complaints = server.diagnostics_for(&root);
    let reported = complaints
        .iter()
        .map(|d| {
            (
                d["range"]["start"]["line"].as_u64().unwrap_or_default() + 1,
                d["message"].as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect::<Vec<_>>();

    let on = |row: u64, name: &str| {
        reported
            .iter()
            .any(|(line, message)| *line == row && message.contains(name))
    };

    assert!(on(3, "missing_one"), "got {reported:#?}");
    assert!(on(5, "missing_two"), "got {reported:#?}");
    // A name written in a *signature* carries no position of its own, so it is
    // reported where its declaration was written rather than at the top of the file.
    assert!(on(7, "Missing_Type"), "got {reported:#?}");

    // One per declaration broken, and nothing said about the ones that are fine.
    assert_eq!(reported.len(), 3, "got {reported:#?}");

    server.shutdown();
    let _ = fs::remove_dir_all(&directory);
}

/// A project somewhere else on the machine, opened by an editor that has been told
/// nothing: the server brings its own library.
#[test]
fn a_project_outside_the_repository_needs_no_configuration() {
    let directory = program_directory("standalone")
        .canonicalize()
        .expect("the program directory");
    let root = directory.join("Root.lady");
    let program = "use Stdlib.\n\nstart :: Int -> Unit := λ_.\n  print_endline \"ok\"\n";
    fs::write(&root, program).expect("write the program");

    let mut server = Server::launch(
        Command::new(env!("CARGO_BIN_EXE_lady-lsp"))
            .current_dir(&directory)
            .env("MARMELADE_HOME", directory.join("home"))
            .env_remove("LADY_LIBRARY"),
    );
    server.request(
        "initialize",
        serde_json::json!({
            "processId": std::process::id(),
            "rootUri": null,
            "capabilities": {},
            "workspaceFolders": [{ "uri": format!("file://{}", directory.display()), "name": "mine" }],
        }),
    );
    server.notify("initialized", serde_json::json!({}));
    server.notify(
        "textDocument/didOpen",
        serde_json::json!({ "textDocument": {
            "uri": format!("file://{}", root.display()),
            "languageId": "marmelade", "version": 1, "text": program,
        }}),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");

    server.notify(
        "textDocument/didChange",
        serde_json::json!({
            "textDocument": { "uri": format!("file://{}", root.display()), "version": 2 },
            "contentChanges": [{ "text": program.replace("\"ok\"", "(1 + \"x\")") }],
        }),
    );
    let diagnostics = server.diagnostics_for(&root);
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");

    server.shutdown();
    let _ = fs::remove_dir_all(directory);
}
