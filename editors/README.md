# Editor support

`tree-sitter-marmelade/` — a tree-sitter grammar for `.lady`.
`zed/` — a Zed extension: highlighting, brackets, indent, outline, and the
language server. The server itself is `../lsp` (`lady-lsp`), which runs the
compiler's own front end — see `../notes/language-server.md`.

## Install (local)

```sh
just install        # `lady` on PATH, and the extension in Zed
just install-zed    # only the extension
```

Both wasm artifacts are checked in — `zed/grammars/marmelade.wasm` (the grammar)
and `zed/extension.wasm` (the extension itself) — so installing the extension is a
copy into Zed's `extensions/installed/marmelade`; nothing is fetched or built.

Zed notices the new directory, rebuilds its extension index, and picks the
language up by the `.lady` suffix; the status bar reads **Marmelade**.

### Where the server comes from

The extension runs, in this order:

1. `"lsp": { "lady-lsp": { "binary": { "path": "…" } } }` in Zed's settings, the
   user's or the project's;
2. `lady lsp`, with `lady` found on `PATH`;
3. `lady lsp` from the newest GitHub release, downloaded into Zed's own directory for
   the extension. That one is only for the editor: it does not put `lady` on `PATH`.

It does not look for a server inside the open folder by itself: that would run a
binary out of whatever happens to be open. This repository asks for its own in
`.zed/settings.json` — `target/release/lady-lsp`, so build it first with
`cargo build --release -p marmelade-lsp` — and Zed wants the folder trusted before it
starts that.

The server finds the standard library itself: the one in a Marmelade checkout, if
the program or an open folder is in one, and otherwise the one it carries.
`"initialization_options": { "library": "…" }` in the LSP settings overrides it.

### When the editor and the server disagree

Zed reads a server's capabilities once, when it starts the server: a rebuilt
`lady-lsp` changes nothing until the server *process* restarts (command palette →
`editor: restart language server`). `ps ax -o lstart,command | grep lady-lsp` says
which processes are actually running, and when they started.

If something still does not appear, have the server say what it is being asked:

```json
{
  "lsp": {
    "lady-lsp": {
      "initialization_options": {
        "library": "/absolute/path/to/ladies/stdlib",
        "log": "/tmp/lady-lsp.log"
      }
    }
  }
}
```

The log opens with the binary that is answering and its build time -- which settles
"is this even the new server" -- followed by a line per request and what it was
answered with. A feature the client never asks for leaves no line at all; Zed 1.18
never sends `textDocument/prepareCallHierarchy` or `textDocument/selectionRange`,
whatever the server offers.

### What the server does

Diagnostics (every error, not the first; on every change, not only on save), hover,
go-to-definition, find-references, document and workspace symbols, completion (fields
after a dot, then what is bound nearby, then globals), document highlight, go-to-type
-definition, go-to-implementation (a `signature`'s witnesses), rename, inlay hints,
signature help, semantic tokens, and code actions including *add signature*,
*deconstruct <expression>*, *introduce value of expected type*, and *use M.*

Two more are answered but never asked for by Zed 1.18 — selection range and call
hierarchy. See "When the editor and the server disagree" above for how to tell.

Not there yet: formatting.

Unsaved buffers are what gets checked, so the answers are about what is on screen.
A check of a `use Stdlib.` program costs seconds the first time and a fraction of one
after that — the library is elaborated once and carried — so a re-check lands in
roughly a third of a second on a large file. Until it lands, the index still
describes the text as it was, which is why the two actions that *write* code refuse
to act on a buffer that has moved on. See `notes/incremental-checking.md`.
Field completion can also recover when the server first sees an unfinished
projection such as `λplayer. player.`: it checks a temporary version with a hole in
place of the unfinished projection result, then discards that speculative index.

The Zed extension renders completion labels as syntax-highlighted Marmelade
declarations, following Zed's Rust presentation: `Attack :: Int`,
`is_dead :: Player -> Bool`, and `player :: Player`. The filter range remains the
name alone, so the displayed signature does not interfere with matching.

To have Zed's own word completions offered alongside the server's:

```json
"languages": { "Marmelade": { "completions": { "words": "enabled" } } }
```

## Working on the grammar

```sh
cd editors/tree-sitter-marmelade
tree-sitter generate                    # rebuild src/parser.c from grammar.js
tree-sitter parse -q --stat $(find ../../ladies -name '*.lady')
tree-sitter highlight ../../ladies/lang/10_syntax/Root.lady
```

The last two are the regression suite: every `.lady` in `ladies/` must parse
without an ERROR node, and `highlight` renders the colours in the terminal.
(`tree-sitter highlight` needs `parser-directories` in
`~/.config/tree-sitter/config.json` to include this `editors/` directory.)

After changing `grammar.js`, rebuild the wasm the same way Zed does, with the
wasi-sdk Zed keeps in its support directory:

```sh
WASI=~/Library/Application\ Support/Zed/extensions/build/wasi-sdk/bin
"$WASI/wasm32-wasip1-clang" -o ../zed/grammars/marmelade.wasm \
  -fPIC -shared -Os -fno-exceptions \
  -Wl,--export=tree_sitter_marmelade -I src src/parser.c
```

Then `just install-zed` again. Query files
(`zed/languages/marmelade/*.scm`) are read from disk, so editing those needs no
rebuild -- only a Zed restart.

## Working on the extension itself

`zed/src/lib.rs` is a wasm component built against Zed's extension API. It is
excluded from the workspace (it targets wasm, not the host):

```sh
just extension
```

`wasm32-wasip2` emits the component directly, which is what Zed loads; the usual
`zed: install dev extension` route builds the same thing through `wasm32-wasip1`
plus an adapter, and needs the grammar to live in a git repository.

## Publishing

Zed's registry builds the extension and the grammar from this repository, at the
commits named in two places:

* `rev` in `zed/extension.toml` is the commit the **grammar** is built from. After
  changing the grammar, push it and move `rev` to that commit.
* The registry's own list names the commit the **extension** is built from:

  ```toml
  # extensions.toml in zed-industries/extensions
  [marmelade]
  submodule = "extensions/marmelade"
  path = "editors/zed"
  version = "0.4.0"
  ```

  `version` has to be the one in `zed/extension.toml` at that commit. A new version is
  a pull request there that moves both.

The registry ignores the checked-in `.wasm` files, and it wants the licence inside
`zed/`, which is why there is a copy.

The extension downloads `lady` from this repository's GitHub releases, so the first
release has to exist before the extension is submitted. To make one, set `version` in
the root `Cargo.toml` (and beside the three paths under it), then push the tag
`v<version>`. `.github/workflows/release.yml` builds and tries every platform and
leaves a draft release to look over and publish by hand.

## How it works, and what it does not do

Marmelade is layout-sensitive, and a tree-sitter grammar that understood the
offside rule would need a hand-written external scanner in the
tree-sitter-haskell weight class. This grammar does not do that. It is close to
a lexer -- one node per token, from the same token set as `src/lexer.rs` -- plus:

* **balanced bracket groups**, for bracket matching, indent and folding;
* **`declaration`**, a name and the `::` / `:=` / `::=` that introduces it, so a
  definition can be told from a use;
* **`annotation`**, everything from `::` to the end of the signature;
* **`witness_declaration`**, a witness head up to its `:=`;
* **`selection`**, `point.X` -- told from the `.` that closes `λx.` by the
  space, since nothing in `ladies/` writes `p. X` or `λx.body`;
* **line breaks as tokens**. Indentation *depth* is what would cost an external
  scanner; the line break alone is free, and it is what stops a signature from
  swallowing the declaration underneath it.

Highlight queries recover the rest, so the colours do not depend on the order
the editor resolves overlapping patterns in (declared names and record fields
are aliased to their own node types rather than relying on pattern precedence).

Known limits:

* A signature that wraps onto a second line stops at the line break; the
  continuation highlights as ordinary tokens rather than as types.
* A lowercase type name in a signature is coloured as a type *variable* --
  Marmelade's own are Greek, but `∀e a.` is coloured the same way.
* A qualified name is coloured like a record field: `Files.Mmap_Error` and
  `point.X` are the same shape, and nothing local tells them apart.
* Data constructors and type names share one colour; nothing in the token stream
  tells `Nil` in a pattern from `List` in a type.
* Outline entries point at the declaration head, not the whole declaration:
  without layout a body has no end.
* `ladies/known_bugs/nested_block_comment/Root.lady` is the one file that does
  not parse cleanly, for the reason it exists: comments do not nest, so the text
  after the inner `*)` is code, and its unbalanced `)` is an error here. The
  compiler's own lexer reads it the same way.
