//! What the server knows between messages: the open buffers, and which program
//! any given file belongs to.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use marmelade_toolchain::Toolchain;

use crate::uri;

/// The compiler's unit of work: a directory holding `Root.lady`, plus the library
/// its modules are resolved against. There is no such thing as checking one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub source: PathBuf,
    pub library: PathBuf,
}

#[derive(Clone)]
pub struct Workspace {
    /// Open documents, by path. These stand in for what is on disk while a check
    /// runs (see `source_map::with_overlay`), so what is checked is what is on
    /// screen -- saved or not.
    buffers: HashMap<PathBuf, String>,
    /// LSP document versions for open buffers. Diagnostics carry the version they
    /// were computed from so the client can reject one that crossed a newer edit.
    versions: HashMap<PathBuf, i32>,
    /// The library, if the client's `initializationOptions.library` names one.
    /// Otherwise it is the toolchain's; see `library_for`.
    library: Option<PathBuf>,
    folders: Vec<PathBuf>,
    /// The last program a file resolved to. A library module has no `Root.lady`
    /// above it and belongs to *every* program; checking the one most recently
    /// worked on is the answer that needs no configuration.
    last: Option<Program>,
}

impl Workspace {
    pub fn new(initialize: &serde_json::Value) -> Self {
        let folders = initialize
            .get("workspaceFolders")
            .and_then(serde_json::Value::as_array)
            .map(|folders| {
                folders
                    .iter()
                    .filter_map(|folder| folder.get("uri")?.as_str()?.parse().ok())
                    .filter_map(|folder| uri::to_path(&folder))
                    .collect()
            })
            .unwrap_or_default();

        let library = initialize
            .get("initializationOptions")
            .and_then(|options| options.get("library"))
            .and_then(serde_json::Value::as_str)
            .map(PathBuf::from);

        Self {
            buffers: HashMap::new(),
            versions: HashMap::new(),
            library,
            folders,
            last: None,
        }
    }

    pub fn open(&mut self, path: PathBuf, text: String, version: Option<i32>) {
        self.buffers.insert(path.clone(), text);
        if let Some(version) = version {
            self.versions.insert(path, version);
        }
    }

    pub fn close(&mut self, path: &Path) {
        self.buffers.remove(path);
        self.versions.remove(path);
    }

    pub fn buffers(&self) -> HashMap<PathBuf, String> {
        self.buffers.clone()
    }

    pub fn versions(&self) -> HashMap<PathBuf, i32> {
        self.versions.clone()
    }

    /// The text of an open buffer, which is what the editor is looking at.
    pub fn text(&self, path: &Path) -> Option<String> {
        self.buffers.get(path).cloned()
    }

    pub fn open_paths(&self) -> Vec<PathBuf> {
        self.buffers.keys().cloned().collect()
    }

    /// A program to check before anyone asks for one, so the session's first check
    /// is paid for while the editor is still opening rather than at the first
    /// keystroke. Any program that reaches the library will do -- what is expensive
    /// is elaborating the library, and that is carried between checks -- so this
    /// prefers one that imports `Stdlib` and settles for whatever it finds.
    pub fn a_program_to_warm_up_on(&mut self) -> Option<Program> {
        let mut fallback = None;

        for folder in self.folders.clone() {
            for root in roots_under(&folder, WARM_UP_SEARCH_DEPTH) {
                let imports_library =
                    std::fs::read_to_string(&root).is_ok_and(|text| text.contains(LIBRARY_IMPORT));
                let program = self.program_for(&root)?;
                if imports_library {
                    return Some(program);
                }
                fallback.get_or_insert(program);
            }
        }

        fallback
    }

    /// The program `file` belongs to: the nearest enclosing directory holding a
    /// `Root.lady`, with a library beside it. A file that is part of no program of
    /// its own -- a library module -- falls back to the last program seen.
    pub fn program_for(&mut self, file: &Path) -> Option<Program> {
        let program = self.program_for_query(file)?;
        self.last = Some(program.clone());
        Some(program)
    }

    /// Resolve a file without changing which program subsequent library-file
    /// notifications belong to. Requests use this while the checker may already
    /// be working on the program selected by the preceding notification.
    pub fn program_for_query(&self, file: &Path) -> Option<Program> {
        let source = file
            .ancestors()
            .skip(1)
            .find(|directory| directory.join(ROOT_MODULE).is_file());

        let Some(source) = source else {
            return self.last.clone();
        };

        let program = Program {
            library: self.library_for(source),
            source: source.to_path_buf(),
        };
        Some(program)
    }

    /// A configured library wins; otherwise it is the one `lady build` would use,
    /// except that a checkout open in the editor counts even for a program outside it.
    fn library_for(&self, source: &Path) -> PathBuf {
        let near = std::iter::once(source).chain(self.folders.iter().map(PathBuf::as_path));

        match &self.library {
            Some(library) => library.clone(),
            // With nowhere to unpack to there is no library, and the check says so:
            // the missing module it reports is under this path.
            None => Toolchain::find(near)
                .map(|toolchain| toolchain.library)
                .unwrap_or_else(|_| PathBuf::from(DEFAULT_LIBRARY)),
        }
    }
}

/// Every `Root.lady` under `directory`, no deeper than `depth`. Hidden directories
/// and build output are skipped: a workspace holds one `target/` with thousands of
/// files in it and no Marmelade program.
fn roots_under(directory: &Path, depth: usize) -> Vec<PathBuf> {
    let root = directory.join(ROOT_MODULE);
    if root.is_file() {
        return vec![root];
    }
    if depth == 0 {
        return Vec::new();
    }

    let Ok(entries) = std::fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    let mut children = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter(|path| !skipped(path))
        .collect::<Vec<_>>();
    // `read_dir` is in whatever order the filesystem gives; a server that warms up
    // on a different program each time it starts is hard to reason about.
    children.sort();

    for child in children {
        found.extend(roots_under(&child, depth - 1));
    }
    found
}

fn skipped(directory: &Path) -> bool {
    directory
        .file_name()
        .and_then(|name| name.to_str())
        .is_none_or(|name| name.starts_with('.') || name == "target" || name == "build")
}

const ROOT_MODULE: &str = "Root.lady";
const DEFAULT_LIBRARY: &str = "ladies/stdlib";
/// What makes a program worth warming up on: it reaches the standard library, so
/// checking it elaborates the library the next program will want carried.
const LIBRARY_IMPORT: &str = "use Stdlib";
/// How far under a workspace folder to look. `ladies/examples/01_.../Root.lady` is
/// three; a program buried deeper than this is not worth a directory walk.
const WARM_UP_SEARCH_DEPTH: usize = 4;
