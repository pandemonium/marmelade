//! A project is a directory with a `Root.lady` in it. There is no manifest: there
//! is nothing yet for one to say.

use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use marmelade_compiler::compiler::{Backend, Compiler, ExecutionProfile};
use marmelade_toolchain::Toolchain;

use crate::Fault;

const ROOT_MODULE: &str = "Root.lady";
/// Where everything generated goes. The language server does not look in here.
const BUILD: &str = "build";

pub struct Project {
    pub source: PathBuf,
    pub toolchain: Toolchain,
}

impl Project {
    pub fn open(directory: &Path) -> Result<Self, Fault> {
        // Absolute, because the toolchain is looked for upwards from here and the C
        // compiler reports errors in whatever terms it is given.
        let source = directory
            .canonicalize()
            .ok()
            .filter(|source| source.join(ROOT_MODULE).is_file())
            .ok_or_else(|| Fault::NotAProject(directory.to_owned()))?;
        let toolchain =
            Toolchain::find([source.as_path()]).map_err(|error| Fault::Other(error.to_string()))?;

        Ok(Self { source, toolchain })
    }

    pub fn build_directory(&self) -> PathBuf {
        self.source.join(BUILD)
    }

    /// The compiler set up for this project and the machine it is running on.
    pub fn compiler(&self) -> Compiler {
        Compiler {
            library_path: self.toolchain.library.clone(),
            source_path: self.source.clone(),
            backend: Backend::Native,
            profile: ExecutionProfile::Host,
            capability_config: None,
            provider_plan: None,
            requirements_report: None,
            output_file: None,
        }
    }

    pub fn check(&self) -> Result<(), Fault> {
        Ok(self.compiler().check().map(|_| ())?)
    }
}

pub fn init(directory: &Path) -> Result<(), Fault> {
    let files = [
        (ROOT_MODULE, include_str!("../template/Root.lady")),
        (".gitignore", "/build\n"),
    ]
    .map(|(name, contents)| (directory.join(name), contents));

    // Before writing anything, so a refusal leaves the directory as it was.
    if let Some((path, _)) = files.iter().find(|(path, _)| path.exists()) {
        return Err(Fault::AlreadyExists(path.clone()));
    }

    fs::create_dir_all(directory).map_err(|error| Fault::File {
        path: directory.to_owned(),
        error,
    })?;
    for (path, contents) in files {
        create(&path, contents).map_err(|error| Fault::File { path, error })?;
    }
    Ok(())
}

fn create(path: &Path, contents: &str) -> io::Result<()> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(contents.as_bytes())
}
