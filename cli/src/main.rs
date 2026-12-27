//! `lady` -- the Marmelade toolchain as one command, usable from any directory.
//!
//! `mc` stays what it is: the compiler's own front door, told explicitly where
//! everything is. This one knows.

mod native;
mod project;

use std::{
    path::PathBuf,
    process::{Command, ExitCode},
};

use clap::{Parser, Subcommand};
use marmelade_compiler::compiler::CompilationError;
use thiserror::Error;

use project::Project;

#[derive(Parser)]
#[command(name = "lady", version, about = "The Marmelade toolchain")]
struct Cli {
    #[command(subcommand)]
    task: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Make a directory a Marmelade project
    Init {
        /// Created if it does not exist
        #[arg(default_value = ".")]
        directory: PathBuf,
    },
    /// Report errors without building anything
    Check {
        #[arg(default_value = ".")]
        directory: PathBuf,
    },
    /// Build a native executable in the project's `build` directory
    Build {
        #[arg(default_value = ".")]
        directory: PathBuf,
    },
    /// Build the project and run it
    Run {
        #[arg(default_value = ".")]
        directory: PathBuf,
        /// Passed on to the program
        #[arg(last = true)]
        arguments: Vec<String>,
    },
    /// Run the language server on standard input and output, for an editor
    Lsp,
}

#[derive(Debug, Error)]
pub enum Fault {
    #[error("there is no Root.lady in {} (`lady init` makes a project)", .0.display())]
    NotAProject(PathBuf),

    #[error("{} already exists", .0.display())]
    AlreadyExists(PathBuf),

    #[error(transparent)]
    Compilation(#[from] CompilationError),

    #[error(
        "the C compiler `{0}` was not found. Install clang 18 or newer \
         (macOS: `xcode-select --install`), or name another compiler in CC"
    )]
    NoCCompiler(String),

    #[error("the C compiler `{0}` failed (it has to be clang 18 or newer)")]
    CCompiler(String),

    #[error("{}: {error}", .path.display())]
    File {
        path: PathBuf,
        error: std::io::Error,
    },

    #[error("{0}")]
    Other(String),
}

fn main() -> ExitCode {
    marmelade_compiler::trace::init();
    match perform(Cli::parse().task) {
        Ok(code) => code,
        Err(fault) => {
            eprintln!("error: {fault}");
            ExitCode::FAILURE
        }
    }
}

fn perform(task: Task) -> Result<ExitCode, Fault> {
    match task {
        Task::Init { directory } => {
            project::init(&directory)?;
            println!("{} is a Marmelade project", directory.display());
            Ok(ExitCode::SUCCESS)
        }

        Task::Check { directory } => {
            Project::open(&directory)?.check()?;
            println!("ok");
            Ok(ExitCode::SUCCESS)
        }

        Task::Build { directory } => {
            let executable = native::build(&Project::open(&directory)?)?;
            println!("{}", executable.display());
            Ok(ExitCode::SUCCESS)
        }

        Task::Run {
            directory,
            arguments,
        } => {
            let executable = native::build(&Project::open(&directory)?)?;
            launch(Command::new(&executable).args(arguments)).map_err(|error| Fault::File {
                path: executable,
                error,
            })
        }

        Task::Lsp => marmelade_lsp::run()
            .map(|()| ExitCode::SUCCESS)
            .map_err(|error| Fault::Other(error.to_string())),
    }
}

/// Become the program, rather than wait for it: a console program then has the
/// terminal, and its signals, to itself.
#[cfg(unix)]
fn launch(program: &mut Command) -> std::io::Result<ExitCode> {
    use std::os::unix::process::CommandExt;
    Err(program.exec())
}

#[cfg(not(unix))]
fn launch(program: &mut Command) -> std::io::Result<ExitCode> {
    let status = program.status()?;
    Ok(ExitCode::from(
        status.code().map_or(1, |code| code.clamp(0, 255) as u8),
    ))
}
