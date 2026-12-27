//! From a project to an executable: emit C, then have a C compiler link it with the
//! runtime and the C halves of the modules that have one. `compile-lady.sh` does the
//! same for the targets this does not cover yet (Wasm, Scheme).

use std::{
    env::{self, consts::EXE_SUFFIX},
    fs,
    io::{self, ErrorKind},
    path::{Path, PathBuf},
    process::Command,
};

use marmelade_compiler::compiler::Compiler;

use crate::{Fault, project::Project};

/// `c/cflags.sh` says why these are what they are, and a test below holds the two
/// together. `CSTD` and `CFLAGS` override them here as they do there.
const CSTD: &str = "-std=c23";
const CFLAGS: &str = "-O2 -flto -pthread";

pub fn build(project: &Project) -> Result<PathBuf, Fault> {
    let directory = project.build_directory();
    let generated = directory.join("program.c");
    let provider_plan = directory.join("providers.txt");
    let executable = directory.join(executable_name(&project.source));

    fs::create_dir_all(&directory).map_err(at(&directory))?;
    // What an earlier build left must not pass for the result of this one.
    for stale in [&generated, &provider_plan, &executable] {
        remove_if_present(stale).map_err(at(stale))?;
    }

    Compiler {
        output_file: Some(generated.clone()),
        provider_plan: Some(provider_plan.clone()),
        ..project.compiler()
    }
    .compiler_main()?;

    let plan = fs::read_to_string(&provider_plan)
        .map(|plan| ProviderPlan::parse(&plan))
        .map_err(at(&provider_plan))?;
    let companions = companions(project)?;

    let compiler = env::var("CC").unwrap_or_else(|_| "clang".to_owned());
    let status = Command::new(&compiler)
        .args(flags("CSTD", CSTD))
        .arg("-I")
        .arg(&project.toolchain.runtime)
        .args(flags("CFLAGS", CFLAGS))
        .args(plan.defines.iter().map(|define| format!("-D{define}=1")))
        .arg("-o")
        .arg(&executable)
        .args(["runtime.c", "gc.c"].map(|file| project.toolchain.runtime.join(file)))
        .args(companions.iter().filter(|file| !plan.manages(file)))
        .args(&plan.sources)
        .arg(&generated)
        .status()
        .map_err(|error| match error.kind() {
            ErrorKind::NotFound => Fault::NoCCompiler(compiler.clone()),
            _ => at(Path::new(&compiler))(error),
        })?;

    if status.success() {
        Ok(executable)
    } else {
        Err(Fault::CCompiler(compiler))
    }
}

fn at(path: &Path) -> impl FnOnce(io::Error) -> Fault {
    let path = path.to_owned();
    move |error| Fault::File { path, error }
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

fn executable_name(source: &Path) -> String {
    let name = source
        .file_name()
        .map_or("program".into(), |name| name.to_string_lossy());
    format!("{name}{EXE_SUFFIX}")
}

fn flags(variable: &str, default: &str) -> Vec<String> {
    env::var(variable)
        .unwrap_or_else(|_| default.to_owned())
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

/// The C halves of modules with `foreign` declarations: the project's own, beside
/// its `Root.lady`, and every one in the library.
fn companions(project: &Project) -> Result<Vec<PathBuf>, Fault> {
    let mut files = c_files(&project.source, false).map_err(at(&project.source))?;
    let library = &project.toolchain.library;
    files.extend(c_files(library, true).map_err(at(library))?);
    Ok(files)
}

fn c_files(directory: &Path, nested: bool) -> io::Result<Vec<PathBuf>> {
    let mut entries = fs::read_dir(directory)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<io::Result<Vec<_>>>()?;
    entries.sort();

    let mut files = Vec::new();
    for path in entries {
        if path.is_dir() {
            if nested {
                files.extend(c_files(&path, nested)?);
            }
        } else if path.extension().is_some_and(|extension| extension == "c") && !hidden(&path) {
            files.push(path);
        }
    }
    Ok(files)
}

/// `compile-lady.sh` leaves its generated C beside `Root.lady`, as a dot file.
fn hidden(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.to_string_lossy().starts_with('.'))
}

/// What the compiler decided about capability providers; see
/// `marmelade_compiler::requirements::Resolution::write_plan`.
#[derive(Debug, Default, PartialEq)]
struct ProviderPlan {
    defines: Vec<String>,
    sources: Vec<PathBuf>,
    /// Sources belonging to some provider, chosen or not: linked only if chosen.
    managed: Vec<PathBuf>,
}

impl ProviderPlan {
    fn parse(plan: &str) -> Self {
        plan.lines().filter_map(|line| line.split_once(' ')).fold(
            Self::default(),
            |mut plan, (kind, value)| {
                match kind {
                    "define" => plan.defines.push(value.to_owned()),
                    "source" => plan.sources.push(value.into()),
                    "managed-source" => plan.managed.push(value.into()),
                    _ => (),
                }
                plan
            },
        )
    }

    fn manages(&self, file: &Path) -> bool {
        self.managed.iter().any(|managed| managed == file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_flags_are_the_ones_the_scripts_use() {
        let script = include_str!("../../c/cflags.sh");
        assert!(script.contains(&format!("${{CSTD:={CSTD}}}")));
        assert!(script.contains(&format!("${{CFLAGS:={CFLAGS}}}")));
    }

    #[test]
    fn a_provider_plan_is_read_back() {
        let plan = ProviderPlan::parse(
            "target Native_MacOS\nmanaged-source /l/a b.c\nmanaged-source /l/c.c\n\
             provider P\ndefine D\nsource /l/a b.c\n",
        );
        assert_eq!(plan.defines, ["D"]);
        assert_eq!(plan.sources, [PathBuf::from("/l/a b.c")]);
        assert!(plan.manages(Path::new("/l/c.c")));
        assert!(!plan.manages(Path::new("/l/d.c")));
    }
}
