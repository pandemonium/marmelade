//! Embeds what a compiled Marmelade program needs besides the compiler: the
//! standard library and the C runtime. Generates a table of `include_bytes!`, so
//! adding a library module needs no edit here.

use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

const LIBRARY: &str = "ladies/stdlib";
const LIBRARY_EXTENSIONS: [&str; 5] = ["lady", "c", "js", "ss", "conf"];
const RUNTIME: [&str; 4] = ["c/runtime.c", "c/runtime.h", "c/gc.c", "c/gc.h"];

fn main() -> io::Result<()> {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let repository = manifest.parent().expect("the workspace root");

    let mut files = RUNTIME
        .iter()
        .map(|file| repository.join(file))
        .collect::<Vec<_>>();
    collect(&repository.join(LIBRARY), &mut files)?;
    files.sort();

    println!("cargo::rerun-if-changed=build.rs");
    println!(
        "cargo::rerun-if-changed={}",
        repository.join(LIBRARY).display()
    );
    for file in RUNTIME {
        println!(
            "cargo::rerun-if-changed={}",
            repository.join(file).display()
        );
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("set by cargo")).join("files.rs");
    let mut table = fs::File::create(out)?;
    writeln!(table, "&[")?;
    for file in files {
        let name = file
            .strip_prefix(repository)
            .expect("collected from the repository")
            .to_str()
            .expect("asset paths are UTF-8")
            .replace('\\', "/");
        writeln!(table, "({name:?}, include_bytes!({file:?})),")?;
    }
    writeln!(table, "]")
}

/// Every library file under `directory`. Selected by extension, so an editor's or
/// the Finder's droppings do not end up in the binary.
fn collect(directory: &Path, files: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        if path.is_dir() {
            collect(&path, files)?;
        } else if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| LIBRARY_EXTENSIONS.contains(&extension))
        {
            files.push(path);
        }
    }
    Ok(())
}
