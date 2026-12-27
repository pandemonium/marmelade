//! Embeds what a compiled Marmelade program needs besides the compiler: the
//! standard library and the C runtime. Generates a table of `include_bytes!`, so
//! adding a library module needs no edit here.
//!
//! `assets` holds symbolic links to the real files elsewhere in the repository. A
//! published crate can only contain what is under its own directory, and Cargo puts
//! what a link points at in the package.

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
    let assets = manifest.join("assets");

    let mut files = RUNTIME
        .iter()
        .map(|file| assets.join(file))
        .collect::<Vec<_>>();
    collect(&assets.join(LIBRARY), &mut files)?;
    files.sort();

    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=assets/{LIBRARY}");
    for file in RUNTIME {
        println!("cargo::rerun-if-changed=assets/{file}");
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("set by cargo")).join("files.rs");
    let mut table = fs::File::create(out)?;
    writeln!(table, "&[")?;
    for file in files {
        let name = file
            .strip_prefix(&assets)
            .expect("collected from the assets")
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
