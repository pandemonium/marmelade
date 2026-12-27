//! Where the standard library and the C runtime are.
//!
//! An installed binary has no checkout beside it, so it carries both and unpacks
//! them the first time they are needed. They have to be real files: the C compiler
//! wants paths, and so does an editor going to a library definition.
//!
//! This is a crate of its own rather than part of the compiler so that editing a library
//! module does not recompile the compiler.

use std::{
    env, fs,
    hash::{DefaultHasher, Hash, Hasher},
    io,
    path::{Path, PathBuf},
    process,
    sync::{
        LazyLock,
        atomic::{AtomicU32, Ordering},
    },
};

/// Path relative to the toolchain's root, and contents.
static FILES: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/files.rs"));

/// Laid out as in the Marmelade repository, so that a checkout is a toolchain too.
const LIBRARY: &str = "ladies/stdlib";
const RUNTIME: &str = "c";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Toolchain {
    /// The directory `--library` names.
    pub library: PathBuf,
    /// The directory holding `runtime.c`, `gc.c` and their headers.
    pub runtime: PathBuf,
}

impl Toolchain {
    /// The toolchain for a program: a Marmelade checkout at or above one of `near`,
    /// so that working on the library uses the library being worked on; otherwise
    /// the one embedded in this binary. `LADY_LIBRARY` overrides the library alone.
    pub fn find<'a>(near: impl IntoIterator<Item = &'a Path>) -> io::Result<Self> {
        let checkout = near
            .into_iter()
            .flat_map(Path::ancestors)
            .find(|directory| is_toolchain(directory))
            .map(Path::to_path_buf);

        let toolchain = match checkout {
            Some(root) => Self::at(&root),
            None => Self::at(&unpacked(&home()?)?),
        };

        Ok(match env::var_os("LADY_LIBRARY") {
            Some(library) => Self {
                library: library.into(),
                ..toolchain
            },
            None => toolchain,
        })
    }

    fn at(root: &Path) -> Self {
        Self {
            library: root.join(LIBRARY),
            runtime: root.join(RUNTIME),
        }
    }
}

fn is_toolchain(directory: &Path) -> bool {
    directory.join(LIBRARY).join("Prelude.lady").is_file()
        && directory.join(RUNTIME).join("runtime.c").is_file()
}

/// `MARMELADE_HOME`, or `.marmelade` in the user's home directory.
fn home() -> io::Result<PathBuf> {
    env::var_os("MARMELADE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|home| home.join(".marmelade")))
        .ok_or_else(|| io::Error::other("no home directory; set MARMELADE_HOME"))
}

/// Names the embedded files by what is in them, so a binary built from an edited
/// library never picks up the copy an earlier one unpacked.
static NAME: LazyLock<String> = LazyLock::new(|| {
    let mut hasher = DefaultHasher::new();
    FILES.hash(&mut hasher);
    format!("{}-{:016x}", env!("CARGO_PKG_VERSION"), hasher.finish())
});

/// The embedded toolchain's directory under `home`, unpacking it if this is the
/// first use.
fn unpacked(home: &Path) -> io::Result<PathBuf> {
    let toolchains = home.join("toolchains");
    let root = toolchains.join(&*NAME);

    if !root.is_dir() {
        // Written aside and renamed into place: the compiler and the language server
        // may both be doing this, and neither may see the other's half.
        static ATTEMPT: AtomicU32 = AtomicU32::new(0);
        let staging = toolchains.join(format!(
            ".{}.{}.{}",
            *NAME,
            process::id(),
            ATTEMPT.fetch_add(1, Ordering::Relaxed)
        ));
        let placed = write_files(&staging).and_then(|()| fs::rename(&staging, &root));

        if let Err(error) = placed {
            let _ = fs::remove_dir_all(&staging);
            // Losing the race is success: somebody else put the same files there.
            if !root.is_dir() {
                return Err(io::Error::new(
                    error.kind(),
                    format!(
                        "cannot unpack the standard library to {}: {error}",
                        root.display()
                    ),
                ));
            }
        }
    }

    Ok(root)
}

fn write_files(root: &Path) -> io::Result<()> {
    for (name, contents) in FILES {
        let path = root.join(name);
        if let Some(directory) = path.parent() {
            fs::create_dir_all(directory)?;
        }
        fs::write(&path, contents)?;

        // An editor will open these on go-to-definition. An edit would change this
        // machine's library for every program, silently, until the next upgrade.
        let mut permissions = fs::metadata(&path)?.permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&path, permissions)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn scratch(name: &str) -> PathBuf {
        let directory =
            env::temp_dir().join(format!("marmelade_toolchain_{name}_{}", process::id()));
        let _ = fs::remove_dir_all(&directory);
        directory
    }

    #[test]
    fn an_unpacked_toolchain_is_a_toolchain_and_holds_what_was_embedded() {
        let home = scratch("contents");
        let root = unpacked(&home).expect("unpacks");

        assert!(is_toolchain(&root));
        for (name, contents) in FILES {
            assert_eq!(&fs::read(root.join(name)).expect(name), contents, "{name}");
        }
        assert_eq!(unpacked(&home).expect("is found again"), root);
        fs::remove_dir_all(home).expect("clean up");
    }

    #[test]
    fn unpacking_from_several_places_at_once_leaves_one_toolchain() {
        let home = scratch("race");
        let roots = thread::scope(|scope| {
            let unpacking = (0..8)
                .map(|_| scope.spawn(|| unpacked(&home).expect("unpacks")))
                .collect::<Vec<_>>();
            unpacking
                .into_iter()
                .map(|thread| thread.join().expect("does not panic"))
                .collect::<Vec<_>>()
        });

        assert!(roots.iter().all(|root| root == &roots[0]));
        assert_eq!(
            fs::read_dir(home.join("toolchains"))
                .expect("the toolchains")
                .count(),
            1,
            "nothing half-written is left behind"
        );
        fs::remove_dir_all(home).expect("clean up");
    }

    #[test]
    fn a_checkout_above_the_program_wins() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("the workspace root");
        let program = repository.join("ladies/examples/03_functions");

        let toolchain = Toolchain::find([program.as_path()]).expect("a toolchain");
        assert_eq!(toolchain.runtime, repository.join("c"));
    }
}
