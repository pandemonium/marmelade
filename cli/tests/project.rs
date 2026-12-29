//! Uses `lady` the way a person does: in a directory that is not the Marmelade
//! repository, with nothing configured.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{self, Command, Output},
};

/// A directory with a home of its own beside it, so the test unpacks its own copy
/// of the library rather than finding, or leaving, one in the user's.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let directory = env::temp_dir().join(format!("lady_cli_{name}_{}", process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("a scratch directory");
        Self(directory)
    }

    fn lady(&self, directory: &Path, arguments: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_lady"))
            .args(arguments)
            .current_dir(directory)
            .env("MARMELADE_HOME", self.0.join("home"))
            .env_remove("LADY_LIBRARY")
            .output()
            .expect("lady starts")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn a_new_project_checks_and_runs() {
    let scratch = Scratch::new("new");
    let project = scratch.0.join("my project");

    let made = scratch.lady(&scratch.0, &["init", "my project"]);
    assert!(made.status.success(), "{}", stderr(&made));

    let checked = scratch.lady(&project, &["check"]);
    assert!(checked.status.success(), "{}", stderr(&checked));

    let ran = scratch.lady(&project, &["run"]);
    assert!(ran.status.success(), "{}", stderr(&ran));
    assert!(
        String::from_utf8_lossy(&ran.stdout).contains("Hello from Marmelade"),
        "{ran:?}"
    );
}

#[test]
fn a_top_level_function_value_is_initialized_once() {
    let scratch = Scratch::new("eager_function");
    fs::write(
        scratch.0.join("Root.lady"),
        r#"
ready :: Unit -> Bool := let _ = print_endline "initialized" in λ_. true

start :: Int -> Unit := λ_.
  let _ = if ready () then print_endline "first" else () in
  if ready () then print_endline "second" else ()
"#,
    )
    .expect("write project");

    let ran = scratch.lady(&scratch.0, &["run"]);
    assert!(ran.status.success(), "{}", stderr(&ran));
    assert_eq!(ran.stdout, b"initialized\nfirst\nsecond\n");
}

#[test]
fn integer_division_by_zero_reports_a_runtime_error() {
    let scratch = Scratch::new("division_by_zero");
    fs::write(
        scratch.0.join("Root.lady"),
        r#"
start :: Int -> Unit := λ_.
  let _ = print_endline "`10 / 3`, `10 % 3`" in
  print_endline "`10 / 0`"
"#,
    )
    .expect("write project");

    let ran = scratch.lady(&scratch.0, &["run"]);
    assert_eq!(ran.status.code(), Some(1), "{ran:?}");
    assert_eq!(ran.stdout, b"3, 1\n");
    assert_eq!(stderr(&ran), "runtime error: integer division by zero\n");
}

#[test]
fn integer_remainder_by_zero_fails_even_when_the_branches_agree() {
    let scratch = Scratch::new("remainder_by_zero");
    fs::write(
        scratch.0.join("Root.lady"),
        r#"
start :: Int -> Unit := λnow.
  if 10 % (now - now) = 0 then () else ()
"#,
    )
    .expect("write project");

    let ran = scratch.lady(&scratch.0, &["run"]);
    assert_eq!(ran.status.code(), Some(1), "{ran:?}");
    assert_eq!(stderr(&ran), "runtime error: integer remainder by zero\n");
}

#[test]
fn init_leaves_an_existing_project_alone() {
    let scratch = Scratch::new("existing");
    let root = scratch.0.join("Root.lady");
    fs::write(&root, "mine").expect("write");

    let refused = scratch.lady(&scratch.0, &["init"]);
    assert!(!refused.status.success());
    assert!(stderr(&refused).contains("already exists"));
    assert_eq!(fs::read_to_string(&root).expect("read"), "mine");
    assert!(!scratch.0.join(".gitignore").exists());
}

#[test]
fn a_program_that_does_not_check_fails_and_is_not_run() {
    let scratch = Scratch::new("broken");
    assert!(scratch.lady(&scratch.0, &["init"]).status.success());
    assert!(scratch.lady(&scratch.0, &["build"]).status.success());

    fs::write(
        scratch.0.join("Root.lady"),
        "start :: Int -> Unit := λ_.\n  print_endline (1 + \"x\")\n",
    )
    .expect("write");

    let ran = scratch.lady(&scratch.0, &["run"]);
    assert_eq!(ran.status.code(), Some(1));
    assert!(ran.stdout.is_empty(), "the old build ran: {ran:?}");
    assert!(stderr(&ran).contains("cannot unify"), "{}", stderr(&ran));
}

#[test]
fn a_directory_without_a_root_module_is_told_about_init() {
    let scratch = Scratch::new("empty");
    let refused = scratch.lady(&scratch.0, &["build"]);
    assert!(!refused.status.success());
    assert!(stderr(&refused).contains("lady init"));
}

#[test]
fn a_missing_c_compiler_is_named() {
    let scratch = Scratch::new("no_cc");
    assert!(scratch.lady(&scratch.0, &["init"]).status.success());
    let refused = Command::new(env!("CARGO_BIN_EXE_lady"))
        .arg("build")
        .current_dir(&scratch.0)
        .env("MARMELADE_HOME", scratch.0.join("home"))
        .env("CC", "no-such-compiler")
        .output()
        .expect("lady starts");
    assert!(stderr(&refused).contains("`no-such-compiler` was not found"));
}
