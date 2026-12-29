use std::{fs, path::PathBuf};

use marmelade_compiler::{
    ast::{
        ROOT_MODULE_NAME,
        namer::{QualifiedName, SymbolName},
    },
    compiler::{Backend, CompilationError, Compiler},
    parser::IdentifierPath,
    typer::Elaborated,
};

fn compiler_for(test_name: &str, source: &str) -> Compiler {
    let dir = std::env::temp_dir().join(format!("lukas_type_error_{test_name}"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("Root.lady"), source).unwrap();
    let output_file = dir.join("out.c");
    Compiler {
        library_path: PathBuf::from("ladies/stdlib"),
        source_path: dir,
        backend: Backend::Native,
        profile: marmelade_compiler::compiler::ExecutionProfile::Host,
        capability_config: None,
        provider_plan: None,
        requirements_report: None,
        output_file: Some(output_file),
    }
}

/// Compile a program that must be accepted, returning nothing. Used for the
/// positive half of the confinement gate matrix: a boundary check is only as
/// good as the safe programs it still admits.
fn accepts(test_name: &str, source: &str) {
    if let Err(error) = compiler_for(test_name, source).compiler_main() {
        panic!("{test_name} must compile, but: {error}");
    }
}

/// Compile a program that must be rejected, returning the diagnostic.
fn rejects(test_name: &str, source: &str) -> String {
    compiler_for(test_name, source)
        .compiler_main()
        .expect_err("this program must be rejected")
        .to_string()
}

#[test]
fn logical_operators_require_concrete_bool_or_int_operands() {
    for (name, operator, source) in [
        (
            "generalized_and",
            "and",
            "both := λa b. a and b\nstart := λ_. both true false\n",
        ),
        (
            "generalized_local_or",
            "or",
            "start := λ_. let either = λa b. a or b in either 6 3\n",
        ),
        (
            "universally_quantified_and",
            "and",
            "both :: ∀a. a -> a -> a := λa b. a and b\nstart := λ_. ()\n",
        ),
        ("float_or", "or", "start := λ_. 1.0 or 2.0\n"),
    ] {
        let error = compiler_for(name, source)
            .check()
            .expect_err("the invalid operand type must be rejected during checking");
        let diagnostic = error.to_string();
        assert!(
            diagnostic.contains(&format!(
                "`{operator}` requires operands of type Bool or Int"
            )),
            "{diagnostic}"
        );
    }

    accepts(
        "known_logical_operands",
        r#"
both :: Bool -> Bool -> Bool := λa b. a and b
either := λa. a or true
mask := λbits. bits and 3
add_flag :: Int -> Int -> Int := λa b. a or b
immediate := (λa b. a and b) true false
start := λ_. ()
"#,
    );
}

#[test]
fn tuple_elements_share_type_substitutions() {
    for (name, source) in [
        (
            "tuple_infer_bool_then_int",
            "start := λa. (a and true), (a or 1)\n",
        ),
        (
            "tuple_infer_int_then_bool",
            "start := λa. (a or 1), (a and true)\n",
        ),
        (
            "tuple_check_bool_then_int",
            "start :: ∀a. a -> (Bool, Int) := λa. (a and true), (a or 1)\n",
        ),
        (
            "tuple_check_shared_element_type",
            "start :: ∀a. Unit -> (a, a) := λ_. true, 1\n",
        ),
    ] {
        let error = compiler_for(name, source)
            .check()
            .expect_err("the elements must agree on their shared type");
        let diagnostic = error.to_string();
        assert!(diagnostic.contains("cannot unify"), "{diagnostic}");
        assert!(diagnostic.contains("Bool"), "{diagnostic}");
        assert!(diagnostic.contains("Int"), "{diagnostic}");
    }

    accepts(
        "tuple_shares_bool_and_instantiates_generic_functions",
        r#"
both := λa. (a and true), (a or false)
start := λ_. let same = λa. a in both (same true), same 1
"#,
    );
}

#[test]
fn records_arrays_and_interpolation_share_type_substitutions() {
    for (name, source) in [
        (
            "record_infer_conflicting_fields",
            r#"
Pair ::= { Flag :: Bool; Bits :: Int }
start := λa. { Flag := a and true; Bits := a or 1 }
"#,
        ),
        (
            "record_check_conflicting_fields",
            r#"
Pair ::= { Flag :: Bool; Bits :: Int }
start := λa. ({ Flag := a and true; Bits := a or 1 } :: Pair)
"#,
        ),
        (
            "record_update_conflicting_fields",
            r#"
Pair ::= { Flag :: Bool; Bits :: Int }
base := { Flag := false; Bits := 0 }

start := λa.
  { base:
      Flag := a and true
      Bits := a or 1
  }
"#,
        ),
        (
            "array_conflicting_elements",
            "start := λa. [ (let _ = a and true in ()); (let _ = a or 1 in ()) ]\n",
        ),
        (
            "array_unification_reaches_later_elements",
            "start := λa. [ a; 1; (let _ = a and true in 0) ]\n",
        ),
        (
            "interpolation_conflicting_segments",
            "start := λa. \"`a and true` `a or 1`\"\n",
        ),
    ] {
        let error = compiler_for(name, source)
            .check()
            .expect_err("the expressions must agree on their shared type");
        let diagnostic = error.to_string();
        assert!(diagnostic.contains("cannot unify"), "{diagnostic}");
        assert!(diagnostic.contains("Bool"), "{diagnostic}");
        assert!(diagnostic.contains("Int"), "{diagnostic}");
    }

    accepts(
        "records_arrays_and_interpolation_with_consistent_types",
        r#"
Pair ::= { Flag :: Bool; Bits :: Int }
flags := λa. [ a and true; a or false ]
pair := λa. { Flag := a and true; Bits := if a then 1 else 0 }
label := λa. "`a and true` `a or false`"
start := λ_. ()
"#,
    );
}

#[test]
fn inferred_constraint_variables_absent_from_the_public_type_are_ambiguous() {
    let diagnostic = rejects(
        "inferred_ambiguous_constraint",
        r#"
use Stdlib.

start := λ_.
  let values = from [1; 2; 3] in
  print_endline "`fold_right (λvalue total. value + total) 0 values`"
"#,
    );

    assert!(diagnostic.contains("ambiguous constraint"), "{diagnostic}");
    assert!(diagnostic.contains("Root.start"), "{diagnostic}");
}

/// The annotated counterpart. `IO Unit` mentions no type variable, so the list's
/// element type is fixed by nothing; the body's `Display α` used to become a
/// dictionary parameter no caller passes, and the program compiled to a
/// closure that never ran.
#[test]
fn body_constraint_variables_absent_from_a_declared_type_are_ambiguous() {
    let diagnostic = rejects(
        "declared_ambiguous_body_constraint",
        r#"
use Stdlib.
use Stdlib.Data.

program :: IO Unit :=
  IO.output (List.text " " (from [ 3; 1; 2 ]))

start :: Int -> Unit := λ_. IO.unsafe_run_IO program
"#,
    );

    assert!(diagnostic.contains("ambiguous constraint"), "{diagnostic}");
    assert!(diagnostic.contains("Root.program"), "{diagnostic}");
}

/// Fixing the element type in a binding of its own removes the ambiguity.
#[test]
fn pinning_the_element_type_resolves_the_body_constraint() {
    accepts(
        "declared_pinned_body_constraint",
        r#"
use Stdlib.
use Stdlib.Data.

numbers :: List Int := from [ 3; 1; 2 ]

program :: IO Unit :=
  IO.output (List.text " " numbers)

start :: Int -> Unit := λ_. IO.unsafe_run_IO program
"#,
    );
}

#[test]
fn a_constraint_the_body_needs_must_be_declared() {
    let cases = [
        ("method", "Eq α", "f :: ∀α. α -> α -> Bool := λp q. eq p q"),
        (
            "operator",
            "Ord α",
            "f :: ∀α. α -> α -> Bool := λp q. p < q",
        ),
        (
            "interpolation",
            "Display α",
            "f :: ∀α. α -> Text := λp. \"`p`\"",
        ),
        (
            "function",
            "Ord α",
            "f :: ∀α. List α -> List α := λxs. List.sort xs",
        ),
        (
            "premise_of_a_witness",
            "Display α",
            "f :: ∀α. α -> Text := λp. display (Cons p Nil)",
        ),
        (
            "one_of_two",
            "Display α",
            "f :: ∀α. Ord α |- α -> α -> Text := λp q. if p < q then display p else display q",
        ),
    ];

    for (case, needs, definition) in cases {
        let diagnostic = rejects(
            &format!("undeclared_constraint_{case}"),
            &format!("use Stdlib.\n\n{definition}\n\nstart :: Int -> Unit := λ_. ()\n"),
        );
        assert!(
            diagnostic.contains(&format!("`Root.f` needs `{needs}`")),
            "{case}: {diagnostic}"
        );
        assert!(diagnostic.contains("Root.lady:3:"), "{case}: {diagnostic}");
    }
}

#[test]
fn a_witness_must_declare_the_premises_it_uses() {
    let diagnostic = rejects(
        "undeclared_premise",
        r#"
use Stdlib.

Box ::= ∀α. Box α

witness ∀α. Display (Box α) :=
  { display := λ(Box a). display a
  }

start :: Int -> Unit := λ_. ()
"#,
    );
    assert!(diagnostic.contains("needs `Display α`"), "{diagnostic}");
}

#[test]
fn a_constraint_that_is_implied_or_inferred_need_not_be_declared() {
    accepts(
        "implied_or_inferred_constraint",
        r#"
use Stdlib.

implied :: ∀α. Ord α |- α -> α -> Bool := λp q. p = q

implied_in_a_list :: ∀α. Ord α |- α -> α -> Bool := λp q. Cons p Nil = Cons q Nil

inferred := λp q. p < q

inferred_in_a_list := λp q. Cons p Nil = Cons q Nil

start :: Int -> Unit := λ_.
  print_endline "`implied 1 1` `implied_in_a_list 1 1` `inferred 1 2` `inferred_in_a_list 1 1`"
"#,
    );
}

#[test]
fn coproduct_pattern_against_function_is_a_located_type_error() {
    let source = r#"
Box ::= Box Int

bad :: (Int -> Int) -> Int := λvalue.
  deconstruct value into
    Box n -> n

start := λ_. 0
"#;

    let error = compiler_for("pattern_type_mismatch", source)
        .compiler_main()
        .expect_err("the ill-typed pattern must be rejected");
    let diagnostic = error.to_string();

    assert!(diagnostic.contains("Root.lady:6:"), "{diagnostic}");
    assert!(
        diagnostic.contains("cannot match a value of type"),
        "{diagnostic}"
    );
    assert!(diagnostic.contains("Int -> Int"), "{diagnostic}");
}

#[test]
fn thread_spawn_rejects_io_returning_a_confined_value() {
    // Inline, like every other case here. This used to compile `ladies/examples/37_threads`
    // instead -- a program that must NOT compile, sitting in the suite `c/run-all.sh`
    // expects to pass end to end, where it read as a broken example rather than as this
    // test's fixture.
    let diagnostic = rejects(
        "thread_confined_result",
        r#"
use Stdlib.
use Stdlib.Threading.
use Stdlib.IO.

main :: IO Int :=
  let* buffer = Buffer.new_buffer 3 in
  let* t = Thread.spawn (pure buffer) in
  pure 2

start := λ_. ()
"#,
    );

    assert!(diagnostic.contains("Root.lady:8:"), "{diagnostic}");
    assert!(
        diagnostic.contains("type `Buffer` is confined, but this context requires unconfined"),
        "{diagnostic}"
    );
}

#[test]
fn thread_spawn_rejects_io_capturing_a_confined_value() {
    let diagnostic = rejects(
        "thread_confined_capture",
        r#"
use Stdlib.
use Stdlib.Threading.
use Stdlib.IO.

main :: IO Int :=
  let* buffer = Buffer.new_buffer 3 in
  let* t = Thread.spawn (Suspend (λ_.
    let ignored = Buffer.put_u8 buffer 1 in
    ())) in
  pure 2

start := λ_. ()
"#,
    );

    assert!(diagnostic.contains("Root.lady:8:"), "{diagnostic}");
    assert!(
        diagnostic.contains("this action captures `Buffer`, which is confined"),
        "{diagnostic}"
    );
}

// ----------------------------------------------------------------- the gate matrix
//
// `Thread.spawn` takes `(IO α) : unconfined`, which constrains both the values the
// action captured before it began and the value crossing back at `join`. These
// cover both halves, and both the accepting and rejecting side of each: a boundary
// that rejects everything is not a boundary, it is a wall.

#[test]
fn thread_spawn_accepts_an_action_capturing_only_unconfined_values() {
    accepts(
        "thread_unconfined_capture",
        r#"
use Stdlib.
use Stdlib.Threading.
use Stdlib.IO.

Config ::=
  { retries :: Int
    label   :: Text
  }

main :: IO Int :=
  let config = { retries := 3; label := "worker" } in
  let* t = Thread.spawn (Suspend (λ_. config.retries)) in
  pure 2

start := λ_. ()
"#,
    );
}

#[test]
fn thread_spawn_accepts_a_confined_intermediate_consumed_inside_the_action() {
    // The whole point of keeping the capture index separate from the result
    // capability: a Buffer created, used and discarded inside the action never
    // reaches a thread boundary, so the action stays spawnable.
    accepts(
        "thread_confined_intermediate",
        r#"
use Stdlib.
use Stdlib.Threading.
use Stdlib.IO.

fill :: IO Unit :=
  let* buffer = Buffer.new_buffer 3 in
  let ignored = Buffer.put_u8 buffer 1 in
  pure ()

main :: IO Int :=
  let* t = Thread.spawn fill in
  pure 2

start := λ_. ()
"#,
    );
}

#[test]
fn thread_spawn_accepts_an_unconfined_opaque_wrapper() {
    // A trusted assertion by the defining module: the confined representation is
    // reachable only through an API that mediates every access. The compiler takes
    // the author's word for it -- that is what `unconfined opaque` means.
    accepts(
        "thread_unconfined_opaque",
        r#"
use Stdlib.
use Stdlib.Threading.
use Stdlib.IO.

unconfined opaque Locked_Buffer ::= Make_Locked_Buffer Buffer

module Locked_Buffer:
  new :: Int -> IO Locked_Buffer := λn.
    let* raw = Buffer.new_buffer n in
    pure (Make_Locked_Buffer raw)

main :: IO Int :=
  let* locked = Locked_Buffer.new 3 in
  let* t = Thread.spawn (Suspend (λ_. deconstruct locked into Make_Locked_Buffer _ -> 1)) in
  pure 2

start := λ_. ()
"#,
    );
}

#[test]
fn thread_spawn_rejects_a_confined_value_nested_in_a_captured_record() {
    // Wrapping a Buffer in a record must not launder it, and the diagnostic must
    // name the field rather than only the enclosing type.
    let diagnostic = rejects(
        "thread_nested_confined_capture",
        r#"
use Stdlib.
use Stdlib.Threading.
use Stdlib.IO.

Workspace ::=
  { scratch :: Buffer
    retries :: Int
  }

main :: IO Int :=
  let* buffer = Buffer.new_buffer 3 in
  let workspace = { scratch := buffer; retries := 3 } in
  let* t = Thread.spawn (Suspend (λ_. workspace.retries)) in
  pure 2

start := λ_. ()
"#,
    );

    assert!(
        diagnostic.contains("this action captures `Workspace`"),
        "{diagnostic}"
    );
    assert!(
        diagnostic.contains("confined because `scratch` is `Buffer`"),
        "{diagnostic}"
    );
}

#[test]
fn thread_spawn_rejects_a_transparent_wrapper_around_a_confined_value() {
    // Unlike `unconfined opaque`, a transparent coproduct cannot override
    // structural confinement: callers can unwrap it without going through any API.
    let diagnostic = rejects(
        "thread_transparent_wrapper",
        r#"
use Stdlib.
use Stdlib.Threading.
use Stdlib.IO.

Wrapped ::= Wrap Buffer

main :: IO Int :=
  let* buffer = Buffer.new_buffer 3 in
  let wrapped = Wrap buffer in
  let* t = Thread.spawn (Suspend (λ_. deconstruct wrapped into Wrap _ -> 1)) in
  pure 2

start := λ_. ()
"#,
    );

    assert!(
        diagnostic.contains("this action captures `Wrapped`"),
        "{diagnostic}"
    );
    assert!(
        diagnostic.contains("confined because `Wrap` is `Buffer`"),
        "{diagnostic}"
    );
}

#[test]
fn thread_spawn_rejects_a_confined_value_nested_in_the_result() {
    // The result half of the judgment: nothing confined crosses back at `join`
    // either, however deeply it is buried.
    let diagnostic = rejects(
        "thread_nested_confined_result",
        r#"
use Stdlib.
use Stdlib.Threading.
use Stdlib.IO.

Workspace ::=
  { scratch :: Buffer
    retries :: Int
  }

build :: IO Workspace :=
  let* buffer = Buffer.new_buffer 3 in
  pure { scratch := buffer; retries := 3 }

main :: IO Int :=
  let* t = Thread.spawn build in
  pure 2

start := λ_. ()
"#,
    );

    assert!(
        diagnostic.contains("type `Workspace` is confined"),
        "{diagnostic}"
    );
    assert!(
        diagnostic.contains("because `scratch` is `Buffer`"),
        "{diagnostic}"
    );
}

// ---------------------------------------------------------------- exhaustiveness
//
// The covered space of a match is a UNION OF BOXES, and widening it to the single box
// that contains them accepts matches that are not exhaustive. These pin the boundary
// from both sides: the widening cases must be rejected, and the ordinary case splits a
// person actually writes must still be accepted.

#[test]
fn a_missing_combination_of_two_scrutinees_is_not_exhaustive() {
    // Three of the four pairs. Joining them gives {This,Nope} x {This,Nope} -- the full
    // space -- which is exactly the false "exhaustive" this guards.
    let source = r#"
use Stdlib.

both :: Perhaps Int -> Perhaps Int -> Int := λa b.
  deconstruct (a, b) into
    (This x, This y) -> x + y
  | (This x, Nope)   -> x
  | (Nope,   This y) -> y

start := λ_. 0
"#;

    let diagnostic = rejects("nonexhaustive_pair", source);
    assert!(diagnostic.contains("not exhaustive"), "{diagnostic}");
    assert!(diagnostic.contains("(Nope, Nope)"), "{diagnostic}");
}

#[test]
fn a_gap_inside_a_matched_constructor_is_not_exhaustive() {
    let source = r#"
use Stdlib.

inner :: Perhaps (Perhaps Int) -> Int := λa.
  deconstruct a into
    This (This x) -> x
  | Nope -> 0

start := λ_. 0
"#;

    let diagnostic = rejects("nonexhaustive_nested", source);
    assert!(diagnostic.contains("not exhaustive"), "{diagnostic}");
    assert!(diagnostic.contains("This Nope"), "{diagnostic}");
}

#[test]
fn every_combination_of_two_scrutinees_is_exhaustive() {
    let source = r#"
use Stdlib.

both :: Perhaps Int -> Perhaps Int -> Int := λa b.
  deconstruct (a, b) into
    (This x, This y) -> x + y
  | (This x, Nope)   -> x
  | (Nope,   This y) -> y
  | (Nope,   Nope)   -> 0

start := λ_. 0
"#;

    accepts("exhaustive_pair", source);
}

#[test]
fn the_fourth_clause_of_a_two_scrutinee_split_is_still_useful() {
    // The reject-side twin of the case above: `Nope, Nope` is reachable, and reporting
    // it as dead code would refuse a perfectly ordinary program.
    let source = r#"
use Stdlib.

both :: Perhaps Int -> Perhaps Int -> Int := λa b.
  deconstruct (a, b) into
    (This x, This y) -> x + y
  | (This x, Nope)   -> x
  | (Nope,   This y) -> y
  | (Nope,   Nope)   -> 0

start := λ_. 0
"#;

    accepts("useful_fourth_clause", source);
}

#[test]
fn a_recursive_type_matched_only_by_a_binding_is_exhaustive() {
    // Splitting a column whose constructors nobody wrote would expand `List` for ever;
    // this is the termination case.
    let source = r#"
use Stdlib.

count :: List Int -> Int := λxs.
  deconstruct xs into
    everything -> 0

start := λ_. 0
"#;

    accepts("wildcard_over_recursive_type", source);
}

// ------------------------------------------------- constraints at repeated use sites
//
// Two self-recursive calls spliced into ONE interpolation used to leave the second
// `display` with a metavariable that no substitution could ground: unification reached
// the lambda's codomain twice and bound it to a fresh variable each time, and composing
// the two dropped the earlier image instead of recording that the two were equal. The
// stale constraint was then misread as parametric, giving a signature-free dictionary
// parameter to a term whose signature has no context -- and the generated code called a
// `Node` as though it were a dictionary.

#[test]
fn two_self_recursive_calls_in_one_interpolation_ground_the_same_constraint() {
    let source = r#"
use Stdlib.

Node ::= Leaf Text | Pair Node Node

render :: Node -> Text := λnode.
  let walk = λn.
    deconstruct n into
      Leaf t -> t
    | Pair x y -> "`walk x``walk y`"
  in walk node

start := λ_. 0
"#;

    accepts("repeated_self_recursive_splice", source);
}

// What an error says is written the way the program is: `List α`, and not
// `Root.Stdlib.Data.List.List [ $2732:* ]`.

#[test]
fn an_error_names_types_as_a_program_does() {
    let diagnostic = rejects(
        "readable_types",
        "use Stdlib.\n\nbroken :: ∀α. List α -> Text := λxs. xs\n\nstart :: Int -> Int := λn. n\n",
    );
    assert!(diagnostic.contains("left:  List α"), "{diagnostic}");
    assert!(diagnostic.contains("right: Text"), "{diagnostic}");
    assert!(!diagnostic.contains('$'), "{diagnostic}");
}

#[test]
fn an_error_names_a_type_variable_the_same_throughout() {
    let diagnostic = rejects("infinite_type", "start := λf. f f\n");
    assert!(
        diagnostic.contains("`α` would have to be `α -> β`"),
        "{diagnostic}"
    );
}

#[test]
fn a_missing_witness_is_named_as_a_constraint_is_written() {
    let diagnostic = rejects(
        "missing_witness",
        "Foo ::= { Number :: Int }\n\nshow :: Foo -> Text := λfoo. \"`foo`\"\n\nstart :: Int -> Int := λn. n\n",
    );
    assert!(
        diagnostic.contains("no witness found for `Display Foo`"),
        "{diagnostic}"
    );
}

#[test]
fn editor_keeps_independent_declarations_after_dictionary_errors() {
    let compiler = compiler_for(
        "editor_dictionary_errors",
        r#"
Foo ::= { Number :: Int }
Bar ::= { Flag :: Bool }

show_foo :: Foo -> Text := λfoo. "`foo`"
caller :: Foo -> Text := λfoo. show_foo foo
transitive_caller :: Foo -> Text := λfoo. caller foo
show_bar :: Bar -> Text := λbar. "`bar`"

start :: Int -> Int := λn. n
"#,
    );

    let strict_error = compiler.check().expect_err("strict check must fail");
    let CompilationError::TypeErrors(strict_errors) = strict_error else {
        panic!("expected a type error, got {strict_error}");
    };
    assert_eq!(strict_errors.0.len(), 1, "{strict_errors}");
    assert!(strict_errors.to_string().contains("no witness found"));

    let program = compiler.parse_compilation_unit().expect("parse program");
    let (editor, name_errors) = compiler
        .check_for_editor(program, &Elaborated::default())
        .expect("editor check returns a partial result");
    assert!(name_errors.is_empty());
    assert_eq!(editor.errors.0.len(), 2, "{:?}", editor.errors);
    assert!(editor.reusable.is_none());

    let has_term = |member| {
        let name = QualifiedName::new(IdentifierPath::new(ROOT_MODULE_NAME), member);
        editor.symbols.symbols.contains_key(&SymbolName::Term(name))
    };
    assert!(has_term("start"));
    for member in ["show_foo", "show_bar", "caller", "transitive_caller"] {
        assert!(!has_term(member), "the editor kept {member}");
    }
}

#[test]
fn a_misspelled_field_is_an_error_even_when_the_number_of_fields_is_right() {
    let diagnostic = rejects(
        "misspelled_field",
        "Pair ::= { X :: Int; Y :: Int }\n\npair :: Pair := { X := 1; Z := 2 }\n\nstart :: Int -> Int := λn. n\n",
    );
    assert!(diagnostic.contains("Root.lady:3:"), "{diagnostic}");
    assert!(
        diagnostic.contains("this record is missing `Y`, and is not to have `Z`"),
        "{diagnostic}"
    );
}

#[test]
fn using_something_with_an_error_in_it_is_not_an_error_of_its_own() {
    let diagnostic = rejects(
        "follow_on_errors",
        "broken :: Int -> Text := λn. n + 1\n\n\
         caller :: Int -> Text := λn. broken n\n\n\
         start :: Int -> Text := λn. caller n\n",
    );
    assert!(diagnostic.contains("cannot unify"), "{diagnostic}");
    assert!(!diagnostic.contains("more)"), "{diagnostic}");
}
