# Known bugs

The list of open bugs in the compiler, the runtime and the standard library. Last checked
2026-12-27, through the C backend.

A bug that fits in a small program gets a folder here with a `Root.lady`, whose header
comment states **Expected** and **Actual**. Nothing marked open is expected to pass. When
one is fixed, move its row to *Fixed* and keep the program as a guard.

Run one, or survey them all with `./ladies/known_bugs/run.sh`:

```
cargo run -q -p marmelade -- run ladies/known_bugs/library_name_capture
```

## Fix first

1. `list_stack_overflow`: crashes on input of a normal size.
2. `premised_witness_method`: no generic type can be made `Hashable`.

## Open

### Thread compiler state through callers

**Large refactor.** Make the Rust compiler's state dependencies explicit. Give
state to the phase or operation that owns its lifetime. Use a receiver for state
the operation owns and parameters or return values for state that crosses calls
and phases. Keep contexts focused so a function's signature shows what it needs.
The cleanup covers thread-locals, mutable statics, and invocation-specific state
held on broadly accessible compiler objects.

- [Parser tracing](../../src/parser.rs#L327) stores a trace-depth counter. Remove
  the dormant tracing scaffold or make any retained depth parser-owned.
- [Source map](../../src/source_map.rs#L38) stores file IDs, the current file and
  unsaved editor buffers. Give each compilation or speculative check its own
  source context and pass it through parsing, incremental checking, diagnostic
  rendering and editor indexing. Today each check manually resets the source map,
  and the buffer overlay is restored only when the callback returns normally.
  Verify that cached declarations, diagnostics and navigation still refer to the
  correct files across successive checks and speculative queries.
- [C code generation](../../src/codegen.rs#L316) uses thread-locals for placement,
  ownership and worker analysis. Move analysis data onto the emission context and
  keep temporary bindings scoped to the function, expression or loop that uses
  them. Verify repeated emissions on the same thread and preserve the native
  output and code-generation regression tests.
- Fresh-name and ID generation also uses process-wide counters, including
  [desugaring](../../src/ast/desugar.rs#L29) and [type inference](../../src/typer.rs#L5122).
  Put each counter in the context that owns its namespace. Account for identities
  carried into later checks by incremental elaboration when choosing that lifetime.

### Names and modules

| Folder | Bug | What happens |
|--------|-----|--------------|
| `mutual_recursion` | Two top-level functions that call each other. | `undefined name Root.pong` |
| `opaque_record_leak` | `opaque` does not hide the fields of a record from other modules. | Compiles |

### Parser and layout

| Folder | Bug | What happens |
|--------|-----|--------------|
| `multiline_application` | Arguments at the *same* column as the function are read as separate items, and the binding takes the last one. An argument wrapped below `r := f 1` is not accepted. | Wrong result; parse error |
| `nested_tuple_projection` | `pair.0.1` is read as `pair` and the number `0.1`. | Parse error |
| `qualified_ctor_pattern` | A qualified constructor in a *pattern* (`Root.Cons`, `M.Red`). | Parse error |
| `multiline_record_pattern` | A record pattern cannot span lines. | `expected }` |
| `brace_on_last_line` | The closing `}` of a record *type* must be on its own line. | `expected }` |
| `nested_block_comment` | Block comments don't nest: the first `*)` closes `(* a (* b *) c *)`. | Parse error |

### Types and runtime

| Folder | Bug | What happens |
|--------|-----|--------------|
| `premised_witness_method` | A witness with a premise, for a signature whose method has its own constraint: `Hashable α \|- Hashable (Box α)`. | Compiler panics in `discharge_constraints` (`src/typer.rs`) |

### Standard library

| Where | Bug | What happens |
|-------|-----|--------------|
| `list_stack_overflow` | `List.map`, `filter`, `append`, `zip` and `sort` are not tail recursive; `fmap` and `take`, `unfold`, `collect`, `zip_with_index` are written the same way. | Crash: `sort` between 32,000 and 64,000 elements, `map`, `filter` and `append` above 100,000, `zip` above 160,000 |
| `ladies/benchmarks/utf8_get` | `Text.Utf8.is_valid` overflows the stack on a text of 6 MB. | Crash |
| `Tree_Map` | Never balanced, so keys inserted in order make one long chain. `map_with_key` always builds one. | Slow |
| `Json` | Waiting for a rewrite. No `true`, `false` or `null`; only an object or array at the top; `\ud83d\ude00` rejected; `[1]]`, `[[1]`, `[1] x`, `[007]` and `[1.]` accepted; large integers lose digits. | Wrong results |

### Backends

| Where | Bug | What happens |
|-------|-----|--------------|
| Scheme | Cannot compile a program that uses `Stdlib`. | `Root.Prelude.Float.ss: No such file or directory` |

## Fixed

- **Integer division and remainder by zero** (`div_by_zero/`, kept as a guard) —
  the C runtime now reports a runtime error and exits with status 1.
- **Short-circuiting in inferred functions** (`strict_and_without_signature/`, kept
  as a guard) — `and` and `or` require operands whose type resolves to `Bool` or
  `Int` in the definition. Boolean uses short-circuit and integer uses evaluate
  both operands.
- **Library name capture** (`library_name_capture/`, kept as a guard) — a program's
  top-level declarations could change which terms and types resolved inside the
  library. A mounted file sees its parents after its own imports. An independently
  loaded library has its own scope, even when its qualified path starts with
  `Root`. The hash repro prints `218 219` with the application's `modify` still
  in scope in `Root.lady`.
- **Fixed since they were recorded** (all kept as guards): `prefix_operator` (`(-5)` works; `(+ 1)`
  and `(1, 2,)` are parse errors), `comment_between_decls`, `use_local_module`,
  `ladies/nested_deconstruct/`, and the false *not useful* in `ladies/lang/09_pattern_matching/`.
- **Recursive dictionary method** (`ladies/examples/22_monoid_and_foldable/`) — a ground
  `Foldable List` witness whose `fold_right` recurses through the class method crashed
  with `BadProjection … Ordinal(0)`. Fixed in `resolve_constraints`: a recursive
  dictionary is rewritten to the self-slot `#0` only when the tree actually has one; a
  ground witness (record body, no self-slot) keeps its global self-reference, resolved
  via the shared live globals.
- **Concrete-witness method in a self-recursive function** (`recursive_witness_method/`,
  now a passing guard) — a self-recursive function (`foldExpr`, a `cata` over an `Expr`
  newtype) that calls a type-class method (`fmap`) resolved against a *concrete* global
  witness (`Functor (ExprF name a)`) crashed at run time with `ExpectedMatch`. In
  `resolve_constraints` the self-reference `#0` was bound with *all* the function's
  constraints, but only *parametric* (bare-variable-headed, e.g. `Functor f`) constraints
  become dictionary parameters; a resolvable constructor-headed one is discharged inline
  and takes no parameter. So the recursive call injected a phantom dictionary argument
  (`foldExpr <dict> alg`), shifting the value arguments and deconstructing the algebra
  closure against `MkExpr`. Fixed by binding the self-reference with only the parametric
  constraints. (Non-recursive uses, and the generic `cata` whose `Functor f` dictionary is
  a real parameter, always worked.)
- **Higher-kinded payload extraction** (`hkt_sum_extract/`, now a passing guard) — pulling
  an `f α` payload out of a sum type in a context polymorphic in the `* -> *` constructor
  `f` (e.g. `unwrap :: ∀f : *->* α. Wrap f α -> f α`, or `unfix`/`cata` over
  `Fix ::= ∀f : *->*. MkFix (f (Fix f))`) failed with `kind mismatch: cannot unify f with
  f α`. Root cause in `reduce_applied_constructor`: normalizing an applied type peels the
  arguments off the spine, but when the head is a *variable* (`f`) rather than a named
  constructor, the fallback returned just the head and **dropped the arguments**, so `f α`
  collapsed to `f`. The pattern binder then bound the payload at the truncated, mis-kinded
  type `f` instead of `f α`. Fixed by rebuilding the applied spine in that fallback. This
  is what unblocks `Fix`/`cata` and the whole recursion-schemes layer.
- **Cyclic substitution in multi-clause `deconstruct`** (`functor_partial_multi_ctor/`,
  now a passing guard) —
  elaborating a `Functor` witness for a *partially applied*,
  *multi-constructor* type (e.g. `Functor (Q a)` where `Q ::= ∀a r. MkQ1 a r | MkQ2 a r`)
  overflowed the stack in the typer. Each match clause normalizes the scrutinee to its
  own freshly-instantiated constructor spine; unifying those spines across clauses
  composed a substitution with a variable↔variable cycle (`$a ↦ $b`, `$b ↦ $a`) that the
  single-step occurs-check couldn't catch, and `Type::apply` chased it forever. Fixed by
  resolving variable chains iteratively to a canonical representative in `Type::apply`
  (the cycle is sound — the variables were unified, hence equal). `ExprF`
  (`ladies/examples/29_ExprF/`) is the real program that hit this.

## Design critiques

- [`module_critique.md`](module_critique.md) — how the module system actually works
  (name resolution + loading) and where the design falls short. `use_local_module`,
  `qualified_ctor_pattern`, and `brace_on_last_line` are its concrete symptoms.
