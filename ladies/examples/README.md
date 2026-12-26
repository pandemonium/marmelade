# Example gallery

A guided tour of Marmelade, one concept per folder, building up to combinations.
Each program is self-contained (except where it demonstrates the standard library),
prints a `##TC` sentinel followed by its results, and is verified to run.

Run one:

```
cargo run -q --bin lukas -- --library ladies/stdlib --source ladies/examples/09_pattern_matching
```

Or the whole gallery: `./ladies/examples/run.sh`.

For an interactive arbitrary-precision example, see the native
[`humongous_primes`](../interactive/humongous_primes/) prime finder.

## Core language

| # | Folder | Concept | Output |
|---|--------|---------|--------|
| 01 | `literals_and_operators` | Int/Text/Char/Bool literals, arithmetic, comparison, boolean ops, `if` | `10` / `yes` / `t` / … |
| 02 | `let_bindings` | `let … in`, nested lets, shadowing | `30` |
| 03 | `functions` | lambdas, currying, partial application | `42` / `42` |
| 04 | `higher_order_functions` | `id`, `compose`, `flip`, `const` | `42` / `2` / `5` |
| 05 | `recursion` | self-recursive definitions | `120` / `89` |
| 06 | `algebraic_data_types` | sum types, constructors, `deconstruct` | `300` / `12` / `0` |
| 07 | `records` | declaration, construction, projection, patterns | `25` / `7` |
| 08 | `tuples` | construction, ordinal projection, tuple patterns | `6` / `100` / `12` |
| 09 | `pattern_matching` | matching several scrutinees, `otherwise` | `42` / `nope` |
| 10 | `switch` | literal patterns with a catch-all | `two` / `many` |

## Types, modules, strings

| # | Folder | Concept | Output |
|---|--------|---------|--------|
| 11 | `polymorphism` | `∀`-quantified definitions used at several types | `3` / `2` |
| 12 | `type_ascription` | pinning a type with `::` | `66` / `3` |
| 13 | `higher_kinded_types` | a function generic over a type constructor `f : * -> *` (`Functor f \|- …`), applied at two constructors | `41` / `2` |
| 14 | `modules` | `module M:` grouping and qualified access | `27` / `6` |
| 15 | `string_interpolation` | `` "`expr`" `` rendered via a `Display` instance | `Hello Ada, next year you will be 37.` |
| 31 | `opaque_types` | `opaque T ::= …`: the type name is exported but its constructors stay private to the declaring module, so a smart constructor can enforce an invariant | `25` / `-273` |

## Type classes

| # | Folder | Concept | Output |
|---|--------|---------|--------|
| 16 | `type_classes` | `signature` (class) + `witness` (instance), dispatch on a type | `42` / `true` |
| 17 | `constrained_functions` | a `Monoid α \|- …` function threading a dictionary | `6` |
| 18 | `derived_instances` | a conditional instance `Eq α \|- Eq (List α)` | `true` / `false` |
| 19 | `functor` | a higher-kinded class over `* -> *` | `42` / `-` |
| 20 | `method_constraints` | a method that itself carries a constraint | `5` |

## Combinations

| # | Folder | Concept | Output |
|---|--------|---------|--------|
| 21 | `functor_applicative_monad` | the whole hierarchy on one type | `41` |
| 22 | `monoid_and_foldable` | fold a structure into a monoid (`fold_map`); `Foldable List`'s `fold_right` recurses through the class method | `6` |
| 23 | `traversable` | `traverse` under a *distinct* `Applicative` | `3` |
| 24 | `state_monad` | the standard-library `State` monad | `41` / `42` |
| 25 | `error_handling` | a `Result` type with custom errors and chaining | `42` / `error: divide by zero` |
| 26 | `expression_evaluator` | a tiny interpreter: recursive ADT + pattern matching | `30` |
| 27 | `binding_operators` | idiom syntax: `let*` (monadic `bind`) and `let+` (applicative `fmap`) sugar | `30` / `stopped` / `42` |
| 39 | `binary_trees` | strict allocation and traversal of recursive trees, including a tree kept live across the allocation loop | `8388607` / `65011712` / … / `4194303` |
| 40 | `binarytrees` | the Benchmarks Game *binary-trees* program: payload-free nodes, one allocation each, built and walked in the spec's four phases | `8388607` / `65011712` / … / `4194303` |
| 41 | `triangular_sweep` | plain, higher-order and tail recursion combined into a small arithmetic workload | `510050` |

The binary trees examples run at depth 21, the size the Benchmarks Game uses to
measure performance. Lower the argument to `benchmark` in `39_binary_trees/Root.lady`
or `40_binarytrees/Root.lady` for a quicker run.

## Notes on layout (learned building these)

The parser is layout-sensitive in a few ways worth knowing:

- A record **type** declaration's closing `}` must be on its own line, not on the
  last field's line.
- A record field whose value is a multi-line `deconstruct` can't be followed by
  another field — delegate such fields to a top-level helper (as the stdlib does).
- **Recursive dictionary method (fixed):** `22`'s `Foldable List` witness defines
  `fold_right` inline, recursing through the class method itself. This used to crash with
  `BadProjection … Ordinal(0)` — the ground witness had no self-reference slot, so the
  recursive dictionary was rewritten to `#0`, colliding with the field lambda's own
  parameter. Fixed in `resolve_constraints` (only rewrite a recursive dictionary to `#0`
  when the tree actually has a self-slot; a ground witness keeps its global
  self-reference, resolved via the shared live globals).
- A single-clause `deconstruct` on its own line, immediately before another top-level
  declaration, mis-parses; put such a definition last, or bind its result in a `let`.
- **Higher-kinded type parameters** are accepted in ordinary sum/record declarations,
  not just `signature` — all three share the same kind-aware `∀` parser. Two gotchas:
  every parameter must live in *one* forall (`∀f : * -> * α.`; a *second* `∀` in the body
  panics the parser at `parser.rs:858` — that was the confusion), and a bare parameter
  defaults to kind `*`, so a higher-kinded one needs the explicit `: * -> *`. A **record**
  type with an `f α` field works end to end. A **sum** type can be declared, constructed,
  and inline-`deconstruct`ed, but extracting its `f α` payload through a *polymorphic*
  function hits a kind-unification bug (`cannot unify f with f α`) even with an
  annotation. `13` goes through a `Functor` class because the point is higher-kinded
  *polymorphism* (one function generic over the constructor `f`), which needs a method to
  call — not because data types can't be higher-kinded.
- **Type annotations are optional.** Term-level definitions here mostly omit `::`
  signatures — inference handles them, including self-recursion, let-polymorphism, and
  even class constraints (`bump` in `13` is inferred as `Functor f |- f Int -> f Int`).
