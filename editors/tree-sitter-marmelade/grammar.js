/**
 * Marmelade (`.lady`) grammar for tree-sitter.
 *
 * Marmelade is layout-sensitive: indentation and line breaks carry meaning, and
 * modelling the offside rule here would take a hand-written external scanner in
 * the tree-sitter-haskell weight class. This grammar deliberately does not do
 * that. It is close to a lexer -- one node per token, over the same token set
 * as `src/lexer.rs` (see `LexicalAnalyzer::tokenize`) -- and it adds only the
 * structure that colouring cannot do without:
 *
 *   - balanced bracket groups, for matching, indent and folding;
 *   - `declaration`, a name and the `::`/`:=`/`::=` that introduces it;
 *   - `annotation`, a signature, and `witness_declaration`, a witness head;
 *   - `selection`, `point.X`, told from the `.` that closes `λx.` by spacing;
 *   - line breaks as tokens, which is what bounds the three above.
 *
 * Indentation *depth* is the expensive half of layout and is not modelled; the
 * line break on its own is free, and it is all a signature needs to know where
 * it ends. Names that are declared or projected are aliased to nodes of their
 * own (`value_name`, `type_name`, `field`) so that the highlight queries never
 * overlap -- the colours do not depend on how an editor orders its patterns.
 */

// Latin letters, digits, `_` and `'`, plus the Latin-1/Extended-A range, so
// accented identifiers survive. Greek is deliberately absent: it belongs to
// type variables, and `λ` lives in that block.
const ID_CONTINUATION = /[A-Za-z0-9_'\u00C0-\u024F]*/;

// Lowercase Greek minus `λ` (U+03BB), which is the lambda keyword.
const GREEK = /[\u03B1-\u03BA\u03BC-\u03C9\u0393\u0394\u0398\u039E\u03A0\u03A3\u03A6\u03A8\u03A9]/;

module.exports = grammar({
  name: 'marmelade',

  // A line break is a token, not whitespace. Marmelade's layout rule needs
  // indentation *depth*, which is what would take an external scanner; but the
  // line break on its own is free, and it is all that is needed to stop a
  // signature from running into the declaration underneath it.
  extras: ($) => [/[ \t\r\f]|\uFEFF/, $.comment],

  word: ($) => $.identifier,

  rules: {
    source_file: ($) => repeat($._item),

    _item: ($) =>
      choice(
        $.use_declaration,
        $.module_declaration,
        $.witness_declaration,
        $.declaration,
        $.annotation,
        $.pattern_field,
        $.selection,
        $._token,
        $._newline,
        $.paren_group,
        $.brace_group,
        $.bracket_group,
      ),

    // -- structure -----------------------------------------------------------
    //
    // The only structure worth having without layout: balanced brackets. They
    // give bracket matching, indentation and folding, and they scope the record
    // queries (a name before `:=` inside `{}` is a field, not a definition).

    paren_group: ($) => seq('(', repeat($._item), ')'),
    brace_group: ($) => seq('{', repeat($._item), '}'),
    bracket_group: ($) => seq('[', repeat($._item), ']'),

    // `use Stdlib.Data.List.` -- the path is one token, which is what keeps the
    // trailing `.` from swallowing the next line's first name. It is only ever
    // valid directly after `use`, so the context-aware lexer will not apply it
    // to field selection (`point.X`) elsewhere.
    use_declaration: ($) => prec(1, seq($.use, field('path', $.module_path))),
    module_path: () => token(/[A-Za-z_][A-Za-z0-9_']*(\.[A-Za-z_][A-Za-z0-9_']*)*\.?/),

    // Two forms (see `Parser::parse_declaration`): `module Math:` opens an
    // indented block -- only the head is modelled -- and `module Control.`
    // names an external module in another file.
    module_declaration: ($) =>
      prec(
        1,
        seq(
          $.module,
          field('name', choice($.constructor, $.identifier)),
          choice($.colon, $.period),
        ),
      ),

    // -- tokens --------------------------------------------------------------

    _token: ($) =>
      choice(
        $._keyword,
        $.identifier,
        $.constructor,
        $.type_variable,
        $.integer,
        $.float,
        $.char,
        $.text,
        $.unit,
        $.type_assign,
        $.assign,
        $.arrow,
        $.constraint,
        $.operator,
        $.pipe,
        $.comma,
        $.semicolon,
        $.colon,
        $.period,
        $.wildcard,
      ),

    _keyword: ($) =>
      choice(
        $.let,
        $.in,
        $.if,
        $.then,
        $.else,
        $.deconstruct,
        $.into,
        $.where,
        $.signature,
        $.foreign,
        $.opaque,
        $.confined,
        $.unconfined,
        $.struct,
        $.coproduct,
        $.alias,
        $.module,
        $.use,
        $.lambda,
        $.forall,
        $.logical_operator,
        $.boolean,
      ),

    // `let`, and its monadic (`let*`) and applicative (`let+`) binders.
    let: () => choice('let', 'let*', 'let+'),
    in: () => 'in',
    if: () => 'if',
    then: () => 'then',
    else: () => 'else',
    deconstruct: () => 'deconstruct',
    into: () => 'into',
    where: () => 'where',
    signature: () => 'signature',
    witness: () => 'witness',
    foreign: () => 'foreign',
    opaque: () => 'opaque',
    confined: () => 'confined',
    unconfined: () => 'unconfined',
    struct: () => 'struct',
    coproduct: () => 'coproduct',
    alias: () => 'alias',
    module: () => 'module',
    use: () => 'use',
    lambda: () => choice('lambda', 'λ'),
    forall: () => choice('forall', '∀'),
    logical_operator: () => choice('and', 'or', 'xor', 'not'),
    boolean: () => choice('true', 'false'),

    identifier: () => token(seq(/[a-z_]/, ID_CONTINUATION)),
    constructor: () => token(seq(/[A-Z]/, ID_CONTINUATION)),
    type_variable: () => token(seq(GREEK, /[0-9_']*/)),

    float: () => token(/#?[0-9]+\.[0-9]+/),
    integer: () => token(choice(/0x[0-9a-fA-F]+/, /#?[0-9]+/)),
    char: () => token(/'(\\.|[^'\\])'/),
    unit: () => '()',

    // A declaration *head*: the name, its signature, and the `:=` or `::=` that
    // introduces the body -- but not the body itself, which without layout has
    // no end. That is enough for the queries to know a definition from a use,
    // and enough for the outline.
    declaration: ($) =>
      prec.right(
        1,
        seq(
          field('name', $._declared_name),
          choice(
            seq(field('signature', $.annotation), optional($.assign)),
            $.assign,
            $.type_assign,
          ),
        ),
      ),

    // `witness ∀α. Monoid α |- Foldable (List α) :=` -- the head of a witness,
    // up to but not including the `:=`. Same bound as a signature: the type
    // items run out, or the line ends. Keeping it whole is what stops the `List
    // :=` at the end from being read as a declaration of its own.
    witness_declaration: ($) => prec.right(seq($.witness, repeat($._type_item))),

    // A declared name is aliased away from `identifier`/`constructor` so that a
    // query for "any constructor" cannot also match the name of a record field
    // -- which would leave the colour of `{ X := 3 }` depending on the order the
    // editor happens to resolve overlapping patterns in.
    _declared_name: ($) =>
      prec(1, choice(alias($.identifier, $.value_name), alias($.constructor, $.type_name))),

    // `{ X: a; Y: b }` -- a field in a record pattern. Same node as the name in
    // a selection, and for the same reason: it is a field, not a type.
    pattern_field: ($) =>
      prec(
        1,
        seq(
          choice(alias($.identifier, $.field), alias($.constructor, $.field)),
          $.colon,
        ),
      ),

    // Everything from `::` to the end of the signature is one node: it keeps a
    // trailing type variable (`fold_right :: ... -> z := ...`) from sitting next
    // to the `:=` and reading as a definition head, and it lets the queries
    // colour names in type position as types.
    //
    // The run is greedy but bounded: `:=`, `;`, `|`, a closing bracket, any
    // keyword or literal, and -- above all -- the end of the line stop it.
    annotation: ($) => prec.right(seq($.type_ascribe, repeat($._type_item))),

    _type_item: ($) =>
      choice(
        $.selection,
        $.identifier,
        $.constructor,
        $.type_variable,
        $.forall,
        $.arrow,
        $.constraint,
        $.comma,
        $.period,
        $.unit,
        $.paren_group,
        $.brace_group,
        $.bracket_group,
      ),

    type_assign: () => '::=',
    type_ascribe: () => '::',
    assign: () => ':=',
    arrow: () => '->',
    constraint: () => '|-',
    operator: () =>
      choice('|>', '>>', '∘', '+', '-', '*', '/', '%', '=', '<', '>', '<=', '>='),
    pipe: () => '|',
    comma: () => ',',
    semicolon: () => ';',
    colon: () => ':',
    period: () => '.',
    wildcard: () => token(prec(1, '_')),

    // -- text literals -------------------------------------------------------
    //
    // A `` `expr` `` splice is real syntax, not an injection: its contents are
    // ordinary tokens, so they highlight as code without a second parser.

    text: ($) =>
      seq(
        '"',
        repeat(choice($.escape_sequence, $.interpolation, $._text_fragment)),
        '"',
      ),
    _text_fragment: () => token.immediate(/[^"\\`]+/),
    escape_sequence: () => token.immediate(/\\./),
    interpolation: ($) => seq(token.immediate('`'), repeat($._item), '`'),

    // `point.X`, `Stdlib.Text.length`. What separates a selection from the dot
    // that closes a binder is the space after it: the whole corpus writes
    // `λx. body` and `∀α. type`, and none of it writes `p. X`.
    selection: ($) => prec(1, seq($.period, $.field)),
    field: () => token.immediate(prec(1, /[A-Za-z_][A-Za-z0-9_'\u00C0-\u024F]*/)),

    _newline: () => token(/\r?\n/),

    // Comments do not nest: a stray `(*` inside one is just more comment text.
    comment: () => token(seq('(*', /[^*]*\*+([^*)][^*]*\*+)*/, ')')),
  },
});
