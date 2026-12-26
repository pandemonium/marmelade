; Marmelade syntax highlighting.
;
; The grammar is close to a lexer: one node per token, balanced bracket groups,
; and just two structural nodes -- `declaration` (a name and the `::`/`:=`/`::=`
; that introduces it) and `annotation` (a signature, bounded by the end of its
; line). Those two carry every colour that a plain token cannot.

; --- definitions -------------------------------------------------------------

; Record fields, in values (`{ X := 3 }`), in record types (`{ display :: α ->
; Text }`) and in witness bodies (`{ fmap := λ... }`).
(brace_group
  (declaration
    name: (_) @property))

; A field in a record pattern (`{ X: a }`) or after a dot (`point.X`,
; `Math.square`) is one node either way.
(field) @property

; `mk :: Int -> Point := ...`, `foreign now_millis :: Unit -> Int`, `empty := ...`
(source_file
  (declaration
    name: (value_name) @function))

; `List ::= ...`, `signature Display ::= ...`, `alias Console ::= ...`
(source_file
  (declaration
    name: (type_name) @type))

; --- types -------------------------------------------------------------------

; Inside a signature every bare name is a type variable: Marmelade's own are
; Greek (`∀α.`), but plenty of code writes `∀e a.` instead.
(annotation
  (identifier) @type.parameter)

(annotation
  (paren_group
    (identifier) @type.parameter))

(constructor) @type
(module_path) @type
(type_variable) @type.parameter
(wildcard) @variable.special

; Compiler primitives (`prim_show`) and the raw foreign layer (`raw_mmap_open`).
((identifier) @function.builtin
  (#match? @function.builtin "^(prim_|raw_)"))

; --- literals ----------------------------------------------------------------

(text) @string
(escape_sequence) @string.escape
(char) @string.special.symbol
(integer) @number
(float) @number
(boolean) @boolean
(unit) @constant
(comment) @comment

; A `` `expr` `` splice: the delimiters, and the names inside it, which would
; otherwise inherit the colour of the string they sit in.
(interpolation
  "`" @punctuation.special)

(interpolation
  (identifier) @variable)

(interpolation
  (paren_group
    (identifier) @variable))

; --- keywords ----------------------------------------------------------------

[
  (let)
  (in)
  (if)
  (then)
  (else)
  (deconstruct)
  (into)
  (where)
  (signature)
  (witness)
  (foreign)
  (opaque)
  (confined)
  (unconfined)
  (struct)
  (coproduct)
  (alias)
  (module)
  (use)
  (lambda)
  (forall)
  (logical_operator)
] @keyword

; --- operators and punctuation -----------------------------------------------

[
  (operator)
  (arrow)
  (constraint)
  (type_assign)
  (type_ascribe)
  (assign)
  (pipe)
] @operator

[
  (comma)
  (semicolon)
  (colon)
  (period)
] @punctuation.delimiter

[
  "("
  ")"
  "{"
  "}"
  "["
  "]"
] @punctuation.bracket
