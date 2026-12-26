; `mk :: Int -> Point := ...`, `List ::= ...`, `foreign errno :: Int`,
; `signature Display ::= ...` -- every declaration head, at the top level of a
; file or of a `module M:` block. The `@item` range is the head rather than the
; whole declaration: without layout a body has no end, and the head is what the
; outline needs to jump to.
(source_file
  (declaration
    name: (_) @name) @item)

; `witness Functor List := ...`, `witness ∀α. Monoid α |- Foldable (List α) := ...`
; The whole head is the label: a witness has no one name, and the class alone
; ("Functor") loses which type it is a witness for.
(witness_declaration) @item @name

; `module Math:`
(module_declaration
  (module) @context
  name: (_) @name) @item
