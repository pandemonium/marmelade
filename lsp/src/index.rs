//! What the editor asks about a *name*: its type, where it was declared, and
//! everywhere else it is used.
//!
//! All of it comes off one walk of the elaborated symbol table. Nothing here
//! analyses anything -- elaboration already worked out every node's type and
//! resolved every global to a `QualifiedName`; this only writes those facts down
//! in a form a cursor position can be looked up in.
//!
//! Positions are points, not spans (see `notes/language-search.md` rung 4), so the
//! key is where a name *starts*: a `Variable` node's own position is exactly its
//! identifier's first character, and the server maps a cursor back to that start by
//! scanning the buffer.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

use marmelade_compiler::{
    ast::{
        ApplyTypeExpr, ArrowTypeExpr, ConstraintExpression, Expr, ProductElement, Segment,
        TupleTypeExpr, TypeExpression, TypeSignature,
        namer::{
            Access, FieldSymbol, Identifier, ModuleMember, NameError, QualifiedName, Symbol,
            SymbolName, SymbolTable, TypeDefinition,
        },
        pattern::Pattern,
    },
    compiler::Located,
    lexer::{BindingOperator, SourceLocation},
    parser::{IdentifierPath, ParseInfo, Parsed},
    phase, render, source_map,
    typer::{BaseType, Type, TypeInfo, Types},
};

/// A position in a file, in the compiler's terms: 1-based row and column, counted
/// in characters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Place {
    pub file: PathBuf,
    pub row: u32,
    pub column: u32,
}

/// What sits at a position: the type elaboration inferred for it, and -- when the
/// name resolved to a global -- which one.
#[derive(Clone, Debug)]
pub struct Occurrence {
    pub type_of: String,
    pub target: Option<QualifiedName>,
    pub sort: Sort,
    /// The type whose declaration belongs under this one. Reading `self :: Character`
    /// leaves you wanting `Character`'s fields, and they are one lookup away -- so a
    /// value of a type carries the same card its *name* would answer with. For a
    /// record literal's label that is the record being built, not the field's own
    /// type: the label already reports its field on the line above.
    pub structure: Option<QualifiedName>,
    /// Whether `type_of` is what this use instantiated `target` to, settled all the
    /// way down. Only then is it worth showing beside the declaration: a partly-open
    /// type says where elaboration had got to rather than anything about this use,
    /// and a pattern's type is the type it *matches*, not the constructor's.
    pub instantiated: bool,
    /// The type itself, kept beside its rendering so that a use can be lined up
    /// against the signature it came from and say what each parameter became.
    pub inferred: Option<Type>,
}

impl Occurrence {
    /// What elaboration knows about a node: its type, and the global it resolved to.
    fn of(info: &TypeInfo, target: Option<QualifiedName>) -> Self {
        Self {
            type_of: type_of(info),
            target,
            sort: Sort::Term,
            instantiated: render::is_ground(&info.inferred_type),
            structure: head_constructor(&info.inferred_type).cloned(),
            inferred: Some(info.inferred_type.clone()),
        }
    }

    /// A construction site: `This 42` is annotated with the constructor's *function*
    /// type, so the type being built is what that function returns.
    fn built(info: &TypeInfo, target: Option<QualifiedName>) -> Self {
        let mut result = &info.inferred_type;
        while let Type::Arrow { codomain, .. } = result {
            result = codomain;
        }

        Self {
            structure: head_constructor(result).cloned(),
            ..Self::of(info, target)
        }
    }
}

/// How a value of a type is taken apart.
#[derive(Clone, Debug)]
pub enum Matchable {
    /// Each constructor, with a name for each argument it binds.
    Coproduct(Vec<(String, Vec<String>)>),
    /// A record has one shape, so one clause: its fields.
    Record(Vec<String>),
    /// An example literal pattern, followed by a catch-all for every other value.
    Literal(&'static str),
}

/// What a name is, for highlighting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Type,
    Constructor,
    Field,
    Global,
    Local,
}

/// A written application: where it reaches, what it applies, and the extent of each
/// argument given so far.
struct Call {
    span: ParseInfo,
    callee: QualifiedName,
    arguments: Vec<ParseInfo>,
}

/// What a binder introduces: where it stands, the type of the name it binds, and
/// that type's own declaration to show underneath.
struct Binder {
    column: u32,
    type_of: String,
    structure: Option<QualifiedName>,
}

/// The source spans needed to replace `let name = bound in body` with `body`,
/// after substituting the one use of `name`. Only identity bindings can be inlined
/// this way; `let*` and `let+` encode operations rather than substitution.
#[derive(Clone, Copy)]
pub struct LocalBinding {
    pub whole: ParseInfo,
    pub bound: ParseInfo,
    pub body: ParseInfo,
    pub operator: BindingOperator,
}

/// A type's declaration as the editor shows it: in full, and -- for an `opaque`
/// type -- the abstract form everywhere its structure is hidden.
struct TypeCard {
    written: String,
    sealed: Option<(Access, String)>,
    /// Whether the card says anything a name does not. A builtin's does not: `Int`
    /// is declared nowhere, so its card is just `Int`, and printing that under
    /// `n :: Int` would be saying the same thing twice.
    structural: bool,
}

/// Whether what stands at a position is a term -- something with a type, which the
/// editor shows as `name :: type` -- or the name of a type, which has no type of its
/// own to report and answers with where it comes from instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sort {
    Term,
    TypeName,
}

#[derive(Default)]
pub struct Index {
    /// Some term bodies failed to type-check and are missing from this index.
    pub partial: bool,
    occurrences: HashMap<Place, Occurrence>,
    definitions: HashMap<QualifiedName, Place>,
    uses: HashMap<QualifiedName, Vec<Place>>,
    /// Declarations by file, in source order: the outline, and the completion list.
    declarations: HashMap<PathBuf, Vec<(String, Place)>>,
    /// Every global a program can name, with its type, for completion.
    names: Vec<(String, String)>,
    /// Each term's declared signature, as written. `signatures` keeps the rendering;
    /// this keeps the tree, which is what a use can be walked against to say what
    /// each of its type parameters became.
    declared_types: HashMap<QualifiedName, TypeExpression<ParseInfo, QualifiedName>>,
    /// What each module declares, with each member's type: what can follow the dot
    /// in `Console.`, which is a different question from what can follow the dot in
    /// `point.` and has a different answer.
    members: HashMap<IdentifierPath, Vec<(String, Kind, String)>>,
    /// Field projections, by where the projection starts and which field it selects.
    /// `Expr::Project` is annotated at its *base*, so `self.Requires.Strength` is two
    /// projections at one position and the field name has to be part of the key.
    projections: HashMap<(Place, String), Occurrence>,
    /// Each record's fields, in declaration order. Elaboration resolves `point.X`
    /// to a *position*, so this is what turns the ordinal in the tree back into the
    /// name the programmer's cursor is on.
    record_fields: HashMap<QualifiedName, Vec<String>>,
    /// What each binder binds, by file and row: the column it sits at and the type
    /// of the name it introduces. A binder's *name* has no position in the tree, so
    /// this is what a cursor on that name is matched against.
    binders: HashMap<(PathBuf, u32), Vec<Binder>>,
    local_bindings: HashMap<Place, LocalBinding>,
    /// Uses of a local, mapped to the binder that introduced it. Locals have no
    /// `QualifiedName` to hang a definition off -- they are de Bruijn levels.
    locals: HashMap<Place, Place>,
    /// Parameters of a lambda bound directly by a local `let`, mapped to that
    /// function's binder and their source-level argument index. A polymorphic hole
    /// can leave these parameters open even when the function's uses settle them.
    contextual_parameters: HashMap<Place, (Place, usize)>,
    /// The signature each term was *declared* with, rendered. This is the only
    /// place the author's own type-parameter names survive -- elaboration replaces
    /// `∀α.` with a numbered metavariable and keeps no note of what it was called.
    signatures: HashMap<QualifiedName, String>,
    /// Each type's declaration, rendered. A type's *name* has no type of its own to
    /// report, so this is what the editor shows for it.
    type_declarations: HashMap<QualifiedName, TypeCard>,
    /// The modules each file declares something in. An `opaque` type shows its
    /// structure only to the module that declared it, and this is what says whether
    /// the file being read is that module.
    modules_by_file: HashMap<PathBuf, Vec<IdentifierPath>>,
    /// What each file said when this index was built. Everything here describes
    /// *that* text: a buffer edited since is described by nothing, and answering
    /// about it -- above all, writing code into it -- would be answering about a
    /// program that no longer exists.
    built_from: HashMap<PathBuf, u64>,
    /// What a type can be taken apart into: the constructors of a coproduct, or the
    /// fields of a record. This is what makes a generated `deconstruct` exhaustive.
    matchable: HashMap<QualifiedName, Matchable>,
    /// Who calls whom: for each name, the declarations that mention it and where.
    callers: HashMap<QualifiedName, Vec<(QualifiedName, Place)>>,
    /// Which modules declare a name, by the name alone. A name the program cannot
    /// see is often one it has not opened, and this is what says where it lives.
    declaring_modules: HashMap<String, Vec<IdentifierPath>>,
    /// Every field, by name: what makes a name a *property* rather than a function.
    fields: HashSet<QualifiedName>,
    /// The types that are `signature`s. A value of one is a dictionary, and a
    /// dictionary is not written by anybody: elaboration abstracts and applies them.
    /// Nothing in a source file can be a cursor on one.
    signature_types: HashSet<QualifiedName>,
    /// The terms that are constructors. Their bodies are synthesized -- and every
    /// node of one is annotated at a position in the *type's* declaration, where the
    /// constructors are written -- so walking them writes nonsense over the names
    /// that really are written there.
    constructor_terms: HashSet<QualifiedName>,
    /// Every node's extent and what it is, by file. A cursor that is not on a name
    /// -- inside a call, on a literal, on a parenthesis -- is answered by the
    /// narrowest of these that contains it, which is the question spans exist to
    /// make askable.
    nodes: HashMap<PathBuf, Vec<(ParseInfo, Occurrence)>>,
    /// What each field's own type is, by the field's name. Walking `{ p.X.Y := 1 }`
    /// needs the type at every step, and only the first is on the node.
    field_types: HashMap<QualifiedName, QualifiedName>,
    /// Every call written in a file: what is being applied, and where each argument
    /// is. An application is a *spine* (`f a b` is `Apply(Apply(f, a), b)`), so a
    /// call is recorded at each step of it -- the innermost one containing a cursor
    /// is the call that cursor is inside the arguments of.
    calls: HashMap<PathBuf, Vec<Call>>,
    /// The witnesses of each `signature`, by the signature's name: what "go to
    /// implementation" means in a language whose instances are values.
    implementations: HashMap<QualifiedName, Vec<Place>>,
    /// Where each module starts: its first declaration. A module has no declaration
    /// of its own to point at -- it is a file, or a `module M:` block -- so the
    /// nearest useful answer to "where is `Console`" is where its contents begin.
    modules: HashMap<IdentifierPath, Place>,
}

impl Index {
    /// Build from an elaborated table. Must run while the source map still holds the
    /// files this table was built from -- `FileId`s resolve to paths through it.
    pub fn build(symbols: &phase::SymbolTable<Types>) -> Self {
        let mut index = Self::default();

        for (name, at) in &symbols.declaration_sites {
            // A witness is a declaration, and the compiler records where it was
            // written, but it has no name anybody wrote: `witness_8134…` is
            // derived from its type signature. It belongs in no outline and
            // answers no query, so it is not indexed.
            if symbols.witnesses.contains(name.name()) {
                continue;
            }
            let Some(place) = place_of(at.file, at.location.row, at.location.column) else {
                continue;
            };
            index
                .declarations
                .entry(place.file.clone())
                .or_default()
                .push((name.name().member.as_str().to_owned(), place.clone()));
            index
                .modules
                .entry(name.name().module.clone())
                .and_modify(|first| {
                    if place < *first {
                        *first = place.clone();
                    }
                })
                .or_insert_with(|| place.clone());
            index
                .modules_by_file
                .entry(place.file.clone())
                .or_default()
                .push(name.name().module.clone());
            index
                .declaring_modules
                .entry(name.name().member.as_str().to_owned())
                .or_default()
                .push(name.name().module.clone());
            index.definitions.insert(name.name().clone(), place);
        }

        for (name, symbol) in &symbols.symbols {
            let (SymbolName::Type(type_name), Symbol::Type(declaration)) = (name, symbol) else {
                continue;
            };
            let place = index.definitions.get(type_name).cloned();
            let opaque = !matches!(declaration.opacity, Access::Anywhere);
            if let Some(written) = render::declaration(
                type_name.member.as_str(),
                &declaration.definition,
                &declaration.kind,
                opaque,
            ) {
                let sealed = match &declaration.opacity {
                    Access::Anywhere => None,
                    restricted @ Access::Within(declared_in) => Some((
                        restricted.clone(),
                        render::sealed_declaration(
                            type_name.member.as_str(),
                            &declaration.definition,
                            &declaration.kind,
                            declared_in,
                        ),
                    )),
                };
                index.type_declarations.insert(
                    type_name.clone(),
                    TypeCard {
                        written,
                        sealed,
                        structural: !matches!(declaration.definition, TypeDefinition::BaseType(..)),
                    },
                );
            }

            // The type's own name, so a cursor on `Character ::= ...` answers.
            if let Some(place) = place.clone() {
                index.occurrences.insert(
                    place,
                    Occurrence {
                        type_of: type_name.to_string(),
                        target: Some(type_name.clone()),
                        sort: Sort::TypeName,
                        instantiated: false,
                        structure: None,
                        inferred: None,
                    },
                );
            }

            match &declaration.definition {
                // A constructor has no declaration of its own: it is written inside
                // its type's, so that is where "go to definition" on `Cons` belongs.
                TypeDefinition::Coproduct(coproduct) => {
                    index.matchable.insert(
                        type_name.clone(),
                        Matchable::Coproduct(
                            coproduct
                                .constructors
                                .iter()
                                .map(|constructor| {
                                    (
                                        constructor.name.member.as_str().to_owned(),
                                        binder_names(&constructor.signature),
                                    )
                                })
                                .collect(),
                        ),
                    );
                    for constructor in &coproduct.constructors {
                        index.constructor_terms.insert(constructor.name.clone());
                        index.declare(
                            &constructor.name,
                            constructor.declared_at,
                            place.clone(),
                            constructor.name.to_string(),
                            Some(type_name.clone()),
                        );
                        for argument in &constructor.signature {
                            index.record_type(argument);
                        }
                    }
                }
                // A record's fields: their labels, and the types they are declared
                // with.
                TypeDefinition::Record(record) => {
                    // Sorted, not declared: a projection's ordinal indexes the
                    // record's fields in name order, which is how the type stores
                    // them -- `{ Strength, Dexterity, Magic, Vitality }` makes
                    // `.Strength` the *third* field.
                    let mut fields = record
                        .fields
                        .iter()
                        .map(|field| field.name.as_str().to_owned())
                        .collect::<Vec<_>>();
                    fields.sort();
                    index.matchable.insert(
                        type_name.clone(),
                        Matchable::Record(
                            record
                                .fields
                                .iter()
                                .map(|field| field.name.as_str().to_owned())
                                .collect(),
                        ),
                    );
                    index.record_fields.insert(type_name.clone(), fields);
                    for field in &record.fields {
                        index.declare_field(type_name, field);
                        index.record_signature(&field.type_signature);
                    }
                }
                TypeDefinition::Signature(signature) => {
                    index.signature_types.insert(type_name.clone());
                    for constraint in &signature.supersignatures {
                        index.record_constraint(constraint);
                    }
                    for field in &signature.vtable.fields {
                        index.declare_field(type_name, field);
                        index.record_signature(&field.type_signature);
                    }
                }
                TypeDefinition::Alias(alias) => index.record_type(&alias.body),
                TypeDefinition::BaseType(_) => {}
            }
        }

        // A witness is declared without a name of its own -- `witness Display Coin :=
        // …` -- so it has no declaration site to point at. Its body does: that is
        // where it is written.
        for witness in &symbols.witnesses {
            let Some(Symbol::Term(term)) = symbols.symbols.get(&SymbolName::Term(witness.clone()))
            else {
                continue;
            };
            let at = term.body.annotation().parse_info;
            let (Some(place), Some(signature)) = (
                place_of(at.file, at.location.row, at.location.column),
                term.type_signature
                    .as_ref()
                    .and_then(|signature| written_head(&signature.body)),
            ) else {
                continue;
            };

            index
                .implementations
                .entry(signature.clone())
                .or_default()
                .push(place);
        }

        for places in index.implementations.values_mut() {
            places.sort();
        }

        for (name, symbol) in &symbols.symbols {
            let Symbol::Term(term) = symbol else {
                continue;
            };

            // A constructor's term is synthesized whole: its body, and the signature
            // standing for it, are annotated at positions inside the *type's*
            // declaration, where the constructors are written. Walking either writes
            // over the names that really are written there -- `Tails`'s signature
            // landed on `Heads`. Its own declaration is recorded below regardless.
            let synthesized = matches!(name, SymbolName::Term(term_name)
                if index.constructor_terms.contains(term_name));

            // The names written in a signature -- `mk :: Int -> Point` -- are not
            // expressions, so the walk below never sees them.
            if let Some(signature) = &term.type_signature
                && !synthesized
            {
                index.record_signature(signature);
            }

            let mut declaration = None;
            if let SymbolName::Term(term_name) = name {
                // What the author wrote, when they wrote one: it keeps their own
                // type-parameter names, which the inferred type cannot.
                let declared_type = match &term.type_signature {
                    Some(signature) => {
                        let rendered = render::signature(signature);
                        index.signatures.insert(term_name.clone(), rendered.clone());
                        index
                            .declared_types
                            .insert(term_name.clone(), signature.body.clone());
                        rendered
                    }
                    // No signature, so this is the one it would have.
                    None => index.inferred_signature(&term.body.annotation().inferred_type),
                };
                index
                    .names
                    .push((term_name.member.as_str().to_owned(), declared_type.clone()));

                // A value of a type shows that type's structure; a function does
                // not -- `head_constructor` of an arrow is nothing, which is the
                // answer that keeps a signature to one line. A constructor is the
                // exception: it is a function, and what it builds is the point of it.
                let body = term.body.annotation();
                let structure = if index.constructor_terms.contains(term_name) {
                    Occurrence::built(body, None).structure
                } else {
                    head_constructor(&body.inferred_type).cloned()
                };
                declaration = index
                    .definitions
                    .get(term_name)
                    .cloned()
                    .map(|place| (place, term_name.clone(), declared_type, structure));
            }

            // Two passes over the body: `walk` for the flat facts, and a walk that
            // tracks binders for the local ones. `Expr::walk` cannot do the latter --
            // it visits nodes without saying what is in scope at each.
            if !synthesized {
                term.body.walk(&mut |node| index.record(node));
                index.record_locals(&term.body, &mut Vec::new());
            }

            // The declaration is not a *use* of itself, so the walk above did not
            // record it -- but a cursor on the name being defined should still answer
            // with its type, and it must answer with *that*: a constructor's body is
            // synthesized, every node of it annotated at the one position where the
            // constructor is written, so the walk leaves the innermost of them
            // (`Wrap`'s parameter, type `α`) sitting where the constructor's own name
            // is. The declaration is written last so that it wins.
            if let Some((place, term_name, declared_type, structure)) = declaration {
                index.occurrences.insert(
                    place,
                    Occurrence {
                        type_of: declared_type,
                        target: Some(term_name),
                        sort: Sort::Term,
                        instantiated: false,
                        structure,
                        inferred: None,
                    },
                );
            }
        }

        for modules in index.declaring_modules.values_mut() {
            modules.sort();
            modules.dedup();
        }

        for places in index.declarations.values_mut() {
            places.sort_by(|left, right| left.1.cmp(&right.1));
        }
        index.names.sort();
        index.names.dedup();
        index.record_module_members(symbols);
        index
    }

    /// Replace the synthetic `omg_wtf_bbq` occurrence used to type an unresolved
    /// term with an occurrence bearing the missing expression's inferred type.
    /// This makes hover and refactors describe the spelling in the source rather
    /// than the implementation detail used for recovery.
    pub fn mark_unknown_names(&mut self, errors: &[Located<NameError>]) {
        for error in errors {
            if !matches!(error.error.as_ref(), NameError::UnknownName(..)) {
                continue;
            }
            let at = error.parse_info.location;
            let Some(file) = source_map::path_of(error.parse_info.file) else {
                continue;
            };
            let Some(mut occurrence) = self.node_at(&file, at.row, at.column).cloned() else {
                continue;
            };
            occurrence.target = None;
            occurrence.instantiated = false;
            if let Some(inferred) = &occurrence.inferred {
                occurrence.type_of = render::quantified(inferred);
            }
            self.occurrences.insert(
                Place {
                    file,
                    row: at.row,
                    column: at.column,
                },
                occurrence,
            );
        }
    }

    /// What each module offers a name after its dot.
    ///
    /// Taken from the compiler's own `module_members`, which is the authority on
    /// what a module declares -- and which includes the modules mounted inside it,
    /// so `Stdlib.` offers `Data` and `Console` as well as its functions. What it
    /// also includes, and this does not: the witnesses, whose names are derived
    /// from a type signature rather than written; the `$`-prefixed fields
    /// elaboration splices into dictionaries; and the `foreign` primitives, which
    /// are private to the module that declares them.
    fn record_module_members(&mut self, symbols: &phase::SymbolTable<Types>) {
        for (module, members) in &symbols.module_members {
            let mut listed = Vec::new();

            for (symbol, kind) in public_module_members(symbols, module, members) {
                let qualified = symbol.name();
                let type_of = match kind {
                    Kind::Type => self
                        .type_declarations
                        .get(qualified)
                        .map(|card| card.written.clone())
                        .unwrap_or_default(),
                    _ => self.signature(qualified).unwrap_or_default().to_owned(),
                };
                listed.push((qualified.member.as_str().to_owned(), kind, type_of));
            }

            listed.sort_by(|left, right| left.0.cmp(&right.0));
            listed.dedup_by(|left, right| left.0 == right.0);
            self.members.insert(module.clone(), listed);
        }
    }

    fn record(&mut self, node: &Expr<TypeInfo, Identifier>) {
        let info = node.annotation();
        self.record_node(node, info);

        // A *reference* to a dictionary is elaboration's -- it abstracts them,
        // passes them and projects methods out of them, and every node it builds to
        // do so borrows the position of whatever it was inserted around. The witness
        // body that *builds* a dictionary is written by hand, though, so it is only
        // the reference forms that are skipped here.
        if matches!(node, Expr::Variable(..)) && self.is_dictionary(&info.inferred_type) {
            return;
        }
        let Some(place) = place_of(
            info.parse_info.file,
            info.parse_info.location.row,
            info.parse_info.location.column,
        ) else {
            return;
        };

        // A projection selects a field of whatever its base is: the node's own type
        // is the field's, and the record it came from says which field declaration
        // that is.
        if let Expr::Project(_, projection) = node {
            let base = &projection.base.annotation().inferred_type;
            if self.is_dictionary(base) {
                return;
            }
            let record = head_constructor(base);

            // By the time a projection is typed, `point.X` has become `point.0`:
            // elaboration resolves the field to its position. The record's
            // declaration says which name that was.
            let field = match &projection.select {
                ProductElement::Name(name) => Some(name.as_str().to_owned()),
                ProductElement::Ordinal(ordinal) => record
                    .and_then(|record| self.record_fields.get(record))
                    .and_then(|fields| fields.get(*ordinal))
                    .cloned(),
            };

            if let Some(field) = field {
                let target = record.map(|record| field_of(record, &field));

                // Reading a field is a use of it, so that asking for a field's
                // references finds the projections as well as the literals that
                // write it. A projection carries no position of its own for the
                // label, so the whole `box.Width` stands in for it.
                if let Some(target) = &target {
                    self.uses
                        .entry(target.clone())
                        .or_default()
                        .push(place.clone());
                }

                self.projections
                    .insert((place, field), Occurrence::of(info, target));
            }
            return;
        }

        self.record_call(node, info);

        // A record update's labels: `{ point: X := … }` and `{ p.X.Y := … }` write
        // the same fields a literal writes, one step at a time. Each step is a field
        // of whatever the step before selected, so the walk needs both the base's
        // type and each field's own.
        if let Expr::RecordUpdate(_, update) = node {
            for field in &update.fields {
                let mut record = head_constructor(&update.base.annotation().inferred_type).cloned();
                for (segment, at) in field.path.iter().zip(&field.path_at) {
                    let (Some(owner), Some(place)) = (
                        record.clone(),
                        place_of(
                            at.parse_info.file,
                            at.parse_info.location.row,
                            at.parse_info.location.column,
                        ),
                    ) else {
                        break;
                    };

                    let target = field_of(&owner, segment.as_str());
                    record = self.field_types.get(&target).cloned();
                    self.uses
                        .entry(target.clone())
                        .or_default()
                        .push(place.clone());
                    self.occurrences.entry(place).or_insert(Occurrence {
                        structure: Some(owner),
                        ..Occurrence::of(at, Some(target))
                    });
                }
            }
            return;
        }

        // A record literal's labels: `{ Width := 1 }` writes the same field a
        // projection reads, so a label resolves to the field's declaration and
        // reports the field's type. Compiler-synthesized supersignature fields are
        // spliced into witness records with a borrowed position -- they name no
        // source label, so they must not claim one.
        if let Expr::Record(_, literal) = node {
            let record = head_constructor(&info.inferred_type);
            for (label, name, _) in &literal.fields {
                if name.as_str().starts_with(SUPER_FIELD_PREFIX) {
                    continue;
                }
                let at = &label.parse_info;
                let Some(label_place) = place_of(at.file, at.location.row, at.location.column)
                else {
                    continue;
                };

                let target = record.map(|record| field_of(record, name.as_str()));
                if let Some(target) = &target {
                    self.uses
                        .entry(target.clone())
                        .or_default()
                        .push(label_place.clone());
                }
                self.occurrences.entry(label_place).or_insert(Occurrence {
                    structure: record.cloned(),
                    ..Occurrence::of(label, target)
                });
            }
            return;
        }

        let mut structure = None;
        let target = match node {
            Expr::Variable(_, Identifier::Free(name)) => match self.written_name(name) {
                Some((name, owner)) => {
                    // A signature's method belongs to that signature, and reading the
                    // method is a good moment to be shown the rest of them.
                    structure = owner.or(structure);
                    Some(name)
                }
                // A name elaboration made up, standing where something else is
                // written. There is nothing here to answer about.
                None => return,
            },
            Expr::Inject(_, injection) => Some(injection.constructor.clone()),
            // A local: its type is worth reporting, but it resolves to a binder
            // rather than to a declaration, and de Bruijn indices carry no position.
            Expr::Variable(_, Identifier::Bound(_)) => None,
            _ => return,
        };

        if let Some(target) = &target {
            self.uses
                .entry(target.clone())
                .or_default()
                .push(place.clone());

            // Which declaration this mention is *inside* -- `TypeInfo` carries it,
            // stamped after elaboration, and a call hierarchy is that read the other
            // way round.
            if let Some(caller) = &info.enclosing_term
                && caller.as_ref() != target
            {
                self.callers
                    .entry(target.clone())
                    .or_default()
                    .push((caller.as_ref().clone(), place.clone()));
            }
        }

        // A constructor names what it builds, whether it is written applied
        // (`Wrap 42`, an injection) or passed along (`map Wrap`, a function): either
        // way the type worth showing is the one at the end of its arrows.
        let builds = target
            .as_ref()
            .is_some_and(|target| self.constructor_terms.contains(target));
        let occurrence = if builds {
            Occurrence::built(info, target)
        } else {
            Occurrence::of(info, target)
        };
        self.occurrences.insert(
            place,
            match structure {
                Some(structure) => Occurrence {
                    structure: Some(structure),
                    ..occurrence
                },
                None => occurrence,
            },
        );
    }

    /// Every node that knows its extent, so that a cursor anywhere inside an
    /// expression can be told what that expression is. Named nodes are answered
    /// through `occurrences` first -- those know what they resolve *to* -- and this
    /// catches everything else.
    fn record_node(&mut self, node: &Expr<TypeInfo, Identifier>, info: &TypeInfo) {
        let span = info.parse_info;
        if span.end == span.location || self.is_dictionary(&info.inferred_type) {
            return;
        }
        let Some(file) = source_map::path_of(span.file) else {
            return;
        };

        let occurrence = match node {
            Expr::Inject(_, injection) => {
                Occurrence::built(info, Some(injection.constructor.clone()))
            }
            _ => Occurrence::of(info, None),
        };
        self.nodes.entry(file).or_default().push((span, occurrence));
    }

    /// An application, from the outside in: `f a b` applies `f` to `a` and `b`. Only
    /// calls of a *name* are recorded -- there is nothing to say about applying an
    /// expression whose signature nobody wrote.
    fn record_call(&mut self, node: &Expr<TypeInfo, Identifier>, info: &TypeInfo) {
        let Expr::Apply(..) = node else {
            return;
        };
        if info.parse_info.end == info.parse_info.location {
            return;
        }

        let mut arguments = Vec::new();
        let mut function = node;
        while let Expr::Apply(_, apply) = function {
            arguments.push(apply.argument.annotation().parse_info);
            function = &apply.function;
        }
        arguments.reverse();

        let Expr::Variable(head, Identifier::Free(name)) = function else {
            return;
        };
        let Some(callee) = self.written_name(name).map(|(name, _)| name) else {
            return;
        };
        let _ = head;

        let Some(file) = source_map::path_of(info.parse_info.file) else {
            return;
        };
        self.calls.entry(file).or_default().push(Call {
            span: info.parse_info,
            callee,
            arguments,
        });
    }

    /// The call a cursor is inside the arguments of, and which argument that is: the
    /// innermost application containing it, since `f (g x) y` puts the cursor in
    /// `g`'s arguments, not `f`'s.
    pub fn call_at(&self, file: &Path, row: u32, column: u32) -> Option<(&QualifiedName, usize)> {
        let at = SourceLocation { row, column };
        let call = self
            .calls
            .get(file)?
            .iter()
            .filter(|call| call.span.contains(at))
            .min_by_key(|call| call.span.width())?;

        let argument = call
            .arguments
            .iter()
            .position(|argument| argument.contains(at))
            .unwrap_or(call.arguments.len().saturating_sub(1));

        Some((&call.callee, argument))
    }

    /// What stands at a position, when nothing named does: the narrowest node whose
    /// extent contains it.
    pub fn node_at(&self, file: &Path, row: u32, column: u32) -> Option<&Occurrence> {
        let at = SourceLocation { row, column };
        self.nodes
            .get(file)?
            .iter()
            .filter(|(span, _)| span.contains(at))
            .min_by_key(|(span, _)| span.width())
            .map(|(_, occurrence)| occurrence)
    }

    /// A name written inside another declaration -- a constructor in its type, say.
    /// It gets a definition of its own (where it is written) and an occurrence there,
    /// so a cursor on it answers rather than falling through to the enclosing type.
    fn declare(
        &mut self,
        name: &QualifiedName,
        at: ParseInfo,
        fallback: Option<Place>,
        type_of: String,
        structure: Option<QualifiedName>,
    ) {
        let place = place_of(at.file, at.location.row, at.location.column).or(fallback);
        let Some(place) = place else {
            return;
        };

        self.definitions
            .entry(name.clone())
            .or_insert(place.clone());
        self.occurrences.entry(place).or_insert(Occurrence {
            type_of,
            target: Some(name.clone()),
            sort: Sort::Term,
            instantiated: false,
            structure,
            inferred: None,
        });
    }

    /// A record field's label. Its name is the field's, qualified by the record it
    /// belongs to, so that two records may both have a `Name`.
    fn declare_field(&mut self, record: &QualifiedName, field: &FieldSymbol<QualifiedName>) {
        let name = field_of(record, field.name.as_str());
        let declared = render::signature(&field.type_signature);
        self.signatures.insert(name.clone(), declared.clone());
        // A field declared at a type shows that type: reading `Class :: Character_Class`
        // leaves you wanting what a `Character_Class` is.
        self.fields.insert(name.clone());
        let structure = written_head(&field.type_signature.body).cloned();
        if let Some(structure) = structure.clone() {
            self.field_types.insert(name.clone(), structure);
        }
        self.declare(&name, field.declared_at, None, declared, structure);
    }

    /// The record a field of `record` holds, when it holds one: what makes
    /// `player.Stats.` answerable, given that `player.` was. Taken from the field's
    /// *declared* type, which is the only place a field's own type is written.
    pub fn field_record(&self, record: &QualifiedName, field: &str) -> Option<QualifiedName> {
        self.field_types.get(&field_of(record, field)).cloned()
    }

    /// What the cursor means when it sits on the `X` of `point.X`.
    pub fn projection(&self, base: &Place, field: &str) -> Option<&Occurrence> {
        self.projections.get(&(base.clone(), field.to_owned()))
    }

    /// Names in a type expression: every constructor mentioned resolves to the type
    /// it names, so a signature is as navigable as a body.
    fn record_signature(&mut self, signature: &TypeSignature<ParseInfo, QualifiedName>) {
        for constraint in &signature.constraints {
            self.record_constraint(constraint);
        }
        self.record_type(&signature.body);
    }

    /// A constraint's class is a type name in its own right. Its parameters may
    /// themselves contain named type constructors, just as the signature body can.
    fn record_constraint(&mut self, constraint: &ConstraintExpression<ParseInfo, QualifiedName>) {
        let at = constraint.annotation;
        if let Some(place) = place_of(at.file, at.location.row, at.location.column) {
            self.uses
                .entry(constraint.class.clone())
                .or_default()
                .push(place.clone());
            self.occurrences.insert(
                place,
                Occurrence {
                    type_of: constraint.class.to_string(),
                    target: Some(constraint.class.clone()),
                    sort: Sort::TypeName,
                    instantiated: false,
                    structure: None,
                    inferred: None,
                },
            );
        }

        for parameter in &constraint.parameters {
            self.record_type(parameter);
        }
    }

    fn record_type(&mut self, expression: &TypeExpression<ParseInfo, QualifiedName>) {
        match expression {
            TypeExpression::Constructor(at, name) => {
                if let Some(place) = place_of(at.file, at.location.row, at.location.column) {
                    self.uses
                        .entry(name.clone())
                        .or_default()
                        .push(place.clone());
                    self.occurrences.insert(
                        place,
                        Occurrence {
                            type_of: name.to_string(),
                            target: Some(name.clone()),
                            sort: Sort::TypeName,
                            instantiated: false,
                            structure: None,
                            inferred: None,
                        },
                    );
                }
            }
            TypeExpression::Apply(
                _,
                ApplyTypeExpr {
                    function, argument, ..
                },
            ) => {
                self.record_type(function);
                self.record_type(argument);
            }
            TypeExpression::Arrow(
                _,
                ArrowTypeExpr {
                    domain, codomain, ..
                },
            ) => {
                self.record_type(domain);
                self.record_type(codomain);
            }
            TypeExpression::ConfinementAscription(_, inner, _) => self.record_type(inner),
            TypeExpression::Tuple(_, TupleTypeExpr(elements)) => {
                elements
                    .iter()
                    .for_each(|element| self.record_type(element));
            }
            TypeExpression::Parameter(..) => {}
        }
    }

    /// Resolve locals, which the flat walk cannot: a `Bound(n)` identifier names the
    /// n'th binder counted from the outside (`DeBruijn::bind_and_then` pushes at
    /// `stack.len()`), so the binders in scope have to be carried down the tree in
    /// the order the namer pushed them -- lambda parameter before body, a `let`'s
    /// bound expression *outside* its own binder, a clause's pattern binders
    /// left to right.
    fn record_locals(&mut self, node: &Expr<TypeInfo, Identifier>, scope: &mut Vec<Place>) {
        let here = |info: &TypeInfo| {
            place_of(
                info.parse_info.file,
                info.parse_info.location.row,
                info.parse_info.location.column,
            )
        };

        match node {
            Expr::Variable(info, Identifier::Bound(level)) => {
                let (Some(place), Some(binder)) = (here(info), scope.get(*level)) else {
                    return;
                };
                self.locals.insert(place, binder.clone());
            }

            Expr::Lambda(info, lambda) => {
                // A dictionary parameter is elaboration's, not the author's, and it
                // borrows the position of the binder it was inserted around -- so it
                // and a real binder can stand at the same row and column. Which one
                // answers is otherwise decided by the order they were pushed in; this
                // makes it decided by what is written. The lambda still binds a de
                // Bruijn level, so it keeps its slot in the scope; it just has
                // nowhere to be.
                if self.binds_a_dictionary(info) {
                    scope.push(unplaced());
                    self.record_locals(&lambda.body, scope);
                    scope.pop();
                    return;
                }

                // The binder's own name has no position -- a `Lambda`'s parameter is
                // a bare identifier -- so the lambda itself is where a local is
                // declared, which puts the cursor on the `λ` binding it.
                if let Some(place) = here(info) {
                    let bound = match &info.inferred_type {
                        Type::Arrow { domain, .. } => domain,
                        whole => whole,
                    };
                    self.note_binder(
                        place.clone(),
                        parameter_type(info),
                        head_constructor(bound).cloned(),
                    );
                    // The lambda's position is its parameter's name, so a cursor
                    // there is on the binder: let it resolve to itself.
                    self.locals.entry(place.clone()).or_insert(place);
                }
                scope.push(here(info).unwrap_or_else(|| unplaced()));
                self.record_locals(&lambda.body, scope);
                scope.pop();
            }

            Expr::RecursiveLambda(info, recursive) => {
                // A top-level function is elaborated as a *recursive* lambda, so this
                // -- not the `Lambda` arm -- is where the parameter of `f := λx. …`
                // is bound. Without this its name answers with nothing, which is what
                // "top-level binders are unindexed" meant.
                if let Some(place) = here(info) {
                    let bound = match &info.inferred_type {
                        Type::Arrow { domain, .. } => domain,
                        whole => whole,
                    };
                    self.note_binder(
                        place.clone(),
                        parameter_type(info),
                        head_constructor(bound).cloned(),
                    );
                    self.locals.entry(place.clone()).or_insert(place);
                }
                scope.push(here(info).unwrap_or_else(|| unplaced()));
                scope.push(here(info).unwrap_or_else(|| unplaced()));
                self.record_locals(&recursive.lambda.body, scope);
                scope.pop();
                scope.pop();
            }

            Expr::Let(info, binding) => {
                // Bound outside its own binder.
                if let Some(place) = here(info) {
                    self.local_bindings.insert(
                        place.clone(),
                        LocalBinding {
                            whole: info.parse_info,
                            bound: binding.bound.annotation().parse_info,
                            body: binding.body.annotation().parse_info,
                            operator: binding.operator,
                        },
                    );
                    self.record_contextual_parameters(&binding.bound, &place);
                }
                self.record_locals(&binding.bound, scope);
                if let Some(place) = here(info) {
                    let bound = binding.bound.annotation();
                    self.note_binder(
                        place.clone(),
                        type_of(bound),
                        head_constructor(&bound.inferred_type).cloned(),
                    );
                    // The `let`'s position is its bound name's, so a cursor there is
                    // on the binder: let it resolve to itself, as a lambda's does.
                    self.locals.entry(place.clone()).or_insert(place);
                }
                scope.push(here(info).unwrap_or_else(|| unplaced()));
                self.record_locals(&binding.body, scope);
                scope.pop();
            }

            Expr::Deconstruct(_, deconstruct) => {
                self.record_locals(&deconstruct.scrutinee, scope);
                for clause in &deconstruct.match_clauses {
                    let depth = scope.len();
                    self.bind_pattern(&clause.pattern, scope);
                    self.record_locals(&clause.consequent, scope);
                    scope.truncate(depth);
                }
            }

            Expr::Apply(_, apply) => {
                self.record_locals(&apply.function, scope);
                self.record_locals(&apply.argument, scope);
            }
            Expr::Record(_, record) => record
                .fields
                .iter()
                .for_each(|(_, _, value)| self.record_locals(value, scope)),
            Expr::RecordUpdate(_, update) => {
                self.record_locals(&update.base, scope);
                update
                    .fields
                    .iter()
                    .for_each(|field| self.record_locals(&field.value, scope));
            }
            Expr::Tuple(_, tuple) => tuple
                .elements
                .iter()
                .for_each(|element| self.record_locals(element, scope)),
            Expr::Inject(_, injection) => injection
                .arguments
                .iter()
                .for_each(|argument| self.record_locals(argument, scope)),
            Expr::Array(_, array) => array
                .elements
                .iter()
                .for_each(|element| self.record_locals(element, scope)),
            Expr::Project(_, projection) => self.record_locals(&projection.base, scope),
            Expr::Sequence(_, sequence) => {
                self.record_locals(&sequence.this, scope);
                self.record_locals(&sequence.and_then, scope);
            }
            Expr::If(_, conditional) => {
                self.record_locals(&conditional.predicate, scope);
                self.record_locals(&conditional.consequent, scope);
                self.record_locals(&conditional.alternate, scope);
            }
            Expr::Interpolate(_, interpolation) => {
                for segment in &interpolation.0 {
                    if let Segment::Expression(expression) = segment {
                        self.record_locals(expression, scope);
                    }
                }
            }
            Expr::Ascription(_, ascription) => self.record_locals(&ascription.ascribed_tree, scope),

            Expr::Variable(..)
            | Expr::InvokeBridge(..)
            | Expr::Constant(..)
            | Expr::MakeClosure(..) => {}
        }
    }

    /// Remember the written parameters at the head of a locally bound lambda. Any
    /// inferred dictionary lambdas are implementation details and consume no
    /// source-level argument position.
    fn record_contextual_parameters(
        &mut self,
        expression: &Expr<TypeInfo, Identifier>,
        owner: &Place,
    ) {
        let mut expression = expression;
        let mut argument = 0;
        loop {
            match expression {
                Expr::Lambda(info, lambda) => {
                    if !self.binds_a_dictionary(info) {
                        if let Some(parameter) = place_of(
                            info.parse_info.file,
                            info.parse_info.location.row,
                            info.parse_info.location.column,
                        ) {
                            self.contextual_parameters
                                .insert(parameter, (owner.clone(), argument));
                        }
                        argument += 1;
                    }
                    expression = &lambda.body;
                }
                Expr::RecursiveLambda(info, recursive) => {
                    if !self.binds_a_dictionary(info) {
                        if let Some(parameter) = place_of(
                            info.parse_info.file,
                            info.parse_info.location.row,
                            info.parse_info.location.column,
                        ) {
                            self.contextual_parameters
                                .insert(parameter, (owner.clone(), argument));
                        }
                        argument += 1;
                    }
                    expression = &recursive.lambda.body;
                }
                Expr::Ascription(_, ascription) => expression = &ascription.ascribed_tree,
                _ => break,
            }
        }
    }

    /// Whether this lambda's parameter is a dictionary -- a value of a `signature`'s
    /// type. Only elaboration makes those.
    fn binds_a_dictionary(&self, info: &TypeInfo) -> bool {
        // What it binds, by the same reading `parameter_type` uses: a synthesized
        // lambda is not always annotated with its own arrow type.
        let parameter = match &info.inferred_type {
            Type::Arrow { domain, .. } => domain,
            whole => whole,
        };
        self.is_dictionary(parameter)
    }

    /// The name a cursor could be on, for a global the tree resolved to. Most names
    /// are their own answer; the ones elaboration makes up carry a `$`, which no
    /// source name may:
    ///
    /// - `Renders$render` is the accessor generated for a signature's method, and it
    ///   stands exactly where `render` is *written*, so it answers as that method.
    /// - anything else -- a witness's lifted method (`<witness>$<method>`), a
    ///   supersignature field (`$super$…`) -- belongs to no written name at all.
    fn written_name(&self, name: &QualifiedName) -> Option<(QualifiedName, Option<QualifiedName>)> {
        let Some((owner, member)) = name.member.as_str().split_once('$') else {
            return Some((name.clone(), None));
        };

        let owner = QualifiedName::new(name.module.clone(), owner);
        (self.signature_types.contains(&owner) && !member.contains('$'))
            .then(|| (field_of(&owner, member), Some(owner)))
    }

    /// The signature a term would have been given, read off what it elaborated to.
    /// The dictionary parameters elaboration prepended are the constraints it was
    /// written with -- peel them back off and they are premises again.
    pub fn inferred_signature(&self, ty: &Type) -> String {
        let mut premises = Vec::new();
        let mut body = ty;
        while let Type::Arrow {
            domain, codomain, ..
        } = body
        {
            if !self.is_dictionary(domain) {
                break;
            }
            premises.push(domain.as_ref());
            body = codomain;
        }

        render::constrained(&premises, body)
    }

    /// Whether a type is a `signature`'s -- which makes any value of it a dictionary.
    /// Dictionaries are not reachable from source: elaboration abstracts them, passes
    /// them and projects them, and every node it builds to do so borrows the position
    /// of whatever it was inserted around. So they are indexed nowhere, and a cursor
    /// on that position finds what the author actually wrote there.
    ///
    /// (A signature's type can be *named* in a signature -- `f :: Display α -> Text`
    /// -- but that is what `|-` is for, and nobody writes it.)
    fn is_dictionary(&self, ty: &Type) -> bool {
        head_constructor(ty).is_some_and(|head| self.signature_types.contains(head))
    }

    /// A pattern's binders, left to right, as the namer pushes them. Unlike a
    /// lambda's parameter, these *do* carry their own position.
    fn bind_pattern(&mut self, pattern: &Pattern<TypeInfo, Identifier>, scope: &mut Vec<Place>) {
        match pattern {
            Pattern::Bind(info, _) => {
                let place = place_of(
                    info.parse_info.file,
                    info.parse_info.location.row,
                    info.parse_info.location.column,
                );
                scope.push(place.clone().unwrap_or_else(|| unplaced()));
                if let Some(place) = place {
                    self.occurrences
                        .entry(place.clone())
                        .or_insert(Occurrence::of(info, None));
                    self.locals.insert(place.clone(), place);
                }
            }
            // A constructor written in a pattern is a use of it, exactly as one
            // written in an expression is. The pattern is annotated at the
            // constructor's own name -- and an inline pattern (`λ(Make_Id id). e`)
            // desugars to a `deconstruct`, so both spellings arrive here.
            Pattern::Coproduct(info, constructor) => {
                if let (Some(place), Identifier::Free(name)) = (
                    place_of(
                        info.parse_info.file,
                        info.parse_info.location.row,
                        info.parse_info.location.column,
                    ),
                    &constructor.constructor,
                ) {
                    self.uses
                        .entry((**name).clone())
                        .or_default()
                        .push(place.clone());
                    self.occurrences.entry(place).or_insert(Occurrence {
                        instantiated: false,
                        ..Occurrence::of(info, Some((**name).clone()))
                    });
                }

                constructor
                    .arguments
                    .iter()
                    .for_each(|argument| self.bind_pattern(argument, scope));
            }
            Pattern::Tuple(_, tuple) => tuple
                .elements
                .iter()
                .for_each(|element| self.bind_pattern(element, scope)),
            // `deconstruct box into { Width: w } -> ...`: the label names the same
            // field a literal writes and a projection reads.
            Pattern::Struct(info, structure) => {
                let record = head_constructor(&info.inferred_type);
                for (label, name, field) in &structure.fields {
                    if let Some(place) = place_of(
                        label.parse_info.file,
                        label.parse_info.location.row,
                        label.parse_info.location.column,
                    ) {
                        let target = record.map(|record| field_of(record, name.as_str()));
                        if let Some(target) = &target {
                            self.uses
                                .entry(target.clone())
                                .or_default()
                                .push(place.clone());
                        }
                        self.occurrences
                            .entry(place)
                            .or_insert(Occurrence::of(label, target));
                    }
                    self.bind_pattern(field, scope);
                }
            }
            Pattern::Literally(..) => {}
        }
    }

    fn note_binder(&mut self, place: Place, type_of: String, structure: Option<QualifiedName>) {
        self.binders
            .entry((place.file, place.row))
            .or_default()
            .push(Binder {
                column: place.column,
                type_of,
                structure,
            });
    }

    /// The fields of a record type, with what each one is -- for completing after a
    /// dot, where only that record's fields can follow.
    pub fn fields_of(&self, record: &QualifiedName) -> Vec<(String, String)> {
        self.record_fields
            .get(record)
            .map(|fields| {
                fields
                    .iter()
                    .map(|field| {
                        let name = field_of(record, field);
                        let type_of = self.signature(&name).unwrap_or_default().to_owned();
                        (field.clone(), type_of)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// What a cursor can see that is not a global: the binders standing above it in
    /// the same file, nearest first. Scope is not tracked, so this is every binder
    /// earlier in the file -- which is what a completion list wants to *offer*, not
    /// what a checker would accept.
    pub fn locals_above(&self, file: &Path, row: u32) -> Vec<(u32, u32, &str)> {
        let mut binders = self.binders_in(file, 1..row + 1);
        binders.reverse();
        binders
    }

    /// A local binding whose definition is still completely polymorphic can be
    /// made concrete by its uses. `let step = ??? in fold_left step ...`, for
    /// example, gives the hole no type of its own beyond `∀α. α`, while the use of
    /// `step` is instantiated to the exact accumulator function type.
    ///
    /// Return that type only when the nearest binder earlier on this line has one
    /// distinct, fully settled instantiation. Several different instantiations mean
    /// the binding is genuinely polymorphic and must remain so.
    pub fn sole_local_instantiation(&self, file: &Path, row: u32, column: u32) -> Option<Type> {
        let binder = self
            .binders
            .get(&(file.to_path_buf(), row))?
            .iter()
            .filter(|binder| binder.column <= column)
            .max_by_key(|binder| binder.column)?;
        let binder = Place {
            file: file.to_path_buf(),
            row,
            column: binder.column,
        };

        self.sole_local_instantiation_of(&binder)
    }

    fn sole_local_instantiation_of(&self, binder: &Place) -> Option<Type> {
        let mut types = self
            .locals
            .iter()
            .filter(|(use_site, bound_by)| *use_site != binder && *bound_by == binder)
            .filter_map(|(use_site, _)| self.occurrences.get(use_site))
            .filter(|occurrence| occurrence.instantiated)
            .filter_map(|occurrence| occurrence.inferred.clone())
            .collect::<Vec<_>>();
        types.sort();
        types.dedup();
        (types.len() == 1).then(|| types.remove(0))
    }

    /// The concrete record or coproduct type of a locally bound function
    /// parameter, recovered from that function's sole settled instantiation.
    pub fn contextual_parameter_structure(&self, parameter: &Place) -> Option<QualifiedName> {
        let (function, wanted) = self.contextual_parameters.get(parameter)?;
        let function_type = self.sole_local_instantiation_of(function)?;
        let mut remaining = &function_type;
        for argument in 0..=*wanted {
            let Type::Arrow {
                domain, codomain, ..
            } = remaining
            else {
                return None;
            };
            if argument == *wanted {
                return head_constructor(domain).cloned();
            }
            remaining = codomain;
        }
        None
    }

    /// Say what this index was built from, so a later question can tell whether it
    /// is still about the file being asked about.
    pub fn built_from(&mut self, buffers: &HashMap<PathBuf, String>) {
        self.built_from = buffers
            .iter()
            .map(|(path, text)| (path.clone(), digest(text)))
            .collect();
    }

    /// Whether this index was built from exactly `text`. The callers use this only
    /// for an open buffer; absence therefore means the file has never completed a
    /// successful check, rather than that its contents came from disk.
    pub fn describes(&self, file: &Path, text: &str) -> bool {
        self.built_from
            .get(file)
            .is_some_and(|built| *built == digest(text))
    }

    /// How a value of this type is taken apart, if it can be.
    pub fn matchable(&self, name: &QualifiedName) -> Option<&Matchable> {
        self.matchable.get(name)
    }

    pub fn matchable_expression(&self, occurrence: &Occurrence) -> Option<&Matchable> {
        match occurrence.inferred.as_ref() {
            Some(Type::Base(BaseType::Char)) => Some(&Matchable::Literal("'a'")),
            _ => self.matchable(occurrence.structure.as_ref()?),
        }
    }

    /// The declarations that mention `name`, and where each mention is.
    pub fn callers(&self, name: &QualifiedName) -> &[(QualifiedName, Place)] {
        self.callers.get(name).map_or(&[], Vec::as_slice)
    }

    /// What `name`'s own body mentions, and where.
    pub fn callees(&self, name: &QualifiedName) -> Vec<(QualifiedName, Place)> {
        let mut callees = self
            .callers
            .iter()
            .flat_map(|(callee, callers)| {
                callers
                    .iter()
                    .filter(|(caller, _)| caller == name)
                    .map(move |(_, place)| (callee.clone(), place.clone()))
            })
            .collect::<Vec<_>>();
        callees.sort();
        callees.dedup();
        callees
    }

    /// The modules that declare `name`, for a name this file cannot see.
    pub fn declaring_modules(&self, name: &str) -> &[IdentifierPath] {
        self.declaring_modules.get(name).map_or(&[], Vec::as_slice)
    }

    /// Whether a term was declared with a signature of its own.
    pub fn has_signature(&self, name: &QualifiedName) -> bool {
        self.signatures.contains_key(name)
    }

    /// What each name in a file *is*, for highlighting that knows more than the
    /// shape of the word: a type, a constructor, a field, a global, or something
    /// bound locally.
    pub fn kinds_in(&self, file: &Path) -> Vec<(Place, Kind)> {
        let mut kinds = self
            .occurrences
            .iter()
            .filter(|(place, _)| place.file == file)
            .map(|(place, occurrence)| {
                let kind = match &occurrence.target {
                    _ if occurrence.sort == Sort::TypeName => Kind::Type,
                    Some(target) if self.constructor_terms.contains(target) => Kind::Constructor,
                    Some(target) if self.fields.contains(target) => Kind::Field,
                    Some(..) => Kind::Global,
                    None => Kind::Local,
                };
                (place.clone(), kind)
            })
            .collect::<Vec<_>>();

        // Binders are not occurrences, and they are the other half of what a reader
        // wants coloured differently from the globals around them.
        kinds.extend(
            self.binders
                .iter()
                .filter(|((it, _), _)| it == file)
                .flat_map(|((file, row), binders)| {
                    binders.iter().map(move |binder| {
                        (
                            Place {
                                file: file.clone(),
                                row: *row,
                                column: binder.column,
                            },
                            Kind::Local,
                        )
                    })
                }),
        );

        kinds.sort_by(|(left, _), (right, _)| left.cmp(right));
        kinds.dedup_by(|(left, _), (right, _)| left == right);
        kinds
    }

    /// Every binder in a file, by row: where it stands and what it binds. This is
    /// what an inlay hint is -- the type the author did not have to write.
    pub fn binders_in(&self, file: &Path, rows: std::ops::Range<u32>) -> Vec<(u32, u32, &str)> {
        let mut found = rows
            .filter_map(|row| {
                self.binders
                    .get(&(file.to_path_buf(), row))
                    .map(|it| (row, it))
            })
            .flat_map(|(row, binders)| {
                binders
                    .iter()
                    .map(move |binder| (row, binder.column, binder.type_of.as_str()))
            })
            .collect::<Vec<_>>();
        found.sort_by_key(|(row, column, _)| (*row, *column));
        found
    }

    /// The type bound by a binder standing at `column` or earlier on this row, when
    /// the text between the two is only the keyword that introduces it. A cursor on
    /// `self` in `λself.` is on a name the tree records no position for; the `λ`
    /// beside it is the only handle there is.
    pub fn binder_before(
        &self,
        file: &Path,
        row: u32,
        column: u32,
        line: &str,
    ) -> Option<(&str, Option<&QualifiedName>, Place)> {
        let characters = line.chars().collect::<Vec<_>>();

        self.binders
            .get(&(file.to_path_buf(), row))?
            .iter()
            .filter(|binder| binder.column <= column)
            .max_by_key(|binder| binder.column)
            .filter(|binder| {
                let at = binder.column;
                let between = characters
                    .get(at as usize - 1..column as usize - 1)
                    .map(|between| between.iter().collect::<String>())
                    .unwrap_or_default();
                // Empty when the binder's own position *is* the name's -- which is
                // where a lambda's is -- and the keyword when it is the token that
                // introduces it, as a `let`'s is.
                matches!(
                    between.trim(),
                    "" | "λ" | "lambda" | "let" | "let*" | "let+"
                )
            })
            .map(|binder| {
                let place = Place {
                    file: file.to_path_buf(),
                    row,
                    column: binder.column,
                };
                (binder.type_of.as_str(), binder.structure.as_ref(), place)
            })
    }

    /// Where the binder of the local at `place` is.
    pub fn local(&self, place: &Place) -> Option<&Place> {
        self.locals.get(place)
    }

    pub fn local_binding(&self, binder: &Place) -> Option<&LocalBinding> {
        self.local_bindings.get(binder)
    }

    pub fn local_uses(&self, binder: &Place) -> Vec<Place> {
        let mut uses = self
            .locals
            .iter()
            .filter(|(place, bound_by)| *place != binder && *bound_by == binder)
            .map(|(place, _)| place.clone())
            .collect::<Vec<_>>();
        uses.sort();
        uses.dedup();
        uses
    }

    pub fn at(&self, place: &Place) -> Option<&Occurrence> {
        self.occurrences.get(place)
    }

    /// The symbol declared at `place`, for a cursor sitting on a definition rather
    /// than on a use of one.
    pub fn declared_name(&self, place: &Place) -> Option<QualifiedName> {
        self.definitions
            .iter()
            .find_map(|(name, at)| (at == place).then(|| name.clone()))
    }

    pub fn definition(&self, name: &QualifiedName) -> Option<&Place> {
        self.definitions.get(name)
    }

    /// Where a module's contents begin.
    pub fn module(&self, path: &IdentifierPath) -> Option<&Place> {
        self.modules.get(path)
    }

    pub fn uses(&self, name: &QualifiedName) -> &[Place] {
        self.uses.get(name).map_or(&[], Vec::as_slice)
    }

    pub fn declarations(&self, file: &Path) -> &[(String, Place)] {
        self.declarations.get(file).map_or(&[], Vec::as_slice)
    }

    /// Every name a program can refer to, with its type. Not scope-aware: a name
    /// from a module this file never opened is still offered, which is wrong in
    /// principle and useful in practice until scopes are threaded through.
    /// The declaration to show *under* a value of this type -- nothing for a builtin,
    /// whose card only repeats its name, and nothing where the structure is hidden,
    /// which the line above has already said.
    pub fn visible_structure(&self, name: &QualifiedName, viewer: &Path) -> Option<&str> {
        let card = self.type_declarations.get(name)?;
        if !card.structural {
            return None;
        }
        match self.type_declaration(name, viewer)? {
            shown if shown == card.written => Some(shown),
            _sealed => None,
        }
    }

    /// How a type was declared, as read from `viewer`. An `opaque` type keeps its
    /// structure to the module that declared it; everywhere else it answers with its
    /// name alone.
    pub fn type_declaration(&self, name: &QualifiedName, viewer: &Path) -> Option<&str> {
        let card = self.type_declarations.get(name)?;
        let Some((visible_from, sealed)) = &card.sealed else {
            return Some(&card.written);
        };

        let reader_may_look = self
            .modules_by_file
            .get(viewer)
            .is_some_and(|modules| modules.iter().any(|it| visible_from.is_visible_from(it)));

        Some(if reader_may_look {
            &card.written
        } else {
            sealed
        })
    }

    /// The witnesses of a signature, in source order.
    pub fn implementations(&self, signature: &QualifiedName) -> &[Place] {
        self.implementations
            .get(signature)
            .map_or(&[], Vec::as_slice)
    }

    /// Every place that means the same thing as the one at `place`, in every file: a
    /// global's uses and its declaration, or -- for a local -- every use of the
    /// binder it resolves to, and the binder itself. This is what a rename edits.
    pub fn everywhere(&self, place: &Place, target: Option<&QualifiedName>) -> Vec<Place> {
        let mut places = match target {
            Some(name) => self
                .uses(name)
                .iter()
                .chain(self.definition(name))
                .cloned()
                .collect::<Vec<_>>(),

            None => {
                let Some(binder) = self.local(place) else {
                    return vec![place.clone()];
                };
                let mut places = self
                    .locals
                    .iter()
                    .filter(|(_, bound_by)| *bound_by == binder)
                    .map(|(use_site, _)| use_site.clone())
                    .collect::<Vec<_>>();
                places.push(binder.clone());
                places
            }
        };

        places.sort();
        places.dedup();
        places
    }

    /// The same, kept to one file: what an editor highlights while the cursor sits
    /// on a name.
    pub fn occurrences_of(&self, place: &Place, target: Option<&QualifiedName>) -> Vec<Place> {
        self.everywhere(place, target)
            .into_iter()
            .filter(|it| it.file == place.file)
            .collect()
    }

    /// Every node containing this position with what it is, narrowest first: the
    /// expressions a cursor is inside of, from the smallest out.
    pub fn enclosing_nodes(
        &self,
        file: &Path,
        row: u32,
        column: u32,
    ) -> Vec<(ParseInfo, &Occurrence)> {
        let at = SourceLocation { row, column };
        let mut found = self
            .nodes
            .get(file)
            .map(|nodes| {
                nodes
                    .iter()
                    .filter(|(span, _)| span.contains(at))
                    .map(|(span, occurrence)| (*span, occurrence))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        found.sort_by_key(|(span, _)| span.width());
        found
    }

    /// Every node containing this position, narrowest first: what a selection grows
    /// through when it is expanded.
    pub fn enclosing(&self, file: &Path, row: u32, column: u32) -> Vec<ParseInfo> {
        let at = SourceLocation { row, column };
        let mut spans = self
            .nodes
            .get(file)
            .map(|nodes| {
                nodes
                    .iter()
                    .map(|(span, _)| *span)
                    .filter(|span| span.contains(at))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        spans.sort_by_key(ParseInfo::width);
        spans.dedup_by_key(|span| (span.location, span.end));
        spans
    }

    /// Every declaration in the program, for a search across the workspace.
    pub fn everything_declared(&self) -> impl Iterator<Item = (&str, &Place)> {
        self.declarations
            .values()
            .flatten()
            .map(|(name, place)| (name.as_str(), place))
    }

    /// The signature a name was declared with, if it was declared with one.
    pub fn signature(&self, name: &QualifiedName) -> Option<&str> {
        self.signatures.get(name).map(String::as_str)
    }

    /// What each of `name`'s declared type parameters became at this use of it.
    /// Empty for a name with no signature of its own, or none that mentions a
    /// parameter, or a use that did not settle them.
    pub fn instantiations(
        &self,
        name: &QualifiedName,
        occurrence: &Occurrence,
    ) -> Vec<(String, String)> {
        let (Some(declared), Some(inferred)) =
            (self.declared_types.get(name), occurrence.inferred.as_ref())
        else {
            return Vec::new();
        };

        render::instantiations(declared, inferred)
    }

    pub fn names(&self) -> &[(String, String)] {
        &self.names
    }

    /// The members of every module whose path *ends* in `written`.
    ///
    /// A program writes `Console.` for what is really `Root.Stdlib.Console`: the
    /// prefix it opened is not the prefix the compiler knows the module by. Matching
    /// on the tail is what makes the written form find it, and merging every match
    /// is right for the same reason completing a bare name offers every module's --
    /// the editor is offering what could be meant, not deciding what is.
    pub fn module_members(&self, written: &[String]) -> Vec<(String, Kind, String)> {
        if written.is_empty() {
            return Vec::new();
        }

        let mut found = self
            .members
            .iter()
            .filter(|(path, _)| ends_with_segments(path, written))
            .flat_map(|(_, members)| members.iter().cloned())
            .collect::<Vec<_>>();

        found.sort_by(|left, right| left.0.cmp(&right.0));
        found.dedup_by(|left, right| left.0 == right.0);
        found
    }
}

/// Match module paths and render the signatures that are available before
/// type checking. An inferred type is only available in a typed index.
pub fn declared_module_members(
    symbols: &phase::SymbolTable<Parsed>,
    written: &[String],
) -> Vec<(String, Kind, String)> {
    let mut found = symbols
        .module_members
        .iter()
        .filter(|(module, _)| ends_with_segments(module, written))
        .flat_map(|(module, members)| public_module_members(symbols, module, members))
        .map(|(name, kind)| {
            let detail = match symbols.symbols.get(&name) {
                Some(Symbol::Term(term)) => term
                    .type_signature
                    .as_ref()
                    .map(render::signature)
                    .unwrap_or_default(),
                _ => String::new(),
            };
            (name.name().member.as_str().to_owned(), kind, detail)
        })
        .collect::<Vec<_>>();
    found.sort_by(|left, right| left.0.cmp(&right.0));
    found.dedup_by(|left, right| left.0 == right.0);
    found
}

fn public_module_members<'a, A, G, L>(
    symbols: &'a SymbolTable<A, G, L>,
    module: &'a IdentifierPath,
    members: &'a [ModuleMember],
) -> impl Iterator<Item = (SymbolName, Kind)> + 'a {
    members.iter().filter_map(move |member| {
        let (name, kind) = match member {
            ModuleMember::Term(name) => (name, Kind::Global),
            ModuleMember::Type(name) => (name, Kind::Type),
        };
        let qualified = QualifiedName {
            module: module.clone(),
            member: name.clone(),
        };
        if name.as_str().starts_with('$') || symbols.witnesses.contains(&qualified) {
            return None;
        }
        let symbol = match kind {
            Kind::Type => SymbolName::Type(qualified),
            _ => SymbolName::Term(qualified),
        };
        if matches!(
            symbols.member_visibility.get(&symbol),
            Some(Access::Within(_))
        ) {
            return None;
        }
        Some((symbol, kind))
    })
}

/// Whether `path`'s last segments are exactly `written` -- how a module named by a
/// suffix of its full path (`Console` for `Root.Stdlib.Console`) is recognised.
fn ends_with_segments(path: &IdentifierPath, written: &[String]) -> bool {
    let mut segments = std::iter::once(&path.head).chain(path.tail.iter());
    let taken = segments.by_ref().count();
    if taken < written.len() {
        return false;
    }

    let path = std::iter::once(&path.head)
        .chain(path.tail.iter())
        .skip(taken - written.len());
    path.zip(written).all(|(segment, want)| segment == want)
}

/// Fields the typer splices into a witness's dictionary for its supersignatures.
/// They are not written anywhere, so they are not navigable.
const SUPER_FIELD_PREFIX: &str = "$super$";

fn type_of(info: &TypeInfo) -> String {
    render::monotype(&info.inferred_type)
}

/// A field's name, qualified by the record that declares it, so that two records
/// may both have a `Name`.
fn field_of(record: &QualifiedName, field: &str) -> QualifiedName {
    QualifiedName::new(
        IdentifierPath::new(record.member.as_str()).in_module(&record.module),
        field,
    )
}

/// The type constructor at the head of an application: `Perhaps Item` is `Perhaps`.
/// What to call each thing a constructor's pattern binds. A name says more than a
/// letter -- `Doing_Battle battle` is how this language writes it -- so each argument
/// is named after its own type, and the ones that would collide are numbered.
fn binder_names(signature: &[TypeExpression<ParseInfo, QualifiedName>]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for argument in signature {
        let suggestion = written_head(argument)
            .map(|head| head.member.as_str().to_lowercase())
            .unwrap_or_else(|| "x".to_owned());

        let taken = names.iter().filter(|name| **name == suggestion).count();
        names.push(match taken {
            0 => suggestion,
            n => format!("{suggestion}{}", n + 1),
        });
    }
    names
}

/// The type a written type expression names: `Perhaps Item_Instance` is a
/// `Perhaps`.
fn written_head(expression: &TypeExpression<ParseInfo, QualifiedName>) -> Option<&QualifiedName> {
    match expression {
        TypeExpression::Constructor(_, name) => Some(name),
        TypeExpression::Apply(_, ApplyTypeExpr { function, .. }) => written_head(function),
        TypeExpression::ConfinementAscription(_, inner, _) => written_head(inner),
        _ => None,
    }
}

fn head_constructor(ty: &Type) -> Option<&QualifiedName> {
    match ty {
        Type::Constructor(name) => Some(name),
        Type::Apply { constructor, .. } => head_constructor(constructor),
        _ => None,
    }
}

/// What a lambda binds: the domain of its own type.
fn parameter_type(info: &TypeInfo) -> String {
    render::domain(&info.inferred_type)
}

fn digest(text: &str) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

/// A stand-in for a binder whose position is unknown, so that the levels of the
/// binders around it still line up. It matches no cursor.
fn unplaced() -> Place {
    Place {
        file: PathBuf::new(),
        row: 0,
        column: 0,
    }
}

fn place_of(file: source_map::FileId, row: u32, column: u32) -> Option<Place> {
    Some(Place {
        file: source_map::path_of(file)?,
        row,
        column,
    })
}
