//! Preparing and elaborating the declarations of a compilation unit.

use std::{collections::BTreeMap, marker::PhantomData, rc::Rc};

use tracing::instrument;

use crate::{
    ast::{
        self, Apply, Confinement, ConstraintExpression, Kind, Lambda, ProductElement, Projection,
        SelfReferential, TypeAscription, TypeExpression,
        constraints::{Witness, WitnessEnvironment},
        namer::{
            self, DependencyMatrix, FieldSymbol, Identifier, Named, QualifiedName, Symbol,
            SymbolName, TermSymbol, TypeDefinition, TypeSymbol,
        },
    },
    compiler::{Located, LocatedError},
    hash::{HashMap, HashSet},
    lexer::SourceLocation,
    parser::{self, ParseInfo},
    phase::{self, Phase},
    source_map::{self, FileId},
};

use super::{
    Constrained, Constraint, ConstraintSet, Elaborating, Substitutions, SymbolTable, Type,
    TypeConstructor, TypeError, TypeErrors, TypeInfo, TypeScheme, TypeStructure, Typed, Types,
    Typing, TypingContext, UntypedExpr, elaborate_term_constraints, is_super_field,
    memory_layout_class, memory_layout_requires_parameter, super_field_name, super_projection_path,
};

/// What one elaboration leaves behind that a later one can start from: the type it
/// inferred for each free term, the terms it finished elaborating, and a digest of
/// the source text each declaration was elaborated from.
///
/// A compiler run has no use for this -- it elaborates once and exits. A language
/// server does: it re-checks the same program after every keystroke, and almost
/// none of it changed. The digests are what makes that decidable per declaration:
/// see `reusable_symbols`.
#[derive(Clone, Debug, Default)]
pub struct Elaborated {
    terms: HashMap<QualifiedName, TypeScheme>,
    symbols: ElaboratedSymbols,
    digests: HashMap<SymbolName, u64>,
}

impl Elaborated {
    pub fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }

    /// How many terms are carried over -- the number of `type term:` entries a
    /// warm elaboration does not have to pay for again.
    pub fn len(&self) -> usize {
        self.symbols.len()
    }
}

impl phase::ConstraintExpression<Named> {
    fn from_signature_type_constructor(
        annotation: <Named as Phase>::Annotation,
        type_constructor: &TypeConstructor,
    ) -> ConstraintExpression<<Named as Phase>::Annotation, QualifiedName> {
        ConstraintExpression {
            annotation,
            class: type_constructor.definition().name.clone(),
            parameters: type_constructor
                .definition()
                .defining_symbol
                .type_parameters()
                .iter()
                .map(|tv| TypeExpression::Parameter(annotation, tv.name.clone()))
                .collect(),
        }
    }
}

/// How a term's body refers to its own (global) name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelfReference {
    /// The body never names itself.
    None,
    /// Every self-reference sits under a lambda, so the value's own global slot
    /// is only read once that lambda is later invoked -- by which time `startup`
    /// has filled it. Sound value recursion with no backend support required.
    Guarded,
    /// At least one self-reference is evaluated while the binding's own value is
    /// still being computed (e.g. `x := x`, `ones := Cons 1 ones`). A strict
    /// backend would read the still-empty slot, so this must be rejected.
    Unguarded,
}

impl SelfReference {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unguarded, _) | (_, Self::Unguarded) => Self::Unguarded,
            (Self::Guarded, _) | (_, Self::Guarded) => Self::Guarded,
            _ => Self::None,
        }
    }
}

/// Classify how `body` refers to its own name `own`. A self-reference under a
/// lambda is *guarded* (its evaluation is deferred to call time, when the global
/// slot is populated); one evaluated eagerly during the binding's own init is
/// *unguarded*. Self-references carried as a bound De Bruijn (the `RecursiveLambda`
/// path for lambda-valued bindings) are handled elsewhere and never appear as a
/// `Free(own)` here.
fn classify_self_reference(body: &UntypedExpr, own: &QualifiedName) -> SelfReference {
    fn walk(expr: &UntypedExpr, own: &QualifiedName, under_lambda: bool) -> SelfReference {
        match expr {
            UntypedExpr::Variable(_, Identifier::Free(name)) if name.as_ref() == own => {
                if under_lambda {
                    SelfReference::Guarded
                } else {
                    SelfReference::Unguarded
                }
            }
            UntypedExpr::Lambda(_, Lambda { body, .. }) => walk(body, own, true),
            UntypedExpr::RecursiveLambda(_, SelfReferential { lambda, .. }) => {
                walk(&lambda.body, own, true)
            }
            other => crate::simplify::children(other)
                .into_iter()
                .fold(SelfReference::None, |acc, child| {
                    acc.join(walk(&**child, own, under_lambda))
                }),
        }
    }
    walk(body, own, false)
}

impl phase::SymbolTable<Named> {
    pub fn elaborate_compilation_unit(self) -> Elaborating<phase::SymbolTable<Types>> {
        self.elaborate_compilation_unit_reusing(&Elaborated::default())
            .map(|(symbols, _)| symbols)
    }

    /// Elaborate, starting from what `warm` already worked out, and hand back what
    /// the next elaboration could start from in turn.
    ///
    /// What is worth carrying is decided per declaration, by comparing the source
    /// text each symbol was elaborated from against what is there now -- see
    /// `reusable_symbols`. A compiler run passes an empty `warm` and carries
    /// nothing; an editor passes the last check's result and carries everything the
    /// programmer did not touch, which after a keystroke is nearly all of it.
    pub fn elaborate_compilation_unit_reusing(
        mut self,
        warm: &Elaborated,
    ) -> Elaborating<(phase::SymbolTable<Types>, Elaborated)> {
        let mut elaboration = self.prepare_elaboration(warm)?;
        crate::profile::time("type checker: elaborate terms", || -> Elaborating<()> {
            let InferredDeclarations {
                bodies,
                selectors,
                witnesses,
                failures,
                ..
            } = self.infer_declarations(&mut elaboration, Self::type_term)?;
            if !failures.is_empty() {
                return Err(term_errors(failures));
            }

            let terms = terms_for_discharge(bodies, selectors);
            let _discharge = crate::profile::span("type checker: discharge constraints");
            for (symbol, term) in terms {
                elaboration.discharge_term(symbol, term, &witnesses)?;
            }
            Ok(())
        })?;

        let symbols = self.finish_elaboration(elaboration.symbols);
        let reusable = snapshot_elaboration(&symbols, &elaboration.ctx, elaboration.digests);
        Ok((symbols, reusable))
    }

    pub(super) fn prepare_elaboration(&mut self, warm: &Elaborated) -> Elaborating<Elaboration> {
        crate::profile::time("type checker: check signature cycles", || {
            self.check_supersignature_acyclicity()
        })?;
        crate::profile::time("type checker: check alias cycles", || {
            self.check_type_alias_acyclicity()
        })?;

        let mut ctx =
            crate::profile::time("type checker: elaborate types", || self.elaborate_types())?;

        crate::profile::time("type checker: elaborate foreign terms", || {
            self.elaborate_foreign_terms(&mut ctx)
        })?;

        // Gives rise to signature method placeholders -- term typer needs this
        let selector_names = crate::profile::time("type checker: elaborate constraints", || {
            self.elaborate_constraints(&mut ctx)
        })?;

        // Everything `warm` already knows that this program still says. A term whose
        // type is already in the context is skipped by `type_terms`, and its
        // elaborated body is seeded below.
        let digests = crate::profile::time("type checker: declaration digests", || {
            self.declaration_digests()
        });
        let carried = crate::profile::time("type checker: carry over", || {
            self.carry_over(warm, &digests)
        });
        for (name, scheme) in &carried.terms {
            if ctx.terms.lookup_free(name).is_none() {
                ctx.bind_free_term(name.clone(), scheme.clone());
            }
        }

        let mut symbols = carried.symbols;
        symbols.reserve(self.symbols.len());
        Ok(Elaboration {
            ctx,
            symbols,
            digests,
            selector_names: selector_names.into_iter().collect(),
        })
    }

    pub(super) fn finish_elaboration(self, symbols: ElaboratedSymbols) -> SymbolTable {
        // Stamped before the snapshot rather than after the check, so that a symbol
        // carried into a later elaboration arrives already stamped and that check
        // does not rebuild its tree to say the same thing again.
        crate::profile::time("type checker: stamp enclosing terms", || {
            SymbolTable {
                declaration_sites: self.declaration_sites,
                module_members: self.module_members,
                member_modules: self.member_modules,
                symbols,
                base_imports: self.base_imports,
                module_imports: self.module_imports,
                scope_roots: self.scope_roots,
                foreign_terms: self.foreign_terms,
                signatures: self.signatures,
                witnesses: self.witnesses,
                constructor_opacity: self.constructor_opacity,
                member_visibility: self.member_visibility,
            }
            .stamp_enclosing_terms()
        })
    }

    /// A digest of the source text every declaration was written as.
    ///
    /// The declarations of a file partition it: each one owns the text from where
    /// it starts to where the next one starts, and whatever comes before the first
    /// -- the `use` lines, and the layout they sit in -- is folded into all of
    /// them, because it decides what the names in any of them mean. So every
    /// character of a file belongs to exactly one declaration's digest, and an edit
    /// anywhere changes at least one of them.
    ///
    /// A declaration the map cannot place -- one the compiler synthesised, with no
    /// file of its own -- gets no digest. Such a symbol is carried by the module it
    /// belongs to instead; see `reusable_symbols`.
    fn declaration_digests(&self) -> HashMap<SymbolName, u64> {
        use std::hash::{Hash, Hasher};

        let mut by_file: HashMap<FileId, Vec<(&SymbolName, SourceLocation)>> = HashMap::default();
        for (name, at) in &self.declaration_sites {
            if at.file != FileId::UNKNOWN {
                by_file
                    .entry(at.file)
                    .or_default()
                    .push((name, at.location));
            }
        }

        let mut digests = HashMap::default();
        for (file, mut sites) in by_file {
            sites.sort_by_key(|(_, at)| (at.row, at.column));
            let first = sites.first().map(|(_, at)| *at);
            let preamble =
                source_map::digest_between(file, SourceLocation { row: 1, column: 1 }, first);

            for (index, (name, from)) in sites.iter().enumerate() {
                let to = sites.get(index + 1).map(|(_, at)| *at);
                let (Some(preamble), Some(text)) =
                    (preamble, source_map::digest_between(file, *from, to))
                else {
                    continue;
                };
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                preamble.hash(&mut hasher);
                text.hash(&mut hasher);
                digests.insert((*name).clone(), hasher.finish());
            }
        }

        digests
    }

    /// Which of `warm`'s symbols this check may take over instead of elaborating.
    ///
    /// A symbol survives three questions. Is its own text unchanged? Is everything
    /// it depends on unchanged -- transitively, because a type flows along the
    /// dependency graph? And is the program still made of the same declarations
    /// answering to the same names?
    ///
    /// The last one is coarse on purpose. Adding a declaration can change what a
    /// name in an untouched declaration *means*: resolution takes the first match
    /// in a search order, so a new name in a visible module silently wins. Rather
    /// than work out who could see it, a check that finds the set of declared names
    /// changed reuses nothing. That is the cost of adding, removing or renaming a
    /// declaration -- one full check -- and it is not what editing costs.
    ///
    /// Instance selection is global in the same way: a new `witness` changes what
    /// an untouched term elaborates to, and a `signature` changes every witness of
    /// it. Until that is understood well enough to bound, any change to one of
    /// those, or to any type declaration, also reuses nothing.
    fn reusable_symbols(
        &self,
        warm: &Elaborated,
        digests: &HashMap<SymbolName, u64>,
    ) -> HashSet<SymbolName> {
        // The same declarations, by name?
        if digests.len() != warm.digests.len()
            || digests.keys().any(|name| !warm.digests.contains_key(name))
        {
            return HashSet::default();
        }

        let changed = digests
            .iter()
            .filter(|(name, digest)| warm.digests.get(*name) != Some(*digest))
            .map(|(name, _)| name)
            .collect::<Vec<_>>();

        // A type, a signature or a witness: elaboration of everything else can turn
        // on it, so there is nothing to be careful about here that is worth being
        // clever about.
        if changed.iter().any(|name| {
            matches!(name, SymbolName::Type(..))
                || self.witnesses.contains(name.name())
                || self.signatures.contains(name.name())
        }) {
            return HashSet::default();
        }

        // Whatever changed, plus everything that reads it, however far away.
        let stale = with_dependents(&self.dependency_matrix(), changed.into_iter().cloned());

        // A module holding a stale declaration also holds whatever the compiler
        // synthesised from it -- a signature's selectors, a witness's dictionary --
        // and those have no text of their own to compare.
        let unsettled = stale
            .iter()
            .map(|name| name.name().module.clone())
            .collect::<HashSet<_>>();

        warm.symbols
            .keys()
            .filter(|name| {
                if digests.contains_key(*name) {
                    !stale.contains(*name)
                } else {
                    !unsettled.contains(&name.name().module)
                }
            })
            .cloned()
            .collect()
    }

    /// The part of a previous elaboration that still applies here.
    fn carry_over(&self, warm: &Elaborated, digests: &HashMap<SymbolName, u64>) -> Elaborated {
        if warm.is_empty() {
            return Elaborated::default();
        }
        let reusable = self.reusable_symbols(warm, digests);

        Elaborated {
            terms: warm
                .terms
                .iter()
                .filter(|(name, _)| reusable.contains(&SymbolName::Term((*name).clone())))
                .map(|(name, scheme)| (name.clone(), scheme.clone()))
                .collect(),
            symbols: warm
                .symbols
                .iter()
                .filter(|(name, _)| reusable.contains(*name))
                .map(|(name, symbol)| (name.clone(), symbol.clone()))
                .collect(),
            digests: HashMap::default(),
        }
    }

    /// The direct supersignatures of `sig` — the class names of its `|-` context,
    /// read off the signature's vtable record symbol. Empty for non-signatures.
    fn direct_supersignatures(&self, sig: &QualifiedName) -> Vec<QualifiedName> {
        if let Some(Symbol::Type(TypeSymbol {
            definition: TypeDefinition::Signature(signature),
            ..
        })) = self.symbols.get(&SymbolName::Type(sig.clone()))
        {
            signature
                .supersignatures
                .iter()
                .map(|c| c.class.clone())
                .collect()
        } else {
            Vec::new()
        }
    }

    /// Reject cyclic supersignature declarations (`A requires B`, `B requires A`)
    /// before any elaboration walks the super-edges.
    fn check_supersignature_acyclicity(&self) -> Typing<()> {
        let mut done: HashSet<QualifiedName> = HashSet::default();
        let mut signatures = self.signatures.iter().cloned().collect::<Vec<_>>();
        signatures.sort();
        for sig in &signatures {
            self.detect_super_cycle(sig, &mut Vec::new(), &mut done)?;
        }
        Ok(())
    }

    fn check_type_alias_acyclicity(&self) -> Typing<()> {
        fn visit(
            table: &phase::SymbolTable<Named>,
            name: &QualifiedName,
            path: &mut Vec<QualifiedName>,
            done: &mut HashSet<QualifiedName>,
        ) -> Typing<()> {
            if done.contains(name) {
                return Ok(());
            }
            if let Some(start) = path.iter().position(|candidate| candidate == name) {
                let mut cycle = path[start..].to_vec();
                cycle.push(name.clone());
                return Err(TypeError::CyclicTypeAlias { cycle }.at(ParseInfo::default()));
            }
            let Some(Symbol::Type(TypeSymbol {
                definition: TypeDefinition::Alias(alias),
                ..
            })) = table.symbols.get(&SymbolName::Type(name.clone()))
            else {
                return Ok(());
            };

            path.push(name.clone());
            let mut dependencies = alias
                .body
                .free_variables()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>();
            dependencies.sort();
            for dependency in dependencies {
                visit(table, &dependency, path, done)?;
            }
            path.pop();
            done.insert(name.clone());
            Ok(())
        }

        let mut aliases = self
            .symbols
            .iter()
            .filter_map(|(name, symbol)| {
                matches!(
                    symbol,
                    Symbol::Type(TypeSymbol {
                        definition: TypeDefinition::Alias(_),
                        ..
                    })
                )
                .then(|| name.name().clone())
            })
            .collect::<Vec<_>>();
        aliases.sort();
        let mut done = HashSet::default();
        for alias in aliases {
            visit(self, &alias, &mut Vec::new(), &mut done)?;
        }
        Ok(())
    }

    fn detect_super_cycle(
        &self,
        node: &QualifiedName,
        path: &mut Vec<QualifiedName>,
        done: &mut HashSet<QualifiedName>,
    ) -> Typing<()> {
        if done.contains(node) {
            return Ok(());
        }
        if let Some(start) = path.iter().position(|n| n == node) {
            let mut cycle = path[start..].to_vec();
            cycle.push(node.clone());
            return Err(TypeError::CyclicSupersignature { cycle }.at(ParseInfo::default()));
        }

        path.push(node.clone());
        for sup in self.direct_supersignatures(node) {
            self.detect_super_cycle(&sup, path, done)?;
        }
        path.pop();
        done.insert(node.clone());
        Ok(())
    }

    #[instrument(skip_all)]
    pub(super) fn infer_declarations(
        &self,
        elaboration: &mut Elaboration,
        check_term: TermChecker,
    ) -> Elaborating<InferredDeclarations<'_>> {
        let Elaboration {
            ctx,
            symbols,
            selector_names,
            ..
        } = elaboration;
        let witnesses =
            crate::profile::time("type checker: witnesses", || self.elaborate_witnesses(ctx))?;
        let witness_deps = crate::profile::time("type checker: witness deps", || {
            witnesses.dependency_matrix(&ctx.types)
        })
        .map_err(|e| e.at(ParseInfo::default()))?;

        let dependencies = crate::profile::time("type checker: term deps", || {
            let mut deps = self.dependency_matrix();
            deps.merge(witness_deps.map(SymbolName::Term));
            deps
        });

        let mut failures = Vec::new();
        let bodies = crate::profile::time("type checker: term bodies", || {
            self.type_terms(
                symbols,
                dependencies
                    .in_resolvable_order()
                    .iter()
                    .copied()
                    .filter(|term| !selector_names.contains(*term)),
                ctx,
                &mut failures,
                check_term,
            )
        });

        crate::profile::time("type checker: signature type constructors", || {
            self.elaborate_signature_type_constructors(ctx)
        })?;

        let selectors = crate::profile::time("type checker: selectors", || {
            self.type_terms(
                symbols,
                selector_names.iter(),
                ctx,
                &mut failures,
                check_term,
            )
        });

        Ok(InferredDeclarations {
            bodies,
            selectors,
            dependencies,
            witnesses,
            failures,
        })
    }

    /// Type each term in turn, collecting the ones that fail into `failures` rather
    /// than stopping at the first. Each term is typed against the context, not
    /// against its neighbours' bodies, so one that fails leaves the others typeable --
    /// except the ones that use it, which fail too, and have nothing to report.
    fn type_terms<'a>(
        &self,
        symbols: &mut ElaboratedSymbols,
        evaluation_order: impl Iterator<Item = &'a SymbolName>,
        ctx: &mut TypingContext,
        failures: &mut TermFailures,
        check_term: TermChecker,
    ) -> Vec<TypedDeclaration<'_>> {
        let mut typed_terms = Vec::default();

        for name in evaluation_order {
            // Rewrite in terms of a match instead?
            if let SymbolName::Term(term_name) = &name
                // signature method placeholders are already typed
                && !ctx.terms.free.contains_key(&term_name)
                && let Symbol::Term(symbol) = &self.symbols[&name]
            {
                //                tracing::trace!("@@@ {} := {:?}", symbol.name, symbol.body);
                let label = format!("type term: {}", symbol.name);
                match crate::profile::time_if_slow(label, 10.0, || check_term(self, symbol, ctx)) {
                    Ok(typed) => typed_terms.push((symbol, typed)),
                    Err(failure) => {
                        let is_consequence = matches!(
                            &*failure.error,
                            TypeError::UndefinedName {
                                name: Identifier::Free(missing),
                            } if failures.iter().any(|(failed, _)| {
                                matches!(failed, SymbolName::Term(failed) if *failed == **missing)
                            })
                        );
                        failures.push((name.clone(), (!is_consequence).then_some(failure)));
                    }
                }
            }

            if let SymbolName::Type(..) = name
                && let Symbol::Type(symbol) = &self.symbols[&name]
            {
                symbols.insert(name.clone(), Symbol::Type(symbol.clone()));
            }
        }
        typed_terms
    }

    fn elaborate_witnesses(&self, ctx: &TypingContext) -> Typing<WitnessEnvironment> {
        let mut witnesses = WitnessEnvironment::default();

        // Deterministic order: witnesses are registered (and instantiated with
        // fresh variables) here; HashSet order would make resolution flaky.
        let mut witness_names = self.witnesses.iter().collect::<Vec<_>>();
        witness_names.sort();
        for witness_name in witness_names {
            let Symbol::Term(symbol) = &self.symbols[&SymbolName::Term(witness_name.clone())]
            else {
                panic!("non-term witness")
            };

            witnesses.register(Witness::from_type_signature(
                witness_name.clone(),
                symbol
                    .type_signature
                    .clone()
                    .expect("all witnesses have type signatures"),
                ctx,
            )?);
        }

        Ok(witnesses)
    }

    pub(super) fn infer_type_kinds(&self) -> Typing<HashMap<QualifiedName, Kind>> {
        fn expression_kind(
            table: &phase::SymbolTable<Named>,
            expression: &phase::TypeExpression<Named>,
            parameters: &HashMap<parser::Identifier, Kind>,
            kinds: &HashMap<QualifiedName, Kind>,
        ) -> Typing<Kind> {
            match expression {
                TypeExpression::Constructor(pi, name) => {
                    let Some(Symbol::Type(_)) = table.symbols.get(&SymbolName::Type(name.clone()))
                    else {
                        return Err(TypeError::UndefinedType(name.clone()).at(*pi));
                    };
                    kinds
                        .get(name)
                        .cloned()
                        .ok_or_else(|| TypeError::UndefinedType(name.clone()).at(*pi))
                }
                TypeExpression::Parameter(pi, parameter) => parameters
                    .get(parameter)
                    .cloned()
                    .ok_or_else(|| TypeError::UnquantifiedTypeParameter(parameter.clone()).at(*pi)),
                TypeExpression::Apply(pi, application) => {
                    expression_kind(table, &application.function, parameters, kinds)?
                        .apply(expression_kind(
                            table,
                            &application.argument,
                            parameters,
                            kinds,
                        )?)
                        .map_err(|error| error.at(*pi))
                }
                TypeExpression::ConfinementAscription(pi, body, required) => {
                    let kind = expression_kind(table, body, parameters, kinds)?;
                    let actual = kind.confinement().cloned().ok_or_else(|| {
                        TypeError::ExpectedMonotypeKind { kind: kind.clone() }.at(*pi)
                    })?;
                    let required = Confinement::from(*required);
                    let substitutions = actual.require(required.clone()).ok_or_else(|| {
                        TypeError::ConfinementMismatch {
                            lhs: actual,
                            rhs: required,
                        }
                        .at(*pi)
                    })?;
                    Ok(kind.apply_confinement_substitutions(&substitutions))
                }
                TypeExpression::Arrow(pi, arrow) => {
                    for component in [&arrow.domain, &arrow.codomain] {
                        let kind = expression_kind(table, component, parameters, kinds)?;
                        if !kind.is_star() {
                            return Err(TypeError::ExpectedMonotypeKind { kind }.at(*pi));
                        }
                    }
                    Ok(Kind::Star(arrow.capture.clone()))
                }
                TypeExpression::Tuple(pi, tuple) => Ok(Kind::Star(Confinement::join(
                    tuple
                        .0
                        .iter()
                        .map(|element| {
                            let kind = expression_kind(table, element, parameters, kinds)?;
                            kind.confinement()
                                .cloned()
                                .ok_or_else(|| TypeError::ExpectedMonotypeKind { kind }.at(*pi))
                        })
                        .collect::<Typing<Vec<_>>>()?,
                ))),
            }
        }

        fn signature_confinement(
            table: &phase::SymbolTable<Named>,
            signature: &phase::TypeSignature<Named>,
            enclosing_parameters: &HashMap<parser::Identifier, Kind>,
            kinds: &HashMap<QualifiedName, Kind>,
        ) -> Typing<Confinement> {
            let mut parameters = enclosing_parameters.clone();
            parameters.extend(
                signature
                    .universal_quantifiers
                    .iter()
                    .map(|parameter| (parameter.name.clone(), parameter.kind.clone())),
            );
            let kind = expression_kind(table, &signature.body, &parameters, kinds)?;
            kind.confinement().cloned().ok_or_else(|| {
                TypeError::ExpectedMonotypeKind { kind }.at(*signature.body.annotation())
            })
        }

        fn is_fixed(symbol: &TypeSymbol<QualifiedName>) -> bool {
            matches!(
                symbol.origin,
                namer::TypeOrigin::Builtin | namer::TypeOrigin::Foreign
            ) || matches!(symbol.opacity, namer::Access::Within(_))
                && matches!(
                    symbol.kind.result_confinement(),
                    Some(Confinement::Confined | Confinement::Unconfined)
                )
        }

        let mut symbols = self
            .symbols
            .values()
            .filter_map(|symbol| match symbol {
                Symbol::Type(symbol) => Some((symbol.qualified_name(), symbol)),
                _ => None,
            })
            .collect::<Vec<_>>();
        symbols.sort_by(|(lhs, _), (rhs, _)| lhs.cmp(rhs));

        let mut kinds = symbols
            .iter()
            .map(|(name, symbol)| {
                let kind = if is_fixed(symbol) {
                    symbol.kind.clone()
                } else {
                    symbol.kind.with_result_confinement(Confinement::Unconfined)
                };
                (name.clone(), kind)
            })
            .collect::<HashMap<_, _>>();

        // Equations are monotone joins over a finite lattice. Starting every
        // inferred result at unconfined computes the least fixed point, including
        // mutually recursive declarations.
        for iteration in 0..=symbols.len() + 1 {
            let mut changed = false;
            let previous = kinds.clone();

            for (name, symbol) in &symbols {
                if is_fixed(symbol) {
                    continue;
                }

                let parameters = symbol
                    .type_parameters()
                    .iter()
                    .map(|parameter| (parameter.name.clone(), parameter.kind.clone()))
                    .collect::<HashMap<_, _>>();

                let next = match &symbol.definition {
                    TypeDefinition::Record(record) => {
                        symbol.kind.with_result_confinement(Confinement::join(
                            record
                                .fields
                                .iter()
                                .map(|field| {
                                    signature_confinement(
                                        self,
                                        &field.type_signature,
                                        &parameters,
                                        &previous,
                                    )
                                })
                                .collect::<Typing<Vec<_>>>()?,
                        ))
                    }
                    TypeDefinition::Signature(signature) => {
                        symbol.kind.with_result_confinement(Confinement::join(
                            signature
                                .vtable
                                .fields
                                .iter()
                                .map(|field| {
                                    signature_confinement(
                                        self,
                                        &field.type_signature,
                                        &parameters,
                                        &previous,
                                    )
                                })
                                .collect::<Typing<Vec<_>>>()?,
                        ))
                    }
                    TypeDefinition::Coproduct(coproduct) => {
                        symbol.kind.with_result_confinement(Confinement::join(
                            coproduct
                                .constructors
                                .iter()
                                .flat_map(|constructor| constructor.signature.iter())
                                .map(|field| {
                                    let kind =
                                        expression_kind(self, field, &parameters, &previous)?;
                                    kind.confinement().cloned().ok_or_else(|| {
                                        TypeError::ExpectedMonotypeKind { kind }
                                            .at(*field.annotation())
                                    })
                                })
                                .collect::<Typing<Vec<_>>>()?,
                        ))
                    }
                    TypeDefinition::Alias(alias) => {
                        let body_kind = expression_kind(self, &alias.body, &parameters, &previous)?;
                        symbol.type_parameters().iter().rev().fold(
                            body_kind,
                            |codomain, parameter| {
                                Kind::Arrow(parameter.kind.clone().into(), codomain.into())
                            },
                        )
                    }
                    TypeDefinition::BaseType(_) => continue,
                };

                if previous.get(name) != Some(&next) {
                    kinds.insert(name.clone(), next);
                    changed = true;
                }
            }

            if !changed {
                return Ok(kinds);
            }
            assert!(
                iteration <= symbols.len(),
                "confinement kind inference did not converge"
            );
        }

        unreachable!("finite confinement inference loop must converge")
    }

    fn elaborate_types(&self) -> Typing<TypingContext> {
        let mut ctx = TypingContext::default();
        let inferred_kinds = self.infer_type_kinds()?;

        for symbol in self.symbols.iter().filter_map(|(_, sym)| match sym {
            Symbol::Type(symbol) => Some(symbol),
            _ => None,
        }) {
            let mut symbol = symbol.clone();
            if let Some(kind) = inferred_kinds.get(&symbol.qualified_name()) {
                symbol.kind = kind.clone();
            }
            ctx.bind_type(
                symbol.qualified_name().clone(),
                TypeConstructor::from_symbol(&symbol),
            );
        }

        ctx.elaborate_type_constructors()?;

        Ok(ctx)
    }

    fn elaborate_constraints(&mut self, ctx: &mut TypingContext) -> Typing<Vec<SymbolName>> {
        self.insert_signature_method_placeholders(ctx)?;
        let selector_terms = self.elaborate_signature_method_selectors(ctx)?;
        self.symbols.extend(
            selector_terms
                .iter()
                .map(|t| (SymbolName::Term(t.name.clone()), Symbol::Term(t.clone()))),
        );

        self.lift_constrained_witness_methods(ctx);

        Ok(selector_terms
            .into_iter()
            .map(|term| SymbolName::Term(term.name))
            .collect())
    }

    /// A signature method that carries its own constraint (e.g.
    /// `mconcat :: ∀α. Monoid α |- m α -> α`) is a rank-2 field: its value must be
    /// a polymorphic, dictionary-taking function. That cannot be discharged at the
    /// witness/builder level, so -- mirroring how accessor selectors are emitted as
    /// top-level symbols -- we lift each such witness method body to its own
    /// top-level term `<witness>$<method>` and replace the record field with a
    /// reference to it. The lifted term then rides the ordinary type + discharge
    /// path, so its constraint becomes a leading dictionary parameter of the field.
    fn lift_constrained_witness_methods(&mut self, ctx: &TypingContext) {
        // Method names whose signature type carries a constraint. Ordinary methods
        // (e.g. `eq`) stay inline so the witness can discharge its own premises.
        let mut constrained_methods: HashSet<parser::Identifier> = HashSet::default();
        for signature in &self.signatures {
            if let Some(tc) = ctx.types.lookup(signature)
                && let TypeDefinition::Signature(sig) = &tc.definition().defining_symbol.definition
            {
                for field in &sig.vtable.fields {
                    if !field.type_signature.constraints.is_empty() {
                        constrained_methods.insert(field.name.clone());
                    }
                }
            }
        }
        if constrained_methods.is_empty() {
            return;
        }

        // Collect the fields to lift (borrow self.symbols immutably first).
        let mut lifts = Vec::new();
        let mut witness_names = self.witnesses.iter().cloned().collect::<Vec<_>>();
        witness_names.sort();
        for witness in witness_names {
            let Some(Symbol::Term(symbol)) = self.symbols.get(&SymbolName::Term(witness.clone()))
            else {
                continue;
            };
            // The witness body is a record, wrapped in an ascription to the
            // instance's dictionary type.
            let record = match &symbol.body {
                ast::Expr::Record(_, record) => record,
                ast::Expr::Ascription(_, ascription) => match ascription.ascribed_tree.as_ref() {
                    ast::Expr::Record(_, record) => record,
                    _ => continue,
                },
                _ => continue,
            };
            for (_, field_name, field_body) in &record.fields {
                if constrained_methods.contains(field_name) {
                    let lifted_name = QualifiedName::new(
                        witness.module().clone(),
                        &format!("{}${}", witness.member().as_str(), field_name.as_str()),
                    );
                    // Standing on its own the body would lose what it was being
                    // checked against, and with it what `c` is in `hash := λc. c.X`.
                    // So it is declared, as if it had been written at the top level.
                    let type_signature = self.witness_method_signature(symbol, field_name, ctx);
                    let body = match &type_signature {
                        Some(type_signature) => ast::Expr::Ascription(
                            *field_body.annotation(),
                            TypeAscription {
                                ascribed_tree: field_body.clone(),
                                type_signature: type_signature.clone().into(),
                            },
                        ),
                        None => field_body.as_ref().clone(),
                    };
                    lifts.push((
                        witness.clone(),
                        field_name.clone(),
                        TermSymbol {
                            name: lifted_name,
                            type_signature,
                            body: body.into(),
                        },
                    ));
                }
            }
        }

        for (witness, field_name, lifted) in lifts {
            let pi = *lifted.body.annotation();
            let lifted_name = lifted.name.clone();
            self.symbols
                .insert(SymbolName::Term(lifted_name.clone()), Symbol::Term(lifted));

            let Some(Symbol::Term(symbol)) =
                self.symbols.get_mut(&SymbolName::Term(witness.clone()))
            else {
                continue;
            };
            let record = match &mut symbol.body {
                ast::Expr::Record(_, record) => Some(record),
                ast::Expr::Ascription(_, ascription) => {
                    match Rc::make_mut(&mut ascription.ascribed_tree) {
                        ast::Expr::Record(_, record) => Some(record),
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some(record) = record {
                let reference = Rc::new(ast::Expr::Variable(
                    pi,
                    Identifier::Free(lifted_name.clone().into()),
                ));
                for (_, name, value) in &mut record.fields {
                    if *name == field_name {
                        *value = reference.clone();
                    }
                }
            }
        }
    }

    /// What a witness's method is declared to be: what its signature says, at the types
    /// this witness is for. In `witness Hashable Coord`, `hash` is a
    /// `∀h. Hash_Stream h |- Coord -> State h Unit`. It can count on whatever the
    /// witness itself requires, too.
    fn witness_method_signature(
        &self,
        witness: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
        method: &parser::Identifier,
        ctx: &TypingContext,
    ) -> Option<phase::TypeSignature<Named>> {
        // The confinement variables are its own, too: shared with the declaration, they
        // would tie every witness's method, and every use of the signature, together.
        let mut fresh = BTreeMap::new();
        let nothing = HashMap::default();

        let instance = witness.type_signature.as_ref()?;
        let mut head = &instance.body;
        let mut arguments = Vec::new();
        while let TypeExpression::Apply(_, the) = head {
            arguments.push(the.argument.substitute_parameters(&nothing, &mut fresh));
            head = &the.function;
        }
        arguments.reverse();

        let TypeExpression::Constructor(_, class) = head else {
            return None;
        };
        let symbol = &ctx.types.lookup(class)?.definition().defining_symbol;
        let TypeDefinition::Signature(signature) = &symbol.definition else {
            return None;
        };
        let declared = &signature
            .vtable
            .fields
            .iter()
            .find(|field| field.name == *method)?
            .type_signature;

        // The method's own type parameters stand beside the witness's, which may well
        // be called the same. No source name ends in `$`.
        let own = declared
            .universal_quantifiers
            .iter()
            .map(|parameter| ast::TypeVariable {
                name: parser::Identifier::from_str(&format!("{}$", parameter.name)),
                kind: parameter.kind.freshen_confinement_variables(&mut fresh),
            })
            .collect::<Vec<_>>();
        let pi = *declared.body.annotation();
        let substitution = symbol
            .type_parameters()
            .iter()
            .map(|parameter| parameter.name.clone())
            .zip(arguments)
            .chain(
                declared
                    .universal_quantifiers
                    .iter()
                    .zip(&own)
                    .map(|(declared, own)| {
                        (
                            declared.name.clone(),
                            TypeExpression::Parameter(pi, own.name.clone()),
                        )
                    }),
            )
            .collect();

        let constraints = instance
            .constraints
            .iter()
            .map(|constraint| (constraint, &nothing))
            .chain(
                declared
                    .constraints
                    .iter()
                    .map(|constraint| (constraint, &substitution)),
            )
            .map(|(constraint, substitution)| ConstraintExpression {
                annotation: constraint.annotation,
                class: constraint.class.clone(),
                parameters: constraint
                    .parameters
                    .iter()
                    .map(|parameter| parameter.substitute_parameters(substitution, &mut fresh))
                    .collect(),
            })
            .collect();
        let universal_quantifiers = instance
            .universal_quantifiers
            .iter()
            .map(|parameter| ast::TypeVariable {
                name: parameter.name.clone(),
                kind: parameter.kind.freshen_confinement_variables(&mut fresh),
            })
            .chain(own)
            .collect();

        Some(ast::TypeSignature {
            universal_quantifiers,
            constraints,
            body: declared
                .body
                .substitute_parameters(&substitution, &mut fresh),
            phase: PhantomData,
        })
    }

    fn elaborate_signature_type_constructors(&self, ctx: &mut TypingContext) -> Typing<()> {
        for signature in &self.signatures {
            let mut type_constructor = ctx
                .types
                .bindings_mut()
                .remove(signature)
                .expect("internal error: constraint name does not match type constructor.");

            let signature_constraint = ConstraintExpression::from_signature_type_constructor(
                ParseInfo::default(),
                &type_constructor,
            );

            if let TypeDefinition::Signature(sig) =
                &mut type_constructor.definition_mut().defining_symbol.definition
            {
                for field in &mut sig.vtable.fields {
                    let pi = *field.type_signature.body.annotation();
                    let mut c = signature_constraint.clone();
                    c.annotation = pi;

                    // A method takes its dictionaries sorted by class, however its
                    // signature lists them: so do the selector and the witnesses.
                    field
                        .type_signature
                        .constraints
                        .sort_by(|a, b| a.class.cmp(&b.class));
                    field.type_signature.desugar_constraints();
                }

                // Phase 2 (supersignatures): encode each supersignature as a
                // hidden `$super$<Class>` field of the vtable holding that super's
                // dictionary. `$` can't start a surface identifier, so it can't
                // collide with a method; the `$super$` fields are filtered out of
                // the method-facing loops (selectors/placeholders/deps) so they
                // stay pure data. See notes/supersignatures.md.
                let super_fields = sig
                    .supersignatures
                    .iter()
                    .map(|c| FieldSymbol {
                        // Synthesised from the signature's `|-` context, so it is
                        // written wherever the constraint is.
                        declared_at: c.annotation,
                        name: super_field_name(&c.class),
                        type_signature: ast::TypeSignature {
                            universal_quantifiers: Vec::new(),
                            constraints: Vec::new(),
                            body: c.clone().into_type_expression(),
                            phase: PhantomData,
                        },
                    })
                    .collect::<Vec<_>>();
                sig.vtable.fields.extend(super_fields);
            }

            type_constructor = type_constructor.reelaborate(ctx)?;

            ctx.types
                .bindings_mut()
                .insert(signature.clone(), type_constructor);
        }

        Ok(())
    }

    // This has to leave the constaints in the signature
    fn elaborate_signature_method_selectors(
        &self,
        ctx: &TypingContext,
    ) -> Typing<Vec<TermSymbol<ParseInfo, QualifiedName, Identifier>>> {
        let mut symbols = Vec::with_capacity(2 * self.signatures.len());
        let pi = ParseInfo::default();

        for c in &self.signatures {
            let type_constructor = ctx
                .types
                .lookup(c)
                .cloned()
                .expect("internal error: constraint name does not match type constructor.");

            let signature_constraint =
                ConstraintExpression::from_signature_type_constructor(pi, &type_constructor);

            if let TypeDefinition::Signature(sig) =
                &type_constructor.definition().defining_symbol.definition
            {
                for field in sig
                    .vtable
                    .fields
                    .iter()
                    .filter(|f| !is_super_field(&f.name))
                {
                    let method_arity = field.type_signature.body.arrow_arity();
                    tracing::trace!("{} {method_arity}", field.name);

                    let name = QualifiedName::new(
                        type_constructor.defining_context().clone(),
                        &format!(
                            "{}${}",
                            type_constructor.definition().name.member.as_str(),
                            field.name.as_str()
                        ),
                    );

                    // The selector's dictionaries are injected at call sites in
                    // `ConstraintSet` order, i.e. sorted by class name. Lay
                    // the body and the type out in that same order, otherwise the
                    // fixed slot the signature method is projected from disagrees with
                    // the injection whenever the signature class does not sort first
                    // (e.g. `Traversable` after `Applicative`). `None` marks the
                    // signature dictionary; `Some(j)` the method's j-th own dictionary.
                    let mut constraints: Vec<(Option<usize>, phase::ConstraintExpression<Named>)> =
                        vec![(None, signature_constraint.clone())];
                    for (j, c) in field.type_signature.constraints.iter().enumerate() {
                        constraints.push((Some(j), c.clone()));
                    }
                    constraints.sort_by(|(_, a), (_, b)| a.class.cmp(&b.class));

                    let num_constraints = constraints.len();
                    let slot = |origin: Option<usize>| {
                        1 + constraints.iter().position(|(o, _)| *o == origin).unwrap()
                    };

                    // Project the signature method from the signature dictionary, then
                    // apply the method's own dictionaries (in the same sorted order,
                    // which is how the witness's method takes them) and finally the
                    // value arguments (which follow all dictionaries).
                    let mut spine = ast::Expr::Project(
                        pi,
                        Projection {
                            base: ast::Expr::Variable(pi, Identifier::Bound(slot(None))).into(),
                            select: ProductElement::Name(field.name.clone()),
                        },
                    );
                    for (index, (origin, _)) in constraints.iter().enumerate() {
                        if origin.is_some() {
                            spine = ast::Expr::Apply(
                                pi,
                                Apply {
                                    function: spine.into(),
                                    argument: ast::Expr::Variable(pi, Identifier::Bound(1 + index))
                                        .into(),
                                },
                            );
                        }
                    }
                    let total_params = num_constraints + method_arity;
                    for arg in (num_constraints + 1)..=total_params {
                        spine = ast::Expr::Apply(
                            pi,
                            Apply {
                                function: spine.into(),
                                argument: ast::Expr::Variable(pi, Identifier::Bound(arg)).into(),
                            },
                        );
                    }

                    let body = (2..=total_params).rev().fold(spine, |body, x| {
                        ast::Expr::Lambda(
                            pi,
                            Lambda {
                                parameter: Identifier::Bound(x),
                                body: body.into(),
                            },
                        )
                    });
                    let lambda = Lambda {
                        parameter: Identifier::Bound(1),
                        body: body.into(),
                    };

                    let mut type_signature = field.type_signature.clone();

                    type_signature.universal_quantifiers = {
                        let mut signature_parameters = type_constructor
                            .definition()
                            .defining_symbol
                            .type_parameters()
                            .to_vec();
                        signature_parameters
                            .extend_from_slice(&type_signature.universal_quantifiers);
                        signature_parameters
                    };

                    // Constraints in the same sorted order the body expects.
                    type_signature.constraints =
                        constraints.iter().map(|(_, c)| c.clone()).collect();

                    // Put the constraints back on the selector so that solve_constraints
                    // in discharge_ground_constraints can understand what to do. Normal
                    // functions will desuguar completely.
                    let saved = type_signature.constraints.clone();
                    type_signature.desugar_constraints();
                    type_signature.constraints = saved;

                    let tree = ast::Expr::Ascription(
                        pi,
                        TypeAscription {
                            ascribed_tree: ast::Expr::RecursiveLambda(
                                pi,
                                SelfReferential {
                                    own_name: Identifier::Bound(0),
                                    lambda,
                                },
                            )
                            .into(),
                            type_signature: type_signature.clone().into(),
                        },
                    );

                    tracing::trace!("{name} is {}", tree);

                    symbols.push(TermSymbol {
                        name,
                        type_signature: Some(type_signature),
                        body: tree.into(),
                    });
                }
            }
        }

        Ok(symbols)
    }

    fn insert_signature_method_placeholders(&self, ctx: &mut TypingContext) -> Typing<()> {
        // Iterate signatures in a deterministic order. A method name shared by two
        // signatures (e.g. `pure` in both Applicative and Monad) overwrites the
        // placeholder, so a HashSet's iteration order would make resolution -- and
        // thus the whole program -- nondeterministic.
        let mut signatures = self.signatures.iter().collect::<Vec<_>>();
        signatures.sort();
        for c in signatures {
            let type_constructor = ctx
                .types
                .lookup(c)
                .cloned()
                .expect("internal error: constraint name does not match type constructor.");

            let type_constructor = type_constructor.instantiate(ctx)?;
            let constraints = ConstraintSet::from(
                [Constraint::from_type_constructor(&type_constructor)].as_slice(),
            );

            if let TypeStructure::PolyRecord(record_type) = type_constructor.structure()? {
                for (method_id, scheme) in
                    record_type.fields().filter(|(id, _)| !is_super_field(id))
                {
                    let scheme = scheme.clone();
                    let name = QualifiedName::new(
                        type_constructor.defining_context().clone(),
                        method_id.as_str(),
                    );

                    let constrained = Constrained {
                        constraints: scheme.constraints.union(constraints.clone()),
                        underlying: scheme.underlying,
                    };
                    let scheme = constrained.generalize(ctx);

                    tracing::trace!(">>> placeholder {name} :: {scheme}");
                    ctx.bind_free_term(name, scheme.underlying);
                }
            }
        }

        Ok(())
    }

    #[instrument(skip_all)]
    fn type_term(
        &self,
        symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
        ctx: &mut TypingContext,
    ) -> Typing<Typed> {
        let term = self.infer_term(symbol, ctx)?;
        if let Some(body) = &term.signed_body {
            check_body_constraint_ambiguity(symbol, &term.scheme, body)?;
        }
        Ok(term.bind(&symbol.name, ctx))
    }

    pub(super) fn infer_term(
        &self,
        symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
        ctx: &mut TypingContext,
    ) -> Typing<InferredTerm> {
        tracing::debug!("{}, {}", symbol.name, symbol.body);

        let typed = self.infer_term_body(symbol, ctx)?;
        typed.check_logical_operands(&ctx.types)?;

        let (scheme, signed_body) = match &symbol.type_signature {
            Some(signature) => self.reconcile_term_signature(symbol, signature, &typed, ctx)?,
            None => (generalize_term(symbol, &typed, ctx)?, None),
        };

        Ok(InferredTerm {
            typed,
            scheme,
            signed_body,
        })
    }

    fn infer_term_body(
        &self,
        symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
        ctx: &mut TypingContext,
    ) -> Typing<Typed> {
        // Witnesses use the dictionary elaboration path for self-reference.
        if self.witnesses.contains(&symbol.name) {
            return ctx.infer_expr(&symbol.body);
        }

        let pi = *symbol.body.annotation();
        match classify_self_reference(&symbol.body, &symbol.name) {
            SelfReference::None => ctx.infer_expr(&symbol.body),
            SelfReference::Unguarded => Err(TypeError::UnguardedValueRecursion {
                name: symbol.name.clone(),
            }
            .at(pi)),
            SelfReference::Guarded => {
                if let Some(signature) = &symbol.type_signature {
                    // The declared scheme permits polymorphic self-calls.
                    let scheme = signature.type_scheme(&HashMap::default(), ctx)?;
                    ctx.bind_free_term(symbol.name.clone(), scheme);
                    return ctx.infer_expr(&symbol.body);
                }

                // For inferred recursion, the self-reference and body share one type.
                let own = Type::fresh();
                ctx.bind_free_term(symbol.name.clone(), TypeScheme::from_constant(own.clone()));
                let typed = ctx.infer_expr(&symbol.body)?;
                let unification = typed
                    .tree
                    .type_info()
                    .inferred_type
                    .unified_with(&own.apply(&typed.substitutions), &ctx.types)
                    .map_err(|e| e.at(pi))?;
                Ok(typed.apply(&unification))
            }
        }
    }

    fn reconcile_term_signature(
        &self,
        symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
        signature: &phase::TypeSignature<Named>,
        typed: &Typed,
        ctx: &TypingContext,
    ) -> Typing<(TypeScheme, Option<Constrained<Type>>)> {
        let mut declared = signature.type_scheme(&HashMap::default(), ctx)?;
        // Witnesses are verified on the separate dictionary-elaboration path.
        if self.witnesses.contains(&symbol.name) {
            return Ok((declared, None));
        }

        let pi = *symbol.body.annotation();
        let inferred = typed
            .tree
            .type_info()
            .inferred_type
            .apply(&typed.substitutions);
        declared.reject_if_more_general_than(&inferred, &symbol.name, pi, ctx)?;

        // Surface signatures elide arrow captures. Keep the captures solved
        // by the body in the scheme later callers will use.
        let capture_solution = declared
            .underlying
            .unified_with(&inferred, &ctx.types)
            .map_err(|e| e.at(pi))?;
        declared.underlying = declared.underlying.apply(&Substitutions::with_confinements(
            (*capture_solution.confinements).clone(),
        ));
        let declared_variables = declared.underlying.variables();
        declared.quantifiers = declared
            .quantifiers
            .iter()
            .map(|quantifier| {
                declared_variables
                    .iter()
                    .find(|variable| *variable == quantifier)
                    .cloned()
                    .unwrap_or_else(|| quantifier.clone())
            })
            .collect();
        declared.confinement_quantifiers = declared.underlying.confinement_variables();

        // Generic workers need callers to supply layout evidence. Re-express
        // the compiler-derived obligations in the declared scheme's variables.
        let inferred_to_declared = inferred
            .unified_with(&declared.underlying, &ctx.types)
            .map_err(|e| e.at(pi))?;
        let inferred_constraints = typed.constraints.apply(&typed.substitutions);
        let inferred_layouts = inferred_constraints
            .apply(&inferred_to_declared)
            .into_iter()
            .filter(|constraint| {
                *constraint.name() == memory_layout_class()
                    && !constraint.variables().is_empty()
                    && memory_layout_requires_parameter(constraint, &ctx.types)
            })
            .collect::<Vec<_>>();
        declared.constraints = declared
            .constraints
            .union(ConstraintSet::from(inferred_layouts.as_slice()));

        check_declared_term_constraints(symbol, &declared)?;
        Ok((
            declared,
            Some(Constrained {
                underlying: inferred,
                constraints: inferred_constraints,
            }),
        ))
    }

    pub fn elaborate_foreign_terms(&self, ctx: &mut TypingContext) -> Typing<()> {
        for ext in &self.foreign_terms {
            let mut type_scheme = ext.type_signature.type_scheme(&HashMap::default(), ctx)?;
            // A foreign symbol itself is a global code pointer, not a closure.
            // Partial applications may still capture arguments; only the outer
            // arrow receives this unconditional bottom capability.
            if let Type::Arrow { capture, .. } = &mut type_scheme.underlying {
                *capture = Confinement::Unconfined;
            }
            type_scheme.confinement_quantifiers = type_scheme.underlying.confinement_variables();
            ctx.bind_free_term(ext.name.clone(), type_scheme);
        }
        Ok(())
    }
}

type TermChecker = fn(
    &phase::SymbolTable<Named>,
    &TermSymbol<ParseInfo, QualifiedName, Identifier>,
    &mut TypingContext,
) -> Typing<Typed>;

type ElaboratedSymbols = HashMap<SymbolName, Symbol<TypeInfo, QualifiedName, Identifier>>;
type TypedDeclaration<'a> = (&'a TermSymbol<ParseInfo, QualifiedName, Identifier>, Typed);
type TermFailures = Vec<(SymbolName, Option<Located<TypeError>>)>;

pub(super) struct Elaboration {
    pub(super) ctx: TypingContext,
    pub(super) symbols: ElaboratedSymbols,
    pub(super) digests: HashMap<SymbolName, u64>,
    selector_names: HashSet<SymbolName>,
}

impl Elaboration {
    pub(super) fn discharge_term(
        &mut self,
        symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
        term: Typed,
        witnesses: &WitnessEnvironment,
    ) -> Typing<()> {
        let name = SymbolName::Term(symbol.name.clone());
        let pi = term.tree.annotation().parse_info;

        // The `given` constraints are the ones this term declares in its signature,
        // reconciled to the body's metavariables. They become the dictionary parameters.
        // A selector has no givens. It takes its dictionaries as arguments of its own.
        let given = if self.selector_names.contains(&name) {
            ConstraintSet::default()
        } else {
            given_constraints(symbol, &term, &self.ctx)?
        };

        // Zonk the wanted constraints through the term's own substitution before
        // discharge. A constraint collected inside a nested recursive lambda can
        // still carry a metavariable (`Sink $meta`) that later unification bound
        // to a concrete head (`$meta := Box`). Without reapplying the substitution,
        // the stale copy survives alongside its ground form and would add a spurious
        // dictionary parameter. For a witness that would produce a `λself. record`
        // function that callers project unforced. The set deduplicates the two forms
        // once they agree.
        let wanted = term.constraints.apply(&term.substitutions);
        let expr = elaborate_term_constraints(
            &symbol.name,
            witnesses,
            given,
            wanted,
            term.tree,
            &mut self.ctx,
        )
        .map_err(|error| error.at(pi))?;

        tracing::trace!("insert {} := {}", symbol.name, expr);
        self.symbols.insert(
            name,
            Symbol::Term(TermSymbol {
                name: symbol.name.clone(),
                type_signature: symbol.type_signature.clone(),
                body: expr.into(),
            }),
        );
        Ok(())
    }
}

pub(super) struct InferredDeclarations<'a> {
    pub(super) bodies: Vec<TypedDeclaration<'a>>,
    pub(super) selectors: Vec<TypedDeclaration<'a>>,
    pub(super) dependencies: DependencyMatrix<SymbolName>,
    pub(super) witnesses: WitnessEnvironment,
    pub(super) failures: TermFailures,
}

pub(super) fn terms_for_discharge<'a>(
    bodies: Vec<TypedDeclaration<'a>>,
    selectors: Vec<TypedDeclaration<'a>>,
) -> impl Iterator<Item = TypedDeclaration<'a>> {
    for (symbol, typed) in &selectors {
        tracing::trace!("typed selector {} : {}", symbol.name, typed.tree);
    }
    bodies.into_iter().chain(selectors)
}

pub(super) fn term_errors(failures: TermFailures) -> TypeErrors {
    TypeErrors(
        failures
            .into_iter()
            .filter_map(|(_, error)| error)
            .collect(),
    )
}

pub(super) fn snapshot_elaboration(
    symbols: &SymbolTable,
    ctx: &TypingContext,
    digests: HashMap<SymbolName, u64>,
) -> Elaborated {
    crate::profile::time("type checker: snapshot", || Elaborated {
        terms: ctx.free_terms().clone(),
        symbols: symbols.symbols.clone(),
        digests,
    })
}

pub(super) struct InferredTerm {
    typed: Typed,
    scheme: TypeScheme,
    /// Present when the body was reconciled with an ordinary term signature.
    signed_body: Option<Constrained<Type>>,
}

impl InferredTerm {
    pub(super) fn bind(self, name: &QualifiedName, ctx: &mut TypingContext) -> Typed {
        tracing::trace!(">>> {} :: {}", name, self.scheme);
        ctx.bind_free_term(name.clone(), self.scheme);
        self.typed
    }
}

fn check_declared_term_constraints(
    symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
    declared: &TypeScheme,
) -> Typing<()> {
    let pi = *symbol.body.annotation();
    // Callers can only resolve quantified variables that occur in the value's type.
    let type_variables = declared.underlying.variables();
    for constraint in declared.constraints.iter() {
        if constraint
            .constraint_type
            .variables()
            .iter()
            .any(|v| declared.quantifiers.contains(v) && !type_variables.contains(v))
        {
            return Err(TypeError::AmbiguousConstraint {
                name: symbol.name.clone(),
                constraint: constraint.clone(),
                underlying: declared.underlying.clone(),
            }
            .at(pi));
        }
    }

    Ok(())
}

fn check_body_constraint_ambiguity(
    symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
    declared: &TypeScheme,
    inferred: &Constrained<Type>,
) -> Typing<()> {
    let pi = *symbol.body.annotation();
    // A variable-headed body constraint on an unmentioned variable would add
    // a dictionary parameter that no caller supplies.
    let inferred_variables = inferred.underlying.variables();
    for constraint in inferred.constraints.iter() {
        if constraint.is_parametric()
            && *constraint.name() != memory_layout_class()
            && constraint
                .variables()
                .iter()
                .any(|variable| !inferred_variables.contains(variable))
        {
            return Err(TypeError::AmbiguousBodyConstraint {
                name: symbol.name.clone(),
                constraint: constraint.clone(),
                underlying: declared.underlying.clone(),
            }
            .at(pi));
        }
    }
    Ok(())
}

fn generalize_term(
    symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
    typed: &Typed,
    ctx: &TypingContext,
) -> Typing<TypeScheme> {
    let mut scheme = typed.as_constrained_type().generalize(ctx).underlying;
    // Ground constraints are discharged in this body, so callers supply
    // dictionaries only for the remaining constraints.
    scheme
        .constraints
        .without(|constraint| constraint.variables().is_empty());
    scheme.constraints = remove_inferred_supersignatures(scheme.constraints, ctx);

    let type_variables = scheme.underlying.variables();
    for constraint in scheme.constraints.iter() {
        if constraint
            .variables()
            .iter()
            .any(|variable| !type_variables.contains(variable))
        {
            return Err(TypeError::AmbiguousConstraint {
                name: symbol.name.clone(),
                constraint: constraint.clone(),
                underlying: scheme.underlying.clone(),
            }
            .at(*symbol.body.annotation()));
        }
    }
    Ok(scheme)
}

/// The constraints a term *declares* (its signature's `|-` context), instantiated
/// and reconciled to the body's metavariables so supersignature entailment can
/// match them against the body's inferred (wanted) constraints. With no
/// signature, use the inferred context after removing redundant supersignatures.
fn given_constraints(
    symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
    term: &Typed,
    ctx: &TypingContext,
) -> Typing<ConstraintSet> {
    match &symbol.type_signature {
        Some(signature) => {
            let instantiated = signature
                .type_scheme(&HashMap::default(), ctx)?
                .instantiate();
            let subst = instantiated
                .underlying
                .unified_with(&term.tree.type_info().inferred_type, &ctx.types)
                .map_err(|e| e.at(*symbol.body.annotation()))?;
            Ok(instantiated.constraints.apply(&subst))
        }
        None => {
            // As in the registered scheme, where a ground constraint is no concern of
            // the caller's: the body discharges it.
            let mut inferred = term.constraints.apply(&term.substitutions);
            inferred.without(|constraint| constraint.variables().is_empty());
            Ok(remove_inferred_supersignatures(inferred, ctx))
        }
    }
}

fn remove_inferred_supersignatures(
    mut constraints: ConstraintSet,
    ctx: &TypingContext,
) -> ConstraintSet {
    // Both the registered scheme and body elaboration need the same context.
    // For example, a lifted traverse method receives one Applicative dictionary
    // and projects its Functor dictionary from it.
    let inferred = constraints.clone();
    constraints.without(|wanted| {
        !wanted.variables().is_empty()
            && inferred
                .iter()
                .any(|given| given != wanted && super_projection_path(given, wanted, ctx).is_some())
    });
    constraints
}

pub(super) fn with_dependents(
    dependencies: &DependencyMatrix<SymbolName>,
    names: impl IntoIterator<Item = SymbolName>,
) -> HashSet<SymbolName> {
    let mut affected = names.into_iter().collect::<HashSet<_>>();
    if affected.is_empty() {
        return affected;
    }

    let mut dependents: HashMap<&SymbolName, Vec<&SymbolName>> = HashMap::default();
    for (name, reads) in dependencies.edges() {
        for read in reads {
            dependents.entry(read).or_default().push(name);
        }
    }

    let mut frontier = affected.iter().cloned().collect::<Vec<_>>();
    while let Some(name) = frontier.pop() {
        for dependent in dependents.get(&name).into_iter().flatten() {
            if affected.insert((*dependent).clone()) {
                frontier.push((*dependent).clone());
            }
        }
    }
    affected
}
