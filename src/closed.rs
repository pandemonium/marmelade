use std::{fmt, rc::Rc};

use crate::hash::HashMap;

use crate::{
    ast::{
        self, Apply, Array, Binding, Deconstruct, IfThenElse, Injection, Lambda, Projection,
        Record, Segment, SelfReferential, Sequence, Tuple, TypeAscription,
        annotation::Annotated,
        namer::{self, QualifiedName, Symbol, TermSymbol},
        pattern::{ConstructorPattern, MatchClause, Pattern, StructPattern, TuplePattern},
    },
    parser::ParseInfo,
    phase,
    typer::{TupleType, Type, TypeInfo, Types},
};

pub struct Closed;

impl phase::Phase for Closed {
    type Annotation = CaptureInfo;
    type TermId = Identifier;
    type TypeId = QualifiedName;
}

pub type SymbolTable = namer::SymbolTable<CaptureInfo, QualifiedName, Identifier>;

pub type Expr = ast::Expr<CaptureInfo, Identifier>;
type Tree<Id> = ast::Tree<CaptureInfo, Id>;

impl phase::SymbolTable<Types> {
    pub fn closure_conversion(self) -> phase::SymbolTable<Closed> {
        let mut symbols = HashMap::with_capacity_and_hasher(self.symbols.len(), Default::default());

        for t in self.symbols {
            let (name, symbol) = match t {
                (name, Symbol::Type(symbol)) => (name, Symbol::Type(symbol)),
                (name, Symbol::Term(symbol)) => {
                    let closed = symbol.body.close_closures();
                    let closed = TermSymbol {
                        name: symbol.name,
                        body: closed,
                        type_signature: symbol.type_signature,
                    };
                    (name, Symbol::Term(closed))
                }
            };
            symbols.insert(name, symbol);
        }

        SymbolTable {
            symbols,
            declaration_sites: self.declaration_sites,
            module_members: self.module_members,
            member_modules: self.member_modules,
            base_imports: self.base_imports,
            module_imports: self.module_imports,
            scope_roots: self.scope_roots,
            foreign_terms: self.foreign_terms.clone(),
            signatures: self.signatures,
            witnesses: self.witnesses,
            constructor_opacity: self.constructor_opacity,
            member_visibility: self.member_visibility,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Identifier {
    /// A binder within this frame: `Local(0)` is the parameter, `Local(1..)` are
    /// inner `let`/pattern binders. No slot is reserved for self or env.
    Local(LexicalLevel),
    /// A captured free variable -- field `idx` of this frame's environment.
    /// The environment is addressed only through this variant; there is no
    /// whole-environment `Local` slot.
    Captured(CaptureIndex),
    /// The current closure, for recursion. Only appears in a recursive frame.
    /// Applying it is a recursive call; capturing it embeds this closure in a
    /// nested one.
    SelfRef,
    Global(Box<QualifiedName>),
}

#[derive(Debug, Clone, Default)]
pub struct CaptureLayout {
    by_level: HashMap<LexicalLevel, CaptureIndex>,
    by_index: Vec<LexicalLevel>,
    // Parallel to `by_index`: the type of each captured value, recorded from the
    // referencing occurrence so the environment tuple can be typed. Forwarded up
    // the capture chain by `resolve_sources`.
    types: Vec<TypeInfo>,
    // Parallel to `by_index`: how the *enclosing* frame sources each capture --
    // its own local, or (transitively) one of its own captures. Populated by
    // `resolve_sources` once this lambda's own body has been fully walked.
    sources: Vec<Identifier>,
    next: CaptureIndex,
}

#[derive(Copy, Clone, Debug, PartialEq, Hash, Eq)]
pub struct LexicalLevel(pub usize);

impl LexicalLevel {
    fn rebase(self, scope: Self) -> Self {
        assert!(self.0 >= scope.0);
        Self(self.0 - scope.0)
    }

    // Local slot of a bound variable (parameter or inner binder) within its
    // frame, numbered from 0. `Local(0)` is the parameter. In a recursive frame
    // the self-reference occupies `scope` (the `own_name` level) but is *not* a
    // local -- it is `Identifier::SelfRef` -- so the level one above `scope`
    // (the parameter) still maps to `Local(0)`; hence the `-1` shift.
    fn local_slot(self, scope: Self, is_recursive: bool) -> Self {
        Self(self.rebase(scope).0 - usize::from(is_recursive))
    }

    fn is_outside_of(&self, scope: &LexicalLevel) -> bool {
        self.0 < scope.0
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct CaptureIndex(usize);

impl CaptureIndex {
    pub fn index(&self) -> usize {
        self.0
    }

    fn update(&mut self) {
        self.0 += 1;
    }
}

impl CaptureLayout {
    /// The absolute lexical level each capture index refers to, in capture-index
    /// order (which is *encounter* order, not lexical order). The C backend's
    /// uncurrying sorts these to recover parameter order when flattening a
    /// multi-argument function's frame into an N-ary worker.
    pub fn captured_levels(&self) -> &[LexicalLevel] {
        &self.by_index
    }

    fn next_capture_index(&mut self) -> CaptureIndex {
        let slot = self.next;
        self.next.update();
        slot
    }

    fn resolve(
        &mut self,
        scope: LexicalLevel,
        level: LexicalLevel,
        is_recursive: bool,
        ty: TypeInfo,
    ) -> Identifier {
        if level.is_outside_of(&scope) {
            let index = self.by_level.get(&level).copied().unwrap_or_else(|| {
                let slot = self.next_capture_index();
                self.by_level.insert(level, slot);
                self.by_index.push(level);
                self.types.push(ty);
                slot
            });
            Identifier::Captured(index)
        } else if is_recursive && level == scope {
            Identifier::SelfRef
        } else {
            Identifier::Local(level.local_slot(scope, is_recursive))
        }
    }

    // Once this lambda's own captures are known, register each one against the
    // enclosing lambda's layout too -- forwarding it as a further capture if the
    // enclosing lambda doesn't own it either, so nesting of any depth resolves
    // to a chain of direct locals/captures instead of a dangling absolute level.
    fn resolve_sources(
        &mut self,
        enclosing_scope: LexicalLevel,
        enclosing_is_recursive: bool,
        enclosing_layout: &mut CaptureLayout,
    ) {
        self.sources = self
            .by_index
            .iter()
            .zip(&self.types)
            .map(|(level, ty)| {
                enclosing_layout.resolve(
                    enclosing_scope,
                    *level,
                    enclosing_is_recursive,
                    ty.clone(),
                )
            })
            .collect();
    }
}

#[derive(Debug, Clone)]
pub struct CaptureInfo {
    pub type_info: TypeInfo,
    /// Only lambdas have one, so it does not take up room in every other node.
    pub layout: Option<Box<CaptureLayout>>,
}

impl CaptureInfo {
    pub fn dummy() -> Self {
        ParseInfo::default()
            .with_inferred_type(Type::fresh())
            .empty_capture()
    }

    pub(crate) fn captured_types(&self) -> &[TypeInfo] {
        self.layout
            .as_ref()
            .map_or(&[], |captures| captures.types.as_slice())
    }

    pub fn make_environment_tuple(&self) -> Expr {
        let (elements, element_types) = match &self.layout {
            Some(captures) => (
                captures
                    .sources
                    .iter()
                    .zip(&captures.types)
                    .map(|(source, ty)| {
                        Expr::Variable(ty.clone().empty_capture(), source.clone()).into()
                    })
                    .collect(),
                captures
                    .types
                    .iter()
                    .map(|ty| ty.inferred_type.clone())
                    .collect(),
            ),
            None => (vec![], vec![]),
        };
        // The environment is an anonymous tuple of the captured values, so its
        // type is their product.
        let ci = TypeInfo::new(ParseInfo::default(), Type::Tuple(TupleType(element_types)))
            .empty_capture();
        Expr::Tuple(ci, Tuple { elements })
    }
}

impl TypeInfo {
    fn empty_capture(self) -> CaptureInfo {
        CaptureInfo {
            type_info: self,
            layout: None,
        }
    }

    fn with_capture_layout(self, layout: CaptureLayout) -> CaptureInfo {
        CaptureInfo {
            type_info: self,
            layout: Some(Box::new(layout)),
        }
    }
}

/// The function whose body is being closed: where its binders start, and what it
/// has captured so far.
struct Frame<'a> {
    level: LexicalLevel,
    is_recursive: bool,
    layout: &'a mut CaptureLayout,
}

impl phase::Expr<Types> {
    pub fn close_closures(self) -> Expr {
        // really: map self name to Global before closing the tree
        Frame {
            level: LexicalLevel(0),
            is_recursive: false,
            layout: &mut CaptureLayout::default(),
        }
        .close(&self)
    }
}

/// `close` recurses once per level of the program, so what it keeps on the stack is
/// multiplied by how deep the program is. It therefore only borrows the tree, and
/// each kind of node with parts of its own is closed in a method of its own: in one
/// large `match`, every level pays for the locals of every arm.
impl Frame<'_> {
    fn close(&mut self, tree: &phase::Expr<Types>) -> Expr {
        let info = tree.annotation().clone().empty_capture();
        match tree {
            ast::Expr::Variable(ti, id) => Expr::Variable(info, self.close_variable(ti, id)),
            ast::Expr::InvokeBridge(_, the) => Expr::InvokeBridge(info, the.clone()),
            ast::Expr::Constant(_, the) => Expr::Constant(info, the.clone()),
            ast::Expr::RecursiveLambda(ti, the) => self.close_recursive_lambda(ti, the),
            ast::Expr::Lambda(ti, the) => self.close_lambda(ti, the),
            ast::Expr::Apply(_, the) => Expr::Apply(
                info,
                Apply {
                    function: self.close_tree(&the.function),
                    argument: self.close_tree(&the.argument),
                },
            ),
            ast::Expr::Let(_, the) => Expr::Let(info, self.close_binding(the)),
            ast::Expr::Tuple(_, the) => Expr::Tuple(
                info,
                Tuple {
                    elements: self.close_trees(&the.elements),
                },
            ),
            ast::Expr::Record(_, the) => Expr::Record(info, self.close_record(the)),
            ast::Expr::RecordUpdate(_, the) => {
                Expr::RecordUpdate(info, self.close_record_update(the))
            }
            ast::Expr::Inject(_, the) => Expr::Inject(
                info,
                Injection {
                    constructor: the.constructor.clone(),
                    arguments: self.close_trees(&the.arguments),
                },
            ),
            ast::Expr::Array(_, the) => Expr::Array(
                info,
                Array {
                    elements: self.close_trees(&the.elements),
                },
            ),
            ast::Expr::Project(_, the) => Expr::Project(
                info,
                Projection {
                    base: self.close_tree(&the.base),
                    select: the.select.clone(),
                },
            ),
            ast::Expr::Sequence(_, the) => Expr::Sequence(
                info,
                Sequence {
                    this: self.close_tree(&the.this),
                    and_then: self.close_tree(&the.and_then),
                },
            ),
            ast::Expr::Deconstruct(_, the) => Expr::Deconstruct(info, self.close_deconstruct(the)),
            ast::Expr::If(_, the) => Expr::If(
                info,
                IfThenElse {
                    predicate: self.close_tree(&the.predicate),
                    consequent: self.close_tree(&the.consequent),
                    alternate: self.close_tree(&the.alternate),
                },
            ),
            ast::Expr::Interpolate(_, the) => Expr::Interpolate(info, self.close_interpolate(the)),
            ast::Expr::Ascription(_, the) => Expr::Ascription(info, self.close_ascription(the)),
            ast::Expr::MakeClosure(..) => panic!("Bad medicin {tree:?}"),
        }
    }

    fn close_tree(&mut self, tree: &ast::Tree<TypeInfo, namer::Identifier>) -> Tree<Identifier> {
        Rc::new(self.close(tree))
    }

    fn close_trees(
        &mut self,
        trees: &[ast::Tree<TypeInfo, namer::Identifier>],
    ) -> Vec<Tree<Identifier>> {
        trees.iter().map(|tree| self.close_tree(tree)).collect()
    }

    fn close_variable(&mut self, ti: &TypeInfo, id: &namer::Identifier) -> Identifier {
        match id {
            namer::Identifier::Bound(level) => self.layout.resolve(
                self.level,
                LexicalLevel(*level),
                self.is_recursive,
                ti.clone(),
            ),
            namer::Identifier::Free(name) => Identifier::Global(name.clone()),
        }
    }

    /// Close the body of a function nested in this one, whose binders start at
    /// `level`. What it captures from further out, this function captures too.
    fn close_body(
        &mut self,
        level: &namer::Identifier,
        is_recursive: bool,
        body: &ast::Tree<TypeInfo, namer::Identifier>,
    ) -> (Lambda<CaptureInfo, Identifier>, CaptureLayout) {
        let mut layout = CaptureLayout::default();
        let lambda = Lambda {
            // A self-reference is `SelfRef`, not a local, so the parameter is
            // `Local(0)` in a recursive function as in any other.
            parameter: Identifier::Local(LexicalLevel(0)),
            body: Frame {
                level: bound_level(level),
                is_recursive,
                layout: &mut layout,
            }
            .close_tree(body),
        };
        layout.resolve_sources(self.level, self.is_recursive, self.layout);
        (lambda, layout)
    }

    fn close_recursive_lambda(
        &mut self,
        ti: &TypeInfo,
        the: &ast::SelfReferential<TypeInfo, namer::Identifier>,
    ) -> Expr {
        let (lambda, layout) = self.close_body(&the.own_name, true, &the.lambda.body);
        Expr::RecursiveLambda(
            ti.clone().with_capture_layout(layout),
            SelfReferential {
                own_name: Identifier::SelfRef,
                lambda,
            },
        )
    }

    fn close_lambda(
        &mut self,
        ti: &TypeInfo,
        the: &ast::Lambda<TypeInfo, namer::Identifier>,
    ) -> Expr {
        let (lambda, layout) = self.close_body(&the.parameter, false, &the.body);
        Expr::Lambda(ti.clone().with_capture_layout(layout), lambda)
    }

    fn close_binder(&self, binder: &namer::Identifier) -> Identifier {
        Identifier::Local(bound_level(binder).local_slot(self.level, self.is_recursive))
    }

    fn close_binding(
        &mut self,
        the: &ast::Binding<TypeInfo, namer::Identifier>,
    ) -> Binding<CaptureInfo, Identifier> {
        Binding {
            binder: self.close_binder(&the.binder),
            operator: the.operator,
            bound: self.close_tree(&the.bound),
            body: self.close_tree(&the.body),
        }
    }

    fn close_record(
        &mut self,
        the: &ast::Record<TypeInfo, namer::Identifier>,
    ) -> Record<CaptureInfo, Identifier> {
        Record {
            fields: the
                .fields
                .iter()
                .map(|(at, label, value)| {
                    (
                        at.clone().empty_capture(),
                        label.clone(),
                        self.close_tree(value),
                    )
                })
                .collect(),
        }
    }

    fn close_record_update(
        &mut self,
        the: &ast::RecordUpdate<TypeInfo, namer::Identifier>,
    ) -> ast::RecordUpdate<CaptureInfo, Identifier> {
        ast::RecordUpdate {
            base: self.close_tree(&the.base),
            fields: the
                .fields
                .iter()
                .map(|field| ast::RecordUpdateField {
                    path: field.path.clone(),
                    path_at: field
                        .path_at
                        .iter()
                        .map(|at| at.clone().empty_capture())
                        .collect(),
                    indices: field.indices.clone(),
                    arities: field.arities.clone(),
                    value: self.close_tree(&field.value),
                })
                .collect(),
            field_order: the.field_order.clone(),
        }
    }

    fn close_deconstruct(
        &mut self,
        the: &ast::Deconstruct<TypeInfo, namer::Identifier>,
    ) -> Deconstruct<CaptureInfo, Identifier> {
        Deconstruct {
            scrutinee: self.close_tree(&the.scrutinee),
            match_clauses: the
                .match_clauses
                .iter()
                .map(|clause| MatchClause {
                    pattern: self.close_pattern(&clause.pattern),
                    consequent: self.close_tree(&clause.consequent),
                })
                .collect(),
        }
    }

    fn close_interpolate(
        &mut self,
        ast::Interpolate(segments): &ast::Interpolate<TypeInfo, namer::Identifier>,
    ) -> ast::Interpolate<CaptureInfo, Identifier> {
        ast::Interpolate(
            segments
                .iter()
                .map(|segment| match segment {
                    ast::Segment::Literal(ti, literal) => {
                        Segment::Literal(ti.clone().empty_capture(), literal.clone())
                    }
                    ast::Segment::Expression(tree) => Segment::Expression(self.close_tree(tree)),
                })
                .collect(),
        )
    }

    fn close_ascription(
        &mut self,
        the: &ast::TypeAscription<TypeInfo, namer::Identifier>,
    ) -> TypeAscription<CaptureInfo, Identifier> {
        TypeAscription {
            ascribed_tree: self.close_tree(&the.ascribed_tree),
            type_signature: the
                .type_signature
                .map_annotation(&|ti| ti.clone().empty_capture())
                .into(),
        }
    }

    fn close_pattern(&self, pattern: &phase::Pattern<Types>) -> phase::Pattern<Closed> {
        match pattern {
            Pattern::Coproduct(ti, the) => Pattern::Coproduct(
                ti.clone().empty_capture(),
                ConstructorPattern {
                    constructor: match &the.constructor {
                        namer::Identifier::Free(name) => Identifier::Global(name.clone()),
                        otherwise => panic!("illegal constructor {otherwise:?}"),
                    },
                    arguments: the
                        .arguments
                        .iter()
                        .map(|p| self.close_pattern(p))
                        .collect(),
                },
            ),

            Pattern::Tuple(ti, the) => Pattern::Tuple(
                ti.clone().empty_capture(),
                TuplePattern {
                    elements: the.elements.iter().map(|p| self.close_pattern(p)).collect(),
                },
            ),

            Pattern::Struct(ti, the) => Pattern::Struct(
                ti.clone().empty_capture(),
                StructPattern {
                    fields: the
                        .fields
                        .iter()
                        .map(|(at, label, p)| {
                            (
                                at.clone().empty_capture(),
                                label.clone(),
                                self.close_pattern(p),
                            )
                        })
                        .collect(),
                },
            ),

            Pattern::Literally(ti, the) => {
                Pattern::Literally(ti.clone().empty_capture(), the.clone())
            }

            Pattern::Bind(ti, binder) => {
                Pattern::Bind(ti.clone().empty_capture(), self.close_binder(binder))
            }
        }
    }
}

/// The level a binder was given by name resolution, which leaves none of them free.
fn bound_level(binder: &namer::Identifier) -> LexicalLevel {
    match binder {
        namer::Identifier::Bound(level) => LexicalLevel(*level),
        namer::Identifier::Free(name) => panic!("a binder is not a global: {name}"),
    }
}

impl fmt::Display for CaptureInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { .. } = self;
        write!(f, "<<capture-info>>")
    }
}

impl fmt::Display for Identifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local(lexical_level) => write!(f, "Local({lexical_level})"),
            Self::Captured(capture_index) => write!(f, "Captured({capture_index})"),
            Self::SelfRef => write!(f, "self"),
            Self::Global(qualified_name) => write!(f, "Global({qualified_name})"),
        }
    }
}

impl fmt::Display for LexicalLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self(level) = self;
        write!(f, "{level}")
    }
}

impl fmt::Display for CaptureIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self(index) = self;
        write!(f, "{index}")
    }
}
