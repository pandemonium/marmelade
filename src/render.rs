//! Types, written the way a signature is written.
//!
//! The compiler's `Display for Type` is a debugging rendering: it qualifies every
//! name to its module, spells application `F [ A ]`, parenthesises every arrow, and
//! prints a type variable as its serial number and kind (`$4398:*`). That is the
//! right thing in a unification trace and the wrong thing in an editor or an error,
//! where the answer should look like something you could have written:
//!
//! ```text
//!   Root.Prelude.Perhaps [ $4398:* ]                 ->  Perhaps α
//!   (Root.Location_Id -> Root.Prelude.Perhaps [ Root.Site ])
//!                                                    ->  Location_Id -> Perhaps Site
//! ```
//!
//! Two renderings, for the two things there are to show. `signature` renders a
//! *declared* signature from the type expression as written, which is the only place
//! the author's own type-parameter names survive -- elaboration turns `∀α.` into a
//! numbered metavariable and keeps no note of what it was called. `monotype` renders
//! an *inferred* type, naming whatever variables are left in the order they appear.
//! `together` does that for several types that are shown side by side, as the two
//! halves of a type error are.

use std::collections::{HashMap, HashSet};

use crate::{
    ast::{
        ApplyTypeExpr, ArrowTypeExpr, Confinement, ConstraintExpression, Kind, TupleTypeExpr,
        TypeExpression, TypeSignature, TypeVariable,
        namer::{FieldSymbol, QualifiedName, TypeDefinition},
    },
    parser::{IdentifierPath, ParseInfo},
    typer::{BaseType, MetaVariable, Type},
};

pub trait SignatureName {
    fn short_name(&self) -> &str;
}

impl SignatureName for QualifiedName {
    fn short_name(&self) -> &str {
        self.member.as_str()
    }
}

impl SignatureName for IdentifierPath {
    fn short_name(&self) -> &str {
        self.last()
    }
}

/// A declared signature, as written: `∀α β. Ord α |- α -> β -> Perhaps α`.
pub fn signature(signature: &TypeSignature<ParseInfo, impl SignatureName>) -> String {
    let mut rendered = String::new();

    if let Some(binder) = quantifier(&signature.universal_quantifiers) {
        rendered.push_str(&binder);
        rendered.push(' ');
    }

    if !signature.constraints.is_empty() {
        let premises = signature
            .constraints
            .iter()
            .map(constraint)
            .collect::<Vec<_>>()
            .join(" + ");
        rendered.push_str(&premises);
        rendered.push_str(" |- ");
    }

    write_expression(&mut rendered, &signature.body, TOP);
    rendered
}

/// A type's declaration, as it is written. This is what the overlay says about the
/// *name of a type*, which has no type of its own to report: the useful answer to
/// "what is `Character`" is the declaration you would otherwise scroll to.
pub fn declaration(
    name: &str,
    definition: &TypeDefinition<QualifiedName>,
    kind: &Kind,
    opaque: bool,
) -> Option<String> {
    let name = &format!("{}{name}", modifiers(kind, opaque));
    match definition {
        TypeDefinition::Record(record) => Some(format!(
            "{}\n{}",
            head(name, &record.type_parameters),
            fields(&record.fields),
        )),

        TypeDefinition::Coproduct(coproduct) => {
            let head = head(name, &coproduct.type_parameters);
            let constructors = coproduct
                .constructors
                .iter()
                .map(|constructor| {
                    let mut rendered = constructor.name.member.as_str().to_owned();
                    for argument in &constructor.signature {
                        rendered.push(' ');
                        write_expression(&mut rendered, argument, ARGUMENT_OF_APPLY);
                    }
                    rendered
                })
                .collect::<Vec<_>>();

            // Short ones on the line, as they are written; long ones broken the way
            // they are written too -- one per line, the `|` leading.
            let inline = format!("{head} {}", constructors.join(" | "));
            Some(if inline.chars().count() <= WIDTH {
                inline
            } else {
                format!("{head}\n  {}", constructors.join("\n| "))
            })
        }

        TypeDefinition::Signature(signature) => {
            let premises = if signature.supersignatures.is_empty() {
                String::new()
            } else {
                format!(
                    " {} |-",
                    signature
                        .supersignatures
                        .iter()
                        .map(constraint)
                        .collect::<Vec<_>>()
                        .join(" + ")
                )
            };
            Some(format!(
                "signature {}{premises}\n{}",
                head(name, &signature.vtable.type_parameters),
                fields(&signature.vtable.fields),
            ))
        }

        TypeDefinition::Alias(alias) => {
            let mut rendered = format!("{} ", head(name, &alias.type_parameters));
            write_expression(&mut rendered, &alias.body, TOP);
            Some(rendered)
        }

        // A builtin is declared nowhere; its own name is all there is to say, and
        // saying it unqualified beats `__builtin__.Int`.
        TypeDefinition::BaseType(..) => Some(name.to_owned()),
    }
}

/// What an `opaque` type says about itself where its structure is hidden: its name,
/// applied to the parameters it takes, which is how you would write it in a
/// signature. Showing the constructors instead would be showing something the
/// language says is not yours to use.
pub fn sealed_declaration(
    name: &str,
    definition: &TypeDefinition<QualifiedName>,
    kind: &Kind,
    declared_in: &IdentifierPath,
) -> String {
    let parameters = match definition {
        TypeDefinition::Record(record) => record.type_parameters.as_slice(),
        TypeDefinition::Coproduct(coproduct) => coproduct.type_parameters.as_slice(),
        TypeDefinition::Signature(signature) => signature.vtable.type_parameters.as_slice(),
        TypeDefinition::Alias(alias) => alias.type_parameters.as_slice(),
        TypeDefinition::BaseType(..) => &[],
    };

    // The declaration, right up to the `::=`, and then a note in place of the right
    // of it: the shape says there *is* a structure, and the note says both that it is
    // withheld and where it is not.
    format!(
        "{} << structure hidden outside {declared_in} >>",
        head(&format!("{}{name}", modifiers(kind, true)), parameters)
    )
}

/// The words a declaration carries before its name. `confined` decides what may
/// cross a thread and `opaque` what may be looked inside, so both belong on the card
/// -- they are as much a part of the declaration as the constructors are. Every
/// unconfined type carries a confinement *variable* here, so only the ones declared
/// `confined` say so.
fn modifiers(kind: &Kind, opaque: bool) -> String {
    let mut result = kind;
    while let Kind::Arrow(_, codomain) = result {
        result = codomain;
    }

    let confined = match result {
        Kind::Star(Confinement::Confined) => "confined ",
        _ => "",
    };
    let opaque = if opaque { "opaque " } else { "" };
    format!("{confined}{opaque}")
}

/// The left of a declaration, up to and including the parameters it binds:
/// `Character ::=`, or `Menu ::= ∀command.`
fn head(name: &str, parameters: &[TypeVariable]) -> String {
    match quantifier(parameters) {
        Some(quantifier) => format!("{name} ::= {quantifier}"),
        None => format!("{name} ::="),
    }
}

/// A record's fields, laid out as they are written -- one per line, the brace
/// hanging beside the first, and the `::` in a column.
fn fields(fields: &[FieldSymbol<QualifiedName>]) -> String {
    let width = fields
        .iter()
        .map(|field| field.name.as_str().chars().count())
        .max()
        .unwrap_or_default();

    let mut rendered = String::new();
    for (index, field) in fields.iter().enumerate() {
        let label = field.name.as_str();
        rendered.push_str(if index == 0 { "  { " } else { "    " });
        rendered.push_str(label);
        for _ in label.chars().count()..width {
            rendered.push(' ');
        }
        rendered.push_str(" :: ");
        rendered.push_str(&signature(&field.type_signature));
        rendered.push('\n');
    }
    rendered.push_str("  }");
    rendered
}

/// Where a declaration stops fitting on one line. A hover panel is narrow, and a
/// wrapped line reads worse than a broken one.
const WIDTH: usize = 64;

/// What each of a declared signature's type parameters became at one use of it.
///
/// `traverse :: (α -> f β) -> t α -> f (t β)` used at `Text -> IO Unit -> …` says
/// `α = Text`, `f = IO`, `β = Unit`. The declared side is the only place the
/// author's own names survive -- elaboration replaces them with numbered
/// metavariables -- so the answer comes from walking the two in step, the written
/// tree against the inferred type, and reading off what stands where a parameter
/// was written.
///
/// Where the two disagree in shape the walk simply stops: this explains a use, it
/// does not check one. Reported in the order the parameters are met, each once.
pub fn instantiations(
    declared: &TypeExpression<ParseInfo, QualifiedName>,
    inferred: &Type,
) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut names = Names::default();
    align(declared, inferred, &mut found, &mut names);
    found
}

fn align(
    declared: &TypeExpression<ParseInfo, QualifiedName>,
    inferred: &Type,
    found: &mut Vec<(String, String)>,
    names: &mut Names,
) {
    match (declared, inferred) {
        (TypeExpression::Parameter(_, parameter), _) => {
            let name = parameter.as_str().to_owned();
            if !found.iter().any(|(seen, _)| *seen == name) {
                let mut rendered = String::new();
                write_type(&mut rendered, inferred, TOP, names);
                found.push((name, rendered));
            }
        }

        (
            TypeExpression::Arrow(
                _,
                ArrowTypeExpr {
                    domain, codomain, ..
                },
            ),
            Type::Arrow {
                domain: from,
                codomain: to,
                ..
            },
        ) => {
            align(domain, from, found, names);
            align(codomain, to, found, names);
        }

        (
            TypeExpression::Apply(
                _,
                ApplyTypeExpr {
                    function, argument, ..
                },
            ),
            Type::Apply {
                constructor,
                argument: applied,
                ..
            },
        ) => {
            align(function, constructor, found, names);
            align(argument, applied, found, names);
        }

        (TypeExpression::Tuple(_, TupleTypeExpr(written)), Type::Tuple(tuple)) => {
            for (element, actual) in written.iter().zip(tuple.elements()) {
                align(element, actual, found, names);
            }
        }

        (TypeExpression::ConfinementAscription(_, inner, _), _) => {
            align(inner, inferred, found, names);
        }

        // A constructor names itself, and anything else is a disagreement this has
        // nothing to say about.
        _ => {}
    }
}

/// An inferred type. Its variables are unification variables with no names of their
/// own, so they are named here, in the order they are met.
pub fn monotype(ty: &Type) -> String {
    let mut names = Names::default();
    let mut rendered = String::new();
    write_type(&mut rendered, ty, TOP, &mut names);
    rendered
}

/// Several inferred types that are read together. A variable has the same name in each,
/// and two types that merely share a name are told apart by where they are declared.
pub fn together<const N: usize>(types: [&Type; N]) -> [String; N] {
    let mut mentioned = Vec::new();
    for ty in types {
        mention_names(ty, &mut mentioned);
    }
    let mut names = Names {
        qualified: sharing_a_name(&mentioned),
        ..Names::default()
    };
    types.map(|ty| {
        let mut rendered = String::new();
        write_type(&mut rendered, ty, TOP, &mut names);
        rendered
    })
}

/// The names of several declarations, qualified only where that is what tells them apart.
pub fn names(names: &[QualifiedName]) -> Vec<String> {
    let mentioned = names.iter().map(Mention::Declared).collect::<Vec<_>>();
    let qualified = sharing_a_name(&mentioned);
    names
        .iter()
        .map(|name| {
            if qualified.contains(name) {
                name.to_string()
            } else {
                name.short_name().to_owned()
            }
        })
        .collect()
}

/// What a name in a type stands for.
#[derive(Clone, Copy, PartialEq)]
enum Mention<'a> {
    BuiltIn(&'a BaseType),
    Declared(&'a QualifiedName),
}

impl Mention<'_> {
    fn short_name(&self) -> String {
        match self {
            Self::BuiltIn(base) => base.to_string(),
            Self::Declared(name) => name.short_name().to_owned(),
        }
    }
}

fn mention_names<'a>(ty: &'a Type, mentioned: &mut Vec<Mention<'a>>) {
    match ty {
        Type::Variable(..) => {}
        Type::Base(base) => mentioned.push(Mention::BuiltIn(base)),
        Type::Constructor(name) => mentioned.push(Mention::Declared(name)),
        Type::Arrow {
            domain, codomain, ..
        } => {
            mention_names(domain, mentioned);
            mention_names(codomain, mentioned);
        }
        Type::Apply {
            constructor,
            argument,
            ..
        } => {
            mention_names(constructor, mentioned);
            mention_names(argument, mentioned);
        }
        Type::Array(element) => mention_names(element, mentioned),
        Type::Tuple(tuple) => {
            for element in tuple.elements() {
                mention_names(element, mentioned);
            }
        }
        Type::Record(record) => {
            for (_, field) in record.fields() {
                mention_names(field, mentioned);
            }
        }
        Type::Coproduct(coproduct) => {
            for argument in coproduct
                .constructors()
                .flat_map(|(_, arguments)| arguments)
            {
                mention_names(argument, mentioned);
            }
        }
    }
}

/// The declarations that have their name in common with something else mentioned.
fn sharing_a_name(mentioned: &[Mention<'_>]) -> HashSet<QualifiedName> {
    let mut by_name: HashMap<String, Vec<Mention<'_>>> = HashMap::new();
    for mention in mentioned {
        let same_name = by_name.entry(mention.short_name()).or_default();
        if !same_name.contains(mention) {
            same_name.push(*mention);
        }
    }
    by_name
        .into_values()
        .filter(|same_name| same_name.len() > 1)
        .flatten()
        .filter_map(|mention| match mention {
            Mention::BuiltIn(..) => None,
            Mention::Declared(name) => Some(name.clone()),
        })
        .collect()
}

/// The same, as a *signature*: a type with variables left in it is polymorphic, and
/// a signature has to say so -- `α -> α` is not something you may write, `∀α. α -> α`
/// is.
pub fn quantified(ty: &Type) -> String {
    constrained(&[], ty)
}

/// A signature recovered from an elaborated type. Elaboration turns a constraint
/// into a *dictionary parameter*, so a term written `λx. "`x`"` comes back typed
/// `Display α -> α -> Text`: the premise, prepended as an argument. Written back out
/// it belongs where it was written, in the `|-` context -- and the arrow it was
/// standing in is not one of the function's own.
///
/// Everything is named together, so the `α` of the premise is the `α` of the type.
pub fn constrained(premises: &[&Type], body: &Type) -> String {
    let mut names = Names::default();

    let premises = premises
        .iter()
        .map(|premise| {
            let mut rendered = String::new();
            write_type(&mut rendered, premise, TOP, &mut names);
            rendered
        })
        .collect::<Vec<_>>();

    let mut rendered = String::new();
    write_type(&mut rendered, body, TOP, &mut names);

    let context = match premises.as_slice() {
        [] => String::new(),
        premises => format!("{} |- ", premises.join(" + ")),
    };

    match names.in_order.as_slice() {
        [] => format!("{context}{rendered}"),
        bound => {
            let bound = bound
                .iter()
                .map(|name| match names.kinds.get(name) {
                    Some(Kind::Star(..)) | None => name.clone(),
                    Some(kind) => format!("{name} : {kind}"),
                })
                .collect::<Vec<_>>()
                .join(" ");
            format!("∀{bound}. {context}{rendered}")
        }
    }
}

/// Whether a type is fully determined -- no unification variable left anywhere in
/// it. An editor should only report what a use was instantiated to when the answer
/// is the whole answer.
pub fn is_ground(ty: &Type) -> bool {
    match ty {
        Type::Variable(..) => false,
        Type::Base(..) | Type::Constructor(..) => true,
        Type::Arrow {
            domain, codomain, ..
        } => is_ground(domain) && is_ground(codomain),
        Type::Apply {
            constructor,
            argument,
            ..
        } => is_ground(constructor) && is_ground(argument),
        Type::Array(element) => is_ground(element),
        Type::Tuple(tuple) => tuple.elements().iter().all(is_ground),
        Type::Record(record) => record.fields().iter().all(|(_, field)| is_ground(field)),
        Type::Coproduct(coproduct) => coproduct
            .constructors()
            .all(|(_, arguments)| arguments.iter().all(is_ground)),
    }
}

/// The domain of a function type -- what a lambda's parameter is bound at.
pub fn domain(ty: &Type) -> String {
    match ty {
        Type::Arrow { domain, .. } => monotype(domain),
        other => monotype(other),
    }
}

/// Precedence, rising: an arrow binds loosest, then application, then an atom.
/// A rendering at level `n` parenthesises anything that binds looser than `n`.
const TOP: u8 = 0;
const ARGUMENT_OF_ARROW: u8 = 1;
const ARGUMENT_OF_APPLY: u8 = 2;

fn write_type(out: &mut String, ty: &Type, level: u8, names: &mut Names) {
    match ty {
        Type::Variable(variable) => out.push_str(&names.of(variable)),

        Type::Base(base) => out.push_str(&base.to_string()),

        Type::Constructor(name) if names.qualified.contains(name) => {
            out.push_str(&name.to_string());
        }

        Type::Constructor(name) => out.push_str(name.member.as_str()),

        Type::Arrow {
            domain, codomain, ..
        } => parenthesised(out, level > TOP, |out| {
            write_type(out, domain, ARGUMENT_OF_ARROW, names);
            out.push_str(" -> ");
            write_type(out, codomain, TOP, names);
        }),

        Type::Apply {
            constructor,
            argument,
            ..
        } => parenthesised(out, level >= ARGUMENT_OF_APPLY, |out| {
            write_type(out, constructor, ARGUMENT_OF_ARROW, names);
            out.push(' ');
            write_type(out, argument, ARGUMENT_OF_APPLY, names);
        }),

        // `Array` is an ordinary constructor in the source: `Array α`, not `[α]`.
        Type::Array(element) => parenthesised(out, level >= ARGUMENT_OF_APPLY, |out| {
            out.push_str("Array ");
            write_type(out, element, ARGUMENT_OF_APPLY, names);
        }),

        Type::Tuple(tuple) => {
            out.push('(');
            for (index, element) in tuple.elements().iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_type(out, element, TOP, names);
            }
            out.push(')');
        }

        Type::Record(record) => {
            out.push_str("{ ");
            for (index, (label, field)) in record.fields().iter().enumerate() {
                if index > 0 {
                    out.push_str("; ");
                }
                out.push_str(label.as_str());
                out.push_str(" :: ");
                write_type(out, field, TOP, names);
            }
            out.push_str(" }");
        }

        Type::Coproduct(coproduct) => parenthesised(out, level > TOP, |out| {
            for (index, (constructor, arguments)) in coproduct.constructors().enumerate() {
                if index > 0 {
                    out.push_str(" | ");
                }
                out.push_str(constructor.member.as_str());
                for argument in arguments {
                    out.push(' ');
                    write_type(out, argument, ARGUMENT_OF_APPLY, names);
                }
            }
        }),
    }
}

fn write_expression(
    out: &mut String,
    expression: &TypeExpression<ParseInfo, impl SignatureName>,
    level: u8,
) {
    match expression {
        TypeExpression::Constructor(_, name) => out.push_str(name.short_name()),

        TypeExpression::Parameter(_, name) => out.push_str(name.as_str()),

        TypeExpression::Arrow(
            _,
            ArrowTypeExpr {
                domain, codomain, ..
            },
        ) => parenthesised(out, level > TOP, |out| {
            write_expression(out, domain, ARGUMENT_OF_ARROW);
            out.push_str(" -> ");
            write_expression(out, codomain, TOP);
        }),

        TypeExpression::Apply(
            _,
            ApplyTypeExpr {
                function, argument, ..
            },
        ) => parenthesised(out, level >= ARGUMENT_OF_APPLY, |out| {
            write_expression(out, function, ARGUMENT_OF_ARROW);
            out.push(' ');
            write_expression(out, argument, ARGUMENT_OF_APPLY);
        }),

        TypeExpression::Tuple(_, TupleTypeExpr(elements)) => {
            out.push('(');
            for (index, element) in elements.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_expression(out, element, TOP);
            }
            out.push(')');
        }

        // A capability ascription is part of the type's meaning, not of its shape;
        // it is elided here for the same reason kinds are.
        TypeExpression::ConfinementAscription(_, inner, _) => write_expression(out, inner, level),
    }
}

fn constraint(constraint: &ConstraintExpression<ParseInfo, impl SignatureName>) -> String {
    let mut rendered = constraint.class.short_name().to_owned();
    for parameter in &constraint.parameters {
        rendered.push(' ');
        write_expression(&mut rendered, parameter, ARGUMENT_OF_APPLY);
    }
    rendered
}

/// `∀α β.` -- one binder for every variable, never a nest of them, and `None` when
/// nothing is bound. A variable carries its kind only when that kind is not `*`,
/// which is how a signature writes it: `∀m : * -> * α.`
fn quantifier(variables: &[TypeVariable]) -> Option<String> {
    if variables.is_empty() {
        return None;
    }

    let bound = variables
        .iter()
        .map(|variable| match &variable.kind {
            Kind::Star(..) => variable.name.as_str().to_owned(),
            kind => format!("{} : {kind}", variable.name.as_str()),
        })
        .collect::<Vec<_>>()
        .join(" ");

    Some(format!("∀{bound}."))
}

fn parenthesised<F>(out: &mut String, parenthesise: bool, write: F)
where
    F: FnOnce(&mut String),
{
    if parenthesise {
        out.push('(');
    }
    write(out);
    if parenthesise {
        out.push(')');
    }
}

/// Names for the variables of an inferred type. A unification variable has only a
/// serial number, so it is named on sight, in the order the type mentions it -- the
/// Greek letters the standard library's own signatures use.
#[derive(Default)]
struct Names {
    assigned: HashMap<MetaVariable, String>,
    taken: HashSet<String>,
    kinds: HashMap<String, Kind>,
    /// The names handed out, in the order they were: what a `∀` binds, in the order
    /// the type mentions them.
    in_order: Vec<String>,
    /// The types that have to be written with their module, because another one here is
    /// called the same.
    qualified: HashSet<QualifiedName>,
}

const LETTERS: [&str; 8] = ["α", "β", "γ", "δ", "ε", "ζ", "η", "θ"];

impl Names {
    fn of(&mut self, variable: &MetaVariable) -> String {
        if let Some(name) = self.assigned.get(variable) {
            return name.clone();
        }

        let name = (0..)
            .map(|index| match index {
                index if index < LETTERS.len() => LETTERS[index].to_owned(),
                index => format!(
                    "{}{}",
                    LETTERS[index % LETTERS.len()],
                    index / LETTERS.len()
                ),
            })
            .find(|candidate| !self.taken.contains(candidate))
            .expect("an unused name");

        self.taken.insert(name.clone());
        self.assigned.insert(variable.clone(), name.clone());
        self.kinds.insert(name.clone(), variable.kind().clone());
        self.in_order.push(name.clone());
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ast::{Confinement, namer::QualifiedName},
        parser::IdentifierPath,
        typer::{BaseType, TupleType},
    };

    fn named(name: &str) -> Type {
        Type::Constructor(QualifiedName::new(IdentifierPath::new("Stdlib.Data"), name))
    }

    fn arrow(domain: Type, codomain: Type) -> Type {
        Type::Arrow {
            capture: Confinement::Unconfined,
            domain: domain.into(),
            codomain: codomain.into(),
        }
    }

    fn apply(constructor: Type, argument: Type) -> Type {
        Type::Apply {
            constructor: constructor.into(),
            argument: argument.into(),
            capture: None,
        }
    }

    fn variable() -> Type {
        Type::Variable(crate::typer::MetaVariable::fresh())
    }

    #[test]
    fn a_name_is_written_the_way_a_signature_writes_it() {
        // Not `Stdlib.Data.List [ __builtin__.Int ]`.
        assert_eq!(
            monotype(&apply(named("List"), Type::Base(BaseType::Int))),
            "List Int"
        );
    }

    #[test]
    fn an_arrow_associates_to_the_right_and_is_parenthesised_only_where_it_must_be() {
        let int = || Type::Base(BaseType::Int);
        // `Int -> Int -> Int`, not `(Int -> (Int -> Int))`.
        assert_eq!(
            monotype(&arrow(int(), arrow(int(), int()))),
            "Int -> Int -> Int"
        );
        // A function *argument* keeps its parentheses, or it reads as one arrow.
        assert_eq!(
            monotype(&arrow(arrow(int(), int()), int())),
            "(Int -> Int) -> Int"
        );
    }

    #[test]
    fn an_applied_argument_that_is_itself_applied_keeps_its_parentheses() {
        let inner = apply(named("Menu_Item"), variable());
        assert_eq!(monotype(&apply(named("List"), inner)), "List (Menu_Item α)");
    }

    #[test]
    fn a_function_in_an_application_is_parenthesised() {
        let function = arrow(Type::Base(BaseType::Int), Type::Base(BaseType::Text));
        assert_eq!(
            monotype(&apply(named("List"), function)),
            "List (Int -> Text)"
        );
    }

    #[test]
    fn variables_are_named_in_the_order_they_are_met_and_kept_that_way() {
        let first = variable();
        let second = variable();
        // `α -> β -> α`: the same variable twice is the same name twice.
        let ty = arrow(first.clone(), arrow(second, first));
        assert_eq!(monotype(&ty), "α -> β -> α");
    }

    #[test]
    fn a_tuple_and_an_array_read_as_they_are_written() {
        let pair = Type::Tuple(TupleType(vec![Type::Base(BaseType::Int), variable()]));
        assert_eq!(monotype(&pair), "(Int, α)");
        assert_eq!(monotype(&Type::Array(variable().into())), "Array α");
    }

    #[test]
    fn types_shown_together_name_the_same_variable_the_same() {
        let shared = variable();
        let left = arrow(variable(), shared.clone());
        assert_eq!(
            together([&left, &apply(named("List"), shared)]),
            ["α -> β", "List β"]
        );
    }

    #[test]
    fn types_that_share_a_name_are_told_apart_by_their_module() {
        let declared_in =
            |module| Type::Constructor(QualifiedName::new(IdentifierPath::new(module), "Text"));
        assert_eq!(
            together([
                &arrow(declared_in("Mine"), named("List")),
                &declared_in("Theirs")
            ]),
            ["Mine.Text -> List", "Theirs.Text"]
        );
        assert_eq!(
            together([&declared_in("Mine"), &declared_in("Mine")]),
            ["Text", "Text"]
        );
    }

    #[test]
    fn a_type_with_a_variable_in_it_is_not_ground() {
        assert!(is_ground(&apply(named("List"), Type::Base(BaseType::Int))));
        assert!(!is_ground(&apply(named("List"), variable())));
        assert!(!is_ground(&arrow(Type::Base(BaseType::Int), variable())));
    }
}
