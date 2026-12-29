//! Recovering elaboration for editor features.

use tracing::instrument;

use super::{
    Elaborating, SymbolTable, TypeErrors, Typed, Typing, TypingContext,
    elaboration::{
        Elaborated, InferredDeclarations, snapshot_elaboration, term_errors, terms_for_discharge,
        with_dependents,
    },
};
use crate::{
    ast::namer::{Identifier, Named, QualifiedName, SymbolName, TermSymbol},
    parser::ParseInfo,
    phase, profile,
};

pub struct EditorElaboration {
    pub symbols: SymbolTable,
    /// Only a complete check replaces the last successful snapshot.
    pub reusable: Option<Elaborated>,
    pub errors: TypeErrors,
}

impl phase::SymbolTable<Named> {
    pub fn elaborate_for_editor(mut self, warm: &Elaborated) -> Elaborating<EditorElaboration> {
        let mut elaboration = self.prepare_elaboration(warm)?;
        let errors = profile::time("type checker: elaborate terms", || {
            let InferredDeclarations {
                bodies,
                selectors,
                witnesses,
                dependencies,
                mut failures,
            } = self.infer_declarations(&mut elaboration, Self::type_term_for_editor)?;

            let terms = terms_for_discharge(bodies, selectors);
            let _discharge = profile::span("type checker: discharge constraints");
            for (symbol, term) in terms {
                if let Err(error) = elaboration.discharge_term(symbol, term, &witnesses) {
                    failures.push((SymbolName::Term(symbol.name.clone()), Some(error)));
                }
            }

            if !failures.is_empty() {
                // A failed declaration may already have supplied its scheme to callers.
                let affected =
                    with_dependents(&dependencies, failures.iter().map(|(name, _)| name.clone()));
                elaboration
                    .symbols
                    .retain(|name, _| !affected.contains(name));
            }
            Ok::<_, TypeErrors>(term_errors(failures))
        })?;

        let symbols = self.finish_elaboration(elaboration.symbols);
        let reusable = errors
            .0
            .is_empty()
            .then(|| snapshot_elaboration(&symbols, &elaboration.ctx, elaboration.digests));
        Ok(EditorElaboration {
            symbols,
            reusable,
            errors,
        })
    }

    #[instrument(name = "type_term", skip_all)]
    fn type_term_for_editor(
        &self,
        symbol: &TermSymbol<ParseInfo, QualifiedName, Identifier>,
        ctx: &mut TypingContext,
    ) -> Typing<Typed> {
        // An unresolved name may have become a hole whose type is unconstrained.
        // Keep the body available for hover and typed-hole actions.
        Ok(self.infer_term(symbol, ctx)?.bind(&symbol.name, ctx))
    }
}
