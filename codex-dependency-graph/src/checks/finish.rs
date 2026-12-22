use ir::{ast::Op, span::SourceSpan};

use crate::{
    checks::GenericArg,
    graph_type::GraphType,
    infer::{Arg, GraphTypeId, UnresolvedKind},
};

use super::{
    BodyInfer, ExprId, PAT_ORIGIN_BIT, PatternId, UnfinishedCallee,
    diag::{DiagKind, InferDiag, sort_diags},
    env::ProgramBodyQueries,
    result::{BodyTypes, Callee, CalleeContainer, InferredBodyResult, LocalInfo},
};

/// A check that needs resolved types and so waits until the body is done.
#[derive(Clone, Debug)]
pub(crate) enum Deferred<'a> {
    Binary {
        op: Op,
        left: GraphTypeId,
        right: GraphTypeId,
        span: SourceSpan<'a>,
    },
    Unary {
        op: Op,
        operand: GraphTypeId,
        span: SourceSpan<'a>,
    },
    Cast {
        from: GraphTypeId,
        to: GraphTypeId,
        span: SourceSpan<'a>,
    },
}

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn finish(mut self) -> InferredBodyResult<'a, 'bump> {
        self.solve_obligations();
        self.apply_generic_defaults();
        self.infer_context.apply_literal_defaults();
        // Literals now have types, which may be what an obligation was waiting for.
        self.solve_obligations();
        self.report_unsolved_obligations();
        for deferred in std::mem::take(&mut self.deferred) {
            match deferred {
                Deferred::Cast { from, to, span } => self.check_deferred_cast(from, to, span),
                op => self.check_deferred_operator(&op),
            }
        }
        // Resolving the types the checks above looked at is not "unresolved".
        let _ = self.infer_context.take_unresolved();

        let types = self.resolve_body();
        let mut diags = self.unresolved_diags(&types);
        diags.extend(self.resolve_diags());
        sort_diags(&mut diags);
        InferredBodyResult { types, diags }
    }

    fn apply_generic_defaults(&mut self) {
        for (var, default) in std::mem::take(&mut self.defaults) {
            if self.infer_context.as_var(var).is_some() {
                let _ = self.infer_context.unify(var, default);
            }
        }
    }

    fn resolve_body(&mut self) -> BodyTypes<'a, 'bump> {
        let error = self.it.error();
        let exprs = std::mem::take(&mut self.expr_tys)
            .into_iter()
            .map(|t| t.map_or(error, |t| self.infer_context.resolve_to_graph_type(t)))
            .collect();
        let patterns = std::mem::take(&mut self.pat_tys)
            .into_iter()
            .map(|t| t.map_or(error, |t| self.infer_context.resolve_to_graph_type(t)))
            .collect();
        let locals = std::mem::take(&mut self.locals)
            .into_iter()
            .map(|l| LocalInfo {
                name: l.name,
                span: l.span,
                ty: self.infer_context.resolve_to_graph_type(l.ty),
                mutable: l.mutable,
                kind: l.kind,
            })
            .collect();
        let callees = std::mem::take(&mut self.callees)
            .into_iter()
            .map(|(id, c)| (id, self.resolve_callee(c)))
            .collect();
        let coerced_tys = std::mem::take(&mut self.coerced_tys)
            .into_iter()
            .map(|(id, ty)| (id, self.infer_context.resolve_to_graph_type(ty)))
            .collect();
        let ret = self
            .result
            .map_or(error, |t| self.infer_context.resolve_to_graph_type(t));
        BodyTypes {
            exprs,
            patterns,
            locals,
            pat_locals: std::mem::take(&mut self.pat_locals),
            callees,
            adjustments: std::mem::take(&mut self.adjustments),
            coerced_tys,
            fields: std::mem::take(&mut self.fields),
            uses: std::mem::take(&mut self.uses),
            ret,
            values: std::mem::take(&mut self.values),
        }
    }

    fn resolve_callee(&mut self, callee: UnfinishedCallee) -> Callee<'bump> {
        match callee {
            UnfinishedCallee::Func {
                func,
                args,
                container,
            } => Callee::Func {
                func,
                generic_args: self.resolve_generic_args(args),
                container: container.map(|c| CalleeContainer {
                    owner: c.owner,
                    owner_args: self.resolve_generic_args(c.owner_args),
                    container_kind: c.container_kind,
                    receiver_ty: self.infer_context.resolve_to_graph_type(c.receiver_ty),
                }),
            },
            UnfinishedCallee::DynamicFunc => Callee::Value,
            UnfinishedCallee::Variant { adt, variant, args } => Callee::Variant {
                adt,
                variant,
                args: self.resolve_types(args),
            },
            UnfinishedCallee::Struct { adt, args } => Callee::Struct {
                adt,
                args: self.resolve_types(args),
            },
            UnfinishedCallee::Intrinsic { kind, type_args } => Callee::Intrinsic {
                kind,
                type_args: self.resolve_types(type_args),
            },
            UnfinishedCallee::SliceMethod(m) => Callee::SliceMethod(m),
        }
    }

    fn resolve_types(&mut self, tys: Vec<GraphTypeId>) -> Vec<GraphType<'bump>> {
        tys.into_iter()
            .map(|t| self.infer_context.resolve_to_graph_type(t))
            .collect()
    }

    fn resolve_generic_args(&mut self, args: Vec<Arg>) -> Vec<GenericArg<'bump>> {
        args.into_iter()
            .map(|arg| match arg {
                Arg::ArgType(t) => GenericArg::Type(self.infer_context.resolve_to_graph_type(t)),
                Arg::ArgLength(l) => match self.infer_context.resolve_len(l) {
                    Some(len) => GenericArg::Len(len),
                    None => GenericArg::Type(self.it.error()),
                },
            })
            .collect()
    }

    fn unresolved_diags(
        &mut self,
        _types: &BodyTypes<'a, 'bump>,
    ) -> Vec<InferDiag<'a, GraphType<'bump>>> {
        let unresolved = self.infer_context.take_unresolved();
        if !self.diags.is_empty() {
            return Vec::new();
        }
        let mut seen = Vec::new();
        unresolved
            .into_iter()
            .filter(|u| u.what == UnresolvedKind::Type)
            .filter(|u| {
                let first = !seen.contains(&u.origin);
                seen.push(u.origin);
                first
            })
            .filter_map(|u| self.origin_span(u.origin))
            .map(|span| InferDiag {
                span,
                kind: DiagKind::CannotInfer,
            })
            .collect()
    }

    fn origin_span(&self, origin: u32) -> Option<SourceSpan<'a>> {
        if origin == u32::MAX {
            return None;
        }
        if origin & PAT_ORIGIN_BIT != 0 {
            let id = PatternId(origin & !PAT_ORIGIN_BIT);
            return (id.index() < self.index.get_pattern_count())
                .then(|| self.index.get_pattern_span(id));
        }
        let id = ExprId(origin);
        (id.index() < self.index.get_expr_count()).then(|| self.index.get_expr_span(id))
    }

    fn resolve_diags(&mut self) -> Vec<InferDiag<'a, GraphType<'bump>>> {
        let diags = std::mem::take(&mut self.diags);
        let resolved = diags
            .into_iter()
            .map(|d| InferDiag {
                span: d.span,
                kind: d.kind.map(|t| self.infer_context.resolve_to_graph_type(t)),
            })
            .collect();
        let _ = self.infer_context.take_unresolved();
        resolved
    }
}
