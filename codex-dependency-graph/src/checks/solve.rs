use ir::{ast::RefKind, graph_ids::ItemKey};

use crate::{
    checks::env::AutoInterface,
    infer::{Arg, GraphTypeId, Head, Substitution, View},
};

use super::{
    BodyInfer, Obligation,
    diag::DiagKind,
    env::{AdtShape, BoundSatisfactionCandidate, ProgramBodyQueries},
};

/// How far the nested obligations of impls may recurse before giving up.
///
/// If this is hit and you see this, please fix your program, that 390ns is not worth it bro. just reify it atp
const MAX_ROUNDS: usize = 64;

enum Outcome {
    Solved,
    Waiting,
    Failed,
}

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn solve_obligations(&mut self) {
        for _ in 0..MAX_ROUNDS {
            let batch = std::mem::take(&mut self.obligations);
            let mut waiting = Vec::new();
            let mut progressed = false;
            for ob in batch {
                match self.solve_one(&ob) {
                    Outcome::Solved => progressed = true,
                    Outcome::Failed => {
                        progressed = true;
                        self.report(
                            ob.span,
                            DiagKind::UnsatisfiedBound {
                                ty: ob.ty,
                                interface: ob.interface,
                            },
                        );
                    }
                    Outcome::Waiting => waiting.push(ob),
                }
            }

            waiting.append(&mut self.obligations);
            self.obligations = waiting;

            if !progressed {
                return;
            }
        }
    }

    pub(super) fn report_unsolved_obligations(&mut self) {
        for ob in std::mem::take(&mut self.obligations) {
            if matches!(self.infer_context.head(ob.ty), Head::Var(_) | Head::Error) {
                continue;
            }
            self.report(
                ob.span,
                DiagKind::AmbiguousImpl {
                    ty: ob.ty,
                    interface: ob.interface,
                },
            );
        }
    }

    fn solve_one(&mut self, ob: &Obligation<'a>) -> Outcome {
        let head = self.infer_context.head(ob.ty);
        match head {
            Head::Var(_) => return Outcome::Waiting,
            Head::Error => return Outcome::Solved,
            _ => {}
        }
        let is_auto = self.body_queries.is_auto_interface(ob.interface);
        if is_auto {
            match self.infer_context.view(ob.ty) {
                Some(View::Fn { params, ret }) => {
                    for ty in params.to_vec().into_iter().chain([ret]) {
                        self.obligations.push(Obligation {
                            ty,
                            interface: ob.interface,
                            args: Vec::new(),
                            span: ob.span,
                        });
                    }
                    return Outcome::Solved;
                }
                Some(View::Ref { kind, inner, .. }) => {
                    if kind == RefKind::Alias {
                        for k in [AutoInterface::Send, AutoInterface::Sync] {
                            let iface = self
                                .body_queries
                                .get_auto_interface(k)
                                .unwrap_or(ob.interface);
                            self.obligations.push(Obligation {
                                ty: inner,
                                interface: iface,
                                args: Vec::new(),
                                span: ob.span,
                            });
                        }
                    } else {
                        // `&T` needs `T: Sync` and `&mut T` needs `T: Send`
                        let req_iface = if let Some(AutoInterface::Send) =
                            self.body_queries.get_auto_interface_kind(ob.interface)
                            && kind != RefKind::Unique
                        {
                            self.sync_interface().unwrap_or(ob.interface)
                        } else {
                            ob.interface
                        };
                        self.obligations.push(Obligation {
                            ty: inner,
                            interface: req_iface,
                            args: Vec::new(),
                            span: ob.span,
                        });
                    }
                    return Outcome::Solved;
                }
                Some(View::Tuple(elems)) => {
                    for &ty in &*elems {
                        self.obligations.push(Obligation {
                            ty,
                            interface: ob.interface,
                            args: Vec::new(),
                            span: ob.span,
                        });
                    }
                    return Outcome::Solved;
                }
                Some(
                    View::Owned(inner)
                    | View::Nullable(inner)
                    | View::Array { inner, .. }
                    | View::Slice(inner),
                ) => {
                    self.obligations.push(Obligation {
                        ty: inner,
                        interface: ob.interface,
                        args: Vec::new(),
                        span: ob.span,
                    });
                    return Outcome::Solved;
                }
                _ => {}
            }
            if matches!(head, Head::Prim(_)) {
                return Outcome::Solved;
            }
        }

        // `dyn I` implements `I`.
        if !is_auto
            && let Some(bounds) = self.dyn_bounds(ob.ty)
            && let Some((_, args)) = bounds.iter().find(|(i, _)| *i == ob.interface)
        {
            if !ob.args.is_empty() && self.unify_all(&ob.args, args).is_none() {
                return Outcome::Failed;
            }
            return Outcome::Solved;
        }

        let candidates = self.body_queries.find_implementations(ob.interface, &head);
        if candidates.is_empty()
            && is_auto
            && let Some(View::Adt { def, args }) = self.infer_context.view(ob.ty)
            && let Some(adt) = self.body_queries.find_adt(def)
        {
            if !self.auto_visiting.insert((ob.interface, ob.ty)) {
                return Outcome::Solved;
            }
            let subst = self.adt_substitute(&adt, &args);
            let mut push_field = |ty| {
                let instantiated = self.infer_context.instantiate(ty, &subst);
                self.obligations.push(Obligation {
                    ty: instantiated,
                    interface: ob.interface,
                    args: Vec::new(),
                    span: ob.span,
                });
            };
            match &adt.shape {
                AdtShape::Struct(fields) => {
                    for f in fields {
                        push_field(f.ty);
                    }
                }
                AdtShape::Enum(variants) => {
                    for v in variants {
                        for f in &v.fields {
                            push_field(f.ty);
                        }
                    }
                }
            }
            return Outcome::Solved;
        }
        let fitting: Vec<usize> = (0..candidates.len())
            .filter(|&i| self.fits(&candidates[i], ob))
            .collect();

        match fitting[..] {
            [] => Outcome::Failed,
            [only] => {
                self.apply_candidate(&candidates[only], ob);
                Outcome::Solved
            }
            _ => Outcome::Waiting,
        }
    }

    fn fits(&mut self, candidate: &BoundSatisfactionCandidate<'bump>, ob: &Obligation<'a>) -> bool {
        let snap = self.infer_context.get_snapshot();
        let ok = self.unify_candidate(candidate, ob).is_some();
        self.infer_context.rollback_to(snap);
        ok
    }

    fn apply_candidate(
        &mut self,
        candidate: &BoundSatisfactionCandidate<'bump>,
        ob: &Obligation<'a>,
    ) {
        if let Some((subst, args)) = self.unify_candidate(candidate, ob) {
            if let BoundSatisfactionCandidate::Impl(found) = candidate {
                self.apply_generic_bounds(&found.impl_info.generics, &args, &subst, ob.span);
            }
        }
    }

    fn unify_candidate(
        &mut self,
        candidate: &BoundSatisfactionCandidate<'bump>,
        ob: &Obligation<'a>,
    ) -> Option<(Substitution, Vec<Arg>)> {
        match candidate {
            BoundSatisfactionCandidate::Bound { args } => {
                if !ob.args.is_empty() {
                    let wanted: Vec<GraphTypeId> =
                        args.iter().map(|&t| self.infer_context.lift(t)).collect();
                    self.unify_all(&ob.args, &wanted)?;
                }
                Some((Substitution::new(), Vec::new()))
            }
            BoundSatisfactionCandidate::Impl(found) => {
                let is_const: Vec<bool> = found
                    .impl_info
                    .generics
                    .iter()
                    .map(|g| g.is_const)
                    .collect();
                let args = self.infer_context.fresh_args(&is_const, u32::MAX);
                let subst = Substitution::new()
                    .with_args(found.impl_info.item, args.clone())
                    .with_receiver(found.impl_info.item, ob.ty);
                let target = self
                    .infer_context
                    .instantiate(found.impl_info.target, &subst);
                self.infer_context.unify(target, ob.ty).ok()?;
                let theirs: Vec<GraphTypeId> = found
                    .interface_args
                    .iter()
                    .map(|&t| self.infer_context.instantiate(t, &subst))
                    .collect();
                self.unify_all(&ob.args, &theirs)?;

                Some((subst, args))
            }
        }
    }

    fn unify_all(&mut self, ours: &[GraphTypeId], theirs: &[GraphTypeId]) -> Option<()> {
        if ours.len() != theirs.len() {
            return None;
        }
        ours.iter()
            .zip(theirs)
            .all(|(&a, &b)| self.infer_context.unify(a, b).is_ok())
            .then_some(())
    }

    fn sync_interface(&self) -> Option<ItemKey> {
        self.body_queries.get_auto_interface(AutoInterface::Sync)
    }
}
