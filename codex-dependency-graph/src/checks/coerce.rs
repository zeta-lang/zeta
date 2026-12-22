use ir::{
    ast::{MutabilityState, RefKind},
    span::SourceSpan,
};

use crate::{
    checks::result::DerefKind,
    graph_type::GraphPrimitive,
    infer::{GraphTypeId, Head, Mismatch, View},
};

use super::{
    BodyInfer, GraphExpr, Obligation, diag::DiagKind, env::ProgramBodyQueries, result::Adjustment,
};
use crate::nodes::ItemKey;

fn downgrades_ref(from: RefKind, to: RefKind) -> bool {
    matches!(
        (from, to),
        (RefKind::Unique, RefKind::Shared | RefKind::Alias) | (RefKind::Alias, RefKind::Shared)
    )
}

fn downgrades_mut(from: MutabilityState, to: MutabilityState) -> bool {
    matches!((from, to), (MutabilityState::Mut, MutabilityState::Const))
}

impl<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, E> {
    pub(super) fn check_expr_coerce(
        &mut self,
        e: &'a GraphExpr<'a>,
        expected: GraphTypeId,
    ) -> GraphTypeId {
        let found = self.check_expr(e, Some(expected));
        self.coerce(e, found, expected);
        expected
    }

    pub(super) fn unify_at(
        &mut self,
        span: SourceSpan<'a>,
        expected: GraphTypeId,
        found: GraphTypeId,
    ) -> bool {
        match self.infer_context.unify(expected, found) {
            Ok(()) => true,
            Err(m) => {
                self.report_mismatch(span, m);
                false
            }
        }
    }

    fn report_mismatch(&mut self, span: SourceSpan<'a>, m: Mismatch) {
        self.report(
            span,
            DiagKind::TypeMismatch {
                expected: m.expected,
                found: m.found,
                reason: m.reason,
            },
        );
    }

    /// Whether `e` of type `found` can be used as `expected`
    pub(super) fn coerce(
        &mut self,
        e: &'a GraphExpr<'a>,
        found: GraphTypeId,
        expected: GraphTypeId,
    ) -> bool {
        let mismatch = match self.infer_context.unify(expected, found) {
            Ok(()) => return true,
            Err(m) => m,
        };
        match self.try_adjust(found, expected, e.get_span()) {
            Some(adjustments) => {
                if !adjustments.is_empty() {
                    self.coerced_tys.insert(self.id(e), expected);
                    self.adjust(e, adjustments);
                }
                true
            }
            None => {
                self.report_mismatch(e.get_span(), mismatch);
                false
            }
        }
    }

    /// `?^T` or `&?^T` where `?&T`, `?&mut T` or `?&alias T` is wanted.
    fn try_nullable_owned_to_ref(
        &mut self,
        found: GraphTypeId,
        expected: GraphTypeId,
    ) -> Option<Vec<Adjustment>> {
        let Some(View::Nullable(want_opt)) = self.infer_context.view(expected) else {
            return None;
        };
        let Some(View::Ref {
            inner: want,
            kind: want_kind,
        }) = self.infer_context.view(want_opt)
        else {
            return None;
        };
        let (nullable, mut adjustments) = match self.infer_context.view(found)? {
            View::Nullable(_) => (found, Vec::new()),
            View::Ref { inner, kind } if same_or_weaker(kind, want_kind) => {
                (inner, vec![Adjustment::Deref(DerefKind::Ref)])
            }
            _ => return None,
        };
        let Some(View::Nullable(owned)) = self.infer_context.view(nullable) else {
            return None;
        };
        let Some(View::Owned(pointee)) = self.infer_context.view(owned) else {
            return None;
        };
        let snap = self.infer_context.get_snapshot();
        if self.infer_context.unify(want, pointee).is_err() {
            self.infer_context.rollback_to(snap);
            return None;
        }
        self.infer_context.commit(snap);
        adjustments.push(Adjustment::NullableOwnedToRef(want_kind));
        Some(adjustments)
    }

    /// `^T` -> `&T`
    fn try_owned_to_ref(
        &mut self,
        found: GraphTypeId,
        expected: GraphTypeId,
    ) -> Option<Vec<Adjustment>> {
        let Some(View::Ref {
            inner: want,
            kind: want_kind,
        }) = self.infer_context.view(expected)
        else {
            return None;
        };
        let (owned, mut adjustments) = match self.infer_context.view(found)? {
            View::Owned(inner) => (inner, Vec::new()),
            View::Ref { inner, kind } if same_or_weaker(kind, want_kind) => {
                match self.infer_context.view(inner) {
                    Some(View::Owned(owned)) => (owned, vec![Adjustment::Deref(DerefKind::Ref)]),
                    _ => return None,
                }
            }
            _ => return None,
        };
        let snap = self.infer_context.get_snapshot();
        if self.infer_context.unify(want, owned).is_err() {
            self.infer_context.rollback_to(snap);
            return None;
        }
        self.infer_context.commit(snap);
        adjustments.push(Adjustment::Deref(DerefKind::Owned));
        adjustments.push(Adjustment::Autoref(want_kind));
        Some(adjustments)
    }

    fn try_adjust(
        &mut self,
        found: GraphTypeId,
        expected: GraphTypeId,
        span: SourceSpan<'a>,
    ) -> Option<Vec<Adjustment>> {
        if self.infer_context.head(found) == Head::Prim(GraphPrimitive::Never) {
            return Some(vec![Adjustment::NeverToAny]);
        }

        // 3 when we wanted f64.
        if self.infer_context.promote_int_literal(found, expected) {
            return Some(Vec::new());
        }

        // Widen a smaller integer to a larger integer of the same signedness (e.g. u32 -> u64).
        if let (Head::Prim(have_p), Head::Prim(want_p)) = (
            self.infer_context.head(found),
            self.infer_context.head(expected),
        ) {
            if let (Some((have_w, have_s)), Some((want_w, want_s))) =
                (int_width_and_signed(have_p), int_width_and_signed(want_p))
            {
                if have_s == want_s && want_w > have_w {
                    return Some(vec![Adjustment::WidenInt(want_p)]);
                }
            }
        }

        // Auto deref &str and slices
        if let Some(View::Ref { inner, .. }) = self.infer_context.view(found) {
            let wants_view = self.infer_context.head(expected) == Head::Prim(GraphPrimitive::Str)
                || matches!(self.infer_context.view(expected), Some(View::Slice(_)));
            if wants_view {
                let snap = self.infer_context.get_snapshot();
                if self.infer_context.unify(expected, inner).is_ok() {
                    self.infer_context.commit(snap);
                    return Some(vec![Adjustment::Deref(DerefKind::Ref)]);
                }
                self.infer_context.rollback_to(snap);
            }
        }

        if let Some(View::Nullable(inner)) = self.infer_context.view(found) {
            if self.infer_context.as_var(inner).is_some()
                && !matches!(self.infer_context.view(expected), Some(View::Nullable(_)))
            {
                let snap = self.infer_context.get_snapshot();
                if self.infer_context.unify(inner, expected).is_ok() {
                    self.infer_context.commit(snap);
                    return Some(Vec::new());
                }
                self.infer_context.rollback_to(snap);
            }
        }

        if let Some(adj) = self.try_nullable_owned_to_ref(found, expected) {
            return Some(adj);
        }

        if let Some(adj) = self.try_owned_to_ref(found, expected) {
            return Some(adj);
        }

        // str -> &str
        if let Some(View::Ref {
            inner: want,
            kind: want_kind,
        }) = self.infer_context.view(expected)
        {
            if self.infer_context.head(found) == Head::Prim(GraphPrimitive::Str) {
                let snap = self.infer_context.get_snapshot();
                if self.infer_context.unify(want, found).is_ok() {
                    self.infer_context.commit(snap);
                    return Some(vec![Adjustment::Autoref(want_kind)]);
                }
                self.infer_context.rollback_to(snap);
            }

            // Double reference collapse: &&T -> `&T, &alias &mut T -> &alias T, &&mut T -> &T.
            // Disallows &mut &T`, &mut &alias T, &alias &T.
            if let Some(View::Ref {
                inner: outer_inner,
                kind: outer_kind,
            }) = self.infer_context.view(found)
            {
                if let Some(View::Ref {
                    inner: inner_ty,
                    kind: inner_kind,
                }) = self.infer_context.view(outer_inner)
                {
                    if can_collapse_double_ref(outer_kind, inner_kind)
                        && (outer_kind == want_kind || downgrades_ref(outer_kind, want_kind))
                    {
                        let snap = self.infer_context.get_snapshot();
                        if self.infer_context.unify(want, inner_ty).is_ok() {
                            self.infer_context.commit(snap);
                            let mut adj = vec![Adjustment::Deref(DerefKind::Ref)];
                            if outer_kind != want_kind {
                                adj.push(Adjustment::Downgrade(want_kind));
                            }
                            return Some(adj);
                        }
                        self.infer_context.rollback_to(snap);
                    }
                }
            }
        }

        match (
            self.infer_context.view(expected)?,
            self.infer_context.view(found),
        ) {
            // `T` -> `T?` when `found` is not already nullable.
            (View::Nullable(_want_inner), Some(View::Nullable(_))) => None,
            (View::Nullable(want_inner), _) => {
                let snap = self.infer_context.get_snapshot();
                if self.infer_context.unify(want_inner, found).is_ok() {
                    self.infer_context.commit(snap);
                    return Some(vec![Adjustment::ToNullable]);
                }
                self.infer_context.rollback_to(snap);
                None
            }

            // `&mut T` -> `&T`, `&[N]T` -> `&[]T`, etc.
            (
                View::Ref {
                    inner: want,
                    kind: want_kind,
                },
                Some(View::Ref {
                    inner: have,
                    kind: have_kind,
                }),
            ) => {
                let snap = self.infer_context.get_snapshot();
                if downgrades_ref(have_kind, want_kind)
                    && self.infer_context.unify(want, have).is_ok()
                {
                    self.infer_context.commit(snap);
                    return Some(vec![Adjustment::Downgrade(want_kind)]);
                }
                self.infer_context.rollback_to(snap);

                if !same_or_weaker(have_kind, want_kind) {
                    return None;
                }
                let downgrade = downgrades_ref(have_kind, want_kind).then_some(want_kind);
                self.try_unsize(have, want, downgrade, span)
            }

            (View::Slice(want_elem), Some(View::Array { inner: elem, .. })) => {
                let snap = self.infer_context.get_snapshot();
                if self.infer_context.unify(want_elem, elem).is_ok() {
                    self.infer_context.commit(snap);
                    return Some(vec![Adjustment::Unsize]);
                }
                self.infer_context.rollback_to(snap);
                None
            }

            // [*]mut T -> [*]const T, *mut T -> *const T
            (
                View::Ptr {
                    inner: want_inner,
                    mutability: want_mut,
                    safety: want_safety,
                },
                Some(View::Ptr {
                    inner: have_inner,
                    mutability: have_mut,
                    safety: have_safety,
                }),
            ) if want_safety == have_safety => {
                let snap = self.infer_context.get_snapshot();
                if downgrades_mut(have_mut, want_mut)
                    && self.infer_context.unify(want_inner, have_inner).is_ok()
                {
                    self.infer_context.commit(snap);
                    return Some(vec![Adjustment::Downgrade(RefKind::Shared)]);
                }
                self.infer_context.rollback_to(snap);

                if let (
                    Some(View::Array { inner: elem, .. }),
                    Some(
                        View::Slice(want_elem)
                        | View::Ptr {
                            inner: want_elem, ..
                        },
                    ),
                ) = (
                    self.infer_context.view(have_inner),
                    self.infer_context.view(want_inner),
                ) {
                    let snap = self.infer_context.get_snapshot();
                    if self.infer_context.unify(want_elem, elem).is_ok() {
                        self.infer_context.commit(snap);
                        let mut adj = Vec::new();
                        if downgrades_mut(have_mut, want_mut) {
                            adj.push(Adjustment::Downgrade(RefKind::Shared));
                        }
                        adj.push(Adjustment::Unsize);
                        return Some(adj);
                    }
                    self.infer_context.rollback_to(snap);
                }
                None
            }

            _ => None,
        }
    }

    /// `[N]T` -> `[]T`, or `T` -> `dyn I`, behind a reference.
    fn try_unsize(
        &mut self,
        have: GraphTypeId,
        want: GraphTypeId,
        downgrade_to: Option<RefKind>,
        span: SourceSpan<'a>,
    ) -> Option<Vec<Adjustment>> {
        let unsize = if let Some(bounds) = self.dyn_bounds(want) {
            // No `dyn` upcasting, and only single-interface objects for now.
            if self.dyn_bounds(have).is_some() {
                return None;
            }
            let [(interface, args)] = &bounds[..] else {
                return None;
            };
            self.obligations.push(Obligation {
                ty: have,
                interface: *interface,
                args: args.clone(),
                span,
            });
            Adjustment::UnsizeDyn(*interface)
        } else {
            let (Some(View::Array { inner: elem, .. }), Some(View::Slice(want_elem))) =
                (self.infer_context.view(have), self.infer_context.view(want))
            else {
                return None;
            };
            let snap = self.infer_context.get_snapshot();
            if self.infer_context.unify(want_elem, elem).is_err() {
                self.infer_context.rollback_to(snap);
                return None;
            }
            self.infer_context.commit(snap);
            Adjustment::Unsize
        };

        let mut adjustments = Vec::new();
        adjustments.extend(downgrade_to.map(Adjustment::Downgrade));
        adjustments.push(unsize);
        Some(adjustments)
    }

    pub(super) fn dyn_bounds(
        &mut self,
        ty: GraphTypeId,
    ) -> Option<Vec<(ItemKey, Vec<GraphTypeId>)>> {
        let Head::Dyn(bounds) = self.infer_context.head(ty) else {
            return None;
        };
        Some(
            bounds
                .iter()
                .map(|b| {
                    let args = b.args.iter().map(|&a| self.infer_context.lift(a)).collect();
                    (b.interface, args)
                })
                .collect(),
        )
    }
}

fn int_width_and_signed(prim: GraphPrimitive) -> Option<(u32, bool)> {
    let ptr_bits = (std::mem::size_of::<usize>() * 8) as u32;
    match prim {
        GraphPrimitive::I8 => Some((8, true)),
        GraphPrimitive::I16 => Some((16, true)),
        GraphPrimitive::I32 => Some((32, true)),
        GraphPrimitive::I64 => Some((64, true)),
        GraphPrimitive::I128 => Some((128, true)),
        GraphPrimitive::Isize => Some((ptr_bits, true)),
        GraphPrimitive::U8 => Some((8, false)),
        GraphPrimitive::U16 => Some((16, false)),
        GraphPrimitive::U32 => Some((32, false)),
        GraphPrimitive::U64 => Some((64, false)),
        GraphPrimitive::U128 => Some((128, false)),
        GraphPrimitive::Usize => Some((ptr_bits, false)),
        _ => None,
    }
}

pub(crate) fn can_widen_int(from: GraphPrimitive, to: GraphPrimitive) -> bool {
    match (int_width_and_signed(from), int_width_and_signed(to)) {
        (Some((from_w, from_s)), Some((to_w, to_s))) => from_s == to_s && to_w >= from_w,
        _ => false,
    }
}

fn same_or_weaker(from: RefKind, to: RefKind) -> bool {
    matches!(
        (from, to),
        (RefKind::Shared, RefKind::Shared)
            | (RefKind::Unique, RefKind::Unique)
            | (RefKind::Alias, RefKind::Alias)
    ) || downgrades_ref(from, to)
}

/// Whether a double reference `&(outer) &(inner) T` can collapse to `&outer T`.
///
/// Allowed: `&&` -> `&`, `&alias &mut` -> `&alias`, `&&mut` -> `&`,
/// `&mut &mut` -> `&mut`, `&alias &alias` -> `&alias`.
///
/// Disallowed: `&mut &`, `&mut &alias`, `&alias &`.
fn can_collapse_double_ref(outer: RefKind, inner: RefKind) -> bool {
    matches!(
        (outer, inner),
        (RefKind::Shared, RefKind::Shared)
            | (RefKind::Alias, RefKind::Unique)
            | (RefKind::Shared, RefKind::Unique)
            | (RefKind::Unique, RefKind::Unique)
            | (RefKind::Alias, RefKind::Alias)
    )
}
