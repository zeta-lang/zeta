use crate::graph_to_hir;
use crate::hir_lowerer::body_types::shape_ok_allow_fn;
use crate::hir_lowerer::module_lowering::ImplTargetKind;
use codex_dependency_graph::checks::result::DerefKind;
use codex_dependency_graph::checks::{Adjustment, Callee, ContainerKind};
use codex_dependency_graph::graph_type::{GraphType, PtrKind};
use ir::hir::JoinStr;

use super::context::HirLowerer;
use super::monomorphization::substitute_type;
use ir::ast::{
    self, Expr, FieldInit, LambdaParam, Op, Pattern, PatternKind, ProvenanceAnnotation, Type,
    TypeKind,
};
use ir::hir::{
    self, AssignmentOperator, HirCoercionKind, HirExpr, HirFieldInit, HirFunc, HirLambdaParam,
    HirMatchArm, HirModuleAccess, HirPattern, HirStmt, HirType, HirTypeKind, IntrinsicKind,
    Operator, StrId,
};
use ir::hir_utils::lower_cmp_operator;
use ir::span::SourceSpan;
use zetaruntime::arena::GrowableAtomicBump;

static INTRINSICS: &[(&str, IntrinsicKind)] = &[
    ("sizeof", IntrinsicKind::SizeOf),
    ("alignof", IntrinsicKind::AlignOf),
    ("assert_align", IntrinsicKind::AssertAlign),
    ("type_name", IntrinsicKind::TypeName),
    ("own", IntrinsicKind::Own),
    ("cpu_relax", IntrinsicKind::CpuRelax),
    ("unreachable", IntrinsicKind::Unreachable),
    ("reinterpret", IntrinsicKind::Reinterpret),
    ("replace", IntrinsicKind::Replace),
    ("leak", IntrinsicKind::Leak),
    ("func_ptr", IntrinsicKind::FuncPtr),
    ("drop_in_place", IntrinsicKind::DropInPlace),
    ("mem_forget", IntrinsicKind::MemForget),
    ("assume_init", IntrinsicKind::AssumeInit),
    ("atomic_load", IntrinsicKind::AtomicLoad),
    ("atomic_store", IntrinsicKind::AtomicStore),
    ("atomic_swap", IntrinsicKind::AtomicSwap),
    ("atomic_cas", IntrinsicKind::AtomicCas),
    ("atomic_fetch_add", IntrinsicKind::AtomicFetchAdd),
    ("atomic_fetch_sub", IntrinsicKind::AtomicFetchSub),
    ("atomic_fetch_and", IntrinsicKind::AtomicFetchAnd),
    ("atomic_fetch_or", IntrinsicKind::AtomicFetchOr),
    ("atomic_fetch_xor", IntrinsicKind::AtomicFetchXor),
    ("atomic_fence", IntrinsicKind::AtomicFence),
    ("ptr_read", IntrinsicKind::PtrRead),
    ("ptr_write", IntrinsicKind::PtrWrite),
    ("ptr_copy", IntrinsicKind::PtrCopy),
    (
        "ptr_copy_nonoverlapping",
        IntrinsicKind::PtrCopyNonoverlapping,
    ),
];

impl<'a, 'bump> HirLowerer<'a, 'bump> {
    fn canonical_module_path(&self, path: &'bump [StrId], member: StrId) -> Option<&'bump [StrId]> {
        if member.is_empty() {
            return None;
        }
        let dg_borrow = self.ctx.dep_graph.borrow();
        let dg = dg_borrow.get_graph();
        let module_idx = self
            .ctx
            .imported_modules
            .borrow()
            .get(path.last()?)
            .copied()
            .or_else(|| dg.resolve_module_path(path))?;
        let real = dg.resolve_reexport(module_idx, member).ok().flatten()?;
        let segs = dg.get_package_segments(real)?;
        Some(self.ctx.bump.alloc_slice(segs))
    }

    fn canonical_module_access(
        &self,
        path: &'bump [StrId],
        member: StrId,
        span: SourceSpan<'a>,
    ) -> &'bump HirModuleAccess<'a, 'bump> {
        let path = self.canonical_module_path(path, member).unwrap_or(path);
        self.ctx
            .bump
            .alloc_value_immutable(HirModuleAccess { path, member, span })
    }

    pub(super) fn lower_expr(&self, expr: &Expr<'a, 'bump>) -> HirExpr<'a, 'bump> {
        let lowered = self.lower_expr_inner(expr);
        let Some((entry, id)) = self.expr_id(expr) else {
            return lowered;
        };
        let adjustments = entry.types.get_adjustments_of(id);
        if adjustments.is_empty() {
            return lowered;
        }
        let span = expr.get_span();
        let mut cur_ty = self.hir_type_of(entry.types.get_ty(id), span);
        let final_ty = self.hir_type_of(entry.types.get_final_ty(id), span);
        let mut out = lowered;
        let bump = self.ctx.bump;

        for (idx, adj) in adjustments.iter().enumerate() {
            let is_last = idx + 1 == adjustments.len();
            match *adj {
                Adjustment::Deref(kind) => {
                    let pointee = match cur_ty.kind {
                        HirTypeKind::Ref { inner, .. }
                        | HirTypeKind::OwnedPointer { inner, .. }
                        | HirTypeKind::SafePointer { inner, .. }
                        | HirTypeKind::UnsafePointer { inner, .. } => Some(*inner),
                        _ => None,
                    };
                    // `&[]T`/`&str` and `[]T`/`str` share one fat-pointer representation,
                    // so reading through the ref is a no-op and must not become a Deref node.
                    let is_view = matches!(kind, DerefKind::Ref)
                        && matches!(
                            pointee.map(|p| p.kind),
                            Some(HirTypeKind::Slice(_) | HirTypeKind::String)
                        );
                    if !is_view {
                        out = HirExpr::Deref {
                            expr: bump.alloc_value(out),
                            span,
                        };
                    }
                    cur_ty = pointee.unwrap_or(HirType::unknown(span));
                }
                Adjustment::Autoref(k) => {
                    let ref_kind = Self::lower_ref_kind(k);
                    out = HirExpr::Ref {
                        expr: bump.alloc_value(out),
                        ref_kind,
                        span,
                    };
                    cur_ty = HirType {
                        kind: HirTypeKind::Ref {
                            inner: bump.alloc_value(cur_ty),
                            ref_kind,
                            provenance: None,
                        },
                        span,
                    };
                }
                Adjustment::AutoPtr { safety, mutability } => {
                    let inner = bump.alloc_value(cur_ty);
                    let target_type = HirType {
                        kind: match safety {
                            PtrKind::Safe => HirTypeKind::SafePointer {
                                inner,
                                mutability_state: mutability,
                            },
                            PtrKind::Unsafe => HirTypeKind::UnsafePointer {
                                inner,
                                mutability_state: mutability,
                            },
                        },
                        span,
                    };
                    if !matches!(cur_ty.kind, HirTypeKind::Unknown) {
                        out = HirExpr::Coerce {
                            expr: bump.alloc_value_immutable(out),
                            kind: HirCoercionKind::AutoPtr,
                            target_type,
                            span,
                        };
                    }
                    cur_ty = target_type;
                }
                Adjustment::Downgrade(k) => {
                    let ref_kind = Self::lower_ref_kind(k);
                    let target_type = match cur_ty.kind {
                        HirTypeKind::Ref {
                            inner, provenance, ..
                        } => HirType {
                            kind: HirTypeKind::Ref {
                                inner,
                                ref_kind,
                                provenance,
                            },
                            span,
                        },
                        HirTypeKind::SafePointer { inner, .. } => HirType {
                            kind: HirTypeKind::SafePointer {
                                inner,
                                mutability_state: ast::MutabilityState::Const,
                            },
                            span,
                        },
                        HirTypeKind::UnsafePointer { inner, .. } => HirType {
                            kind: HirTypeKind::UnsafePointer {
                                inner,
                                mutability_state: ast::MutabilityState::Const,
                            },
                            span,
                        },
                        _ if is_last => final_ty,
                        _ => HirType::unknown(span),
                    };
                    if !matches!(target_type.kind, HirTypeKind::Unknown) {
                        out = HirExpr::Coerce {
                            expr: bump.alloc_value_immutable(out),
                            kind: HirCoercionKind::Downgrade,
                            target_type,
                            span,
                        };
                    }
                    cur_ty = target_type;
                }
                Adjustment::Unsize => {
                    let target_type = if is_last && !matches!(final_ty.kind, HirTypeKind::Unknown) {
                        final_ty
                    } else {
                        match cur_ty.kind {
                            HirTypeKind::Array(elem, _) => HirType {
                                kind: HirTypeKind::Slice(elem),
                                span,
                            },
                            HirTypeKind::Ref {
                                inner,
                                ref_kind,
                                provenance,
                            } => match inner.kind {
                                HirTypeKind::Array(elem, _) => HirType {
                                    kind: HirTypeKind::Ref {
                                        inner: bump.alloc_value_immutable(HirType {
                                            kind: HirTypeKind::Slice(elem),
                                            span,
                                        }),
                                        ref_kind,
                                        provenance,
                                    },
                                    span,
                                },
                                _ => HirType::unknown(span),
                            },
                            _ => HirType::unknown(span),
                        }
                    };
                    if !matches!(target_type.kind, HirTypeKind::Unknown) {
                        out = HirExpr::Coerce {
                            expr: bump.alloc_value_immutable(out),
                            kind: HirCoercionKind::Unsize,
                            target_type,
                            span,
                        };
                    }
                    cur_ty = target_type;
                }
                Adjustment::UnsizeDyn(_) => {
                    let target_type = final_ty;
                    if !matches!(target_type.kind, HirTypeKind::Unknown) {
                        out = HirExpr::Coerce {
                            expr: bump.alloc_value_immutable(out),
                            kind: HirCoercionKind::UnsizeDyn,
                            target_type,
                            span,
                        };
                    }
                    cur_ty = target_type;
                }
                Adjustment::NeverToAny => {
                    let target_type = final_ty;
                    if !matches!(target_type.kind, HirTypeKind::Unknown | HirTypeKind::Never) {
                        out = HirExpr::Coerce {
                            expr: bump.alloc_value_immutable(out),
                            kind: HirCoercionKind::NeverToAny,
                            target_type,
                            span,
                        };
                    }
                    cur_ty = target_type;
                }
                Adjustment::ToNullable => {
                    let target_type = if is_last && !matches!(final_ty.kind, HirTypeKind::Unknown) {
                        final_ty
                    } else if !matches!(cur_ty.kind, HirTypeKind::Unknown) {
                        HirType::nullable(bump.alloc_value(cur_ty), span)
                    } else {
                        HirType::unknown(span)
                    };
                    if !matches!(target_type.kind, HirTypeKind::Unknown) {
                        out = HirExpr::Coerce {
                            expr: bump.alloc_value_immutable(out),
                            kind: HirCoercionKind::ToNullable,
                            target_type,
                            span,
                        };
                    }
                    cur_ty = target_type;
                }
                Adjustment::WidenInt(p) => {
                    let target_type = graph_to_hir::prim_hir(p, span);
                    out = HirExpr::Cast {
                        expr: bump.alloc_value_immutable(out),
                        target_type,
                        span,
                    };
                    cur_ty = target_type;
                }
                Adjustment::NullableOwnedToRef(k) => {
                    let ref_kind = Self::lower_ref_kind(k);
                    let target_type = if is_last && !matches!(final_ty.kind, HirTypeKind::Unknown) {
                        final_ty
                    } else if let HirTypeKind::Nullable(inner) = cur_ty.kind {
                        if let HirTypeKind::OwnedPointer { inner: pointee, .. } = inner.kind {
                            HirType::nullable(
                                bump.alloc_value(HirType {
                                    kind: HirTypeKind::Ref {
                                        inner: pointee,
                                        ref_kind,
                                        provenance: None,
                                    },
                                    span,
                                }),
                                span,
                            )
                        } else {
                            HirType::unknown(span)
                        }
                    } else {
                        HirType::unknown(span)
                    };
                    if !matches!(target_type.kind, HirTypeKind::Unknown) {
                        out = HirExpr::Coerce {
                            expr: bump.alloc_value_immutable(out),
                            kind: HirCoercionKind::NullableOwnedToRef,
                            target_type,
                            span,
                        };
                    }
                    cur_ty = target_type;
                }
                // AssumeNonNull stays a marker for the flow checker.
                Adjustment::AssumeNonNull => {
                    if let HirTypeKind::Nullable(inner) = cur_ty.kind {
                        cur_ty = *inner;
                    }
                }
            }
        }
        out
    }

    /// The receiver of a field access is auto-dereffed by HIR itself, so the
    /// `Deref`/`AssumeNonNull` adjustments `field_of` recorded on it stay out of the HIR.
    /// A method callee's receiver (no `fields` entry) keeps its adjustments.
    fn lower_field_object(
        &self,
        field_access: &Expr<'a, 'bump>,
        object: &Expr<'a, 'bump>,
    ) -> HirExpr<'a, 'bump> {
        let is_field = matches!(
            self.expr_id(field_access),
            Some((entry, id)) if entry.types.fields.contains_key(&id)
        );
        if is_field {
            self.lower_expr_inner(object)
        } else {
            self.lower_expr(object)
        }
    }

    pub(super) fn lower_expr_inner(&self, expr: &Expr<'a, 'bump>) -> HirExpr<'a, 'bump> {
        match expr {
            Expr::OrElse {
                value,
                else_block,
                span,
            } => {
                let v = self.lower_expr(value);
                let HirStmt::Block { body, .. } = self.lower_block(else_block) else {
                    unreachable!()
                };
                HirExpr::OrElse {
                    value: self.ctx.bump.alloc_value_immutable(v),
                    else_body: body,
                    span: *span,
                }
            }
            Expr::Null { span } => HirExpr::Null(*span),
            Expr::Ref {
                expr,
                span,
                ref_kind,
            } => HirExpr::Ref {
                expr: self.ctx.bump.alloc_value(self.lower_expr(expr)),
                ref_kind: Self::lower_ref_kind(*ref_kind),
                span: *span,
            },
            Expr::Call {
                callee,
                generic_args,
                arguments,
                span,
            } => self.lower_expr_call(expr, callee, arguments, *span, generic_args),

            Expr::Number { value, span } => HirExpr::Number(*value, *span),
            Expr::Decimal { value, span } => HirExpr::Decimal(*value, *span),
            Expr::String { value, span } => HirExpr::String(*value, *span),
            Expr::Boolean { value, span } => HirExpr::Boolean(*value, *span),

            Expr::Ident { name, span } => {
                if let Some(r) = self.resolved_value(expr, *span) {
                    return r;
                }

                if let Some((entry, id)) = self.expr_id(expr) {
                    if entry.types.uses.contains_key(&id) {
                        return HirExpr::Ident(*name, *span);
                    }
                }

                if self.ctx.variable_types.borrow().contains_key(&name) {
                    HirExpr::Ident(*name, *span)
                } else if self.ctx.imported_modules.borrow().contains_key(&name)
                    || self.ctx.named_imports.borrow().contains_key(&name)
                {
                    let access = self.ctx.bump.alloc_value_immutable(HirModuleAccess {
                        path: self.ctx.bump.alloc_slice(&[*name]),
                        member: StrId::from_static(""),
                        span: *span,
                    });
                    HirExpr::ModuleAccess(access)
                } else {
                    HirExpr::Ident(*name, *span)
                }
            }

            Expr::FieldAccess {
                object,
                field,
                span,
            } => {
                if let Some(r) = self.resolved_value(expr, *span) {
                    return r;
                }
                if let Some(done) = self.resolved_value(expr, *span) {
                    return done;
                }

                if let Some(Callee::Variant { adt, variant, args }) = self.callee_at(expr) {
                    if let Some((enum_name, vname)) = self.variant_parts(adt, variant) {
                        return HirExpr::EnumInit {
                            enum_name,
                            variant: vname,
                            variant_span: *span,
                            type_args: self.hir_types(&args, *span),
                            args: &[],
                            span: *span,
                        };
                    }
                }

                let lowered_object = self.lower_field_object(expr, object);
                match lowered_object {
                    HirExpr::ModuleAccess(acc) => {
                        let resolved_enum_opt = if acc.member.is_empty() {
                            if acc.path.len() == 1 {
                                let res =
                                    self.ctx.resolve_type_path_name(&[], acc.path[0], acc.span);
                                if self.ctx.enums.read().unwrap().contains_key(&res) {
                                    Some(res)
                                } else {
                                    None
                                }
                            } else {
                                let (prefix, last) = acc.path.split_at(acc.path.len() - 1);
                                let res =
                                    self.ctx.resolve_type_path_name(prefix, last[0], acc.span);
                                if self.ctx.enums.read().unwrap().contains_key(&res) {
                                    Some(res)
                                } else {
                                    None
                                }
                            }
                        } else {
                            let res = self
                                .ctx
                                .resolve_type_path_name(acc.path, acc.member, acc.span);
                            if self.ctx.enums.read().unwrap().contains_key(&res) {
                                Some(res)
                            } else {
                                None
                            }
                        };

                        if let Some(enum_name) = resolved_enum_opt {
                            if let Some(hir_enum) = self.ctx.enums.read().unwrap().get(&enum_name) {
                                if hir_enum.variants.iter().any(|v| v.name == *field) {
                                    return HirExpr::EnumInit {
                                        enum_name,
                                        variant: *field,
                                        variant_span: *span,
                                        type_args: None,
                                        args: &[],
                                        span: *span,
                                    };
                                }
                            }
                        }

                        if acc.member.is_empty() {
                            if self.in_body() {
                                self.ctx
                                    .value_fallbacks
                                    .set(self.ctx.value_fallbacks.get() + 1);
                            }

                            if let Some(c) = self.try_module_const(acc.path, *field) {
                                return c;
                            }

                            HirExpr::ModuleAccess(
                                self.canonical_module_access(acc.path, *field, *span),
                            )
                        } else {
                            HirExpr::FieldAccess {
                                object: self.ctx.bump.alloc_value_immutable(lowered_object),
                                field: *field,
                                span: *span,
                            }
                        }
                    }
                    other => {
                        let resolved_enum_opt = match &other {
                            HirExpr::Ident(name, _) => {
                                let res = self.ctx.resolve_type_path_name(&[], *name, *span);
                                if self.ctx.enums.read().unwrap().contains_key(&res) {
                                    Some(res)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };

                        if let Some(enum_name) = resolved_enum_opt {
                            if let Some(hir_enum) = self.ctx.enums.read().unwrap().get(&enum_name) {
                                if hir_enum.variants.iter().any(|v| v.name == *field) {
                                    return HirExpr::EnumInit {
                                        enum_name,
                                        variant: *field,
                                        variant_span: *span,
                                        type_args: None,
                                        args: &[],
                                        span: *span,
                                    };
                                }
                            }
                        }

                        HirExpr::FieldAccess {
                            object: self.ctx.bump.alloc_value_immutable(other),
                            field: *field,
                            span: *span,
                        }
                    }
                }
            }

            Expr::Cast {
                expr,
                target_type,
                span,
            } => {
                let hir_expr = self.lower_expr(expr);
                let hir_target_type = self.lower_type(target_type, *span);

                HirExpr::Cast {
                    expr: self.ctx.bump.alloc_value_immutable(hir_expr),
                    target_type: hir_target_type,
                    span: *span,
                }
            }

            Expr::GenericIdent {
                name,
                generic_args,
                span,
            } => HirExpr::GenericIdent(
                *name,
                self.ctx.bump.alloc_slice(
                    generic_args
                        .iter()
                        .map(|a| self.lower_type(a, *span))
                        .collect::<Vec<_>>()
                        .as_slice(),
                ),
                *span,
            ),

            Expr::Comparison { lhs, op, rhs, span } => {
                let left = self.lower_expr(lhs);
                let right = self.lower_expr(rhs);
                HirExpr::Comparison {
                    left: self.ctx.bump.alloc_value(left),
                    op: lower_cmp_operator(*op),
                    right: self.ctx.bump.alloc_value(right),
                    span: *span,
                }
            }

            Expr::StructInit {
                callee,
                arguments,
                span,
                type_args,
            } => {
                match self.callee_at(expr) {
                    Some(Callee::Variant {
                        adt,
                        variant,
                        args: targs,
                    }) => {
                        if let Some((enum_name, vname)) = self.variant_parts(adt, variant) {
                            if let Ok(type_args) = self.hir_types_checked(&targs, *span) {
                                let vals: Vec<HirExpr<'a, 'bump>> = arguments
                                    .iter()
                                    .map(|a| {
                                        self.lower_field_init(
                                            a,
                                            self.enum_variant_field_type(enum_name, vname, a.name),
                                        )
                                        .value
                                    })
                                    .collect();
                                return HirExpr::EnumInit {
                                    enum_name,
                                    variant: vname,
                                    variant_span: *span,
                                    type_args,
                                    args: self.ctx.bump.alloc_slice(&vals),
                                    span: *span,
                                };
                            }
                        }
                    }
                    Some(Callee::Struct { adt, args: targs }) => {
                        let names = self.ctx.names.borrow().clone();
                        if let Some(n) = names.adts.get(&adt).filter(|n| !n.is_enum) {
                            if let Ok(type_args) = self.hir_types_checked(&targs, *span) {
                                let fields: Vec<_> = arguments
                                    .iter()
                                    .map(|a| {
                                        self.lower_field_init(
                                            a,
                                            self.struct_field_type(n.mangled, a.name),
                                        )
                                    })
                                    .collect();
                                return HirExpr::StructInit {
                                    name: self
                                        .ctx
                                        .bump
                                        .alloc_value(HirExpr::Ident(n.mangled, *span)),
                                    args: self.ctx.bump.alloc_slice(&fields),
                                    span: *span,
                                    type_args,
                                };
                            }
                        }
                    }
                    _ => {}
                }

                if let Expr::FieldAccess {
                    object,
                    field,
                    span: variant_span,
                    ..
                } = callee
                {
                    if let Expr::Ident {
                        name: enum_name, ..
                    } = **object
                    {
                        if self
                            .ctx
                            .enums
                            .read()
                            .unwrap()
                            .contains_key(&self.ctx.resolve_type_path_name(&[], enum_name, *span))
                        {
                            let resolved_enum =
                                self.ctx.resolve_type_path_name(&[], enum_name, *span);
                            let args_vec: Vec<HirFieldInit<'a, 'bump>> = arguments
                                .iter()
                                .map(|a| {
                                    self.lower_field_init(
                                        a,
                                        self.enum_variant_field_type(resolved_enum, *field, a.name),
                                    )
                                })
                                .collect();
                            let args = self.ctx.bump.alloc_slice(&args_vec);
                            let type_args_vec: Vec<HirType<'a, 'bump>> = type_args
                                .iter()
                                .map(|a| self.lower_type(a, *span))
                                .collect();
                            let type_args_opt = if type_args_vec.is_empty() {
                                None
                            } else {
                                Some(self.ctx.bump.alloc_slice(&type_args_vec))
                            };
                            return HirExpr::EnumInit {
                                enum_name: resolved_enum,
                                variant: *field,
                                args: self.ctx.bump.alloc_slice(
                                    &args.iter().map(|fi| fi.value).collect::<Vec<_>>(),
                                ),
                                type_args: type_args_opt,
                                variant_span: *variant_span,
                                span: *span,
                            };
                        }
                    }
                }

                let lowered_callee = self.lower_expr(callee);
                let name = match lowered_callee {
                    HirExpr::Ident(bare_name, ident_span) => HirExpr::Ident(
                        self.ctx.resolve_type_path_name(&[], bare_name, ident_span),
                        ident_span,
                    ),
                    HirExpr::ModuleAccess(acc) if acc.member.is_empty() && acc.path.len() == 1 => {
                        let resolved = self.ctx.resolve_type_path_name(&[], acc.path[0], acc.span);
                        HirExpr::Ident(resolved, acc.span)
                    }
                    HirExpr::ModuleAccess(acc) => {
                        // qualified: `mod::Type { .. }`
                        let resolved = self
                            .ctx
                            .resolve_type_path_name(acc.path, acc.member, acc.span);
                        HirExpr::Ident(resolved, acc.span)
                    }
                    other => other,
                };

                let struct_name_id = match name {
                    HirExpr::Ident(id, _) => Some(id),
                    _ => None,
                };

                let declared = struct_name_id.and_then(|sid| {
                    self.ctx
                        .structs
                        .read()
                        .unwrap()
                        .get(&sid)
                        .map(|s| s.generics)
                });

                let args_vec: Vec<HirFieldInit<'a, 'bump>> = arguments
                    .iter()
                    .map(|a| {
                        let expected =
                            struct_name_id.and_then(|sid| self.struct_field_type(sid, a.name));
                        self.lower_field_init(a, expected)
                    })
                    .collect();
                let args = self.ctx.bump.alloc_slice(&args_vec);

                let mut type_args_vec: Vec<HirType<'a, 'bump>> = type_args
                    .iter()
                    .map(|a| self.lower_type(a, *span))
                    .collect();
                if let Some(Some(declared)) = declared {
                    Self::fill_default_type_args(declared, &mut type_args_vec, self.ctx.bump);
                }
                let type_args = if type_args_vec.is_empty() {
                    None
                } else {
                    Some(self.ctx.bump.alloc_slice(&type_args_vec))
                };
                HirExpr::StructInit {
                    name: self.ctx.bump.alloc_value(name),
                    args,
                    span: *span,
                    type_args,
                }
            }

            Expr::Deref { expr, span } => {
                let inner = self.lower_expr(expr);
                HirExpr::Deref {
                    expr: self.ctx.bump.alloc_value(inner),
                    span: *span,
                }
            }

            Expr::Binary {
                left,
                op,
                right,
                span,
            } => {
                if matches!(op, Op::Range | Op::RangeExcl) {
                    let start = self.lower_expr(left);
                    let end = self.lower_expr(right);
                    return HirExpr::Range {
                        start: self.ctx.bump.alloc_value(start),
                        end: self.ctx.bump.alloc_value(end),
                        inclusive: matches!(op, Op::Range),
                        span: *span,
                    };
                }

                let left_expr = self.lower_expr(left);
                let right_expr = self.lower_expr(right);

                if Self::is_assignment_op(*op) {
                    HirExpr::Assignment {
                        target: self.ctx.bump.alloc_value(left_expr),
                        op: Self::lower_assignment_operator(*op),
                        value: self.ctx.bump.alloc_value(right_expr),
                        span: *span,
                    }
                } else {
                    HirExpr::Binary {
                        left: self.ctx.bump.alloc_value(left_expr),
                        op: Self::lower_op(*op),
                        right: self.ctx.bump.alloc_value(right_expr),
                        span: *span,
                    }
                }
            }

            Expr::Get {
                object,
                field,
                span,
            } => {
                let obj = self.lower_field_object(expr, object);
                HirExpr::Get {
                    object: self.ctx.bump.alloc_value(obj),
                    field: *field,
                    span: *span,
                }
            }

            Expr::Assignment { lhs, op, rhs, span } => {
                let target = self.lower_expr(lhs);
                let value = self.lower_expr(rhs);
                HirExpr::Assignment {
                    target: self.ctx.bump.alloc_value(target),
                    op: Self::lower_assignment_operator(*op),
                    value: self.ctx.bump.alloc_value(value),
                    span: *span,
                }
            }

            Expr::ExprList {
                expressions: exprs,
                span,
            } => {
                let list_vec: Vec<HirExpr<'a, 'bump>> =
                    exprs.iter().map(|e| self.lower_expr(e)).collect();
                let list = self.ctx.bump.alloc_slice(&list_vec);
                HirExpr::ExprList { list, span: *span }
            }

            Expr::Char { value, span } => HirExpr::Char(*value, *span),

            Expr::If { if_stmt, span } => HirExpr::If {
                if_stmt: self.ctx.bump.alloc_value(self.lower_if_stmt(**if_stmt)),
                span: *span,
            },

            Expr::Match { match_stmt, span } => {
                let expr = self.lower_expr(&match_stmt.expr);
                let arms_vec: Vec<HirMatchArm<'a, 'bump>> = match_stmt
                    .arms
                    .iter()
                    .map(|arm| HirMatchArm {
                        pattern: self.lower_pattern(&arm.pattern),
                        guard: arm
                            .guard
                            .map(|g| self.ctx.bump.alloc_value_immutable(self.lower_expr(g))),
                        body: self.ctx.bump.alloc_value(self.lower_block(arm.block)),
                    })
                    .collect();
                HirExpr::Match {
                    expr: self.ctx.bump.alloc_value(expr),
                    arms: self.ctx.bump.alloc_slice(&arms_vec),
                    span: *span,
                }
            }

            Expr::Unary { op, operand, span } => {
                let operand_expr = self.lower_expr(operand);

                match op {
                    Op::LogicalNot => {
                        // !x  =>  x == false
                        HirExpr::Comparison {
                            left: self.ctx.bump.alloc_value(operand_expr),
                            op: Operator::Equals,
                            right: self.ctx.bump.alloc_value(HirExpr::Boolean(false, *span)),
                            span: *span,
                        }
                    }
                    Op::Deref => HirExpr::Deref {
                        expr: self.ctx.bump.alloc_value(operand_expr),
                        span: *span,
                    },
                    Op::BitNot => HirExpr::Binary {
                        left: self.ctx.bump.alloc_value(operand_expr),
                        op: Operator::BitXor,
                        right: self.ctx.bump.alloc_value(self.number_of(
                            self.inferred_prim(expr),
                            -1,
                            *span,
                        )),
                        span: *span,
                    },
                    _ => HirExpr::Binary {
                        left: self.ctx.bump.alloc_value(self.number_of(
                            self.inferred_prim(expr),
                            0,
                            *span,
                        )),
                        op: Self::lower_op(*op),
                        right: self.ctx.bump.alloc_value(operand_expr),
                        span: *span,
                    },
                }
            }

            Expr::Intrinsic {
                name,
                generic_args,
                arguments,
                span,
            } => {
                let Some((_, kind)) = INTRINSICS.iter().find(|(n, _)| *n == name.as_str()) else {
                    return HirExpr::UnknownIntrinsic {
                        span: *span,
                        name: *name,
                    };
                };

                let hir_type_args: Vec<HirType> = generic_args
                    .iter()
                    .map(|t| self.lower_type(t, *span))
                    .collect();

                let type_args_slice = if hir_type_args.is_empty() {
                    match self.callee_at(expr) {
                        Some(Callee::Intrinsic { type_args, .. }) => {
                            self.hir_types(&type_args, *span).unwrap_or(&[])
                        }
                        _ => &[],
                    }
                } else {
                    self.ctx.bump.alloc_slice(&hir_type_args)
                };

                let hir_args: Vec<HirExpr> = arguments.iter().map(|a| self.lower_expr(a)).collect();

                HirExpr::Intrinsic {
                    kind: *kind,
                    type_args: type_args_slice,
                    args: self.ctx.bump.alloc_slice(&hir_args),
                    span: *span,
                }
            }

            Expr::ArrayIndex { expr, index, span } => {
                let array_expr = self.lower_expr_inner(expr);

                if let Expr::Binary {
                    op: Op::Range | Op::RangeExcl,
                    ..
                } = index
                {
                    let HirExpr::Range {
                        start,
                        end,
                        inclusive,
                        ..
                    } = self.lower_expr(index)
                    else {
                        unreachable!()
                    };
                    return HirExpr::Slice {
                        object: self.ctx.bump.alloc_value_immutable(array_expr),
                        start,
                        end,
                        inclusive,
                        span: *span,
                    };
                }

                let index_expr = self.lower_expr(index);
                HirExpr::Index {
                    object: self.ctx.bump.alloc_value_immutable(array_expr),
                    index: self.ctx.bump.alloc_value_immutable(index_expr),
                    span: *span,
                }
            }

            Expr::This { span } => HirExpr::This { span: *span },
            Expr::Lambda {
                is_move,
                modifiers,
                params,
                return_type,
                ensures,
                body,
                span,
            } => {
                let lowered_params: Vec<HirLambdaParam<'a, 'bump>> = params
                    .iter()
                    .map(|p: &LambdaParam<'a, 'bump>| HirLambdaParam {
                        name: p.name,
                        param_type: p
                            .type_annotation
                            .as_ref()
                            .map(|t| self.lower_type(t, p.span)),
                        multi_place: self.lower_multi_place(p.multi_place),
                        span: p.span,
                    })
                    .collect();
                let params_slice = self.ctx.bump.alloc_slice(&lowered_params);

                let ret = match return_type {
                    Some(t) => self.lower_type(t, *span),
                    None => HirType::void(*span),
                };
                let ret_ref = self.ctx.bump.alloc_value(ret);

                let lowered_ensures: Vec<hir::HirEnsures<'a, 'bump>> = ensures
                    .iter()
                    .map(|c| hir::HirEnsures {
                        pattern: None,
                        condition: self.lower_expr(c.condition),
                        span: c.span,
                    })
                    .collect();
                let ensures_slice = self.ctx.bump.alloc_slice(&lowered_ensures);

                let lowered_body = self.lower_block(body);
                let body_ref = self.ctx.bump.alloc_value_immutable(lowered_body);

                HirExpr::Lambda {
                    is_move: *is_move,
                    modifier: *modifiers,
                    params: params_slice,
                    return_type: ret_ref,
                    ensures: ensures_slice,
                    body: body_ref,
                    span: *span,
                }
            }
            Expr::ModulePath { segments, span } => {
                let access = self.ctx.bump.alloc_value_immutable(HirModuleAccess {
                    path: self.ctx.bump.alloc_slice(segments),
                    member: StrId::from_static(""),
                    span: *span,
                });
                HirExpr::ModuleAccess(access)
            }

            Expr::ModuleAccess {
                segments,
                member,
                span,
            } => {
                if let Some(done) = self.resolved_value(expr, *span) {
                    return done;
                }
                if self.in_body() {
                    self.ctx
                        .value_fallbacks
                        .set(self.ctx.value_fallbacks.get() + 1);
                }
                if let Some(c) = self.try_module_const(*segments, *member) {
                    return c;
                }
                HirExpr::ModuleAccess(self.canonical_module_access(*segments, *member, *span))
            }
            Expr::ArrayLiteral { elements, span } => HirExpr::ArrayLiteral {
                elements: self.ctx.bump.alloc_slice(
                    elements
                        .iter()
                        .map(|t| self.lower_expr(t))
                        .collect::<Vec<_>>()
                        .as_slice(),
                ),
                span: *span,
            },
            Expr::Undefined { span } => HirExpr::Undefined {
                span: *span,
                ty: self
                    .inferred_ty(expr)
                    .and_then(|g| self.hir_type_checked(g, *span))
                    .unwrap_or(HirType::unknown(*span)),
            },
            Expr::Uninit { span } => HirExpr::Uninit {
                span: *span,
                ty: self
                    .inferred_ty(expr)
                    .and_then(|g| self.hir_type_checked(g, *span))
                    .unwrap_or(HirType::unknown(*span)),
            },
            Expr::ComptimeBlock(block) => {
                let HirStmt::Block { body, span: _ } = self.lower_block(block) else {
                    unreachable!()
                };
                HirExpr::ComptimeBlock {
                    body,
                    span: block.span,
                }
            }
            Expr::Block(block) => {
                let HirStmt::Block { body, span: _ } = self.lower_block(block) else {
                    unreachable!()
                };
                HirExpr::Block {
                    body,
                    is_unsafe: false,
                    span: block.span,
                }
            }
            Expr::UnsafeBlock(ub) => {
                let HirStmt::Block { body, span: _ } = self.lower_block(ub.block) else {
                    unreachable!()
                };
                HirExpr::Block {
                    body,
                    is_unsafe: true,
                    span: ub.span,
                }
            }
            Expr::Tuple { values, span } => HirExpr::Tuple(
                self.ctx.bump.alloc_slice(
                    values
                        .iter()
                        .map(|a| self.lower_expr(a))
                        .collect::<Vec<_>>()
                        .as_slice(),
                ),
                *span,
            ),
            Expr::Attributed { expr, .. } => self.lower_expr(expr),
            Expr::ComptimeBlock(_block) => todo!(),
        }
    }

    fn resolve_module_function(&self, acc: &HirModuleAccess<'a, 'bump>) -> Option<StrId> {
        if acc.member.is_empty() {
            return None;
        }
        let dg_borrow = self.ctx.dep_graph.borrow();
        let dg = dg_borrow.get_graph();
        let module_idx = self
            .ctx
            .imported_modules
            .borrow()
            .get(acc.path.last()?)
            .copied()
            .or_else(|| dg.resolve_module_path(acc.path))?;

        // Not a facade re-export: leave the ModuleAccess callee alone.
        if dg
            .resolve_reexport(module_idx, acc.member)
            .ok()
            .flatten()
            .is_none()
        {
            return None;
        }

        let real_idx = dg
            .canonical_member_module(module_idx, acc.member)
            .unwrap_or(module_idx);
        let mangled = dg.mangle_free_function_id(real_idx, acc.member, false, &self.ctx.context);
        self.ctx
            .functions
            .read()
            .unwrap()
            .get(&mangled)
            .map(|f| f.name)
    }

    fn is_lambda_arg(expr: &Expr<'a, 'bump>) -> bool {
        match expr {
            Expr::Lambda { .. } => true,
            Expr::Attributed { expr, .. } => Self::is_lambda_arg(expr),
            _ => false,
        }
    }

    pub(super) fn lower_expr_call(
        &self,
        call: &Expr<'a, 'bump>,
        callee: &Expr<'a, 'bump>,
        arguments: &'bump [Expr<'a, 'bump>],
        span: SourceSpan<'a>,
        generic_args: &'bump [Type<'a, 'bump>],
    ) -> HirExpr<'a, 'bump> {
        let inferred = self.callee_at(call);

        if let Some(Callee::Variant {
            adt,
            variant,
            args: targs,
        }) = &inferred
        {
            if let Some((enum_name, vname)) = self.variant_parts(*adt, *variant) {
                let vals: Vec<_> = arguments.iter().map(|a| self.lower_expr(a)).collect();
                return HirExpr::EnumInit {
                    enum_name,
                    variant: vname,
                    variant_span: callee.get_span(),
                    type_args: self.hir_types(targs, span),
                    args: self.ctx.bump.alloc_slice(&vals),
                    span,
                };
            }
        }

        let known_free_fn = matches!(&inferred, Some(Callee::Func { func, container: None, .. }) if self.ctx.func_names.borrow().contains_key(func));
        let direct = match (&inferred, callee) {
            (
                Some(Callee::Func {
                    func,
                    container: None,
                    ..
                }),
                Expr::Ident { .. },
            ) => self.ctx.func_names.borrow().get(func).copied(),
            _ => None,
        };
        let mut lowered_callee = match direct {
            Some(n) => HirExpr::Ident(n, callee.get_span()),
            None => self.lower_expr(callee),
        };
        let resolved = direct.is_some();

        if !resolved {
            if !known_free_fn
                && !matches!(
                    inferred,
                    Some(
                        Callee::Func {
                            container: Some(_),
                            ..
                        } | Callee::Value
                    )
                )
            {
                self.ctx
                    .call_fallbacks
                    .set(self.ctx.call_fallbacks.get() + 1);
            }

            let self_ty = match &inferred {
                Some(Callee::Func {
                    container: Some(c), ..
                }) if matches!(c.container_kind, ContainerKind::Interface) => {
                    self.hir_type_checked(c.receiver_ty, span)
                }
                _ => None,
            };

            let is_dyn = self_ty.map(|t| {
                matches!(
                    t.kind,
                    HirTypeKind::DynInterface { .. } | HirTypeKind::Dyn { .. }
                )
            });

            // Done because there's a difference between &dyn Show and T: Show
            if is_dyn != Some(false) {
                if let Some(value) = self.detect_interface_call(arguments, &lowered_callee, self_ty)
                {
                    return value;
                }
            }

            if let HirExpr::Ident(n, sp) = &lowered_callee {
                if !self.ctx.variable_types.borrow().contains_key(n) {
                    if let Some(f) = self.resolve_function(*n) {
                        lowered_callee = HirExpr::Ident(f.name, *sp);
                    }
                }
            }
            if let HirExpr::ModuleAccess(acc) = &lowered_callee {
                if acc.member.is_empty() && acc.path.len() == 1 {
                    let name = acc.path[0];
                    let module = self.ctx.named_imports.borrow().get(&name).copied();
                    if let Some(m) = module {
                        let found = {
                            let db = self.ctx.dep_graph.borrow();
                            let dg = db.get_graph();
                            let real = dg.canonical_member_module(m, name).unwrap_or(m);
                            let mangled =
                                dg.mangle_free_function_id(real, name, false, &self.ctx.context);
                            self.ctx
                                .functions
                                .read()
                                .unwrap()
                                .get(&mangled)
                                .map(|f| f.name)
                        };
                        if let Some(n) = found {
                            lowered_callee = HirExpr::Ident(n, acc.span);
                        }
                    }
                }
            }
        }

        let args_vec: Vec<_> = arguments.iter().map(|a| self.lower_expr(a)).collect();

        let callee_name = match &lowered_callee {
            HirExpr::Ident(n, _) => Some(*n),
            _ => None,
        };
        let closure_generic = callee_name
            .and_then(|n| self.ctx.functions.read().unwrap().get(&n).copied())
            .and_then(|f| f.generics)
            .is_some_and(|gs| {
                gs.iter().any(|g| {
                    g.constraints
                        .iter()
                        .any(|c| matches!(c.kind, HirTypeKind::Lambda { .. }))
                })
            });
        let has_lambda_arg = arguments.iter().any(Self::is_lambda_arg);

        let inferred_targs = match &inferred {
            Some(Callee::Func {
                generic_args, ..
            }) if !has_lambda_arg && !closure_generic => self.hir_generic_args(generic_args, span),
            _ => None,
        };
        let type_args = inferred_targs.or_else(|| {
            (!generic_args.is_empty()).then(|| {
                let v: Vec<_> = generic_args
                    .iter()
                    .map(|a| self.lower_type(a, span))
                    .collect();
                &*self.ctx.bump.alloc_slice(&v)
            })
        });

        HirExpr::Call {
            callee: self.ctx.bump.alloc_value(lowered_callee),
            args: self.ctx.bump.alloc_slice(&args_vec),
            span,
            type_args,
        }
    }

    fn detect_interface_call(
        &self,
        arguments: &'bump [Expr<'a, 'bump>],
        lowered_callee: &HirExpr<'a, 'bump>,
        self_ty: Option<HirType<'a, 'bump>>,
    ) -> Option<HirExpr<'a, 'bump>> {
        let HirExpr::FieldAccess {
            object,
            field,
            span,
        } = lowered_callee
        else {
            return None;
        };
        let interface = self.find_interface_method(object, *field)?;

        let args_vec: Vec<HirExpr<'a, 'bump>> =
            arguments.iter().map(|a| self.lower_expr(a)).collect();
        let args = self.ctx.bump.alloc_slice(&args_vec);

        Some(HirExpr::InterfaceCall {
            callee: self.ctx.bump.alloc_value(*lowered_callee),
            args,
            interface,
            span: *span,
            self_ty,
        })
    }

    pub(super) fn find_interface_method(&self, object: &HirExpr, method: StrId) -> Option<StrId> {
        let struct_name: StrId = match object {
            HirExpr::Ident(var, _span) => {
                if self.ctx.variable_types.borrow().get(var).is_some() {
                    Some(*var)
                } else if self.ctx.structs.read().unwrap().contains_key(var) {
                    Some(*var)
                } else {
                    None
                }
            }
            _ => None,
        }?;

        let iface_names = self
            .ctx
            .struct_interfaces
            .read()
            .unwrap()
            .get(&struct_name)?
            .clone();

        let if_binding = self.ctx.interfaces.read().unwrap();
        for iface_name in &iface_names {
            let Some(iface) = if_binding.get(iface_name) else {
                continue;
            };
            let Some(methods) = iface.methods else {
                continue;
            };
            if methods.iter().any(|m| m.name == method) {
                return Some(*iface_name);
            }
        }
        None
    }

    pub fn resolve_function(&self, name: StrId) -> Option<HirFunc<'a, 'bump>> {
        if let Some(f) = self.ctx.functions.read().unwrap().get(&name) {
            return Some(*f);
        }

        let mangled = self.mangle_function_name(self.ctx.module_idx, None, name);
        if let Some(f) = self.ctx.functions.read().unwrap().get(&mangled) {
            return Some(*f);
        }

        let imports = self.ctx.imported_modules.borrow();

        for module_idx in imports.values().copied() {
            let dg_borrow = self.ctx.dep_graph.borrow();
            let dg = dg_borrow.get_graph();
            let real_idx = dg
                .canonical_member_module(module_idx, name)
                .unwrap_or(module_idx);
            let mangled = dg.mangle_free_function_id(real_idx, name, false, &self.ctx.context);

            if let Some(f) = self.ctx.functions.read().unwrap().get(&mangled) {
                return Some(*f);
            }
        }

        None
    }

    pub(super) fn is_assignment_op(op: Op) -> bool {
        matches!(
            op,
            Op::Assign
                | Op::AddAssign
                | Op::SubAssign
                | Op::MulAssign
                | Op::DivAssign
                | Op::ModAssign
                | Op::BitAndAssign
                | Op::BitOrAssign
                | Op::BitXorAssign
                | Op::ShlAssign
                | Op::ShrAssign
        )
    }

    pub(super) fn lower_assignment_operator(op: Op) -> AssignmentOperator {
        match op {
            Op::Assign => AssignmentOperator::Assign,
            Op::AddAssign => AssignmentOperator::AddAssign,
            Op::SubAssign => AssignmentOperator::SubtractAssign,
            Op::MulAssign => AssignmentOperator::MultiplyAssign,
            Op::DivAssign => AssignmentOperator::DivideAssign,
            Op::ModAssign => AssignmentOperator::ModuloAssign,
            Op::BitAndAssign => AssignmentOperator::BitAndAssign,
            Op::BitOrAssign => AssignmentOperator::BitOrAssign,
            Op::BitXorAssign => AssignmentOperator::BitXorAssign,
            Op::ShlAssign => AssignmentOperator::ShiftLeftAssign,
            Op::ShrAssign => AssignmentOperator::ShiftRightAssign,
            _ => unreachable!(),
        }
    }

    pub(super) const fn lower_op(op: Op) -> Operator {
        match op {
            Op::AddAssign => Operator::AddAssign,
            Op::SubAssign => Operator::SubtractAssign,
            Op::MulAssign => Operator::MultiplyAssign,
            Op::DivAssign => Operator::DivideAssign,
            Op::ModAssign => Operator::ModuloAssign,
            Op::BitAndAssign => Operator::BitAndAssign,
            Op::BitOrAssign => Operator::BitOrAssign,
            Op::BitXorAssign => Operator::BitXorAssign,
            Op::ShlAssign => Operator::ShiftLeftAssign,
            Op::ShrAssign => Operator::ShiftRightAssign,
            Op::Add => Operator::Add,
            Op::Sub => Operator::Subtract,
            Op::Mul => Operator::Multiply,
            Op::Div => Operator::Divide,
            Op::Mod => Operator::Modulo,
            Op::BitAnd => Operator::BitAnd,
            Op::BitOr => Operator::BitOr,
            Op::BitXor => Operator::BitXor,
            Op::Shl => Operator::ShiftLeft,
            Op::Shr => Operator::ShiftRight,
            Op::Assign => Operator::Assign,
            Op::Eq => Operator::Equals,
            Op::Neq => Operator::NotEquals,
            Op::Gt => Operator::GreaterThan,
            Op::Lt => Operator::LessThan,
            Op::Gte => Operator::GreaterThanOrEqual,
            Op::Lte => Operator::LessThanOrEqual,
            Op::BitNot => Operator::BitNot,
            Op::LogicalNot => Operator::LogicalNot,
            Op::Range => Operator::Add, // Placeholder: Range will be handled specially
            Op::RangeExcl => Operator::Add, // Placeholder: RangeExcl will be handled specially
            Op::Deref => Operator::Deref,
            Op::Ref => Operator::Ref,
            Op::RefMut => Operator::RefMut,
            Op::LogicalAnd => Operator::LogicalAnd,
            Op::LogicalOr => Operator::LogicalOr,
        }
    }

    pub fn infer_type(&self, expr: &HirExpr<'a, 'bump>) -> HirType<'a, 'bump> {
        match expr {
            HirExpr::OrElse { value, span, .. } => match self.infer_type(value).kind {
                HirTypeKind::Nullable(inner) => *inner,
                _ => HirType::unknown(*span),
            },
            HirExpr::This { span, .. } => self
                .ctx
                .current_this_type
                .borrow()
                .unwrap_or(HirType::unknown(*span)),
            HirExpr::Number(_, span) => HirType::i32(*span),
            HirExpr::Decimal(_, span) => HirType::f64(*span),
            HirExpr::Boolean(_, span) => HirType::boolean(*span),
            HirExpr::String(_, span) => HirType::string(*span),
            HirExpr::Undefined { ty, .. } => *ty,

            HirExpr::Ident(name, span) => {
                if let Some(t) = self.ctx.variable_types.borrow().get(name).cloned() {
                    return t;
                }
                let konst = self.ctx.consts.read().unwrap().get(name).copied();
                match konst {
                    Some(v) => self.infer_type(&v),
                    None => HirType::unknown(*span),
                }
            }

            HirExpr::Binary {
                left,
                op,
                right,
                span,
            } => {
                let (lt, rt) = (self.infer_type(left), self.infer_type(right));
                if lt != rt || matches!(lt.kind, HirTypeKind::Unknown) {
                    return HirType::unknown(*span);
                }
                match op {
                    Operator::Equals
                    | Operator::NotEquals
                    | Operator::GreaterThan
                    | Operator::LessThan
                    | Operator::GreaterThanOrEqual
                    | Operator::LessThanOrEqual
                    | Operator::LogicalAnd
                    | Operator::LogicalOr => HirType::boolean(*span),
                    _ => lt,
                }
            }

            HirExpr::Call { callee, span, .. } => {
                let name = match **callee {
                    HirExpr::Ident(n, _) => Some(n),
                    HirExpr::ModuleAccess(acc) => self.resolve_module_function(acc),
                    _ => None,
                };
                let Some(name) = name else {
                    return HirType::unknown(*span);
                };
                match self.ctx.functions.read().unwrap().get(&name) {
                    Some(f) if f.generics.is_none() => {
                        f.return_type.unwrap_or(HirType::void(*span))
                    }
                    _ => HirType::unknown(*span),
                }
            }

            HirExpr::StructInit {
                name,
                type_args,
                span,
                ..
            } => {
                let HirExpr::Ident(n, _) = **name else {
                    return HirType::unknown(*span);
                };
                let (field_slice, unmangled_type): (&[HirType<'a, 'bump>], StrId) =
                    if let Some(ty_struct) = self.ctx.structs.read().unwrap().get(&n) {
                        let mut subs = ir::ir_hasher::FxHashMap::default();
                        if let (Some(generics), Some(targs)) = (ty_struct.generics, type_args) {
                            for (param, arg) in generics.iter().zip(targs.iter()) {
                                subs.insert(param.name, *arg);
                            }
                        }
                        let field_types: Vec<HirType<'a, 'bump>> = ty_struct
                            .fields
                            .iter()
                            .map(|f| {
                                crate::hir_lowerer::monomorphization::substitute_type(
                                    &f.field_type,
                                    &subs,
                                    self.ctx.bump,
                                )
                            })
                            .collect();
                        (
                            self.ctx.bump.alloc_slice(&field_types),
                            ty_struct.unmangled_name,
                        )
                    } else {
                        (&[], StrId::from_static("UNFOUND_INFERRED_TYPE"))
                    };

                HirType {
                    kind: HirTypeKind::Struct {
                        name: n,
                        unmangled_name: unmangled_type,
                        field_types: field_slice,
                        type_args: type_args.unwrap_or(&[]),
                    },
                    span: *span,
                }
            }

            HirExpr::FieldAccess {
                object,
                field,
                span,
                ..
            } => self.infer_field_access_type(object, *field, *span),
            HirExpr::Assignment { value, .. } => self.infer_type(value),
            HirExpr::ExprList { list, span } => list
                .last()
                .map(|e| self.infer_type(e))
                .unwrap_or(HirType::void(*span)),
            HirExpr::Comparison { span, .. } => HirType::boolean(*span),
            HirExpr::Intrinsic {
                kind,
                type_args,
                args,
                span,
            } => self.infer_intrinsic_type(*kind, type_args, args, *span),
            HirExpr::Cast { target_type, .. } | HirExpr::Coerce { target_type, .. } => *target_type,
            HirExpr::Deref { expr, span, .. } => {
                Self::pointee_of(self.infer_type(expr)).unwrap_or(HirType::unknown(*span))
            }
            HirExpr::Index { object, .. } => {
                let pointee = Self::pointee_of_or_self(self.infer_type(object));
                match pointee.kind {
                    HirTypeKind::Array(inner, _) | HirTypeKind::Slice(inner) => *inner,
                    _ => HirType::unknown(pointee.span),
                }
            }
            HirExpr::Ref {
                expr,
                ref_kind,
                span,
            } => {
                let inner = self.infer_type(expr);
                if matches!(inner.kind, HirTypeKind::Unknown) {
                    return HirType::unknown(*span);
                }
                HirType {
                    kind: HirTypeKind::Ref {
                        inner: self.ctx.bump.alloc_value_immutable(inner),
                        ref_kind: *ref_kind,
                        provenance: None,
                    },
                    span: *span,
                }
            }

            other => HirType::unknown(other.get_span()),
        }
    }

    fn pointee_of(ty: HirType<'a, 'bump>) -> Option<HirType<'a, 'bump>> {
        match ty.kind {
            HirTypeKind::Ref { inner, .. }
            | HirTypeKind::SafePointer { inner, .. }
            | HirTypeKind::UnsafePointer { inner, .. }
            | HirTypeKind::OwnedPointer { inner, .. } => Some(*inner),
            _ => None,
        }
    }

    fn pointee_of_or_self(object: HirType<'a, 'bump>) -> HirType<'a, 'bump> {
        Self::pointee_of(object).unwrap_or(object)
    }

    fn infer_intrinsic_type(
        &self,
        kind: IntrinsicKind,
        type_args: &[HirType<'a, 'bump>],
        args: &[HirExpr<'a, 'bump>],
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        use IntrinsicKind::*;
        let first_ty = || type_args.first().copied();
        match kind {
            SizeOf | AlignOf => HirType::usize(span),
            TypeName => HirType::string(span),
            Unreachable => HirType::never(span),
            Reinterpret => first_ty().unwrap_or(HirType::unknown(span)),

            PtrRead => first_ty()
                .or_else(|| {
                    args.first()
                        .and_then(|a| Self::pointee_of(self.infer_type(a)))
                })
                .unwrap_or(HirType::unknown(span)),

            Replace => match args.first() {
                Some(HirExpr::Ref { expr, .. }) => self.infer_type(expr),
                Some(other) => self.infer_type(other),
                None => HirType::unknown(span),
            },

            Leak => match args.first().map(|a| self.infer_type(a)) {
                Some(first) if let HirTypeKind::OwnedPointer { inner, .. } = first.kind => {
                    match inner.kind {
                        HirTypeKind::Slice(elem) => HirType::slice(elem, span),
                        _ => HirType {
                            kind: HirTypeKind::UnsafePointer {
                                inner: self.ctx.bump.alloc_value_immutable(*inner),
                                mutability_state: ir::ast::MutabilityState::Mut,
                            },
                            span,
                        },
                    }
                }
                _ => HirType::unknown(span),
            },

            AtomicLoad | AtomicSwap | AtomicCas | AtomicFetchAdd | AtomicFetchSub
            | AtomicFetchAnd | AtomicFetchOr | AtomicFetchXor => {
                first_ty().unwrap_or(HirType::unknown(span))
            }

            PtrWrite
            | PtrCopy
            | PtrCopyNonoverlapping
            | DropInPlace
            | MemForget
            | AssumeInit
            | AssertAlign
            | CpuRelax
            | AtomicStore
            | AtomicFence => HirType::void(span),

            // allocator provenance / closure tables are needed for these
            Own | FuncPtr => HirType::void(span),
        }
    }

    fn infer_field_access_type(
        &self,
        object: &HirExpr<'a, 'bump>,
        field: StrId,
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        let obj_ty = self.infer_type(object);

        match obj_ty.kind {
            HirTypeKind::Struct { name, .. } => self
                .ctx
                .structs
                .read()
                .unwrap()
                .get(&name)
                .and_then(|s| s.fields.iter().find(|f| f.name == field))
                .map(|f| f.field_type)
                .unwrap_or(HirType::unknown(span)),

            HirTypeKind::DynInterface { .. } => HirType::unknown(span),

            HirTypeKind::Enum {
                name,
                unmangled_name,
                variants,
                type_args,
            } => HirType {
                kind: HirTypeKind::Enum {
                    name,
                    unmangled_name,
                    variants,
                    type_args,
                },
                span,
            },

            _ => HirType::unknown(span),
        }
    }

    pub(super) fn lower_pattern(&self, pattern: &Pattern<'a, 'bump>) -> HirPattern<'a, 'bump> {
        let span = pattern.span;
        match &pattern.kind {
            PatternKind::Ident(name, is_mut) => HirPattern::ident(span, *name, *is_mut),
            PatternKind::Null => HirPattern::null(span),
            PatternKind::Number(n) => HirPattern::number(span, *n),
            PatternKind::String(s) => HirPattern::string(span, *s),
            PatternKind::Boolean(b) => HirPattern::boolean(span, *b),
            PatternKind::Wildcard => HirPattern::wildcard(span),
            PatternKind::Tuple(inner) => {
                let v: Vec<HirPattern<'a, 'bump>> =
                    inner.iter().map(|p| self.lower_pattern(p)).collect();
                HirPattern::tuple(span, self.ctx.bump.alloc_slice(&v))
            }
            PatternKind::Array(inner) => {
                let v: Vec<HirPattern<'a, 'bump>> =
                    inner.iter().map(|p| self.lower_pattern(p)).collect();
                HirPattern::array(span, self.ctx.bump.alloc_slice(&v))
            }
            PatternKind::Or(alts) => {
                let v: Vec<HirPattern<'a, 'bump>> =
                    alts.iter().map(|p| self.lower_pattern(p)).collect();
                HirPattern::or(span, self.ctx.bump.alloc_slice(&v))
            }
            PatternKind::Struct {
                name,
                fields,
                variant_span,
            } => {
                let v: Vec<(StrId, HirPattern<'a, 'bump>)> = fields
                    .iter()
                    .map(|(fname, fp)| (*fname, self.lower_pattern(fp)))
                    .collect();
                HirPattern::struct_pattern(
                    span,
                    *name,
                    self.ctx.bump.alloc_slice(&v),
                    *variant_span,
                )
            }
            PatternKind::EnumVariant {
                name,
                bindings,
                variant_span,
            } => {
                let ids: Vec<StrId> = bindings
                    .iter()
                    .filter_map(|p| match &p.kind {
                        PatternKind::Ident(id, _) => Some(*id),
                        _ => None,
                    })
                    .collect();
                HirPattern::enum_variant(
                    span,
                    *name,
                    self.ctx.bump.alloc_slice(&ids),
                    *variant_span,
                )
            }
        }
    }

    pub(super) fn lower_type(
        &self,
        t: &Type<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        let span = if t.span.line != 0 { t.span } else { span };

        let ty = self.lower_type_inner(t, span);
        if t.nullable {
            HirType::nullable(self.ctx.bump.alloc_value(ty), span)
        } else {
            ty
        }
    }

    pub(super) fn lower_type_inner(
        &self,
        t: &Type<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        match &t.kind {
            TypeKind::I8 => HirType::i8(span),
            TypeKind::I16 => HirType::i16(span),
            TypeKind::I32 => HirType::i32(span),
            TypeKind::I64 => HirType::i64(span),

            TypeKind::U8 => HirType::u8(span),
            TypeKind::U16 => HirType::u16(span),
            TypeKind::U32 => HirType::u32(span),
            TypeKind::U64 => HirType::u64(span),

            TypeKind::I128 => HirType::i128(span),
            TypeKind::U128 => HirType::u128(span),

            TypeKind::F32 => HirType::f32(span),
            TypeKind::F64 => HirType::f64(span),

            TypeKind::String => HirType::string(span),
            TypeKind::Boolean => HirType::boolean(span),
            TypeKind::Void => HirType::void(span),

            TypeKind::This => match *self.ctx.current_this_type.borrow() {
                Some(self_ty) => self_ty,
                None => HirType::this(span), // interface signatures / default bodies
            },

            TypeKind::Struct {
                name,
                path,
                generics: type_args,
            } => {
                if path.is_empty() && self.is_generic_param(*name) {
                    return HirType::generic(*name, span);
                }

                if path.is_empty() && name.as_str() == "This" && !self.is_generic_param(*name) {
                    return self.lower_type_inner(&Type::this(t.span), span);
                }

                let resolved_name = self.ctx.resolve_type_path_name(path, *name, span);
                let mut lowered_type_args: Vec<HirType<'a, 'bump>> = type_args
                    .iter()
                    .map(|ty| self.lower_type(ty, span))
                    .collect();

                if let Some(ty_struct) = self.ctx.structs.read().unwrap().get(&resolved_name) {
                    if let Some(declared) = ty_struct.generics {
                        if !Self::fill_default_type_args(
                            declared,
                            &mut lowered_type_args,
                            self.ctx.bump,
                        ) {
                            self.ctx.record_error(
                                format!(
                                    "type `{}` expects at least {} generic argument(s), found {}",
                                    name,
                                    declared
                                        .iter()
                                        .take_while(|g| g.default_type.is_none())
                                        .count(),
                                    type_args.len(),
                                ),
                                span,
                            );
                        }
                    }
                    let type_args_slice = self.ctx.bump.alloc_slice(&lowered_type_args);
                    let mut subs = ir::ir_hasher::FxHashMap::default();
                    if let Some(generics) = ty_struct.generics {
                        for (param, arg) in generics.iter().zip(lowered_type_args.iter()) {
                            subs.insert(param.name, *arg);
                        }
                    }
                    let field_types: Vec<HirType<'a, 'bump>> = ty_struct
                        .fields
                        .iter()
                        .map(|f| {
                            crate::hir_lowerer::monomorphization::substitute_type(
                                &f.field_type,
                                &subs,
                                self.ctx.bump,
                            )
                        })
                        .collect();
                    let field_slice = self.ctx.bump.alloc_slice(&field_types);
                    return HirType {
                        kind: HirTypeKind::Struct {
                            name: resolved_name,
                            unmangled_name: *name,
                            field_types: field_slice,
                            type_args: type_args_slice,
                        },
                        span,
                    };
                }

                let ty_iface_opt = {
                    let interfaces = self.ctx.interfaces.read().unwrap();
                    interfaces.get(&resolved_name).cloned().or_else(|| {
                        interfaces
                            .values()
                            .find(|iface| iface.unmangled_name == *name || iface.name == *name)
                            .cloned()
                    })
                };
                if let Some(ty_iface) = ty_iface_opt {
                    if let Some(declared) = ty_iface.generics {
                        if !Self::fill_default_type_args(
                            declared,
                            &mut lowered_type_args,
                            self.ctx.bump,
                        ) {
                            self.ctx.record_error(
                                format!(
                                    "interface `{}` expects at least {} generic argument(s), found {}",
                                    name,
                                    declared.iter().take_while(|g| g.default_type.is_none()).count(),
                                    type_args.len(),
                                ),
                                span,
                            );
                        }
                    }
                    let type_args_slice = self.ctx.bump.alloc_slice(&lowered_type_args);
                    return HirType {
                        kind: HirTypeKind::DynInterface {
                            name: ty_iface.name,
                            unmangled_name: *name,
                            type_args: type_args_slice,
                        },
                        span,
                    };
                }

                if let Some(ty_enum) = self.ctx.enums.read().unwrap().get(&resolved_name) {
                    if let Some(declared) = ty_enum.generics {
                        if !Self::fill_default_type_args(
                            declared,
                            &mut lowered_type_args,
                            self.ctx.bump,
                        ) {
                            self.ctx.record_error(
                                format!(
                                    "enum `{}` expects at least {} generic argument(s), found {}",
                                    name,
                                    declared
                                        .iter()
                                        .take_while(|g| g.default_type.is_none())
                                        .count(),
                                    type_args.len(),
                                ),
                                span,
                            );
                        }
                    }
                    let type_args_slice = self.ctx.bump.alloc_slice(&lowered_type_args);
                    let mut subs = ir::ir_hasher::FxHashMap::default();
                    if let Some(generics) = ty_enum.generics {
                        for (param, arg) in generics.iter().zip(lowered_type_args.iter()) {
                            subs.insert(param.name, *arg);
                        }
                    }
                    let new_variants: Vec<ir::hir::HirEnumVariant<'a, 'bump>> = ty_enum
                        .variants
                        .iter()
                        .map(|v| {
                            let new_fields: Vec<ir::hir::HirField<'a, 'bump>> = v
                                .fields
                                .iter()
                                .map(|f| ir::hir::HirField {
                                    name: f.name,
                                    visibility: f.visibility,
                                    field_type:
                                        crate::hir_lowerer::monomorphization::substitute_type(
                                            &f.field_type,
                                            &subs,
                                            self.ctx.bump,
                                        ),
                                    manual: f.manual,
                                    span: f.span,
                                })
                                .collect();
                            ir::hir::HirEnumVariant {
                                name: v.name,
                                fields: self.ctx.bump.alloc_slice(&new_fields),
                                span: v.span,
                            }
                        })
                        .collect();
                    return HirType {
                        kind: HirTypeKind::Enum {
                            name: resolved_name,
                            unmangled_name: *name,
                            variants: self.ctx.bump.alloc_slice(&new_variants),
                            type_args: type_args_slice,
                        },
                        span,
                    };
                }

                if let Some(alias) = self
                    .ctx
                    .type_aliases
                    .read()
                    .unwrap()
                    .get(&resolved_name)
                    .copied()
                {
                    if self
                        .ctx
                        .alias_resolution_stack
                        .borrow()
                        .contains(&resolved_name)
                    {
                        self.ctx.record_error(
                            format!(
                                "type alias `{}` is recursive (aliases cannot refer to themselves, \
                                 directly or indirectly)",
                                name,
                            ),
                            span,
                        );
                        return HirType::unknown(span);
                    }
                    self.ctx
                        .alias_resolution_stack
                        .borrow_mut()
                        .push(resolved_name);

                    let declared = alias.generics.unwrap_or(&[]);
                    for g in declared {
                        self.add_generic_param(g.type_name);
                    }
                    let expanded = strip_spans(self.lower_type(&alias.ty, span), self.ctx.bump);
                    for g in declared {
                        self.remove_generic_param(g.type_name);
                    }

                    self.ctx.alias_resolution_stack.borrow_mut().pop();

                    if declared.is_empty() {
                        return expanded;
                    }

                    if lowered_type_args.len() > declared.len() {
                        self.ctx.record_error(
                            format!(
                                "type alias `{}` expects at most {} generic argument(s), found {}",
                                name,
                                declared.len(),
                                lowered_type_args.len(),
                            ),
                            span,
                        );
                    }

                    let mut subs: ir::ir_hasher::HashMap<StrId, HirType<'a, 'bump>> =
                        ir::ir_hasher::HashMap::default();
                    for (g, a) in declared.iter().zip(lowered_type_args.iter()) {
                        subs.insert(g.type_name, *a);
                    }

                    return substitute_alias_generics(&expanded, &subs, self.ctx.bump);
                }

                let type_path = if path.is_empty() {
                    String::new()
                } else {
                    let built_path = path.join("::");
                    format!("{}.", built_path)
                };

                let msg = format!(
                    "cannot resolve type `{}{}`: no type or function by that name is visible here.",
                    type_path, name,
                );

                self.ctx.record_error(msg, span);
                HirType {
                    kind: HirTypeKind::Struct {
                        name: resolved_name,
                        unmangled_name: *name,
                        field_types: &[],
                        type_args: self.ctx.bump.alloc_slice(&lowered_type_args),
                    },
                    span,
                }
            }
            TypeKind::OwnedPointer { inner, allocator } => {
                let inner = self.ctx.bump.alloc_value(self.lower_type(inner, span));
                HirType {
                    kind: HirTypeKind::OwnedPointer {
                        inner,
                        allocator: allocator.and_then(|a| self.lower_provenance(&Some(a))),
                    },
                    span,
                }
            }

            TypeKind::SafePointer {
                inner,
                mutability_state,
            } => {
                let inner = self.ctx.bump.alloc_value(self.lower_type(inner, span));
                HirType {
                    kind: HirTypeKind::SafePointer {
                        inner,
                        mutability_state: *mutability_state,
                    },
                    span,
                }
            }

            TypeKind::UnsafePointer {
                inner,
                mutability_state,
            } => {
                let inner = self.ctx.bump.alloc_value(self.lower_type(inner, span));
                HirType {
                    kind: HirTypeKind::UnsafePointer {
                        inner,
                        mutability_state: *mutability_state,
                    },
                    span,
                }
            }

            TypeKind::Ref {
                inner,
                ref_kind,
                provenance: ast_provenance,
            } => {
                let lowered_inner = self.lower_type(inner, span);
                // `&func(..)` is just a function pointer.
                if matches!(lowered_inner.kind, HirTypeKind::Lambda { .. }) {
                    return lowered_inner;
                }
                let inner = self.ctx.bump.alloc_value(lowered_inner);
                HirType {
                    kind: HirTypeKind::Ref {
                        inner,
                        ref_kind: Self::lower_ref_kind(*ref_kind),
                        provenance: self.lower_provenance(ast_provenance),
                    },
                    span,
                }
            }

            TypeKind::Lambda {
                params,
                return_type,
            } => {
                let lowered_params: Vec<HirType<'a, 'bump>> =
                    params.iter().map(|p| self.lower_type(p, span)).collect();

                let params_slice = self.ctx.bump.alloc_slice(&lowered_params);

                let ret = self
                    .ctx
                    .bump
                    .alloc_value(self.lower_type(return_type, span));

                HirType {
                    kind: HirTypeKind::Lambda {
                        params: params_slice,
                        return_type: ret,
                    },
                    span,
                }
            }

            TypeKind::Infer => {
                panic!("Infer type reached HIR lowering")
            }

            TypeKind::Array { inner, length } => HirType {
                kind: HirTypeKind::Array(
                    self.ctx
                        .bump
                        .alloc_value_immutable(self.lower_type(inner, span)),
                    self.ctx
                        .bump
                        .alloc_value_immutable(self.without_body(|| self.lower_expr(length))),
                ),
                span,
            },

            TypeKind::Slice { inner } => HirType {
                kind: HirTypeKind::Slice(
                    self.ctx
                        .bump
                        .alloc_value_immutable(self.lower_type(inner, span)),
                ),
                span,
            },

            TypeKind::Char => HirType::char(span),

            TypeKind::UF32 => {
                panic!("UF32 type not yet represented in HIR")
            }

            TypeKind::UF64 => {
                panic!("UF64 type not yet represented in HIR")
            }
            TypeKind::Dyn { bounds } => HirType {
                kind: HirTypeKind::Dyn {
                    bounds: self.ctx.bump.alloc_slice(
                        bounds
                            .iter()
                            .map(|p| self.lower_type(p, span))
                            .collect::<Vec<_>>()
                            .as_slice(),
                    ),
                },
                span,
            },
            TypeKind::Usize => HirType::usize(span),
            TypeKind::Isize => HirType::isize(span),
            TypeKind::Never => HirType::never(span),
            TypeKind::AnySlice => unimplemented!(),
            TypeKind::Tuple { values } => HirType {
                kind: HirTypeKind::Tuple(
                    self.ctx.bump.alloc_slice(
                        values
                            .iter()
                            .map(|v| self.lower_type(v, span))
                            .collect::<Vec<_>>()
                            .as_slice(),
                    ),
                ),
                span,
            },
            TypeKind::AnonStruct { fields } => HirType {
                kind: HirTypeKind::AnonStruct {
                    fields: self.lower_anon_fields(fields, "struct", span),
                },
                span,
            },
            TypeKind::AnonEnum { variants } => {
                let mut seen: Vec<StrId> = Vec::with_capacity(variants.len());
                let lowered: Vec<hir::HirEnumVariant<'a, 'bump>> = variants
                    .iter()
                    .map(|v| {
                        if seen.contains(&v.name) {
                            self.ctx.record_error(
                                format!("duplicate variant `{}` in anonymous enum", v.name),
                                v.span,
                            );
                        }
                        seen.push(v.name);
                        hir::HirEnumVariant {
                            name: v.name,
                            fields: self.lower_anon_fields(v.fields, "variant", v.span),
                            span: v.span,
                        }
                    })
                    .collect();
                HirType {
                    kind: HirTypeKind::AnonEnum {
                        variants: self.ctx.bump.alloc_slice(&lowered),
                    },
                    span,
                }
            }
            TypeKind::Type => HirType::type_type(span),
        }
    }

    /// Fields of an anonymous `struct { .. }` or of an anonymous enum variant. Field types are
    /// lowered in the surrounding generic scope, so `x<T> :: func(): struct { v: T }` yields a
    /// field of type `Generic(T)` that monomorphization substitutes like any other type.
    fn lower_anon_fields(
        &self,
        fields: &[ast::Field<'a, 'bump>],
        what: &'static str,
        span: SourceSpan<'a>,
    ) -> &'bump [hir::HirField<'a, 'bump>] {
        let mut lowered: Vec<hir::HirField<'a, 'bump>> = Vec::with_capacity(fields.len());
        for f in fields {
            if lowered.iter().any(|prev| prev.name == f.name) {
                self.ctx.record_error(
                    format!("duplicate field `{}` in anonymous {}", f.name, what),
                    f.span,
                );
            }
            lowered.push(hir::HirField {
                name: f.name,
                field_type: self
                    .lower_type(&f.field_type, if f.span.line != 0 { f.span } else { span }),
                visibility: f.visibility,
                manual: f.manual,
                span: f.span,
            });
        }
        self.ctx.bump.alloc_slice(&lowered)
    }

    fn lower_provenance_root(&self, root: ast::ProvenanceRoot) -> hir::ProvenanceRoot {
        match root {
            ast::ProvenanceRoot::Var(id) => hir::ProvenanceRoot::Var(id),
            ast::ProvenanceRoot::ThisRoot => hir::ProvenanceRoot::ThisRoot,
            ast::ProvenanceRoot::Global { module_idx, name } => {
                hir::ProvenanceRoot::Global { module_idx, name }
            }
            ast::ProvenanceRoot::ImplicitParam(i) => hir::ProvenanceRoot::ImplicitParam(i),
            ast::ProvenanceRoot::Static => hir::ProvenanceRoot::Static,
        }
    }

    fn lower_provenance_segment(
        &self,
        seg: ast::ProvenancePathSegment,
    ) -> hir::ProvenancePathSegment {
        match seg {
            ast::ProvenancePathSegment::Field(id) => hir::ProvenancePathSegment::Field(id),
            ast::ProvenancePathSegment::Deref => hir::ProvenancePathSegment::Deref,
        }
    }

    pub fn lower_provenance(
        &self,
        option: &Option<ProvenanceAnnotation<'bump>>,
    ) -> Option<hir::ProvenanceAnnotation<'bump>> {
        option.as_ref().map(|ast_provenance| {
            let path: Vec<hir::ProvenancePathSegment> = ast_provenance
                .path
                .iter()
                .map(|seg| self.lower_provenance_segment(*seg))
                .collect();
            hir::ProvenanceAnnotation {
                root: self.lower_provenance_root(ast_provenance.root),
                path: self.ctx.bump.alloc_slice(&path),
            }
        })
    }

    pub(crate) fn lower_field_init(
        &self,
        a: &FieldInit<'a, 'bump>,
        expected: Option<HirType<'a, 'bump>>,
    ) -> HirFieldInit<'a, 'bump> {
        let mut value = self.lower_expr(&a.value);
        if let Some(t) = expected {
            value = match value {
                HirExpr::Undefined { span, ty } if matches!(ty.kind, HirTypeKind::Unknown) => {
                    HirExpr::Undefined { span, ty: t }
                }
                HirExpr::Uninit { span, ty } if matches!(ty.kind, HirTypeKind::Unknown) => {
                    HirExpr::Uninit { span, ty: t }
                }
                other => other,
            };
        }
        HirFieldInit {
            name: a.name,
            name_span: a.name_span,
            value,
        }
    }

    fn struct_field_type(
        &self,
        struct_name: StrId,
        field_name: StrId,
    ) -> Option<HirType<'a, 'bump>> {
        self.ctx
            .structs
            .read()
            .unwrap()
            .get(&struct_name)
            .and_then(|s| s.fields.iter().find(|f| f.name == field_name))
            .map(|f| f.field_type)
    }

    pub(super) fn hir_type_checked(
        &self,
        g: GraphType<'bump>,
        span: SourceSpan<'a>,
    ) -> Option<HirType<'a, 'bump>> {
        if g.has_error() {
            return None;
        }
        let t = self.hir_type_of(g, span);
        // Lambda is fine as a plain type here; only generic arguments reject it
        shape_ok_allow_fn(&t).then_some(t)
    }

    fn enum_variant_field_type(
        &self,
        enum_name: StrId,
        variant_name: StrId,
        field_name: StrId,
    ) -> Option<HirType<'a, 'bump>> {
        self.ctx
            .enums
            .read()
            .unwrap()
            .get(&enum_name)
            .and_then(|e| e.variants.iter().find(|v| v.name == variant_name))
            .and_then(|v| v.fields.iter().find(|f| f.name == field_name))
            .map(|f| f.field_type)
    }

    pub(super) fn impl_self_type(
        &self,
        target: &ir::ast::Type<'a, 'bump>,
        target_key: StrId,
        target_kind: ImplTargetKind,
        impl_generic_names: &[StrId],
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        let mut args: Vec<HirType<'a, 'bump>> = match self.lower_impl_type_args(target, span) {
            Some(explicit) => explicit.to_vec(),
            None => impl_generic_names
                .iter()
                .map(|n| HirType::generic(*n, span))
                .collect(),
        };

        if matches!(target_kind, ImplTargetKind::UserType) {
            if let Some(declared) = self
                .ctx
                .structs
                .read()
                .unwrap()
                .get(&target_key)
                .and_then(|s| s.generics)
            {
                if args.len() < declared.len() {
                    Self::fill_default_type_args(declared, &mut args, self.ctx.bump);
                }
            }
        }

        self.impl_target_self_type(target_key, target_kind, &args, span)
    }

    pub(crate) fn fill_default_type_args(
        declared: &[ir::hir::HirGeneric<'a, 'bump>],
        type_args: &mut Vec<HirType<'a, 'bump>>,
        bump: &'bump GrowableAtomicBump<'bump>,
    ) -> bool {
        if type_args.len() >= declared.len() {
            return true;
        }
        let mut subs: ir::ir_hasher::HashMap<StrId, HirType<'a, 'bump>> =
            ir::ir_hasher::HashMap::default();
        for (p, a) in declared.iter().zip(type_args.iter()) {
            subs.insert(p.name, *a);
        }
        let start_idx = type_args.len();
        for param in &declared[start_idx..] {
            if let Some(ref def_ty) = param.default_type {
                let resolved_def = strip_decl_spans(substitute_type(def_ty, &subs, bump), bump);
                subs.insert(param.name, resolved_def);
                type_args.push(resolved_def);
            } else {
                return false;
            }
        }
        true
    }

    fn try_module_const(&self, path: &'bump [StrId], member: StrId) -> Option<HirExpr<'a, 'bump>> {
        if member.is_empty() {
            return None;
        }
        let dg_borrow = self.ctx.dep_graph.borrow();
        let dg = dg_borrow.get_graph();
        let module_idx = self
            .ctx
            .imported_modules
            .borrow()
            .get(path.last()?)
            .copied()
            .or_else(|| dg.resolve_module_path(path))?;
        self.ctx
            .module_consts
            .read()
            .unwrap()
            .get(&(module_idx, member))
            .copied()
    }
}

fn substitute_alias_generics<'a, 'bump>(
    ty: &HirType<'a, 'bump>,
    subs: &ir::ir_hasher::HashMap<StrId, HirType<'a, 'bump>>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> HirType<'a, 'bump> {
    match ty.kind {
        HirTypeKind::Generic(name) => subs.get(&name).copied().unwrap_or(*ty),
        HirTypeKind::Ref {
            inner,
            ref_kind,
            provenance,
        } => HirType {
            kind: HirTypeKind::Ref {
                inner: bump.alloc_value(substitute_alias_generics(inner, subs, bump)),
                ref_kind,
                provenance,
            },
            span: ty.span,
        },
        HirTypeKind::SafePointer {
            inner,
            mutability_state,
        } => HirType {
            kind: HirTypeKind::SafePointer {
                inner: bump.alloc_value(substitute_alias_generics(inner, subs, bump)),
                mutability_state,
            },
            span: ty.span,
        },
        HirTypeKind::UnsafePointer {
            inner,
            mutability_state,
        } => HirType {
            kind: HirTypeKind::UnsafePointer {
                inner: bump.alloc_value(substitute_alias_generics(inner, subs, bump)),
                mutability_state,
            },
            span: ty.span,
        },
        HirTypeKind::OwnedPointer { inner, allocator } => HirType {
            kind: HirTypeKind::OwnedPointer {
                inner: bump.alloc_value(substitute_alias_generics(inner, subs, bump)),
                allocator,
            },
            span: ty.span,
        },
        HirTypeKind::Array(inner, len) => HirType {
            kind: HirTypeKind::Array(
                bump.alloc_value(substitute_alias_generics(inner, subs, bump)),
                len,
            ),
            span: ty.span,
        },
        HirTypeKind::Slice(inner) => HirType {
            kind: HirTypeKind::Slice(
                bump.alloc_value(substitute_alias_generics(inner, subs, bump)),
            ),
            span: ty.span,
        },
        HirTypeKind::Nullable(inner) => HirType {
            kind: HirTypeKind::Nullable(
                bump.alloc_value(substitute_alias_generics(inner, subs, bump)),
            ),
            span: ty.span,
        },
        HirTypeKind::Lambda {
            params,
            return_type,
        } => {
            let new_params: Vec<_> = params
                .iter()
                .map(|p| substitute_alias_generics(p, subs, bump))
                .collect();
            HirType {
                kind: HirTypeKind::Lambda {
                    params: bump.alloc_slice(&new_params),
                    return_type: bump.alloc_value(substitute_alias_generics(
                        return_type,
                        subs,
                        bump,
                    )),
                },
                span: ty.span,
            }
        }
        HirTypeKind::Tuple(elems) => {
            let new: Vec<_> = elems
                .iter()
                .map(|e| substitute_alias_generics(e, subs, bump))
                .collect();
            HirType {
                kind: HirTypeKind::Tuple(bump.alloc_slice(&new)),
                span: ty.span,
            }
        }
        HirTypeKind::Struct {
            name,
            unmangled_name,
            field_types,
            type_args,
        } => {
            let fields: Vec<_> = field_types
                .iter()
                .map(|f| substitute_alias_generics(f, subs, bump))
                .collect();
            let args: Vec<_> = type_args
                .iter()
                .map(|a| substitute_alias_generics(a, subs, bump))
                .collect();
            HirType {
                kind: HirTypeKind::Struct {
                    name,
                    unmangled_name,
                    field_types: bump.alloc_slice(&fields),
                    type_args: bump.alloc_slice(&args),
                },
                span: ty.span,
            }
        }
        HirTypeKind::Enum {
            name,
            unmangled_name,
            variants,
            type_args,
        } => {
            let args: Vec<_> = type_args
                .iter()
                .map(|a| substitute_alias_generics(a, subs, bump))
                .collect();
            HirType {
                kind: HirTypeKind::Enum {
                    name,
                    unmangled_name,
                    variants,
                    type_args: bump.alloc_slice(&args),
                },
                span: ty.span,
            }
        }
        HirTypeKind::DynInterface {
            name,
            unmangled_name,
            type_args,
        } => {
            let new: Vec<_> = type_args
                .iter()
                .map(|a| substitute_alias_generics(a, subs, bump))
                .collect();
            HirType {
                kind: HirTypeKind::DynInterface {
                    name,
                    unmangled_name,
                    type_args: bump.alloc_slice(&new),
                },
                span: ty.span,
            }
        }
        HirTypeKind::Dyn { bounds } => {
            let new: Vec<_> = bounds
                .iter()
                .map(|b| substitute_alias_generics(b, subs, bump))
                .collect();
            HirType {
                kind: HirTypeKind::Dyn {
                    bounds: bump.alloc_slice(&new),
                },
                span: ty.span,
            }
        }
        HirTypeKind::Range { elem, inclusive } => HirType {
            kind: HirTypeKind::Range {
                elem: bump.alloc_value(substitute_alias_generics(elem, subs, bump)),
                inclusive,
            },
            span: ty.span,
        },
        HirTypeKind::AnonStruct { fields } => HirType {
            kind: HirTypeKind::AnonStruct {
                fields: substitute_alias_fields(fields, subs, bump),
            },
            span: ty.span,
        },
        HirTypeKind::AnonEnum { variants } => {
            let new: Vec<_> = variants
                .iter()
                .map(|v| hir::HirEnumVariant {
                    name: v.name,
                    fields: substitute_alias_fields(v.fields, subs, bump),
                    span: v.span,
                })
                .collect();
            HirType {
                kind: HirTypeKind::AnonEnum {
                    variants: bump.alloc_slice(&new),
                },
                span: ty.span,
            }
        }
        _ => *ty, // primitives, Void, This, etc. carry no generics
    }
}

fn substitute_alias_fields<'a, 'bump>(
    fields: &[hir::HirField<'a, 'bump>],
    subs: &ir::ir_hasher::HashMap<StrId, HirType<'a, 'bump>>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> &'bump [hir::HirField<'a, 'bump>] {
    let new: Vec<_> = fields
        .iter()
        .map(|f| hir::HirField {
            field_type: substitute_alias_generics(&f.field_type, subs, bump),
            ..*f
        })
        .collect();
    bump.alloc_slice(&new)
}

fn strip_decl_spans<'a, 'bump>(
    ty: HirType<'a, 'bump>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> HirType<'a, 'bump> {
    let strip = |args: &'bump [HirType<'a, 'bump>]| -> &'bump [HirType<'a, 'bump>] {
        let v: Vec<_> = args.iter().map(|a| strip_decl_spans(*a, bump)).collect();
        bump.alloc_slice(&v)
    };
    let kind = match ty.kind {
        HirTypeKind::Struct {
            name,
            unmangled_name,
            field_types,
            type_args,
        } => HirTypeKind::Struct {
            name,
            unmangled_name,
            field_types,
            type_args: strip(type_args),
        },
        HirTypeKind::Enum {
            name,
            unmangled_name,
            variants,
            type_args,
        } => HirTypeKind::Enum {
            name,
            unmangled_name,
            variants,
            type_args: strip(type_args),
        },
        HirTypeKind::DynInterface {
            name,
            unmangled_name,
            type_args,
        } => HirTypeKind::DynInterface {
            name,
            unmangled_name,
            type_args: strip(type_args),
        },
        other => other,
    };
    HirType {
        kind,
        span: SourceSpan::default(),
    }
}

fn strip_spans<'a, 'bump>(
    ty: HirType<'a, 'bump>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> HirType<'a, 'bump> {
    use HirTypeKind as K;
    let list = |ts: &[HirType<'a, 'bump>]| -> &'bump [HirType<'a, 'bump>] {
        let v: Vec<_> = ts.iter().map(|t| strip_spans(*t, bump)).collect();
        bump.alloc_slice(&v)
    };
    let kind = match ty.kind {
        K::Ref {
            inner,
            ref_kind,
            provenance,
        } => K::Ref {
            inner: bump.alloc_value(strip_spans(*inner, bump)),
            ref_kind,
            provenance,
        },
        K::SafePointer {
            inner,
            mutability_state,
        } => K::SafePointer {
            inner: bump.alloc_value(strip_spans(*inner, bump)),
            mutability_state,
        },
        K::UnsafePointer {
            inner,
            mutability_state,
        } => K::UnsafePointer {
            inner: bump.alloc_value(strip_spans(*inner, bump)),
            mutability_state,
        },
        K::OwnedPointer { inner, allocator } => K::OwnedPointer {
            inner: bump.alloc_value(strip_spans(*inner, bump)),
            allocator,
        },
        K::Array(inner, n) => K::Array(bump.alloc_value(strip_spans(*inner, bump)), n),
        K::Slice(inner) => K::Slice(bump.alloc_value(strip_spans(*inner, bump))),
        K::Nullable(inner) => K::Nullable(bump.alloc_value(strip_spans(*inner, bump))),
        K::Lambda {
            params,
            return_type,
        } => K::Lambda {
            params: list(params),
            return_type: bump.alloc_value(strip_spans(*return_type, bump)),
        },
        K::Tuple(elems) => K::Tuple(list(elems)),
        K::Dyn { bounds } => K::Dyn {
            bounds: list(bounds),
        },
        K::Struct {
            name,
            unmangled_name,
            field_types,
            type_args,
        } => K::Struct {
            name,
            unmangled_name,
            field_types,
            type_args: list(type_args),
        },
        K::Enum {
            name,
            unmangled_name,
            variants,
            type_args,
        } => K::Enum {
            name,
            unmangled_name,
            variants,
            type_args: list(type_args),
        },
        K::DynInterface {
            name,
            unmangled_name,
            type_args,
        } => K::DynInterface {
            name,
            unmangled_name,
            type_args: list(type_args),
        },
        K::AnonStruct { fields } => K::AnonStruct {
            fields: strip_fields(fields, bump),
        },
        K::AnonEnum { variants } => {
            let new: Vec<_> = variants
                .iter()
                .map(|v| hir::HirEnumVariant {
                    name: v.name,
                    fields: strip_fields(v.fields, bump),
                    span: SourceSpan::default(),
                })
                .collect();
            K::AnonEnum {
                variants: bump.alloc_slice(&new),
            }
        }
        other => other,
    };
    HirType {
        kind,
        span: SourceSpan::default(),
    }
}

fn strip_fields<'a, 'bump>(
    fields: &[hir::HirField<'a, 'bump>],
    bump: &'bump GrowableAtomicBump<'bump>,
) -> &'bump [hir::HirField<'a, 'bump>] {
    let new: Vec<_> = fields
        .iter()
        .map(|f| hir::HirField {
            field_type: strip_spans(f.field_type, bump),
            span: SourceSpan::default(),
            ..*f
        })
        .collect();
    bump.alloc_slice(&new)
}
