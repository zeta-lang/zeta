use ir::hir::{HirExpr, HirType, HirTypeKind};

use crate::{
    TypeChecker,
    type_checker::{LocalSymbolId, SymbolId},
};

impl<'a, 'bump> TypeChecker<'a, 'bump> {
    pub fn types_structurally_equal(&self, a: &HirType<'a, 'bump>, b: &HirType<'a, 'bump>) -> bool {
        use HirTypeKind::*;
        if matches!(a.kind, Generic(_)) || matches!(b.kind, Generic(_)) {
            return true;
        }

        match (&a.kind, &b.kind) {
            (Nullable(inner), _) => self.types_structurally_equal(inner, b),
            (_, Nullable(inner)) => self.types_structurally_equal(a, inner),
            (
                Struct {
                    name: na,
                    type_args: ta,
                    ..
                },
                Struct {
                    name: nb,
                    type_args: tb,
                    ..
                },
            ) => {
                na == nb
                    && ta.len() == tb.len()
                    && ta
                        .iter()
                        .zip(tb.iter())
                        .all(|(x, y)| self.types_structurally_equal(x, y))
            }
            (
                Ref {
                    inner: ia,
                    ref_kind: ma,
                    ..
                },
                Ref {
                    inner: ib,
                    ref_kind: mb,
                    ..
                },
            ) => {
                // Deliberately ignore provenance here, it's borrow-checker
                // bookkeeping about where a reference came from, not part of
                // the reference's type identity. Two `&mut i64` are the same
                // type regardless of which place each one happens to alias.
                ma == mb && self.types_structurally_equal(ia, ib)
            }
            #[allow(unreachable_patterns)]
            (Nullable(ia), Nullable(ib)) => self.types_structurally_equal(ia, ib),
            (
                SafePointer {
                    inner: ia,
                    mutability_state: ma,
                },
                SafePointer {
                    inner: ib,
                    mutability_state: mb,
                },
            ) => ma == mb && self.types_structurally_equal(ia, ib),
            (
                UnsafePointer {
                    inner: ia,
                    mutability_state: ma,
                },
                UnsafePointer {
                    inner: ib,
                    mutability_state: mb,
                },
            ) => ma == mb && self.types_structurally_equal(ia, ib),

            (
                OwnedPointer {
                    inner: ia,
                    allocator: _,
                },
                OwnedPointer {
                    inner: ib,
                    allocator: _,
                },
            ) => self.types_structurally_equal(ia, ib),
            (Array(ia, la), Array(ib, lb)) => la == lb && self.types_structurally_equal(ia, ib),
            (Slice(ia), Slice(ib)) => self.types_structurally_equal(ia, ib),
            (Tuple(ta), Tuple(tb)) => {
                ta.len() == tb.len()
                    && ta
                        .iter()
                        .zip(tb.iter())
                        .all(|(x, y)| self.types_structurally_equal(x, y))
            }
            (Dyn { bounds: ba }, Dyn { bounds: bb }) => {
                ba.len() == bb.len()
                    && ba
                        .iter()
                        .zip(bb.iter())
                        .all(|(x, y)| self.types_structurally_equal(x, y))
            }
            (
                Lambda {
                    params: pa,
                    return_type: ra,
                },
                Lambda {
                    params: pb,
                    return_type: rb,
                },
            ) => {
                pa.len() == pb.len()
                    && pa
                        .iter()
                        .zip(pb.iter())
                        .all(|(x, y)| self.types_structurally_equal(x, y))
                    && self.types_structurally_equal(ra, rb)
            }
            (
                Enum {
                    name: na,
                    type_args: ta,
                    ..
                },
                Enum {
                    name: nb,
                    type_args: tb,
                    ..
                },
            ) => {
                na == nb
                    && ta.len() == tb.len()
                    && ta
                        .iter()
                        .zip(tb.iter())
                        .all(|(x, y)| self.types_structurally_equal(x, y))
            }
            _ => a == b,
        }
    }

    pub fn strip_ref<'x>(ty: &'x HirType<'a, 'bump>) -> &'x HirType<'a, 'bump> {
        match &ty.kind {
            HirTypeKind::Ref { inner, .. } => inner,
            HirTypeKind::OwnedPointer { inner, .. } => inner,
            _ => ty,
        }
    }

    pub fn is_numeric(&self, ty: &HirType<'a, 'bump>) -> bool {
        matches!(
            ty.kind,
            HirTypeKind::I8
                | HirTypeKind::I16
                | HirTypeKind::I32
                | HirTypeKind::I64
                | HirTypeKind::U8
                | HirTypeKind::U16
                | HirTypeKind::U32
                | HirTypeKind::U64
                | HirTypeKind::F32
                | HirTypeKind::F64
                | HirTypeKind::I128
                | HirTypeKind::U128
                | HirTypeKind::Usize
                | HirTypeKind::Isize
        )
    }

    pub fn is_integer(&self, ty: &HirType<'a, 'bump>) -> bool {
        matches!(
            ty.kind,
            HirTypeKind::I8
                | HirTypeKind::I16
                | HirTypeKind::I32
                | HirTypeKind::I64
                | HirTypeKind::U8
                | HirTypeKind::U16
                | HirTypeKind::U32
                | HirTypeKind::U64
                | HirTypeKind::I128
                | HirTypeKind::U128
                | HirTypeKind::Usize
                | HirTypeKind::Isize
        )
    }

    pub fn is_comparable(&self, ty: &HirType<'a, 'bump>) -> bool {
        self.is_numeric(ty) || matches!(ty.kind, HirTypeKind::Boolean | HirTypeKind::String)
    }

    pub fn peek_type(&self, expr: &HirExpr<'a, 'bump>) -> HirType<'a, 'bump> {
        match expr {
            HirExpr::Ident(name, _) => {
                self.context
                    .get_variable(name)
                    .unwrap_or((
                        SymbolId::Local(LocalSymbolId(u32::MAX)),
                        HirType::synthetic(HirTypeKind::Unknown),
                    ))
                    .1
            }
            HirExpr::This { .. } => {
                self.context
                    .get_variable("this")
                    .unwrap_or((
                        SymbolId::Local(LocalSymbolId(u32::MAX)),
                        HirType::synthetic(HirTypeKind::This),
                    ))
                    .1
            }
            HirExpr::FieldAccess { object, field, .. } | HirExpr::Get { object, field, .. } => {
                match Self::peel_indirections(self.peek_type(object)).kind {
                    HirTypeKind::Struct {
                        name: struct_name,
                        type_args,
                        ..
                    } => {
                        let Some(struct_def) = self.context.get_struct(struct_name) else {
                            return HirType::synthetic(HirTypeKind::Unknown);
                        };
                        let Some(field_idx) =
                            struct_def.fields.iter().position(|f| f.name == field)
                        else {
                            return HirType::synthetic(HirTypeKind::Unknown);
                        };
                        if type_args.is_empty() {
                            struct_def.fields[field_idx].field_type
                        } else {
                            self.instantiate_struct(struct_name, type_args)
                                .map(|fields| fields[field_idx])
                                .unwrap_or(struct_def.fields[field_idx].field_type)
                        }
                    }
                    _ => HirType::synthetic(HirTypeKind::Unknown),
                }
            }
            HirExpr::Deref { expr, .. } => match self.peek_type(expr).kind {
                HirTypeKind::Ref { inner, .. } => *inner,
                HirTypeKind::SafePointer { inner, .. } => *inner,
                HirTypeKind::UnsafePointer { inner, .. } => *inner,
                HirTypeKind::OwnedPointer { inner, .. } => *inner,
                _ => HirType::synthetic(HirTypeKind::Unknown),
            },
            HirExpr::Ref {
                expr,
                ref_kind,
                span,
            } => HirType {
                kind: HirTypeKind::Ref {
                    inner: self.context.bump.alloc_value(self.peek_type(expr)),
                    ref_kind: *ref_kind,
                    provenance: None,
                },
                span: *span,
            },
            HirExpr::Index { object, .. } => match self.peek_type(object).kind {
                HirTypeKind::Array(inner, _) => *inner,
                HirTypeKind::Slice(inner) => *inner,
                _ => HirType::synthetic(HirTypeKind::Unknown),
            },
            HirExpr::Cast { target_type, .. } | HirExpr::Coerce { target_type, .. } => *target_type,
            _ => HirType::synthetic(HirTypeKind::Unknown),
        }
    }

    pub fn is_zeroable(&self, ty: &HirType<'a, 'bump>) -> bool {
        match &ty.kind {
            HirTypeKind::I8
            | HirTypeKind::I16
            | HirTypeKind::I32
            | HirTypeKind::I64
            | HirTypeKind::I128
            | HirTypeKind::U8
            | HirTypeKind::U16
            | HirTypeKind::U32
            | HirTypeKind::U64
            | HirTypeKind::U128
            | HirTypeKind::F32
            | HirTypeKind::F64 => true,

            HirTypeKind::Array(inner, _) => self.is_zeroable(inner),

            HirTypeKind::Tuple(elems) => elems.iter().all(|e| self.is_zeroable(e)),

            HirTypeKind::Struct { name, .. } => match self.context.get_struct(name) {
                Some(def) => def.fields.iter().all(|f| self.is_zeroable(&f.field_type)),
                None => false,
            },

            HirTypeKind::Nullable(inner) => match inner.kind {
                // Pointer-shaped: all-zero bits legitimately means "null". Safe to zero-init.
                HirTypeKind::SafePointer { .. }
                | HirTypeKind::UnsafePointer { .. }
                | HirTypeKind::OwnedPointer { .. }
                | HirTypeKind::Ref { .. } => true,
                // Non-pointer nullable (e.g. i32?) needs a discriminant/tag, not just zero
                // bits
                // We could probably add some optimizations like `NonZero<u32>` like in Rust, but for now, this is good enough.
                _ => false,
            },

            // Impermissible: bool, char, string, enums, interfaces/dyn, lambdas,
            // pointers/refs, nullable, slices, generics, void/null/this/unknown.
            // Zeroing these either produces an invalid bit pattern (bool/char/enum
            // discriminants), a dangling/null reference where one shouldn't
            // silently appear (pointers), or is simply meaningless (lambda, dyn).
            _ => false,
        }
    }
}
