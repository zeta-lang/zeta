use codex_dependency_graph::graph_type::{
    ArrayLength, GraphPrimitive, GraphType, GraphTypeKind, PtrKind,
};
use ir::{
    hir::{HirEnumVariant, HirExpr, HirField, HirType, HirTypeKind},
    span::SourceSpan,
};

use crate::hir_lowerer::{HirLowerer, monomorphization::substitute_type, name_table::NameTable};

pub fn prim_hir<'a, 'bump>(p: GraphPrimitive, span: SourceSpan<'a>) -> HirType<'a, 'bump> {
    match p {
        GraphPrimitive::I8 => HirType::i8(span),
        GraphPrimitive::I16 => HirType::i16(span),
        GraphPrimitive::I32 => HirType::i32(span),
        GraphPrimitive::I64 => HirType::i64(span),
        GraphPrimitive::I128 => HirType::i128(span),
        GraphPrimitive::U8 => HirType::u8(span),
        GraphPrimitive::U16 => HirType::u16(span),
        GraphPrimitive::U32 => HirType::u32(span),
        GraphPrimitive::U64 => HirType::u64(span),
        GraphPrimitive::U128 => HirType::u128(span),
        GraphPrimitive::Isize => HirType::isize(span),
        GraphPrimitive::Usize => HirType::usize(span),
        GraphPrimitive::F32 => HirType::f32(span),
        GraphPrimitive::F64 => HirType::f64(span),
        GraphPrimitive::Bool => HirType::boolean(span),
        GraphPrimitive::Char => HirType::char(span),
        GraphPrimitive::Str => HirType::string(span),
        GraphPrimitive::Void => HirType::void(span),
        GraphPrimitive::Never => HirType::never(span),
        GraphPrimitive::Type => HirType::type_type(span),
    }
}

impl<'a, 'bump> HirLowerer<'a, 'bump> {
    /// A resolved inference type as a `HirType`. Anything that has no HIR form
    /// (errors, unknown items) becomes `Unknown`.
    pub fn hir_type_of<'g>(&self, ty: GraphType<'g>, span: SourceSpan<'a>) -> HirType<'a, 'bump> {
        let names = self.ctx.names.borrow().clone();
        let t = self.convert(&names, ty, span);
        t
    }

    fn convert<'g>(
        &self,
        names: &NameTable,
        ty: GraphType<'g>,
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        let bump = self.ctx.bump;
        let rec = |t: GraphType<'g>| self.convert(names, t, span);
        let kind = match *ty.get_kind() {
            GraphTypeKind::Prim(p) => return prim_hir(p, span),
            GraphTypeKind::Error => return HirType::unknown(span),
            GraphTypeKind::ReceiverTy { .. } => return HirType::this(span),
            GraphTypeKind::GenericParam { owner, index } => {
                return match names
                    .generics
                    .get(&owner)
                    .and_then(|g| g.get(index as usize))
                {
                    Some(&n) => HirType::generic(n, span),
                    None => HirType::unknown(span),
                };
            }
            GraphTypeKind::Adt { def, args } => return self.convert_adt(names, def, args, span),
            GraphTypeKind::Dyn(bounds) => {
                let v: Vec<HirType<'a, 'bump>> = bounds
                    .iter()
                    .map(|b| self.convert_interface(names, b.interface, b.args, span))
                    .collect();
                if v.len() == 1 {
                    return v[0];
                }
                HirTypeKind::Dyn {
                    bounds: bump.alloc_slice(&v),
                }
            }
            GraphTypeKind::Ref { inner, kind } => HirTypeKind::Ref {
                inner: bump.alloc_value(rec(inner)),
                ref_kind: Self::lower_ref_kind(kind),
                provenance: None,
            },
            GraphTypeKind::Ptr {
                inner,
                safety,
                mutability,
            } => {
                let inner = bump.alloc_value(rec(inner));
                match safety {
                    PtrKind::Safe => HirTypeKind::SafePointer {
                        inner,
                        mutability_state: mutability,
                    },
                    PtrKind::Unsafe => HirTypeKind::UnsafePointer {
                        inner,
                        mutability_state: mutability,
                    },
                }
            }
            GraphTypeKind::Owned(inner) => HirTypeKind::OwnedPointer {
                inner: bump.alloc_value(rec(inner)),
                allocator: None,
            },
            GraphTypeKind::Slice(inner) => {
                HirTypeKind::Slice(bump.alloc_value_immutable(rec(inner)))
            }
            GraphTypeKind::Nullable(inner) => {
                return HirType::nullable(bump.alloc_value(rec(inner)), span);
            }
            GraphTypeKind::Array { inner, len } => {
                let len_expr = match len {
                    ArrayLength::Known(n) => HirExpr::Number(n as i64, span),
                    ArrayLength::Param { owner, index } => {
                        match names
                            .generics
                            .get(&owner)
                            .and_then(|g| g.get(index as usize))
                        {
                            Some(&n) => HirExpr::Ident(n, span),
                            None => return HirType::unknown(span),
                        }
                    }
                    ArrayLength::Const(key) => match names.consts.get(&key) {
                        Some(&n) => HirExpr::Ident(n, span),
                        None => return HirType::unknown(span),
                    },
                };
                HirTypeKind::Array(
                    bump.alloc_value_immutable(rec(inner)),
                    bump.alloc_value_immutable(len_expr),
                )
            }
            GraphTypeKind::Tuple(elems) => {
                let v: Vec<_> = elems.iter().map(|&e| rec(e)).collect();
                HirTypeKind::Tuple(bump.alloc_slice(&v))
            }
            GraphTypeKind::FuncPtr { params, ret } => {
                let v: Vec<_> = params.iter().map(|&p| rec(p)).collect();
                HirTypeKind::Lambda {
                    params: bump.alloc_slice(&v),
                    return_type: bump.alloc_value(rec(ret)),
                }
            }
            GraphTypeKind::AnonStruct(fields) => HirTypeKind::AnonStruct {
                fields: self.convert_fields(names, fields, span),
            },
            GraphTypeKind::AnonEnum(variants) => {
                let v: Vec<HirEnumVariant<'a, 'bump>> = variants
                    .iter()
                    .map(|v| HirEnumVariant {
                        name: v.name,
                        fields: self.convert_fields(names, v.fields, span),
                        span,
                    })
                    .collect();
                HirTypeKind::AnonEnum {
                    variants: bump.alloc_slice(&v),
                }
            }
        };
        HirType { kind, span }
    }

    fn convert_fields<'g>(
        &self,
        names: &NameTable,
        fields: &[codex_dependency_graph::graph_type::GraphField<'g>],
        span: SourceSpan<'a>,
    ) -> &'bump [HirField<'a, 'bump>] {
        let v: Vec<_> = fields
            .iter()
            .map(|f| HirField {
                name: f.name,
                field_type: self.convert(names, f.ty, span),
                visibility: f.visibility,
                manual: f.manual,
                span,
            })
            .collect();
        self.ctx.bump.alloc_slice(&v)
    }

    fn convert_interface<'g>(
        &self,
        names: &NameTable,
        def: ir::graph_ids::ItemKey,
        args: &[GraphType<'g>],
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        let Some(&(mangled, unmangled)) = names.interfaces.get(&def) else {
            return HirType::unknown(span);
        };
        let v: Vec<_> = args.iter().map(|&a| self.convert(names, a, span)).collect();
        HirType {
            kind: HirTypeKind::DynInterface {
                name: mangled,
                unmangled_name: unmangled,
                type_args: self.ctx.bump.alloc_slice(&v),
            },
            span,
        }
    }

    /// Struct and enum types carry their substituted fields, like `lower_type_inner` builds them.
    fn convert_adt<'g>(
        &self,
        names: &NameTable,
        def: ir::graph_ids::ItemKey,
        args: &[GraphType<'g>],
        span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        let bump = self.ctx.bump;
        let Some(&n) = names.adts.get(&def) else {
            return HirType::unknown(span);
        };
        // Arguments first: converting them must not run under the registry lock.
        let targs: Vec<HirType<'a, 'bump>> =
            args.iter().map(|&a| self.convert(names, a, span)).collect();
        let type_args = bump.alloc_slice(&targs);
        let mut subs = ir::ir_hasher::FxHashMap::default();

        if !n.is_enum {
            let structs = self.ctx.structs.read().unwrap();
            let fields: Vec<HirType<'a, 'bump>> = match structs.get(&n.mangled) {
                Some(s) => {
                    for (p, a) in s.generics.unwrap_or_default().iter().zip(&targs) {
                        subs.insert(p.name, *a);
                    }
                    s.fields
                        .iter()
                        .map(|f| substitute_type(&f.field_type, &subs, bump))
                        .collect()
                }
                None => Vec::new(),
            };
            return HirType {
                kind: HirTypeKind::Struct {
                    name: n.mangled,
                    unmangled_name: n.unmangled,
                    field_types: bump.alloc_slice(&fields),
                    type_args,
                },
                span,
            };
        }

        let enums = self.ctx.enums.read().unwrap();
        let variants: Vec<HirEnumVariant<'a, 'bump>> = match enums.get(&n.mangled) {
            Some(e) => {
                for (p, a) in e.generics.unwrap_or_default().iter().zip(&targs) {
                    subs.insert(p.name, *a);
                }
                e.variants
                    .iter()
                    .map(|v| {
                        let fields: Vec<HirField<'a, 'bump>> = v
                            .fields
                            .iter()
                            .map(|f| HirField {
                                field_type: substitute_type(&f.field_type, &subs, bump),
                                ..*f
                            })
                            .collect();
                        HirEnumVariant {
                            name: v.name,
                            fields: bump.alloc_slice(&fields),
                            span: v.span,
                        }
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        HirType {
            kind: HirTypeKind::Enum {
                name: n.mangled,
                unmangled_name: n.unmangled,
                variants: bump.alloc_slice(&variants),
                type_args,
            },
            span,
        }
    }
}
