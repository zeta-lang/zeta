use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use ir::hir::{Hir, HirEnum, HirStruct, HirType, HirTypeKind, StrId, Visibility};
use ir::hir_utils::hir_contains_this;
use ir::ir_hasher::HashSet;
use zetaruntime::arena::GrowableAtomicBump;

use crate::hir_lowerer::context::LoweringCtx;
use crate::hir_lowerer::monomorphization::assertions::contains_unresolved_generic;

pub const ANON_STRUCT_PREFIX: &str = "__anon_struct_";
pub const ANON_ENUM_PREFIX: &str = "__anon_enum_";

pub fn is_anon_name(name: StrId) -> bool {
    let s = name.as_str();
    s.starts_with(ANON_STRUCT_PREFIX) || s.starts_with(ANON_ENUM_PREFIX)
}

pub fn has_generic(ty: &HirType<'_, '_>) -> bool {
    match ty.kind {
        HirTypeKind::AnonStruct { fields } => fields.iter().any(|f| has_generic(&f.field_type)),
        HirTypeKind::AnonEnum { variants } => variants
            .iter()
            .any(|v| v.fields.iter().any(|f| has_generic(&f.field_type))),
        _ => contains_unresolved_generic(ty),
    }
}

fn structural_name(prefix: &str, ty: &HirType<'_, '_>, ctx: &LoweringCtx<'_, '_>) -> StrId {
    let mut h = DefaultHasher::new();
    ty.to_string().hash(&mut h);
    let name = format!("{prefix}{:016x}", h.finish());
    StrId(ctx.context.intern(&name))
}

pub fn canonicalize_anon_type<'a, 'bump>(
    ctx: &LoweringCtx<'a, 'bump>,
    ty: HirType<'a, 'bump>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> HirType<'a, 'bump> {
    match ty.kind {
        HirTypeKind::AnonStruct { fields } => {
            if has_generic(&ty) || hir_contains_this(&ty) {
                return ty;
            }
            let name = structural_name(ANON_STRUCT_PREFIX, &ty, ctx);
            let unmangled = StrId(ctx.context.intern(&ty.to_string()));
            if !ctx.structs.read().unwrap().contains_key(&name) {
                let def = HirStruct {
                    name,
                    visibility: fields
                        .first()
                        .map(|f| f.visibility)
                        .unwrap_or(Visibility::Public),
                    generics: None,
                    fields,
                    unmangled_name: unmangled,
                    name_span: ty.span,
                    span: ty.span,
                };
                ctx.structs.write().unwrap().insert(name, def);
            }
            let field_types: Vec<HirType<'a, 'bump>> =
                fields.iter().map(|f| f.field_type).collect();
            HirType::struct_type(
                name,
                unmangled,
                bump.alloc_slice(&field_types),
                &[],
                ty.span,
            )
        }
        HirTypeKind::AnonEnum { variants } => {
            if has_generic(&ty) || hir_contains_this(&ty) {
                return ty;
            }
            let name = structural_name(ANON_ENUM_PREFIX, &ty, ctx);
            let unmangled = StrId(ctx.context.intern(&ty.to_string()));
            if !ctx.enums.read().unwrap().contains_key(&name) {
                let def = HirEnum {
                    name,
                    visibility: variants
                        .iter()
                        .flat_map(|v| v.fields.first())
                        .map(|f| f.visibility)
                        .next()
                        .unwrap_or(Visibility::Public),
                    generics: None,
                    variants,
                    unmangled_name: unmangled,
                    name_span: ty.span,
                    span: ty.span,
                };
                ctx.enums.write().unwrap().insert(name, def);
            }
            HirType {
                kind: HirTypeKind::Enum {
                    name,
                    unmangled_name: unmangled,
                    variants,
                    type_args: &[],
                },
                span: ty.span,
            }
        }
        _ => ty,
    }
}

/// Names of the anonymous structs/enums registered so far.
pub fn anon_names(ctx: &LoweringCtx<'_, '_>) -> HashSet<StrId> {
    let mut out = HashSet::default();
    out.extend(
        ctx.structs
            .read()
            .unwrap()
            .keys()
            .copied()
            .filter(|n| is_anon_name(*n)),
    );
    out.extend(
        ctx.enums
            .read()
            .unwrap()
            .keys()
            .copied()
            .filter(|n| is_anon_name(*n)),
    );
    out
}

pub fn emit_new_anon_items<'a, 'bump>(
    ctx: &LoweringCtx<'a, 'bump>,
    before: &HashSet<StrId>,
    bump: &'bump GrowableAtomicBump<'bump>,
    items: &mut Vec<Hir<'a, 'bump>>,
) {
    let mut structs: Vec<HirStruct<'a, 'bump>> = ctx
        .structs
        .read()
        .unwrap()
        .values()
        .filter(|s| is_anon_name(s.name) && !before.contains(&s.name))
        .copied()
        .collect();
    let mut enums: Vec<HirEnum<'a, 'bump>> = ctx
        .enums
        .read()
        .unwrap()
        .values()
        .filter(|e| is_anon_name(e.name) && !before.contains(&e.name))
        .copied()
        .collect();
    structs.sort_by_key(|s| s.name.as_str().to_owned());
    enums.sort_by_key(|e| e.name.as_str().to_owned());

    items.extend(
        enums
            .into_iter()
            .map(|e| Hir::Enum(bump.alloc_value_immutable(e))),
    );
    items.extend(
        structs
            .into_iter()
            .map(|s| Hir::Struct(bump.alloc_value_immutable(s))),
    );
}

pub fn mentions_anon(ty: &HirType<'_, '_>) -> bool {
    match ty.kind {
        HirTypeKind::AnonStruct { .. } | HirTypeKind::AnonEnum { .. } => true,
        HirTypeKind::Nullable(t)
        | HirTypeKind::Slice(t)
        | HirTypeKind::Array(t, _)
        | HirTypeKind::Ref { inner: t, .. }
        | HirTypeKind::SafePointer { inner: t, .. }
        | HirTypeKind::UnsafePointer { inner: t, .. }
        | HirTypeKind::OwnedPointer { inner: t, .. } => mentions_anon(t),
        HirTypeKind::Tuple(ts) => ts.iter().any(mentions_anon),
        HirTypeKind::Struct { type_args, .. } | HirTypeKind::Enum { type_args, .. } => {
            type_args.iter().any(mentions_anon)
        }
        _ => false,
    }
}
