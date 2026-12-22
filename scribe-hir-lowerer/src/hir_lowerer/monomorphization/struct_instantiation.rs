use super::naming::instantiate_struct_name;
use super::type_substitution::substitute_type;
use crate::hir_lowerer::context::LoweringCtx;
use crate::hir_lowerer::monomorphization::anon_types::canonicalize_anon_type;
use crate::hir_lowerer::monomorphization::assertions::contains_unresolved_generic;
use crate::hir_lowerer::monomorphization::naming::instantiate_enum_name;
use crate::hir_lowerer::monomorphization::suffix_for_subs;
use ir::hir::{HirEnum, HirEnumVariant, HirField, HirStruct, HirType, HirTypeKind, StrId};
use ir::hir_utils::hir_contains_this;
use ir::ir_hasher::FxHashMap;
use std::sync::{Arc, RwLock};
use zetaruntime::arena::GrowableAtomicBump;

pub fn instantiate_enum_for_types<'a, 'bump>(
    ctx: &LoweringCtx<'a, 'bump>,
    instantiated_enums: &Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    instantiated_enum_origins: &Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    base_id: StrId,
    concrete_args: &[HirType<'a, 'bump>],
    bump: &'bump GrowableAtomicBump<'bump>,
) -> Option<HirEnum<'a, 'bump>> {
    if concrete_args
        .iter()
        .any(|t| matches!(t.kind, HirTypeKind::Generic(_)) || hir_contains_this(t))
    {
        return None;
    }

    if concrete_args.is_empty() {
        return ctx.enums.read().unwrap().get(&base_id).copied();
    }

    if concrete_args
        .iter()
        .any(|t| matches!(t.kind, HirTypeKind::Generic(_)))
    {
        return None;
    }

    let (base, type_map) = {
        let binding = ctx.enums.read().unwrap();
        let base = binding.get(&base_id)?.clone();
        let type_map = if let Some(generics) = &base.generics {
            let mut map = FxHashMap::default();
            for (param, arg) in generics.iter().zip(concrete_args) {
                map.insert(param.name, arg.clone());
            }
            map
        } else {
            FxHashMap::default()
        };
        (base, type_map)
    };
    let suffix = suffix_for_subs(ctx.context.clone(), &type_map);
    let key = (base_id, suffix);

    {
        let cache = instantiated_enums.read().unwrap();
        if let Some(cached) = cache.get(&key) {
            let ptr = ctx.enums.read().unwrap().get(cached).copied();
            if ptr.is_some() {
                return ptr;
            }
        }
    }

    let mut new_enum = base.clone();
    let interned = instantiate_enum_name(concrete_args, &base, ctx.context.clone());
    new_enum.name = interned;

    if let Some(generics) = &base.generics {
        let mut type_map = FxHashMap::default();
        for (param, arg) in generics.iter().zip(concrete_args) {
            type_map.insert(param.name, arg.clone());
        }
        let mut new_variants: Vec<HirEnumVariant> = Vec::with_capacity(base.variants.len());
        for variant in new_enum.variants {
            let mut new_fields: Vec<HirField> = Vec::with_capacity(variant.fields.len());
            for field in variant.fields {
                let new_field_type = substitute_type(&field.field_type, &type_map, bump);
                new_fields.push(HirField {
                    name: field.name,
                    visibility: field.visibility,
                    field_type: new_field_type,
                    manual: field.manual,
                    span: field.span,
                });
            }
            new_variants.push(HirEnumVariant {
                name: variant.name,
                fields: bump.alloc_slice(&new_fields),
                span: variant.span,
            });
        }
        new_enum.variants = bump.alloc_slice(&new_variants);
        new_enum.generics = None;
    }

    {
        let mut enums = ctx.enums.write().unwrap();
        enums.insert(interned, new_enum);
        instantiated_enums
            .write()
            .unwrap()
            .insert(key, new_enum.name);
        instantiated_enum_origins
            .write()
            .unwrap()
            .insert(interned, (base_id, concrete_args.to_vec()));
    }

    let interfaces = { ctx.struct_interfaces.read().unwrap().get(&base_id).cloned() };
    if let Some(interfaces) = interfaces {
        ctx.struct_interfaces
            .write()
            .unwrap()
            .insert(interned, interfaces);
    }
    let methods = { ctx.struct_methods.read().unwrap().get(&base_id).cloned() };
    if let Some(methods) = methods {
        ctx.struct_methods
            .write()
            .unwrap()
            .insert(interned, methods);
    }

    Some(new_enum)
}

pub fn instantiate_struct_for_types<'a, 'bump>(
    ctx: &LoweringCtx<'a, 'bump>,
    instantiated_structs: &Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    instantiated_struct_origins: &Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    instantiated_enums: &Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    instantiated_enum_origins: &Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    base_id: StrId,
    concrete_args: &[HirType<'a, 'bump>],
    bump: &'bump GrowableAtomicBump<'bump>,
) -> Option<HirStruct<'a, 'bump>> {
    if concrete_args
        .iter()
        .any(|t| matches!(t.kind, HirTypeKind::Generic(_)) || hir_contains_this(t))
    {
        return None;
    }

    if concrete_args.is_empty() {
        return ctx.structs.read().unwrap().get(&base_id).copied();
    }

    if concrete_args
        .iter()
        .any(|t| matches!(t.kind, HirTypeKind::Generic(_)))
    {
        return None;
    }

    let base_owned = {
        let binding = ctx.structs.read().unwrap();
        binding.get(&base_id)?.clone()
    };
    let mut full_concrete_args = concrete_args.to_vec();
    if let Some(generics) = &base_owned.generics {
        if full_concrete_args.len() < generics.len() {
            let mut subs = FxHashMap::default();
            for (param, arg) in generics.iter().zip(full_concrete_args.iter()) {
                subs.insert(param.name, arg.clone());
            }
            let start = full_concrete_args.len();
            for param in &generics[start..] {
                if let Some(ref def_ty) = param.default_type {
                    let resolved = substitute_type(def_ty, &subs, bump);
                    subs.insert(param.name, resolved.clone());
                    full_concrete_args.push(resolved);
                } else {
                    return None;
                }
            }
        }
    }
    let type_map = if let Some(generics) = &base_owned.generics {
        let mut map = FxHashMap::default();
        for (param, arg) in generics.iter().zip(full_concrete_args.iter()) {
            map.insert(param.name, arg.clone());
        }
        map
    } else {
        FxHashMap::default()
    };
    let suffix = suffix_for_subs(ctx.context.clone(), &type_map);
    let key = (base_id, suffix);
    {
        let cache = instantiated_structs.read().unwrap();
        if let Some(cached) = cache.get(&key) {
            let ptr = ctx.structs.read().unwrap().get(cached).copied();
            if ptr.is_some() {
                return ptr;
            }
        }
    }

    let interned = instantiate_struct_name(&full_concrete_args, &base_owned, ctx.context.clone());

    let mut placeholder = base_owned.clone();
    placeholder.name = interned;
    placeholder.generics = None;
    ctx.structs.write().unwrap().insert(interned, placeholder);
    instantiated_structs.write().unwrap().insert(key, interned);
    instantiated_struct_origins
        .write()
        .unwrap()
        .insert(interned, (base_id, full_concrete_args.clone()));

    let interfaces = { ctx.struct_interfaces.read().unwrap().get(&base_id).cloned() };
    if let Some(interfaces) = interfaces {
        ctx.struct_interfaces
            .write()
            .unwrap()
            .insert(interned, interfaces);
    }
    let methods = { ctx.struct_methods.read().unwrap().get(&base_id).cloned() };
    if let Some(methods) = methods {
        ctx.struct_methods
            .write()
            .unwrap()
            .insert(interned, methods);
    }

    let mut new_struct = base_owned.clone();
    new_struct.name = interned;
    if let Some(generics) = &base_owned.generics {
        let mut type_map = FxHashMap::default();
        for (param, arg) in generics.iter().zip(full_concrete_args.iter()) {
            type_map.insert(param.name, arg.clone());
        }
        let mut new_fields = Vec::new();
        for field in new_struct.fields {
            let substituted = substitute_type(&field.field_type, &type_map, bump);

            let new_field_type = instantiate_type_recursively_ctx(
                ctx,
                instantiated_structs,
                instantiated_struct_origins,
                instantiated_enums,
                instantiated_enum_origins,
                substituted,
                bump,
            );
            new_fields.push(HirField {
                name: field.name,
                visibility: field.visibility,
                field_type: new_field_type,
                manual: field.manual,
                span: field.span,
            });
        }
        new_struct.fields = bump.alloc_slice(&new_fields);
        new_struct.generics = None;
    }

    let new_struct_ptr = new_struct.clone();
    ctx.structs.write().unwrap().insert(interned, new_struct);

    Some(new_struct_ptr)
}

pub fn direct_method_lookup<'a, 'bump>(
    ctx: &LoweringCtx<'a, 'bump>,
    instantiated_structs: &Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    instantiated_struct_origins: &Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    instantiated_enums: &Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    instantiated_enum_origins: &Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    struct_name: &StrId,
    struct_args: &[HirType<'a, 'bump>],
    method_name: &StrId,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> Option<StrId> {
    let concrete_name = if struct_args.is_empty() {
        *struct_name
    } else {
        instantiate_struct_for_types(
            ctx,
            instantiated_structs,
            instantiated_struct_origins,
            instantiated_enums,
            instantiated_enum_origins,
            *struct_name,
            struct_args,
            bump,
        )?
        .name
    };
    let struct_methods = ctx.struct_methods.read().unwrap();
    let methods = struct_methods.get(&concrete_name)?;
    methods.get(method_name).map(|m| *m)
}

pub(crate) fn instantiate_type_recursively_ctx<'a, 'bump>(
    ctx: &LoweringCtx<'a, 'bump>,
    instantiated_structs: &Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    instantiated_struct_origins: &Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    instantiated_enums: &Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    instantiated_enum_origins: &Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    ty: HirType<'a, 'bump>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> HirType<'a, 'bump> {
    let span = ty.span;
    match ty.kind {
        HirTypeKind::Struct {
            name, type_args, ..
        } => {
            if !type_args.is_empty()
                && !type_args
                    .iter()
                    .any(|t| matches!(t.kind, HirTypeKind::Generic(_)) || hir_contains_this(t))
            {
                let rec_args: Vec<_> = type_args
                    .iter()
                    .map(|a| {
                        instantiate_type_recursively_ctx(
                            ctx,
                            instantiated_structs,
                            instantiated_struct_origins,
                            instantiated_enums,
                            instantiated_enum_origins,
                            *a,
                            bump,
                        )
                    })
                    .collect();
                if let Some(nested_inst) = instantiate_struct_for_types(
                    ctx,
                    instantiated_structs,
                    instantiated_struct_origins,
                    instantiated_enums,
                    instantiated_enum_origins,
                    name,
                    &rec_args,
                    bump,
                ) {
                    let still_generic = nested_inst
                        .fields
                        .iter()
                        .any(|f| contains_unresolved_generic(&f.field_type));
                    let field_types: &[HirType] = if still_generic {
                        &[]
                    } else {
                        let nested_fields: Vec<HirType> =
                            nested_inst.fields.iter().map(|f| f.field_type).collect();
                        bump.alloc_slice(&nested_fields)
                    };
                    HirType::struct_type(
                        nested_inst.name,
                        nested_inst.unmangled_name,
                        field_types,
                        &[],
                        span,
                    )
                } else {
                    ty
                }
            } else {
                ty
            }
        }
        HirTypeKind::Enum {
            name,
            unmangled_name: _,
            type_args,
            variants: _,
        } => {
            if !type_args.is_empty()
                && !type_args
                    .iter()
                    .any(|t| matches!(t.kind, HirTypeKind::Generic(_)) || hir_contains_this(t))
            {
                let rec_args: Vec<_> = type_args
                    .iter()
                    .map(|a| {
                        instantiate_type_recursively_ctx(
                            ctx,
                            instantiated_structs,
                            instantiated_struct_origins,
                            instantiated_enums,
                            instantiated_enum_origins,
                            *a,
                            bump,
                        )
                    })
                    .collect();
                if let Some(nested_inst) = instantiate_enum_for_types(
                    ctx,
                    instantiated_enums,
                    instantiated_enum_origins,
                    name,
                    &rec_args,
                    bump,
                ) {
                    HirType {
                        kind: HirTypeKind::Enum {
                            name: nested_inst.name,
                            unmangled_name: nested_inst.unmangled_name,
                            variants: nested_inst.variants,
                            type_args: &[],
                        },
                        span,
                    }
                } else {
                    ty
                }
            } else {
                ty
            }
        }
        HirTypeKind::Slice(inner) => HirType::slice(
            bump.alloc_value_immutable(instantiate_type_recursively_ctx(
                ctx,
                instantiated_structs,
                instantiated_struct_origins,
                instantiated_enums,
                instantiated_enum_origins,
                *inner,
                bump,
            )),
            span,
        ),
        HirTypeKind::Array(inner, len) => HirType::array(
            bump.alloc_value_immutable(instantiate_type_recursively_ctx(
                ctx,
                instantiated_structs,
                instantiated_struct_origins,
                instantiated_enums,
                instantiated_enum_origins,
                *inner,
                bump,
            )),
            len,
            span,
        ),
        HirTypeKind::Ref {
            inner,
            ref_kind,
            provenance,
        } => HirType {
            kind: HirTypeKind::Ref {
                inner: bump.alloc_value_immutable(instantiate_type_recursively_ctx(
                    ctx,
                    instantiated_structs,
                    instantiated_struct_origins,
                    instantiated_enums,
                    instantiated_enum_origins,
                    *inner,
                    bump,
                )),
                ref_kind,
                provenance,
            },
            span,
        },
        HirTypeKind::SafePointer {
            inner,
            mutability_state,
        } => HirType {
            kind: HirTypeKind::SafePointer {
                inner: bump.alloc_value_immutable(instantiate_type_recursively_ctx(
                    ctx,
                    instantiated_structs,
                    instantiated_struct_origins,
                    instantiated_enums,
                    instantiated_enum_origins,
                    *inner,
                    bump,
                )),
                mutability_state,
            },
            span,
        },
        HirTypeKind::UnsafePointer {
            inner,
            mutability_state,
        } => HirType {
            kind: HirTypeKind::UnsafePointer {
                inner: bump.alloc_value_immutable(instantiate_type_recursively_ctx(
                    ctx,
                    instantiated_structs,
                    instantiated_struct_origins,
                    instantiated_enums,
                    instantiated_enum_origins,
                    *inner,
                    bump,
                )),
                mutability_state,
            },
            span,
        },
        HirTypeKind::OwnedPointer { inner, allocator } => HirType {
            kind: HirTypeKind::OwnedPointer {
                inner: bump.alloc_value_immutable(instantiate_type_recursively_ctx(
                    ctx,
                    instantiated_structs,
                    instantiated_struct_origins,
                    instantiated_enums,
                    instantiated_enum_origins,
                    *inner,
                    bump,
                )),
                allocator,
            },
            span,
        },
        HirTypeKind::Nullable(inner) => HirType::nullable(
            bump.alloc_value_immutable(instantiate_type_recursively_ctx(
                ctx,
                instantiated_structs,
                instantiated_struct_origins,
                instantiated_enums,
                instantiated_enum_origins,
                *inner,
                bump,
            )),
            span,
        ),
        HirTypeKind::AnonStruct { fields } => {
            let new_fields: Vec<HirField<'a, 'bump>> = fields
                .iter()
                .map(|f| HirField {
                    field_type: instantiate_type_recursively_ctx(
                        ctx,
                        instantiated_structs,
                        instantiated_struct_origins,
                        instantiated_enums,
                        instantiated_enum_origins,
                        f.field_type,
                        bump,
                    ),
                    ..*f
                })
                .collect();
            canonicalize_anon_type(
                ctx,
                HirType::anon_struct(bump.alloc_slice(&new_fields), span),
                bump,
            )
        }
        HirTypeKind::AnonEnum { variants } => {
            let new_variants: Vec<HirEnumVariant<'a, 'bump>> = variants
                .iter()
                .map(|v| {
                    let new_fields: Vec<HirField<'a, 'bump>> = v
                        .fields
                        .iter()
                        .map(|f| HirField {
                            field_type: instantiate_type_recursively_ctx(
                                ctx,
                                instantiated_structs,
                                instantiated_struct_origins,
                                instantiated_enums,
                                instantiated_enum_origins,
                                f.field_type,
                                bump,
                            ),
                            ..*f
                        })
                        .collect();
                    HirEnumVariant {
                        name: v.name,
                        fields: bump.alloc_slice(&new_fields),
                        span: v.span,
                    }
                })
                .collect();
            canonicalize_anon_type(
                ctx,
                HirType::anon_enum(bump.alloc_slice(&new_variants), span),
                bump,
            )
        }

        HirTypeKind::Tuple(hir_types) => {
            let types: Vec<HirType<'a, 'bump>> = hir_types
                .iter()
                .map(|inner| {
                    instantiate_type_recursively_ctx(
                        ctx,
                        instantiated_structs,
                        instantiated_struct_origins,
                        instantiated_enums,
                        instantiated_enum_origins,
                        *inner,
                        bump,
                    )
                })
                .collect::<Vec<_>>();
            HirType::tuple(bump.alloc_slice(types.as_slice()), span)
        }
        _ => ty,
    }
}
