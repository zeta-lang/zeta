use crate::midend::copy_analysis::drop_emitter::{
    AllocatorResolver, DropEmitter, find_allocator_field,
};
use crate::midend::ir::block_data::CurrentBlockData;
use crate::midend::ir::mir_lowering::const_table::ConstTable;
use ir::hir::{
    self, DropKind, HirEnum, HirStruct, HirType, HirTypeKind, ProvenanceAnnotation, StrId,
};
use ir::hir_utils::type_suffix_with_pool;
use ir::ir_conversion::lower_type_hir;
use ir::ir_hasher::{FxHashMap, HashMap};
use ir::registry::global_registry::GlobalRegistry;
use ir::span::SourceSpan;
use ir::ssa_ir::{
    AllocatorKind, BasicBlock, BlockId, Function, Instruction, Operand, SsaType, Value,
};
use smallvec::SmallVec;
use std::sync::{Arc, PoisonError, RwLock};
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::intern_fmt;
use zetaruntime::string_pool::StringPool;

struct GlueAllocatorResolver;

impl AllocatorResolver for GlueAllocatorResolver {
    fn resolve_root(&mut self, root: &hir::ProvenanceRoot) -> Value {
        match root {
            hir::ProvenanceRoot::ThisRoot => Value(0),
            hir::ProvenanceRoot::Var(name) => {
                panic!("[resolve_allocator_value] allocator root {name} is not reachable in glue")
            }
            hir::ProvenanceRoot::Global { .. } => {
                unimplemented!("global-rooted allocator provenance in drop glue")
            }
            hir::ProvenanceRoot::ImplicitParam(_) => {
                unreachable!("resolved before MIR")
            }
            hir::ProvenanceRoot::Static => {
                unreachable!("No allocator.")
            }
        }
    }
}

/// Whole-program registry of which structs need drop glue and what each glue function is called
pub struct DropGlueRegistry {
    is_droppable: HashMap<StrId, bool>,
    glue_names: HashMap<StrId, StrId>,
    has_own_drop: HashMap<StrId, bool>,
}

impl DropGlueRegistry {
    pub fn new<'a, 'bump>(registry: GlobalRegistry<'a, 'bump>, context: Arc<StringPool>) -> Self {
        let bare_drop = StrId::from_static("Drop");
        let known_drop = registry.known_type_named(&context, "Drop");

        let struct_names: Vec<StrId> = {
            let structs = registry
                .structs
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            structs
                .iter()
                .filter(|(_, hir_struct)| hir_struct.generics.is_none())
                .map(|(&name, _)| name)
                .collect()
        };

        let mut is_droppable: HashMap<StrId, bool> = HashMap::default();

        let implements_drop = |name: StrId| -> bool {
            registry
                .struct_interfaces
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&name)
                .map(|ifaces| {
                    ifaces.contains(&bare_drop) || known_drop.is_some_and(|k| ifaces.contains(&k))
                })
                .unwrap_or(false)
        };

        let mut has_own_drop: HashMap<StrId, bool> = HashMap::default();

        for &name in &struct_names {
            is_droppable.insert(name, false);
            has_own_drop.insert(name, implements_drop(name));
        }

        let mut changed = true;
        while changed {
            changed = false;
            for &name in &struct_names {
                let computed = if implements_drop(name) {
                    true
                } else {
                    let structs = registry
                        .structs
                        .read()
                        .unwrap_or_else(PoisonError::into_inner);
                    match structs.get(&name) {
                        Some(hir_struct) => hir_struct.fields.iter().any(|f| {
                            Self::type_is_droppable(&f.field_type, &is_droppable, &context)
                        }),
                        None => false,
                    }
                };
                if is_droppable.get(&name).copied() != Some(computed) {
                    is_droppable.insert(name, computed);
                    changed = true;
                }
            }
        }

        let mut glue_names: HashMap<StrId, StrId> = HashMap::default();
        for &name in &struct_names {
            if is_droppable.get(&name).copied().unwrap_or(false) {
                let glue_name = StrId(intern_fmt!(context, "{}_drop_glue", name));
                glue_names.insert(name, glue_name);
            }
        }

        Self {
            is_droppable,
            glue_names,
            has_own_drop,
        }
    }

    pub fn has_own_drop(&self, struct_name: StrId) -> bool {
        self.has_own_drop
            .get(&struct_name)
            .copied()
            .unwrap_or(false)
    }

    fn resolve_struct_key<'a, 'bump>(
        name: StrId,
        ty: &HirType<'a, 'bump>,
        known: &HashMap<StrId, bool>,
        context: &Arc<StringPool>,
    ) -> Option<StrId> {
        if known.contains_key(&name) {
            return Some(name);
        }
        let suffix = type_suffix_with_pool(context.clone(), ty);
        let candidates = [
            format!("{}_{}", name.as_str(), suffix.as_str()),
            suffix.as_str().to_string(),
        ];
        for c in candidates {
            let id = StrId(context.intern(&c));
            if known.contains_key(&id) {
                return Some(id);
            }
        }
        None
    }

    /// Same lookup against a finished registry, for glue construction.
    pub fn resolve_field_struct<'a, 'bump>(
        &self,
        name: StrId,
        ty: &HirType<'a, 'bump>,
        context: &Arc<StringPool>,
    ) -> Option<StrId> {
        Self::resolve_struct_key(name, ty, &self.is_droppable, context)
    }

    fn type_is_droppable<'a, 'bump>(
        ty: &HirType<'a, 'bump>,
        is_droppable: &HashMap<StrId, bool>,
        context: &Arc<StringPool>,
    ) -> bool {
        match ty.kind {
            HirTypeKind::Struct { name, .. } => {
                Self::resolve_struct_key(name, ty, is_droppable, context)
                    .and_then(|k| is_droppable.get(&k).copied())
                    .unwrap_or(false)
            }
            HirTypeKind::Nullable(inner) => Self::type_is_droppable(inner, is_droppable, context),
            HirTypeKind::OwnedPointer { .. } => true,
            _ => false,
        }
    }

    pub fn glue_name_for(&self, struct_name: StrId) -> Option<StrId> {
        self.glue_names.get(&struct_name).copied()
    }

    pub fn is_droppable(&self, struct_name: StrId) -> bool {
        self.is_droppable
            .get(&struct_name)
            .copied()
            .unwrap_or(false)
    }
}

enum FieldDrop<'a, 'bump> {
    Type {
        offset: usize,
        glue: StrId,
    },
    OwnedPointer {
        offset: usize,
        pointee: DropKind<'a, 'bump>,
        pointee_ty: HirType<'a, 'bump>,
        allocator: ProvenanceAnnotation<'bump>,
    },
}

/// Builds SSA `Function` bodies for every droppable struct owned by one module.
pub struct DropGlueBuilder;

impl DropGlueBuilder {
    pub fn build_all<'a, 'bump>(
        glue_registry: &DropGlueRegistry,
        structs: &HashMap<StrId, HirStruct<'a, 'bump>>,
        enums: &HashMap<StrId, HirEnum<'a, 'bump>>,
        struct_mangled_map: &HashMap<StrId, HashMap<StrId, StrId>>,
        struct_field_offsets: &HashMap<StrId, HashMap<StrId, usize>>,
        allocator_kind: &HashMap<StrId, AllocatorKind>,
        context: Arc<StringPool>,
        struct_names_owned_by_this_module: &[StrId],
        instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
        instantiated_struct_methods: Arc<RwLock<FxHashMap<StrId, FxHashMap<StrId, StrId>>>>,
        bump: &'bump GrowableAtomicBump<'bump>,
        constants: &ConstTable<'a, 'bump>,
    ) -> Vec<(StrId, Function)> {
        struct_names_owned_by_this_module
            .iter()
            .filter_map(|&name| {
                Self::build_one(
                    glue_registry,
                    structs,
                    enums,
                    struct_mangled_map,
                    struct_field_offsets,
                    allocator_kind,
                    context.clone(),
                    name,
                    instantiated_functions.clone(),
                    instantiated_struct_methods.clone(),
                    bump,
                    constants,
                )
            })
            .collect()
    }

    fn build_one<'a, 'bump>(
        glue_registry: &DropGlueRegistry,
        structs: &HashMap<StrId, HirStruct<'a, 'bump>>,
        enums: &HashMap<StrId, HirEnum<'a, 'bump>>,
        struct_mangled_map: &HashMap<StrId, HashMap<StrId, StrId>>,
        struct_field_offsets: &HashMap<StrId, HashMap<StrId, usize>>,
        allocator_kind: &HashMap<StrId, AllocatorKind>,
        context: Arc<StringPool>,
        struct_name: StrId,
        instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
        instantiated_struct_methods: Arc<RwLock<FxHashMap<StrId, FxHashMap<StrId, StrId>>>>,
        bump: &'bump GrowableAtomicBump<'bump>,
        constants: &ConstTable<'a, 'bump>,
    ) -> Option<(StrId, Function)> {
        let glue_name = glue_registry.glue_name_for(struct_name)?;

        let hir_struct = structs.get(&struct_name).unwrap_or_else(|| {
            panic!(
                "droppable struct {} missing from module.structs",
                struct_name
            )
        });
        let offsets = struct_field_offsets.get(&struct_name);

        let this_ty = SsaType::Pointer(
            ir::ssa_ir::SsaPointerKind::UnsafeMut,
            Box::new(SsaType::User(struct_name, struct_name, vec![])),
        );
        let this_val = Value(0);
        let this_operand = Operand::Value(this_val);

        let mut func = Function {
            name: glue_name,
            params: SmallVec::new(),
            ret_type: SsaType::Void,
            blocks: SmallVec::new(),
            value_types: HashMap::default(),
            entry: BlockId(0),
            function_metadata: Default::default(),
        };
        func.params.push((this_val, this_ty.clone()));

        let mut value_types = HashMap::default();
        value_types.insert(this_val, this_ty);

        let entry_bb = BlockId(0);
        func.entry = entry_bb;
        func.blocks.push(BasicBlock {
            id: entry_bb,
            instructions: Vec::new(),
        });

        let mut cbd = CurrentBlockData::new(&mut func, entry_bb, 1usize, 1usize, value_types);

        let drop_method_name = StrId::from_static("drop");
        if let Some(mangled_drop) = struct_mangled_map
            .get(&struct_name)
            .and_then(|m| m.get(&drop_method_name))
        {
            cbd.bb().instructions.push(Instruction::Call {
                dest: None,
                func: Operand::FunctionRef(*mangled_drop),
                args: SmallVec::from_slice_copy(&[this_operand.clone()]),
            });
        }

        let mut field_drops: Vec<FieldDrop<'a, 'bump>> = Vec::new();
        for field in hir_struct.fields.iter() {
            if field.manual {
                continue;
            }

            let offset = offsets
                .and_then(|m| m.get(&field.name))
                .copied()
                .unwrap_or_else(|| {
                    panic!(
                        "build_one: missing field offset for {}.{}",
                        struct_name, field.name
                    )
                });

            match &field.field_type.kind {
                HirTypeKind::Struct {
                    name: field_struct_name,
                    ..
                } => {
                    let key = glue_registry
                        .resolve_field_struct(*field_struct_name, &field.field_type, &context)
                        .unwrap_or(*field_struct_name);
                    if let Some(field_glue) = glue_registry.glue_name_for(key) {
                        field_drops.push(FieldDrop::Type {
                            offset,
                            glue: field_glue,
                        });
                    }
                }
                HirTypeKind::OwnedPointer { inner, allocator } => {
                    let resolved: Option<ProvenanceAnnotation<'bump>> =
                        (*allocator).or_else(|| {
                            find_allocator_field(structs, allocator_kind, struct_name)
                                .map(|owner_field| ProvenanceAnnotation {
                                    root: hir::ProvenanceRoot::ThisRoot,
                                    path: bump.alloc_slice(&[hir::ProvenancePathSegment::Field(
                                        owner_field,
                                    )]),
                                })
                                .or_else(|| {
                                    let pointee_name = match inner.kind {
                                        HirTypeKind::Struct { name, .. } => Some(name),
                                        _ => None,
                                    }?;
                                    let alloc_field = find_allocator_field(
                                        structs,
                                        allocator_kind,
                                        pointee_name,
                                    )?;
                                    Some(ProvenanceAnnotation {
                                        root: hir::ProvenanceRoot::ThisRoot,
                                        path: bump.alloc_slice(&[
                                            hir::ProvenancePathSegment::Field(field.name),
                                            hir::ProvenancePathSegment::Deref,
                                            hir::ProvenancePathSegment::Field(alloc_field),
                                        ]),
                                    })
                                })
                        });

                    match resolved {
                        Some(allocator) => field_drops.push(FieldDrop::OwnedPointer {
                            offset,
                            pointee: inner.drop_kind(),
                            pointee_ty: **inner,
                            allocator,
                        }),
                        None => panic!(
                            "build_one: owned-pointer field {}.{} has no allocator, and none could be \
                             inferred from an allocator field on `{}` or on its pointee `{:?}`",
                            struct_name, field.name, struct_name, **inner,
                        ),
                    }
                }
                _ => {}
            }
        }

        let mut emitter = DropEmitter::new(
            &mut cbd,
            context.clone(),
            struct_mangled_map,
            struct_field_offsets,
            structs,
            enums,
            allocator_kind,
            glue_registry,
            instantiated_functions.clone(),
            instantiated_struct_methods.clone(),
            bump,
            constants,
        );
        let mut resolver = GlueAllocatorResolver;

        for drop in field_drops.into_iter().rev() {
            match drop {
                FieldDrop::Type { offset, glue } => {
                    let field_ptr = emitter.current_block_data.fresh_value();
                    emitter.current_block_data.value_types.insert(
                        field_ptr,
                        SsaType::Pointer(
                            ir::ssa_ir::SsaPointerKind::UnsafeMut,
                            Box::new(SsaType::Void),
                        ),
                    );
                    emitter.emit(Instruction::FieldAddr {
                        dest: field_ptr,
                        base: this_operand.clone(),
                        offset,
                    });
                    emitter.emit(Instruction::Call {
                        dest: None,
                        func: Operand::FunctionRef(glue),
                        args: SmallVec::from_slice_copy(&[Operand::Value(field_ptr)]),
                    });
                }
                FieldDrop::OwnedPointer {
                    offset,
                    pointee,
                    pointee_ty,
                    allocator,
                } => {
                    let field_ssa_ty = lower_type_hir(&pointee_ty, enums, structs);
                    let field_addr = emitter.current_block_data.fresh_value();
                    emitter.current_block_data.value_types.insert(
                        field_addr,
                        SsaType::Pointer(
                            ir::ssa_ir::SsaPointerKind::UnsafeMut,
                            Box::new(SsaType::Owned(Box::new(field_ssa_ty.clone()))),
                        ),
                    );
                    emitter.emit(Instruction::FieldAddr {
                        dest: field_addr,
                        base: this_operand.clone(),
                        offset,
                    });

                    let ptr_val = if matches!(pointee_ty.kind, HirTypeKind::Slice(_)) {
                        field_addr
                    } else {
                        let loaded = emitter.current_block_data.fresh_value();
                        emitter.emit(Instruction::Load {
                            dest: loaded,
                            ptr: Operand::Value(field_addr),
                        });
                        emitter
                            .current_block_data
                            .value_types
                            .insert(loaded, SsaType::Owned(Box::new(field_ssa_ty)));
                        loaded
                    };

                    emitter.emit_owned_pointer_drop(
                        None,
                        &pointee,
                        &pointee_ty,
                        &allocator,
                        ptr_val,
                        false,
                        None,
                        &mut resolver,
                        SourceSpan::default(),
                    );
                }
            }
        }

        emitter.emit_owned_chain_field_drops(
            struct_name,
            this_val,
            None,
            None,
            &mut resolver,
            SourceSpan::default(),
        );
        cbd.bb().instructions.push(Instruction::Ret { value: None });
        cbd.finish();

        Some((glue_name, func))
    }
}
