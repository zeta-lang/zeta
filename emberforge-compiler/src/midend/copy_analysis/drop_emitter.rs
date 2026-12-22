use crate::midend::copy_analysis::drop_glue::DropGlueRegistry;
use crate::midend::copy_analysis::drop_tracking::DropMoveState;
use crate::midend::ir::block_data::CurrentBlockData;
use crate::midend::ir::mir_lowering::const_table::ConstTable;
use crate::midend::ir::mir_lowering::lowerer::fun_name;

use codex_dependency_graph::incremental::GraphDb;
use ir::graph_ids::ModuleId;
use ir::hir::{
    self, DropKind, HirEnum, HirExpr, HirStruct, HirType, HirTypeKind, ProvenanceAnnotation, StrId,
};
use ir::hir_utils::type_suffix_with_pool;
use ir::ir_conversion::lower_type_hir;
use ir::ir_hasher::{FxHashMap, HashMap};
use ir::layout::{Layout, TargetInfo, alignof_ssa, layout_of_ssa, round_up_to_align, sizeof_ssa};
use ir::span::SourceSpan;
use ir::ssa_ir::{
    AllocatorKind, BinOp, BlockId, Instruction, IntrinsicOp, Operand, SsaType, Value, cast_kind,
};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::sync::{Arc, RwLock};
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::intern_fmt;
use zetaruntime::string_pool::StringPool;

pub trait AllocatorResolver {
    fn resolve_root(&mut self, root: &hir::ProvenanceRoot) -> Value;
    fn lower_global_ref(&mut self, _module_idx: ModuleId, _name: StrId) -> StrId {
        panic!("lower_global_ref not supported by this allocator resolver");
    }

    fn resolve_const_usize(
        &self,
        expr: &HirExpr<'_, '_>,
        _constants: &ConstTable,
    ) -> Option<usize> {
        match expr {
            HirExpr::Number(n, _) => usize::try_from(*n).ok(),

            _ => None,
        }
    }
}

pub fn const_array_len(
    resolver: &dyn AllocatorResolver,
    len: &HirExpr<'_, '_>,
    constants: &ConstTable,
) -> usize {
    resolver.resolve_const_usize(len, constants).unwrap_or_else(|| {
        panic!(
            "array length must be a compile-time constant (an integer literal or a `const`) until \
             `comptime` is implemented, found `{}`",
            len
        )
    })
}

pub struct FnAllocatorResolver<'r, 'a, 'bump> {
    pub var_map: &'r HashMap<StrId, Value>,
    pub context: Arc<StringPool>,
    pub dep_graph: &'r RefCell<GraphDb<'a, 'bump>>,
}

impl<'r, 'a, 'bump> AllocatorResolver for FnAllocatorResolver<'r, 'a, 'bump> {
    fn resolve_root(&mut self, root: &hir::ProvenanceRoot) -> Value {
        match root {
            hir::ProvenanceRoot::Var(name) => *self.var_map.get(name).unwrap_or_else(|| {
                panic!(
                    "resolve_allocator_value: allocator root `{:?}` not bound",
                    name
                )
            }),
            hir::ProvenanceRoot::ThisRoot => {
                let this_name = StrId::from_static("this");
                *self.var_map.get(&this_name).unwrap_or_else(|| {
                    panic!(
                        "resolve_allocator_value: `this` not bound but allocator root is ThisRoot"
                    )
                })
            }
            hir::ProvenanceRoot::Global { .. } => {
                unreachable!(
                    "Global root is handled directly by DropEmitter::resolve_allocator_value"
                )
            }
            hir::ProvenanceRoot::ImplicitParam(_) => {
                unreachable!("resolved before MIR")
            }
            hir::ProvenanceRoot::Static => {
                unreachable!("No allocator")
            }
        }
    }

    fn resolve_const_usize(&self, expr: &HirExpr<'_, '_>, constants: &ConstTable) -> Option<usize> {
        match expr {
            HirExpr::Number(n, _) => usize::try_from(*n).ok(),
            HirExpr::ModuleAccess(access) => {
                let dep_graph = self.dep_graph.borrow();
                let module_idx = dep_graph.get_graph().resolve_module_path(access.path)?;
                let decl = constants.resolve_bare(module_idx, access.member)?;
                self.resolve_const_usize(&decl.1, constants)
            }
            _ => None,
        }
    }

    fn lower_global_ref(&mut self, module_idx: ModuleId, name: StrId) -> StrId {
        self.dep_graph.borrow().get_graph().mangle_free_function_id(
            module_idx,
            name,
            false,
            &self.context,
        )
    }
}

struct ThisRebased<'r> {
    this_val: Value,
    inner: &'r mut dyn AllocatorResolver,
}

impl<'r> AllocatorResolver for ThisRebased<'r> {
    fn resolve_root(&mut self, root: &hir::ProvenanceRoot) -> Value {
        match root {
            hir::ProvenanceRoot::ThisRoot => self.this_val,
            other => self.inner.resolve_root(other),
        }
    }

    fn lower_global_ref(&mut self, module_idx: ModuleId, name: StrId) -> StrId {
        self.inner.lower_global_ref(module_idx, name)
    }
}

/// A field that owns the head of a singly-linked chain, e.g.
/// `LinkedList.head: ?^Node<T>` where `Node<T>.next: ?^Node<T>`.
#[derive(Clone, Debug)] // Wouldn't want this to be Copy, since it's quite chonky
pub struct OwnedChain<'a, 'bump> {
    pub head_field: StrId,
    pub head_offset: usize,
    pub head_field_ty: HirType<'a, 'bump>,
    pub node_struct: StrId,
    pub node_ty: HirType<'a, 'bump>,
    pub link_field: StrId,
    pub link_offset: usize,
    pub link_field_ty: HirType<'a, 'bump>,
    pub allocator: ChainAlloc<'bump>,
}

#[derive(Clone, Copy, Debug)]
pub enum ChainAlloc<'bump> {
    /// Type carried `?^Node` with a provenance annotation.
    Annotated(ProvenanceAnnotation<'bump>),
    /// No annotation so use the containing struct's allocator field, e.g. `this.<field>`.
    Field(StrId),
}

pub fn owned_link_parts<'a, 'bump>(
    ty: &HirType<'a, 'bump>,
) -> Option<(
    HirType<'a, 'bump>,
    StrId,
    Option<ProvenanceAnnotation<'bump>>,
)> {
    let owned: HirType<'a, 'bump> = match ty.kind {
        HirTypeKind::Nullable(inner) => *inner,
        _ => *ty,
    };
    let HirTypeKind::OwnedPointer { inner, allocator } = owned.kind else {
        return None;
    };
    let HirTypeKind::Struct { name, .. } = inner.kind else {
        return None;
    };
    Some((*inner, name, allocator))
}

/// The single field of `node` that owns another `node` (`next: ?^Node<T>`).
pub fn self_link_of<'a, 'bump>(
    structs: &HashMap<StrId, HirStruct<'a, 'bump>>,
    node: StrId,
) -> Option<(StrId, HirType<'a, 'bump>)> {
    let hir_struct = structs.get(&node)?;
    let mut found: Option<(StrId, HirType<'a, 'bump>)> = None;
    for f in hir_struct.fields.iter() {
        if let Some((_, pointee, _)) = owned_link_parts(&f.field_type) {
            if pointee == node {
                if found.is_some() {
                    return None;
                }
                found = Some((f.name, f.field_type));
            }
        }
    }
    found
}

pub fn find_allocator_field<'a, 'bump>(
    structs: &HashMap<StrId, HirStruct<'a, 'bump>>,
    allocator_kind: &HashMap<StrId, AllocatorKind>,
    struct_name: StrId,
) -> Option<StrId> {
    structs
        .get(&struct_name)?
        .fields
        .iter()
        .find_map(|f| match &f.field_type.kind {
            HirTypeKind::Struct { name, .. } if allocator_kind.contains_key(name) => Some(f.name),
            _ => None,
        })
}

pub fn owned_chains_of<'a, 'bump>(
    structs: &HashMap<StrId, HirStruct<'a, 'bump>>,
    field_offsets: &HashMap<StrId, HashMap<StrId, usize>>,
    allocator_kind: &HashMap<StrId, AllocatorKind>,
    struct_name: StrId,
) -> Vec<OwnedChain<'a, 'bump>> {
    let mut out = Vec::new();
    let Some(hir_struct) = structs.get(&struct_name) else {
        return out;
    };
    let Some(offsets) = field_offsets.get(&struct_name) else {
        return out;
    };
    for f in hir_struct.fields.iter() {
        if f.manual {
            continue;
        }
        let Some((node_ty, node_struct, ann)) = owned_link_parts(&f.field_type) else {
            continue;
        };
        let allocator = match ann {
            Some(a) => ChainAlloc::Annotated(a),
            None => match find_allocator_field(structs, allocator_kind, struct_name) {
                Some(field) => ChainAlloc::Field(field),
                None => continue,
            },
        };
        let Some((link_field, link_field_ty)) = self_link_of(structs, node_struct) else {
            continue;
        };
        let Some(&head_offset) = offsets.get(&f.name) else {
            continue;
        };
        let Some(&link_offset) = field_offsets
            .get(&node_struct)
            .and_then(|o| o.get(&link_field))
        else {
            continue;
        };
        out.push(OwnedChain {
            head_field: f.name,
            head_offset,
            head_field_ty: f.field_type,
            node_struct,
            node_ty,
            link_field,
            link_offset,
            link_field_ty,
            allocator,
        });
    }
    out
}

pub(crate) fn is_struct_owns_chain<'a, 'bump>(
    structs: &HashMap<StrId, HirStruct<'a, 'bump>>,
    field_offsets: &HashMap<StrId, HashMap<StrId, usize>>,
    struct_name: StrId,
) -> bool {
    let Some(hir_struct) = structs.get(&struct_name) else {
        return false;
    };
    let Some(offsets) = field_offsets.get(&struct_name) else {
        return false;
    };
    for f in hir_struct.fields.iter() {
        if f.manual {
            continue;
        }
        let Some((_, node_struct, _)) = owned_link_parts(&f.field_type) else {
            continue;
        };
        let Some((link_field, _)) = self_link_of(structs, node_struct) else {
            continue;
        };
        let Some(_) = offsets.get(&f.name) else {
            continue;
        };
        let Some(_) = field_offsets
            .get(&node_struct)
            .and_then(|o| o.get(&link_field))
        else {
            continue;
        };
        return true;
    }
    false
}

pub struct DropEmitter<'x, 'a, 'bump, 'f> {
    pub current_block_data: &'x mut CurrentBlockData<'f>,
    pub context: Arc<StringPool>,
    pub struct_mangled_map: &'x HashMap<StrId, HashMap<StrId, StrId>>,
    pub struct_field_offsets: &'x HashMap<StrId, HashMap<StrId, usize>>,
    pub structs: &'x HashMap<StrId, HirStruct<'a, 'bump>>,
    pub enums: &'x HashMap<StrId, HirEnum<'a, 'bump>>,
    pub allocator_kind: &'x HashMap<StrId, AllocatorKind>,
    pub glue_registry: &'x DropGlueRegistry,
    pub instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    pub instantiated_struct_methods: Arc<RwLock<FxHashMap<StrId, FxHashMap<StrId, StrId>>>>,
    pub bump: &'bump GrowableAtomicBump<'bump>,
    pub move_prefix: Vec<StrId>,
    pub constants: &'x ConstTable<'a, 'bump>,
}

impl<'x, 'a, 'bump, 'f> DropEmitter<'x, 'a, 'bump, 'f> {
    pub fn new(
        current_block_data: &'x mut CurrentBlockData<'f>,
        context: Arc<StringPool>,
        struct_mangled_map: &'x HashMap<StrId, HashMap<StrId, StrId>>,
        struct_field_offsets: &'x HashMap<StrId, HashMap<StrId, usize>>,
        structs: &'x HashMap<StrId, HirStruct<'a, 'bump>>,
        enums: &'x HashMap<StrId, HirEnum<'a, 'bump>>,
        allocator_kind: &'x HashMap<StrId, AllocatorKind>,
        glue_registry: &'x DropGlueRegistry,
        instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
        instantiated_struct_methods: Arc<RwLock<FxHashMap<StrId, FxHashMap<StrId, StrId>>>>,
        bump: &'bump GrowableAtomicBump<'bump>,
        constants: &'x ConstTable<'a, 'bump>,
    ) -> Self {
        Self {
            current_block_data,
            context,
            struct_mangled_map,
            struct_field_offsets,
            structs,
            enums,
            allocator_kind,
            glue_registry,
            instantiated_functions,
            instantiated_struct_methods,
            bump,
            move_prefix: Vec::default(),
            constants,
        }
    }

    fn emit_struct_drop<R: AllocatorResolver>(
        &mut self,
        struct_name: StrId,
        val: Value,
        owner: Option<StrId>,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        if let (Some(o), Some(ds)) = (owner, drop_state) {
            if ds.has_moved_below(o, &self.move_prefix) {
                self.emit_partial_struct_field_drops(o, struct_name, val, ds, resolver, span);
                self.emit_owned_chain_field_drops(
                    struct_name,
                    val,
                    owner,
                    drop_state,
                    resolver,
                    span,
                );
                return;
            }
        }
        match self.glue_registry.glue_name_for(struct_name) {
            Some(glue) => self.emit(Instruction::Call {
                dest: None,
                func: Operand::FunctionRef(glue),
                args: SmallVec::from_slice_copy(&[Operand::Value(val)]),
            }),
            None => self.emit_owned_chain_field_drops(
                struct_name,
                val,
                owner,
                drop_state,
                resolver,
                span,
            ),
        }
    }

    pub fn emit(&mut self, instruction: Instruction) {
        self.current_block_data.bb().instructions.push(instruction);
    }

    pub fn resolve_allocator_value<R: AllocatorResolver>(
        &mut self,
        allocator: &ProvenanceAnnotation<'bump>,
        resolver: &mut R,
    ) -> Value {
        self.resolve_allocator_value_named(allocator, resolver).0
    }

    fn resolve_allocator_value_named<R: AllocatorResolver>(
        &mut self,
        allocator: &ProvenanceAnnotation<'bump>,
        resolver: &mut R,
    ) -> (Value, Option<StrId>) {
        let mut base = match &allocator.root {
            hir::ProvenanceRoot::Global { module_idx, name } => {
                let mangled = resolver.lower_global_ref(*module_idx, *name);
                let dest = self.current_block_data.fresh_value();
                self.emit(Instruction::Const {
                    dest,
                    ty: SsaType::I64,
                    value: Operand::GlobalRef(mangled),
                });
                self.current_block_data
                    .value_types
                    .insert(dest, SsaType::I64);
                dest
            }
            root => resolver.resolve_root(root),
        };

        let mut known_name: Option<StrId> = None;
        for seg in allocator.path {
            match seg {
                hir::ProvenancePathSegment::Field(field) => {
                    let (addr, _field_ty, name) = self.field_addr_on_value(base, *field);
                    base = addr;
                    known_name = name;
                }
                hir::ProvenancePathSegment::Deref => {
                    let dest = self.current_block_data.fresh_value();
                    self.emit(Instruction::Load {
                        dest,
                        ptr: Operand::Value(base),
                    });
                    let pointee_ty = match self.current_block_data.value_types.get(&base) {
                        Some(SsaType::Pointer(_, inner)) => (**inner).clone(),
                        other => {
                            panic!("[resolve_allocator_value] Deref of non-pointer {:?}", other)
                        }
                    };
                    self.current_block_data.value_types.insert(dest, pointee_ty);
                    base = dest;
                    known_name = None;
                }
            }
        }

        (base, known_name)
    }

    pub fn apply_provenance_path(
        &mut self,
        mut base: Value,
        path: &[hir::ProvenancePathSegment],
    ) -> Value {
        for seg in path {
            match seg {
                hir::ProvenancePathSegment::Field(field) => {
                    let (addr, _field_ty, _known_name) = self.field_addr_on_value(base, *field);
                    base = addr;
                }
                hir::ProvenancePathSegment::Deref => {
                    let dest = self.current_block_data.fresh_value();
                    self.emit(Instruction::Load {
                        dest,
                        ptr: Operand::Value(base),
                    });
                    let pointee_ty = match self.current_block_data.value_types.get(&base) {
                        Some(SsaType::Pointer(_, inner)) => (**inner).clone(),
                        other => panic!("[apply_provenance_path] Deref of non-pointer {:?}", other),
                    };
                    self.current_block_data.value_types.insert(dest, pointee_ty);
                    base = dest;
                }
            }
        }
        base
    }

    pub fn field_addr_on_value(
        &mut self,
        obj_val: Value,
        field: StrId,
    ) -> (Value, SsaType, Option<StrId>) {
        let cls_name = match self.current_block_data.value_types.get(&obj_val) {
            Some(SsaType::User(name, _, _)) => *name,
            Some(SsaType::Pointer(_, inner)) => fun_name(inner),
            Some(SsaType::Owned(inner)) => fun_name(inner),
            other => panic!(
                "[field_addr_on_value] could not determine struct type: {:?}",
                other
            ),
        };

        let offsets = self
            .struct_field_offsets
            .get(&cls_name)
            .unwrap_or_else(|| panic!("Unknown struct {} in provenance path", cls_name));
        let offset = *offsets
            .get(&field)
            .unwrap_or_else(|| panic!("Unknown field {} on struct {}", field, cls_name));

        let hir_field = self
            .structs
            .get(&cls_name)
            .unwrap_or_else(|| {
                panic!(
                    "[field_addr_on_value] struct `{}` not found in DropEmitter's struct map \
                     (looking up field `{}`), even though struct_field_offsets has an entry for \
                     it.",
                    cls_name, field
                )
            })
            .fields
            .iter()
            .find(|f| f.name == field)
            .unwrap_or_else(|| {
                panic!(
                    "[field_addr_on_value] struct `{}` has no field `{}`",
                    cls_name, field
                )
            });

        if let HirTypeKind::Generic(param) = hir_field.field_type.kind {
            panic!(
                "[field_addr_on_value] field `{}` on struct `{}` has unresolved generic type \
                 parameter `{}`.",
                field, cls_name, param
            );
        }

        let known_name = match &hir_field.field_type.kind {
            HirTypeKind::Struct { name, .. }
            | HirTypeKind::Enum { name, .. }
            | HirTypeKind::DynInterface { name, .. } => Some(*name),
            _ => None,
        };

        let field_ty = lower_type_hir(&hir_field.field_type, self.enums, self.structs);

        let addr = self.current_block_data.fresh_value();
        self.emit(Instruction::FieldAddr {
            dest: addr,
            base: Operand::Value(obj_val),
            offset,
        });
        self.current_block_data.value_types.insert(
            addr,
            SsaType::Pointer(
                ir::ssa_ir::SsaPointerKind::UnsafeMut,
                Box::new(field_ty.clone()),
            ),
        );

        (addr, field_ty, known_name)
    }

    pub fn mangled_method_name(&self, struct_name: StrId, method_name: &str) -> StrId {
        let method_id = StrId(self.context.intern(method_name));
        self.struct_mangled_map
            .get(&struct_name)
            .and_then(|m| m.get(&method_id))
            .copied()
            .unwrap_or_else(|| {
                panic!(
                    "mangled_method_name: no mangled entry for `{}::{}`",
                    struct_name, method_name
                )
            })
    }

    pub fn monomorphized_method_name(
        &self,
        struct_name: StrId,
        method_name: &str,
        ty: &HirType,
    ) -> StrId {
        let method_id = StrId(self.context.intern(method_name));

        let from_instantiated = self
            .instantiated_struct_methods
            .read()
            .unwrap()
            .get(&struct_name)
            .and_then(|m| m.get(&method_id))
            .copied();

        let base =
            from_instantiated.unwrap_or_else(|| self.mangled_method_name(struct_name, method_name));

        let suffix = type_suffix_with_pool(self.context.clone(), ty);

        if let Some(&concrete) = self
            .instantiated_functions
            .read()
            .unwrap()
            .get(&(base, suffix))
        {
            return concrete;
        }

        let (base_s, suffix_s) = (base.as_str(), suffix.as_str());
        if base_s.ends_with(suffix_s) {
            return base;
        }
        let final_name = StrId(intern_fmt!(self.context, "{}_{}", base_s, suffix_s));
        final_name
    }

    pub fn struct_name_of_value(&self, v: Value) -> Option<StrId> {
        match self.current_block_data.value_types.get(&v)? {
            SsaType::User(name, _, _) => Some(*name),
            SsaType::Pointer(_, inner) => match inner.as_ref() {
                SsaType::User(name, _, _) => Some(*name),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn emit_owning_free_call(
        &mut self,
        alloc_val: Value,
        alloc_cls_name: StrId,
        pointee_ty: &HirType,
        ptr_val: Value,
    ) {
        let free_fn = self.monomorphized_method_name(alloc_cls_name, "free", pointee_ty);
        self.emit(Instruction::Call {
            dest: None,
            func: Operand::FunctionRef(free_fn),
            args: SmallVec::from_slice_copy(&[Operand::Value(alloc_val), Operand::Value(ptr_val)]),
        });
    }

    pub fn emit_free_raw_call(
        &mut self,
        alloc_val: Value,
        alloc_cls_name: StrId,
        pointee_ty: &HirType,
        ptr_val: Value,
    ) {
        let (data_ptr, size_v, align_v) = if let HirTypeKind::Slice(inner) = pointee_ty.kind {
            let elem_ssa = lower_type_hir(inner, self.enums, self.structs);
            let Layout {
                size: elem_size,
                align: elem_align,
            } = layout_of_ssa(&elem_ssa, TargetInfo { ptr_bytes: 8 })
                .expect("[emit_free_raw_call] layout_of_ssa failed on slice element");

            let data_ptr = self.current_block_data.fresh_value();
            self.emit(Instruction::LoadField {
                dest: data_ptr,
                base: Operand::Value(ptr_val),
                offset: 0,
            });
            self.current_block_data.value_types.insert(
                data_ptr,
                SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(elem_ssa)),
            );

            let cap_v = self.current_block_data.fresh_value();
            self.emit(Instruction::LoadField {
                dest: cap_v,
                base: Operand::Value(ptr_val),
                offset: 16,
            });
            self.current_block_data
                .value_types
                .insert(cap_v, SsaType::Usize);

            let elem_size_v = self.current_block_data.fresh_value();
            self.emit(Instruction::Const {
                dest: elem_size_v,
                ty: SsaType::Usize,
                value: Operand::ConstInt(elem_size as i64),
            });
            self.current_block_data
                .value_types
                .insert(elem_size_v, SsaType::Usize);

            let total_size_v = self.current_block_data.fresh_value();
            self.emit(Instruction::Binary {
                dest: total_size_v,
                op: BinOp::Mul,
                left: Operand::Value(cap_v),
                right: Operand::Value(elem_size_v),
            });
            self.current_block_data
                .value_types
                .insert(total_size_v, SsaType::Usize);

            let align_v = self.current_block_data.fresh_value();
            self.emit(Instruction::Const {
                dest: align_v,
                ty: SsaType::Usize,
                value: Operand::ConstInt(elem_align as i64),
            });
            self.current_block_data
                .value_types
                .insert(align_v, SsaType::Usize);

            (data_ptr, total_size_v, align_v)
        } else {
            let query_ty = lower_type_hir(pointee_ty, self.enums, self.structs);
            let size_v = self.current_block_data.fresh_value();
            self.emit(Instruction::Intrinsic {
                dest: Some(size_v),
                op: IntrinsicOp::SizeOf,
                query_ty: Some(query_ty.clone()),
                args: SmallVec::new(),
            });
            self.current_block_data
                .value_types
                .insert(size_v, SsaType::Usize);

            let align_v = self.current_block_data.fresh_value();
            self.emit(Instruction::Intrinsic {
                dest: Some(align_v),
                op: IntrinsicOp::AlignOf,
                query_ty: Some(query_ty),
                args: SmallVec::new(),
            });
            self.current_block_data
                .value_types
                .insert(align_v, SsaType::Usize);

            (ptr_val, size_v, align_v)
        };

        let free_raw_fn = self.mangled_method_name(alloc_cls_name, "free_raw");
        self.emit(Instruction::Call {
            dest: None,
            func: Operand::FunctionRef(free_raw_fn),
            args: SmallVec::from_slice_copy(&[
                Operand::Value(alloc_val),
                Operand::Value(data_ptr),
                Operand::Value(size_v),
                Operand::Value(align_v),
            ]),
        });
    }

    pub fn emit_owned_pointer_drop_with_known_allocator_ty<R: AllocatorResolver>(
        &mut self,
        owner: Option<StrId>,
        pointee: &DropKind<'a, 'bump>,
        pointee_ty: &HirType<'a, 'bump>,
        allocator: &ProvenanceAnnotation<'bump>,
        known_allocator_field_ty: Option<&HirType<'a, 'bump>>,
        ptr_val: Value,
        track_partial_moves: bool,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        let alloc_val = match (allocator.root, allocator.path, known_allocator_field_ty) {
            (
                hir::ProvenanceRoot::ThisRoot,
                [hir::ProvenancePathSegment::Field(field)],
                Some(field_ty),
            ) => {
                let this_val = resolver.resolve_root(&hir::ProvenanceRoot::ThisRoot);
                self.field_addr_typed(this_val, *field, field_ty).0
            }
            _ => self.resolve_allocator_value(allocator, resolver),
        };
        self.emit_owned_pointer_drop_from_alloc(
            owner,
            pointee,
            pointee_ty,
            allocator,
            alloc_val,
            None,
            ptr_val,
            track_partial_moves,
            drop_state,
            resolver,
            span,
        );
    }

    pub fn emit_owned_pointer_drop<R: AllocatorResolver>(
        &mut self,
        owner: Option<StrId>,
        pointee: &DropKind<'a, 'bump>,
        pointee_ty: &HirType<'a, 'bump>,
        allocator: &ProvenanceAnnotation<'bump>,
        ptr_val: Value,
        track_partial_moves: bool,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        let (alloc_val, known_name) = self.resolve_allocator_value_named(allocator, resolver);
        self.emit_owned_pointer_drop_from_alloc(
            owner,
            pointee,
            pointee_ty,
            allocator,
            alloc_val,
            known_name,
            ptr_val,
            track_partial_moves,
            drop_state,
            resolver,
            span,
        );
    }

    fn emit_owned_pointer_drop_from_alloc<R: AllocatorResolver>(
        &mut self,
        owner: Option<StrId>,
        pointee: &DropKind<'a, 'bump>,
        pointee_ty: &HirType<'a, 'bump>,
        allocator: &ProvenanceAnnotation<'bump>,
        alloc_val: Value,
        known_name: Option<StrId>,
        ptr_val: Value,
        track_partial_moves: bool,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        let alloc_cls_name = known_name
            .or_else(|| self.struct_name_of_value(alloc_val))
            .unwrap_or_else(|| {
                panic!(
                    "emit_owned_pointer_drop: could not determine allocator's struct type \
                 (alloc_val={:?}, resolved SsaType={:?}, allocator={})",
                    alloc_val,
                    self.current_block_data.value_types.get(&alloc_val),
                    allocator,
                )
            });

        let kind = self
            .allocator_kind
            .get(&alloc_cls_name)
            .copied()
            .unwrap_or_else(|| {
                eprintln!(
                    "[alloc-drop] allocator={:?}\n  alloc_val={:?} ty={:?}\n  alloc_cls_name={}",
                    allocator,
                    alloc_val,
                    self.current_block_data.value_types.get(&alloc_val),
                    alloc_cls_name
                );
                unreachable!(
                    "struct `{}` used as an allocator but has no AllocatorKind entry at {span}",
                    alloc_cls_name
                )
            });

        let partial_move = track_partial_moves
            && owner.is_some()
            && drop_state.is_some_and(|ds| ds.has_any_field_moves(owner.unwrap()));

        match pointee {
            DropKind::Array {
                element,
                element_ty,
                len,
            } => {
                self.emit_array_drop(element, element_ty, len, ptr_val, resolver, span);
                self.emit_free_raw_call(alloc_val, alloc_cls_name, pointee_ty, ptr_val);
            }
            DropKind::Nullable {
                inner: n_inner,
                inner_ty: n_ty,
            } => {
                let loaded = self.current_block_data.fresh_value();
                self.emit(Instruction::Load {
                    dest: loaded,
                    ptr: Operand::Value(ptr_val),
                });
                self.current_block_data
                    .value_types
                    .insert(loaded, lower_type_hir(pointee_ty, self.enums, self.structs));
                self.emit_nullable_drop(n_inner, n_ty, loaded, owner, drop_state, resolver, span);
                self.emit_free_raw_call(alloc_val, alloc_cls_name, pointee_ty, ptr_val);
            }
            DropKind::Type(struct_name) => match (kind, partial_move) {
                (AllocatorKind::Owning, false) => {
                    self.emit_owning_free_call(alloc_val, alloc_cls_name, pointee_ty, ptr_val);
                }
                (AllocatorKind::Owning, true) | (AllocatorKind::RawOnly, true) => {
                    if let (Some(o), Some(ds)) = (owner, drop_state) {
                        self.emit_partial_struct_field_drops(
                            o,
                            *struct_name,
                            ptr_val,
                            ds,
                            resolver,
                            span,
                        );
                        self.emit_owned_chain_field_drops(
                            *struct_name,
                            ptr_val,
                            Some(o),
                            Some(ds),
                            resolver,
                            span,
                        );
                    }
                    self.emit_free_raw_call(alloc_val, alloc_cls_name, pointee_ty, ptr_val);
                }
                (AllocatorKind::RawOnly, false) => {
                    if let Some(glue) = self.glue_registry.glue_name_for(*struct_name) {
                        self.emit(Instruction::Call {
                            dest: None,
                            func: Operand::FunctionRef(glue),
                            args: SmallVec::from_slice_copy(&[Operand::Value(ptr_val)]),
                        });
                    }
                    self.emit_free_raw_call(alloc_val, alloc_cls_name, pointee_ty, ptr_val);
                }
            },

            DropKind::Slice {
                element,
                element_ty,
            } => {
                self.emit_slice_loop_drop(element, element_ty, ptr_val, resolver, span);
                self.emit_free_raw_call(alloc_val, alloc_cls_name, pointee_ty, ptr_val);
            }

            DropKind::Undroppable => {
                self.emit_free_raw_call(alloc_val, alloc_cls_name, pointee_ty, ptr_val);
            }

            DropKind::OwnedPointer {
                pointee: inner_pointee,
                pointee_ty: inner_pointee_ty,
                allocator: inner_allocator,
            } => {
                let inner_val = if matches!(inner_pointee_ty.kind, HirTypeKind::Slice(_)) {
                    ptr_val
                } else {
                    let loaded = self.current_block_data.fresh_value();
                    self.emit(Instruction::Load {
                        dest: loaded,
                        ptr: Operand::Value(ptr_val),
                    });
                    self.current_block_data
                        .value_types
                        .insert(loaded, lower_type_hir(pointee_ty, self.enums, self.structs));
                    loaded
                };
                self.emit_owned_pointer_drop(
                    owner,
                    inner_pointee,
                    inner_pointee_ty,
                    inner_allocator,
                    inner_val,
                    false,
                    drop_state,
                    resolver,
                    span,
                );
                self.emit_free_raw_call(alloc_val, alloc_cls_name, pointee_ty, ptr_val);
            }
        }
    }

    fn field_addr_typed(
        &mut self,
        obj_val: Value,
        field: StrId,
        known_field_ty: &HirType<'a, 'bump>,
    ) -> (Value, SsaType) {
        let cls_name = match self.current_block_data.value_types.get(&obj_val) {
            Some(SsaType::User(name, _, _)) => *name,
            Some(SsaType::Pointer(_, inner)) => match inner.as_ref() {
                SsaType::User(name, _, _) => *name,
                other => panic!("[field_addr_typed] pointer to non-User type: {:?}", other),
            },
            other => panic!(
                "[field_addr_typed] could not determine struct type: {:?}",
                other
            ),
        };

        let offsets = self
            .struct_field_offsets
            .get(&cls_name)
            .unwrap_or_else(|| panic!("Unknown struct {} in provenance path", cls_name));
        let offset = *offsets
            .get(&field)
            .unwrap_or_else(|| panic!("Unknown field {} on struct {}", field, cls_name));

        if let HirTypeKind::Generic(param) = known_field_ty.kind {
            panic!(
                "[field_addr_typed] field `{}` on struct `{}` has unresolved generic type \
                 parameter `{}`.",
                field, cls_name, param
            );
        }
        let field_ty = lower_type_hir(known_field_ty, self.enums, self.structs);

        let addr = self.current_block_data.fresh_value();
        self.emit(Instruction::FieldAddr {
            dest: addr,
            base: Operand::Value(obj_val),
            offset,
        });
        self.current_block_data.value_types.insert(
            addr,
            SsaType::Pointer(
                ir::ssa_ir::SsaPointerKind::UnsafeMut,
                Box::new(field_ty.clone()),
            ),
        );

        (addr, field_ty)
    }

    /// Drop a *value* of the given kind (not an address).
    pub fn emit_value_drop<R: AllocatorResolver>(
        &mut self,
        kind: &DropKind<'a, 'bump>,
        val: Value,
        owner: Option<StrId>,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        match kind {
            DropKind::Array {
                element,
                element_ty,
                len,
            } => {
                self.emit_array_drop(element, element_ty, len, val, resolver, span);
            }
            DropKind::Type(struct_name) => {
                self.emit_struct_drop(*struct_name, val, owner, drop_state, resolver, span);
            }
            DropKind::OwnedPointer {
                pointee,
                pointee_ty,
                allocator,
            } => {
                self.emit_owned_pointer_drop(
                    owner, pointee, pointee_ty, allocator, val, true, drop_state, resolver, span,
                );
            }
            DropKind::Slice {
                element,
                element_ty,
            } => {
                self.emit_slice_loop_drop(element, element_ty, val, resolver, span);
            }
            DropKind::Nullable { inner, inner_ty } => {
                self.emit_nullable_drop(inner, inner_ty, val, owner, drop_state, resolver, span);
            }
            DropKind::Undroppable => {}
        }
    }

    fn emit_tagged_nullable_drop<R: AllocatorResolver>(
        &mut self,
        inner: &DropKind<'a, 'bump>,
        inner_ty: &HirType<'a, 'bump>,
        slot: Value,
        owner: Option<StrId>,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        if !inner.is_droppable() {
            return;
        }
        let inner_ssa = lower_type_hir(inner_ty, self.enums, self.structs);
        let payload_align =
            alignof_ssa(&inner_ssa, TargetInfo { ptr_bytes: 8 }).unwrap_or_else(|e| {
                panic!("emit_tagged_nullable_drop: no alignment for payload: {e:?}")
            });
        let payload_offset = round_up_to_align(1, payload_align);

        let tag = self.current_block_data.fresh_value();
        self.emit(Instruction::LoadField {
            dest: tag,
            base: Operand::Value(slot),
            offset: 0,
        });
        self.current_block_data.value_types.insert(tag, SsaType::U8);

        let zero = self.current_block_data.fresh_value();
        self.emit(Instruction::Const {
            dest: zero,
            ty: SsaType::U8,
            value: Operand::ConstInt(0),
        });
        self.current_block_data
            .value_types
            .insert(zero, SsaType::U8);

        let is_null = self.current_block_data.fresh_value();
        self.emit(Instruction::Binary {
            dest: is_null,
            op: BinOp::Eq,
            left: Operand::Value(tag),
            right: Operand::Value(zero),
        });
        self.current_block_data
            .value_types
            .insert(is_null, SsaType::Bool);

        let drop_bb = self.current_block_data.new_block();
        let after_bb = self.current_block_data.new_block();
        self.emit(Instruction::Branch {
            cond: Operand::Value(is_null),
            then_bb: after_bb,
            else_bb: drop_bb,
        });

        self.current_block_data.switch_to(drop_bb);
        let payload_addr = self.current_block_data.fresh_value();
        self.emit(Instruction::FieldAddr {
            dest: payload_addr,
            base: Operand::Value(slot),
            offset: payload_offset,
        });
        self.current_block_data.value_types.insert(
            payload_addr,
            SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(inner_ssa)),
        );
        // the payload is an element at an address, same as a struct field
        self.emit_element_drop_tracked(inner, payload_addr, owner, drop_state, resolver, span);
        self.emit(Instruction::Jump { target: after_bb });
        self.current_block_data.switch_to(after_bb);
    }

    /// `if val != null { drop(inner) }` for a pointer-optimized `?T` value.
    pub fn emit_nullable_drop<R: AllocatorResolver>(
        &mut self,
        inner: &DropKind<'a, 'bump>,
        inner_ty: &HirType<'a, 'bump>,
        val: Value,
        owner: Option<StrId>,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        if !inner.is_droppable() {
            return;
        }
        let Some(ty) = self.current_block_data.value_types.get(&val).cloned() else {
            return;
        };

        // Tag-based nullable: `val` is the slot address, either typed as the
        // nullable itself or as a pointer to it (an element address).
        let is_tagged_slot = match &ty {
            SsaType::Nullable(p) => !p.is_pointer(),
            SsaType::Pointer(_, b) => {
                matches!(b.as_ref(), SsaType::Nullable(p) if !p.is_pointer())
            }
            _ => false,
        };
        if is_tagged_slot {
            self.emit_tagged_nullable_drop(inner, inner_ty, val, owner, drop_state, resolver, span);
            return;
        }

        let Some(pointee) = ty.nullable_pointer_repr().cloned() else {
            return;
        };
        let ptr_ty = SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(pointee));

        let zero = self.current_block_data.fresh_value();
        self.emit(Instruction::Const {
            dest: zero,
            ty: ptr_ty.clone(),
            value: Operand::ConstInt(0),
        });
        self.current_block_data.value_types.insert(zero, ptr_ty);

        let is_null = self.current_block_data.fresh_value();
        self.emit(Instruction::Binary {
            dest: is_null,
            op: BinOp::Eq,
            left: Operand::Value(val),
            right: Operand::Value(zero),
        });
        self.current_block_data
            .value_types
            .insert(is_null, SsaType::Bool);

        let drop_bb = self.current_block_data.new_block();
        let after_bb = self.current_block_data.new_block();
        self.emit(Instruction::Branch {
            cond: Operand::Value(is_null),
            then_bb: after_bb,
            else_bb: drop_bb,
        });

        self.current_block_data.switch_to(drop_bb);
        let inner_ssa = lower_type_hir(inner_ty, self.enums, self.structs);
        let payload = self.current_block_data.fresh_value();
        self.emit(Instruction::Cast {
            dest: payload,
            value: Operand::Value(val),
            kind: cast_kind(&inner_ssa, &inner_ssa, span),
        });
        self.current_block_data
            .value_types
            .insert(payload, inner_ssa);
        self.emit_value_drop(inner, payload, owner, drop_state, resolver, span);
        self.emit(Instruction::Jump { target: after_bb });
        self.current_block_data.switch_to(after_bb);
    }

    pub fn emit_element_drop<R: AllocatorResolver>(
        &mut self,
        kind: &DropKind<'a, 'bump>,
        elem_addr: Value,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        self.emit_element_drop_tracked(kind, elem_addr, None, None, resolver, span);
    }

    /// Drop every element of an inline `[N]T`
    pub fn emit_array_drop<R: AllocatorResolver>(
        &mut self,
        element: &DropKind<'a, 'bump>,
        element_ty: &HirType<'a, 'bump>,
        len: &HirExpr<'a, 'bump>,
        array_addr: Value,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        const UNROLL_MAX: usize = 8;
        let len = const_array_len(&*resolver, len, self.constants);
        if len == 0 || !element.is_droppable() {
            return;
        }

        let elem_ssa = lower_type_hir(element_ty, self.enums, self.structs);
        let elem_size = sizeof_ssa(&elem_ssa, TargetInfo { ptr_bytes: 8 })
            .expect("array element type has no known size");
        let elem_ptr_ty = SsaType::Pointer(
            ir::ssa_ir::SsaPointerKind::UnsafeMut,
            Box::new(elem_ssa.clone()),
        );

        if len <= UNROLL_MAX {
            for i in 0..len {
                let addr = self.current_block_data.fresh_value();
                self.emit(Instruction::FieldAddr {
                    dest: addr,
                    base: Operand::Value(array_addr),
                    offset: i * elem_size,
                });
                self.current_block_data
                    .value_types
                    .insert(addr, elem_ptr_ty.clone());
                self.emit_element_drop(element, addr, resolver, span);
            }
            return;
        }

        let base = self.current_block_data.fresh_value();
        self.emit(Instruction::FieldAddr {
            dest: base,
            base: Operand::Value(array_addr),
            offset: 0,
        });
        self.current_block_data
            .value_types
            .insert(base, elem_ptr_ty);

        let len_v = self.current_block_data.fresh_value();
        self.emit(Instruction::Const {
            dest: len_v,
            ty: SsaType::Usize,
            value: Operand::ConstInt(len as i64),
        });
        self.current_block_data
            .value_types
            .insert(len_v, SsaType::Usize);

        self.emit_elem_loop(element, elem_ssa, base, len_v, resolver, span);
    }

    pub fn emit_elem_loop<R: AllocatorResolver>(
        &mut self,
        element_kind: &DropKind<'a, 'bump>,
        elem_ssa: SsaType,
        data_ptr: Value,
        len_v: Value,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        if !element_kind.is_droppable() {
            return;
        }
        let elem_size = sizeof_ssa(&elem_ssa, TargetInfo { ptr_bytes: 8 })
            .expect("drop loop element type has no known size");
        let elem_ptr_ty =
            SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(elem_ssa));

        let i_init = self.current_block_data.fresh_value();
        self.emit(Instruction::Const {
            dest: i_init,
            ty: SsaType::Usize,
            value: Operand::ConstInt(0),
        });
        self.current_block_data
            .value_types
            .insert(i_init, SsaType::Usize);

        let pre_bb = self.current_block_data.current_block;
        let cond_bb = self.current_block_data.new_block();
        let body_bb = self.current_block_data.new_block();
        let after_bb = self.current_block_data.new_block();
        self.emit(Instruction::Jump { target: cond_bb });

        // header
        self.current_block_data.switch_to(cond_bb);
        let i_phi = self.current_block_data.fresh_value();
        self.current_block_data
            .value_types
            .insert(i_phi, SsaType::Usize);
        let phi_idx = self.current_block_data.bb().instructions.len();
        self.emit(Instruction::Phi {
            dest: i_phi,
            incoming: SmallVec::new(),
        });
        self.contribute_phi_edge(cond_bb, phi_idx, pre_bb, i_init);

        let cond = self.current_block_data.fresh_value();
        self.emit(Instruction::Binary {
            dest: cond,
            op: BinOp::Lt,
            left: Operand::Value(i_phi),
            right: Operand::Value(len_v),
        });
        self.current_block_data
            .value_types
            .insert(cond, SsaType::Bool);
        self.emit(Instruction::Branch {
            cond: Operand::Value(cond),
            then_bb: body_bb,
            else_bb: after_bb,
        });

        // body
        self.current_block_data.switch_to(body_bb);
        let byte_off = self.current_block_data.fresh_value();
        self.emit(Instruction::Binary {
            dest: byte_off,
            op: BinOp::Mul,
            left: Operand::Value(i_phi),
            right: Operand::ConstInt(elem_size as i64),
        });
        self.current_block_data
            .value_types
            .insert(byte_off, SsaType::Usize);

        let elem_addr = self.current_block_data.fresh_value();
        self.emit(Instruction::Binary {
            dest: elem_addr,
            op: BinOp::Add,
            left: Operand::Value(data_ptr),
            right: Operand::Value(byte_off),
        });
        self.current_block_data
            .value_types
            .insert(elem_addr, elem_ptr_ty);

        self.emit_element_drop(element_kind, elem_addr, resolver, span);

        let i_next = self.current_block_data.fresh_value();
        self.emit(Instruction::Binary {
            dest: i_next,
            op: BinOp::Add,
            left: Operand::Value(i_phi),
            right: Operand::ConstInt(1),
        });
        self.current_block_data
            .value_types
            .insert(i_next, SsaType::Usize);

        // the element drop can open new blocks (nullable, chains, nested loops),
        // so the back-edge comes from wherever we ended up, not from body_bb
        let body_tail = self.current_block_data.current_block;
        self.contribute_phi_edge(cond_bb, phi_idx, body_tail, i_next);
        self.emit(Instruction::Jump { target: cond_bb });

        self.current_block_data.switch_to(after_bb);
    }

    pub fn emit_element_drop_tracked<R: AllocatorResolver>(
        &mut self,
        kind: &DropKind<'a, 'bump>,
        elem_addr: Value,
        owner: Option<StrId>,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        match kind {
            DropKind::Array {
                element,
                element_ty,
                len,
            } => {
                debug_assert!(
                    owner
                        .is_none_or(|o| drop_state
                            .is_none_or(|ds| !ds.has_moved_below(o, &self.move_prefix))),
                    "move recorded below an array; index moves aren't tracked"
                );
                self.emit_array_drop(element, element_ty, len, elem_addr, resolver, span);
            }
            DropKind::Nullable { inner, inner_ty } => {
                let Some(SsaType::Pointer(_, loaded_ty)) =
                    self.current_block_data.value_types.get(&elem_addr).cloned()
                else {
                    return;
                };
                let loaded = self.current_block_data.fresh_value();
                self.emit(Instruction::Load {
                    dest: loaded,
                    ptr: Operand::Value(elem_addr),
                });
                self.current_block_data
                    .value_types
                    .insert(loaded, *loaded_ty);
                self.emit_nullable_drop(inner, inner_ty, loaded, owner, drop_state, resolver, span);
            }
            DropKind::Type(s) => {
                self.emit_struct_drop(*s, elem_addr, owner, drop_state, resolver, span)
            }
            DropKind::OwnedPointer {
                pointee,
                pointee_ty,
                allocator,
            } => {
                let ptr_val = if matches!(pointee_ty.kind, HirTypeKind::Slice(_)) {
                    elem_addr
                } else {
                    let pointee_ssa = lower_type_hir(pointee_ty, self.enums, self.structs);
                    let loaded = self.current_block_data.fresh_value();
                    self.emit(Instruction::Load {
                        dest: loaded,
                        ptr: Operand::Value(elem_addr),
                    });
                    self.current_block_data
                        .value_types
                        .insert(loaded, SsaType::Owned(Box::new(pointee_ssa)));
                    loaded
                };
                self.emit_owned_pointer_drop(
                    owner,
                    pointee,
                    pointee_ty,
                    allocator,
                    ptr_val,
                    owner.is_some(),
                    drop_state,
                    resolver,
                    span,
                );
            }
            DropKind::Slice {
                element,
                element_ty,
            } => {
                self.emit_slice_loop_drop(element, element_ty, elem_addr, resolver, span);
            }
            DropKind::Undroppable => {}
        }
    }

    pub fn emit_owned_chain_field_drops<R: AllocatorResolver>(
        &mut self,
        struct_name: StrId,
        base: Value,
        owner: Option<StrId>,
        drop_state: Option<&DropMoveState<'a, 'bump>>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        let structs = self.structs;
        let offsets = self.struct_field_offsets;
        for chain in owned_chains_of(structs, offsets, self.allocator_kind, struct_name) {
            if let (Some(o), Some(ds)) = (owner, drop_state) {
                self.move_prefix.push(chain.head_field);
                let skip = ds.is_path_moved(o, &self.move_prefix)
                    || ds.has_moved_below(o, &self.move_prefix);
                self.move_prefix.pop();
                if skip {
                    continue;
                }
            }
            let mut this_resolver = ThisRebased {
                this_val: base,
                inner: &mut *resolver,
            };
            self.emit_owned_chain_drop(&chain, base, &mut this_resolver, span);
        }
    }

    fn emit_owned_chain_drop<R: AllocatorResolver>(
        &mut self,
        chain: &OwnedChain<'a, 'bump>,
        base: Value,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        let head_ssa = lower_type_hir(&chain.head_field_ty, self.enums, self.structs);
        if head_ssa.is_tagged_nullable() {
            return; // only pointer-optimized nullables or plain owned pointers
        }
        let link_ssa = lower_type_hir(&chain.link_field_ty, self.enums, self.structs);
        let node_ssa = lower_type_hir(&chain.node_ty, self.enums, self.structs);
        let node_ptr_ty =
            SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(node_ssa));

        // every node came from the same allocator.
        let (alloc_val, known_name) = match &chain.allocator {
            ChainAlloc::Annotated(a) => self.resolve_allocator_value_named(a, resolver),
            ChainAlloc::Field(f) => {
                let (addr, _ty, name) = self.field_addr_on_value(base, *f);
                (addr, name)
            }
        };
        let alloc_cls_name = known_name
            .or_else(|| self.struct_name_of_value(alloc_val))
            .unwrap_or_else(|| {
                panic!(
                    "emit_owned_chain_drop: could not determine allocator's struct type \
                     (alloc_val={:?}, resolved SsaType={:?}, allocator={:?})",
                    alloc_val,
                    self.current_block_data.value_types.get(&alloc_val),
                    chain.allocator,
                )
            });

        let head_addr = self.current_block_data.fresh_value();
        self.emit(Instruction::FieldAddr {
            dest: head_addr,
            base: Operand::Value(base),
            offset: chain.head_offset,
        });
        self.current_block_data.value_types.insert(
            head_addr,
            SsaType::Pointer(
                ir::ssa_ir::SsaPointerKind::UnsafeMut,
                Box::new(head_ssa.clone()),
            ),
        );
        let head = self.current_block_data.fresh_value();
        self.emit(Instruction::Load {
            dest: head,
            ptr: Operand::Value(head_addr),
        });
        self.current_block_data
            .value_types
            .insert(head, head_ssa.clone());

        let pre_bb = self.current_block_data.current_block;
        let cond_bb = self.current_block_data.new_block();
        let body_bb = self.current_block_data.new_block();
        let after_bb = self.current_block_data.new_block();
        self.emit(Instruction::Jump { target: cond_bb });

        self.current_block_data.switch_to(cond_bb);
        let cur = self.current_block_data.fresh_value();
        self.current_block_data
            .value_types
            .insert(cur, head_ssa.clone());
        let phi_idx = self.current_block_data.bb().instructions.len();
        self.emit(Instruction::Phi {
            dest: cur,
            incoming: SmallVec::new(),
        });
        self.contribute_phi_edge(cond_bb, phi_idx, pre_bb, head);

        let zero = self.current_block_data.fresh_value();
        self.emit(Instruction::Const {
            dest: zero,
            ty: node_ptr_ty.clone(),
            value: Operand::ConstInt(0),
        });
        self.current_block_data
            .value_types
            .insert(zero, node_ptr_ty.clone());
        let is_null = self.current_block_data.fresh_value();
        self.emit(Instruction::Binary {
            dest: is_null,
            op: BinOp::Eq,
            left: Operand::Value(cur),
            right: Operand::Value(zero),
        });
        self.current_block_data
            .value_types
            .insert(is_null, SsaType::Bool);
        self.emit(Instruction::Branch {
            cond: Operand::Value(is_null),
            then_bb: after_bb,
            else_bb: body_bb,
        });

        self.current_block_data.switch_to(body_bb);
        let node = self.current_block_data.fresh_value();
        self.emit(Instruction::Cast {
            dest: node,
            value: Operand::Value(cur),
            kind: cast_kind(&node_ptr_ty, &node_ptr_ty, span),
        });
        self.current_block_data
            .value_types
            .insert(node, node_ptr_ty.clone());

        // next must be read before the node is freed
        let link_addr = self.current_block_data.fresh_value();
        self.emit(Instruction::FieldAddr {
            dest: link_addr,
            base: Operand::Value(node),
            offset: chain.link_offset,
        });
        self.current_block_data.value_types.insert(
            link_addr,
            SsaType::Pointer(
                ir::ssa_ir::SsaPointerKind::UnsafeMut,
                Box::new(link_ssa.clone()),
            ),
        );
        let next_raw = self.current_block_data.fresh_value();
        self.emit(Instruction::Load {
            dest: next_raw,
            ptr: Operand::Value(link_addr),
        });
        self.current_block_data
            .value_types
            .insert(next_raw, link_ssa.clone());
        let next = if link_ssa != head_ssa {
            let retyped = self.current_block_data.fresh_value();
            self.emit(Instruction::Cast {
                dest: retyped,
                value: Operand::Value(next_raw),
                kind: cast_kind(&head_ssa, &head_ssa, span),
            });
            self.current_block_data
                .value_types
                .insert(retyped, head_ssa.clone());
            retyped
        } else {
            next_raw
        };

        // drop everything in the node except the link (aliases are Undroppable)
        let structs = self.structs;
        let enums = self.enums;
        if let (Some(node_struct), Some(node_offsets)) = (
            structs.get(&chain.node_struct),
            self.struct_field_offsets.get(&chain.node_struct),
        ) {
            let mut node_resolver = ThisRebased {
                this_val: node,
                inner: &mut *resolver,
            };
            let node_default_alloc =
                find_allocator_field(self.structs, self.allocator_kind, chain.node_struct).map(
                    |fld| ProvenanceAnnotation {
                        root: hir::ProvenanceRoot::ThisRoot,
                        path: self
                            .bump
                            .alloc_slice_copy(&[hir::ProvenancePathSegment::Field(fld)]),
                    },
                );
            for f in node_struct.fields.iter() {
                if f.name == chain.link_field {
                    continue;
                }
                let Some(kind) = f.field_type.try_drop_kind_with(node_default_alloc) else {
                    panic!("No resolveable allocator found for {node_default_alloc:?}.")
                };
                if !kind.is_droppable() {
                    continue;
                }
                let Some(&off) = node_offsets.get(&f.name) else {
                    continue;
                };
                let fty = lower_type_hir(&f.field_type, enums, structs);
                let faddr = self.current_block_data.fresh_value();
                self.emit(Instruction::FieldAddr {
                    dest: faddr,
                    base: Operand::Value(node),
                    offset: off,
                });
                self.current_block_data.value_types.insert(
                    faddr,
                    SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(fty)),
                );
                self.emit_element_drop(&kind, faddr, &mut node_resolver, span);
            }
        }

        self.emit_free_raw_call(alloc_val, alloc_cls_name, &chain.node_ty, node);

        let body_tail = self.current_block_data.current_block;
        self.contribute_phi_edge(cond_bb, phi_idx, body_tail, next);
        self.emit(Instruction::Jump { target: cond_bb });

        self.current_block_data.switch_to(after_bb);
    }

    pub fn contribute_phi_edge(
        &mut self,
        block_id: BlockId,
        phi_idx: usize,
        from_bb: BlockId,
        val: Value,
    ) {
        let block = self
            .current_block_data
            .func
            .blocks
            .iter_mut()
            .find(|b| b.id == block_id)
            .expect("phi block missing");
        if let Instruction::Phi { incoming, .. } = &mut block.instructions[phi_idx] {
            incoming.push((from_bb, val));
        }
    }

    pub fn emit_slice_loop_drop<R: AllocatorResolver>(
        &mut self,
        element_kind: &DropKind<'a, 'bump>,
        element_ty: &HirType<'a, 'bump>,
        fat_ptr_addr: Value,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        if !element_kind.is_droppable() {
            return;
        }
        let elem_ssa = lower_type_hir(element_ty, self.enums, self.structs);

        let data_ptr = self.current_block_data.fresh_value();
        self.emit(Instruction::LoadField {
            dest: data_ptr,
            base: Operand::Value(fat_ptr_addr),
            offset: 0,
        });
        self.current_block_data.value_types.insert(
            data_ptr,
            SsaType::Pointer(
                ir::ssa_ir::SsaPointerKind::UnsafeMut,
                Box::new(elem_ssa.clone()),
            ),
        );

        let len_v = self.current_block_data.fresh_value();
        self.emit(Instruction::LoadField {
            dest: len_v,
            base: Operand::Value(fat_ptr_addr),
            offset: 8,
        });
        self.current_block_data
            .value_types
            .insert(len_v, SsaType::Usize);

        self.emit_elem_loop(element_kind, elem_ssa, data_ptr, len_v, resolver, span);
    }

    fn field_default_alloc(
        &self,
        struct_name: StrId,
        field: &hir::HirField<'a, 'bump>,
    ) -> Option<ProvenanceAnnotation<'bump>> {
        let (owned, nullable) = match field.field_type.kind {
            HirTypeKind::Nullable(i) => (*i, true),
            _ => (field.field_type, false),
        };
        let HirTypeKind::OwnedPointer { inner, .. } = owned.kind else {
            return None;
        };
        if let Some(af) = find_allocator_field(self.structs, self.allocator_kind, struct_name) {
            return Some(ProvenanceAnnotation {
                root: hir::ProvenanceRoot::ThisRoot,
                path: self
                    .bump
                    .alloc_slice_copy(&[hir::ProvenancePathSegment::Field(af)]),
            });
        }
        if nullable {
            return None; // the Deref hop below can't walk a nullable slot
        }
        let HirTypeKind::Struct { name, .. } = inner.kind else {
            return None;
        };
        let af = find_allocator_field(self.structs, self.allocator_kind, name)?;
        Some(ProvenanceAnnotation {
            root: hir::ProvenanceRoot::ThisRoot,
            path: self.bump.alloc_slice_copy(&[
                hir::ProvenancePathSegment::Field(field.name),
                hir::ProvenancePathSegment::Deref,
                hir::ProvenancePathSegment::Field(af),
            ]),
        })
    }

    pub fn emit_partial_struct_field_drops<R: AllocatorResolver>(
        &mut self,
        owner: StrId,
        struct_name: StrId,
        base: Value,
        drop_state: &DropMoveState<'a, 'bump>,
        resolver: &mut R,
        span: SourceSpan<'a>,
    ) {
        let structs = self.structs;
        let offsets_map = self.struct_field_offsets;
        let Some(hir_struct) = structs.get(&struct_name) else {
            return;
        };
        let Some(offsets) = offsets_map.get(&struct_name) else {
            return;
        };
        let chain_heads: Vec<StrId> =
            owned_chains_of(structs, offsets_map, self.allocator_kind, struct_name)
                .into_iter()
                .map(|c| c.head_field)
                .collect();

        for field in hir_struct.fields.iter().rev() {
            if field.manual || chain_heads.contains(&field.name) {
                continue;
            }

            self.move_prefix.push(field.name);
            'field: {
                if drop_state.is_path_moved(owner, &self.move_prefix) {
                    break 'field;
                }
                let partial = drop_state.has_moved_below(owner, &self.move_prefix);

                let default_alloc = self.field_default_alloc(struct_name, field);
                let Some(kind) = field.field_type.try_drop_kind_with(default_alloc) else {
                    panic!("No resolveable allocator found for {default_alloc:?}.")
                };
                if !kind.is_droppable() {
                    break 'field;
                }
                let Some(&offset) = offsets.get(&field.name) else {
                    break 'field;
                };

                let fty = lower_type_hir(&field.field_type, self.enums, self.structs);
                let addr = self.current_block_data.fresh_value();
                self.emit(Instruction::FieldAddr {
                    dest: addr,
                    base: Operand::Value(base),
                    offset,
                });
                self.current_block_data.value_types.insert(
                    addr,
                    SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(fty)),
                );

                let mut r = ThisRebased {
                    this_val: base,
                    inner: &mut *resolver,
                };
                if !partial {
                    self.emit_element_drop(&kind, addr, &mut r, span);
                    break 'field;
                }
                match &kind {
                    DropKind::Type(inner) => {
                        self.emit_partial_struct_field_drops(
                            owner, *inner, addr, drop_state, &mut r, span,
                        );
                        self.emit_owned_chain_field_drops(
                            *inner,
                            addr,
                            Some(owner),
                            Some(drop_state),
                            &mut r,
                            span,
                        );
                    }
                    DropKind::OwnedPointer {
                        pointee,
                        pointee_ty,
                        allocator,
                    } if !matches!(pointee_ty.kind, HirTypeKind::Slice(_)) => {
                        let pssa = lower_type_hir(pointee_ty, self.enums, self.structs);
                        let loaded = self.current_block_data.fresh_value();
                        self.emit(Instruction::Load {
                            dest: loaded,
                            ptr: Operand::Value(addr),
                        });
                        self.current_block_data
                            .value_types
                            .insert(loaded, SsaType::Owned(Box::new(pssa)));
                        self.emit_owned_pointer_drop(
                            Some(owner),
                            pointee,
                            pointee_ty,
                            allocator,
                            loaded,
                            true,
                            Some(drop_state),
                            &mut r,
                            span,
                        );
                    }
                    _ => {}
                }
            }
            self.move_prefix.pop();
        }
    }
}
