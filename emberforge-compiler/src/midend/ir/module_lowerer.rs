use crate::midend::copy_analysis::drop_glue::{DropGlueBuilder, DropGlueRegistry};
use crate::midend::ir::mir_lowering::FunctionLowerer;
use crate::midend::ir::mir_lowering::const_table::ConstTable;
use crate::midend::ir::mir_lowering::interfaces::{IfaceInfo, IfaceMethod};
use crate::midend::ir::mir_lowering::lowerer::CalleeSig;

use codex_dependency_graph::incremental::GraphDb;
use ir::graph_ids::ModuleId;
use ir::hir::{
    Hir, HirEnum, HirExpr, HirFunc, HirInterface, HirModule, HirParam, HirStmt, HirStruct, HirType,
    HirTypeKind, Operator, StrId, ThisPassingKind,
};
use ir::hir_utils::hir_contains_this;
use ir::ir_conversion::lower_type_hir;
use ir::ir_hasher::{FxHashMap, HashMap, HashSet};
use ir::registry::global_registry::{
    GlobalRegistry, StaticDef, StaticInit, StaticRelocation, static_flag_name,
};
use ir::span::SourceSpan;
use ir::ssa_ir::{AllocatorKind, Function, Module, SsaPointerKind, SsaType};
use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::{Arc, RwLock};
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::intern_fmt;
use zetaruntime::string_pool::StringPool;

pub struct MirModuleLowerer<'a, 'cx, 'r, 'bump, 'g>
where
    'bump: 'a,
    'bump: 'cx,
    'cx: 'a,
    'r: 'a,
{
    pub module: Module<'a, 'bump>,

    ifaces: HashMap<StrId, IfaceInfo>,
    /// Default bodies instantiated per implementer, still to be lowered.
    iface_defaults: Vec<(ModuleId, HirFunc<'a, 'bump>)>,

    struct_mangled_map: HashMap<StrId, HashMap<StrId, StrId>>,
    struct_field_offsets: HashMap<StrId, HashMap<StrId, usize>>,

    phantom_data: PhantomData<&'cx ()>,

    context: Arc<StringPool>,
    extern_c_names: Rc<HashSet<StrId>>,
    enums: HashMap<StrId, HirEnum<'a, 'bump>>,

    enum_variant_tags: HashMap<StrId, HashMap<StrId, usize>>,
    struct_interfaces: HashMap<StrId, Vec<StrId>>,
    pub dep_graph: &'a RefCell<GraphDb<'a, 'bump>>,
    pub module_idx: ModuleId,
    g_phantom_data: PhantomData<&'g ()>,
    glue_registry: DropGlueRegistry,
    allocator_kind: HashMap<StrId, AllocatorKind>,
    bump: &'bump GrowableAtomicBump<'bump>,
    module_import_aliases: HashMap<ModuleId, HashMap<StrId, ModuleId>>,
    module_named_imports: HashMap<ModuleId, HashMap<StrId, ModuleId>>,
    instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    instantiated_struct_methods: Arc<RwLock<FxHashMap<StrId, FxHashMap<StrId, StrId>>>>,
    registry: GlobalRegistry<'r, 'bump>,
    dynamic_static_inits: Vec<(StrId, HirExpr<'a, 'bump>)>,
    func_sigs: HashMap<StrId, CalleeSig<'a, 'bump>>,
    constants: ConstTable<'a, 'bump>,
}

impl<'a, 'cx, 'r, 'bump, 'g> MirModuleLowerer<'a, 'cx, 'r, 'bump, 'g>
where
    'a: 'bump,
    'bump: 'cx,
    'cx: 'a,
    'r: 'a,
{
    pub fn new(
        context: Arc<StringPool>,
        extern_c_names: Rc<HashSet<StrId>>,
        dep_graph: &'a RefCell<GraphDb<'a, 'bump>>,
        glue_registry: DropGlueRegistry,
        instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
        instantiated_struct_methods: Arc<RwLock<FxHashMap<StrId, FxHashMap<StrId, StrId>>>>,
        registry: GlobalRegistry<'r, 'bump>,
        bump: &'bump GrowableAtomicBump<'bump>,
    ) -> Self {
        let mut enum_variant_tags: HashMap<StrId, HashMap<StrId, usize>> = HashMap::default();

        let nullable_enum_name = StrId::from_static("__nullable");
        let mut nullable_tags = HashMap::default();
        nullable_tags.insert(StrId::from_static("null"), 0usize);
        nullable_tags.insert(StrId::from_static("some"), 1usize);
        enum_variant_tags.insert(nullable_enum_name, nullable_tags);

        let throws_enum_name = StrId::from_static("__throws");
        let mut throws_tags = HashMap::default();
        throws_tags.insert(StrId::from_static("__success"), 0usize);
        enum_variant_tags.insert(throws_enum_name, throws_tags);

        Self {
            module: Module::new(),
            ifaces: HashMap::default(),
            iface_defaults: Vec::new(),
            struct_mangled_map: HashMap::default(),
            struct_field_offsets: HashMap::default(),
            module_import_aliases: HashMap::default(),
            module_named_imports: HashMap::default(),
            constants: ConstTable::new(),
            enum_variant_tags,
            struct_interfaces: HashMap::default(),
            enums: HashMap::default(),
            phantom_data: PhantomData,
            context,
            extern_c_names,

            dep_graph,
            module_idx: ModuleId(0), // sentinel until overwritten
            g_phantom_data: PhantomData,
            allocator_kind: HashMap::default(),
            glue_registry,
            bump,
            instantiated_functions,
            instantiated_struct_methods,
            registry,
            dynamic_static_inits: Vec::new(),
            func_sigs: HashMap::default(),
        }
    }

    fn register_sig(&mut self, f: &HirFunc<'a, 'bump>) {
        self.func_sigs.insert(f.name, CalleeSig::from_hir(f));
    }

    fn register_enum(&mut self, hir_enum: &ir::hir::HirEnum<'a, 'bump>) {
        if self.enums.contains_key(&hir_enum.name) {
            return;
        }

        self.enums.insert(hir_enum.name, *hir_enum);
        self.module.enums.insert(hir_enum.name, hir_enum.clone());
        let mut tags = HashMap::default();
        for (i, variant) in hir_enum.variants.iter().enumerate() {
            tags.insert(variant.name, i);
        }
        self.enum_variant_tags.insert(hir_enum.name, tags);
    }

    pub fn lower_all_modules(
        mut self,
        hir_modules: &HashMap<ModuleId, HirModule<'a, 'bump>>,
        compilation_order: &[ModuleId],
    ) -> Module<'a, 'bump> {
        for hir_module in hir_modules.values() {
            for item in hir_module.items {
                if let Hir::Enum(hir_enum) = item {
                    self.register_enum(*hir_enum);
                }
            }
        }

        for &idx in compilation_order {
            for item in hir_modules[&idx].items {
                match item {
                    Hir::Interface(iface) => {
                        self.module.interfaces.insert(iface.name, (*iface).clone());
                    }
                    Hir::Impl(impl_block) => {
                        if let Some(iface) = impl_block.interface {
                            self.struct_interfaces
                                .entry(impl_block.target)
                                .or_insert_with(Vec::new)
                                .push(iface);
                        }
                    }
                    _ => {}
                }
            }
        }

        self.compute_allocator_kinds();

        for &idx in compilation_order {
            for item in hir_modules[&idx].items {
                if let Hir::Struct(s) = item {
                    self.register_struct(*s);
                }
            }
        }
        for &idx in compilation_order {
            for item in hir_modules[&idx].items {
                if let Hir::Struct(s) = item {
                    if s.generics.is_none() && !self.struct_field_offsets.contains_key(&s.name) {
                        self.compute_field_offsets(s);
                    }
                }
            }
        }

        for &idx in compilation_order {
            for item in hir_modules[&idx].items {
                if let Hir::Interface(iface) = item {
                    self.lower_interface(*iface);
                }
            }
        }

        for &idx in compilation_order {
            let mut aliases = HashMap::default();
            let mut named = HashMap::default();
            let mut const_named = HashMap::default();
            for import_path in hir_modules[&idx].imports {
                let dg = self.dep_graph.borrow();
                let g = dg.get_graph();
                let Some(target_idx) = g.resolve_module_path(import_path.path) else {
                    continue;
                };
                match import_path.member {
                    None => {
                        if let Some(&last) = import_path.path.last() {
                            aliases.insert(last, target_idx);
                        }
                    }
                    Some(member) => {
                        named.insert(member, target_idx);
                        const_named.insert(
                            member,
                            g.canonical_member_module(target_idx, member)
                                .unwrap_or(target_idx),
                        );
                    }
                }
            }
            self.constants
                .set_imports(idx, aliases.clone(), const_named);
            self.module_import_aliases.insert(idx, aliases);
            self.module_named_imports.insert(idx, named);
        }

        let mut ambiguous: HashSet<(StrId, StrId)> = HashSet::default();

        for &idx in compilation_order {
            for item in hir_modules[&idx].items {
                match item {
                    Hir::Func(func) => match func.impl_target {
                        Some(struct_name) => {
                            if func.generics.is_none() {
                                let map = self
                                    .struct_mangled_map
                                    .entry(struct_name)
                                    .or_insert_with(|| HashMap::default());
                                map.insert(func.name, func.name); // exact lookup always works
                                match map.get(&func.unmangled_name).copied() {
                                    Some(prev) if prev != func.name => {
                                        ambiguous.insert((struct_name, func.unmangled_name));
                                    }
                                    _ => {
                                        map.insert(func.unmangled_name, func.name);
                                    }
                                }
                                self.register_method_signature(func);
                            }
                        }
                        None => {
                            if func.generics.is_none() {
                                let f = Function::from_signature(
                                    func,
                                    &self.module.structs,
                                    &self.module.enums,
                                    &self.module.interfaces,
                                    &self.context,
                                );
                                self.module.functions.insert(f.name, f);
                                self.register_sig(func);

                                // Closure fns are callable through their env: `env.__call(args)`.
                                if let Some(env) = Self::closure_env_of(func) {
                                    let call = StrId::from_static("__call");
                                    self.struct_mangled_map
                                        .entry(env)
                                        .or_insert_with(|| HashMap::default())
                                        .insert(call, func.name);
                                }
                            }
                        }
                    },
                    Hir::Impl(impl_block) => {
                        if let Some(methods) = impl_block.methods {
                            for method in methods {
                                if method.generics.is_none() && impl_block.generics.is_none() {
                                    let map = self
                                        .struct_mangled_map
                                        .entry(impl_block.target)
                                        .or_insert_with(|| HashMap::default());
                                    map.insert(method.unmangled_name, method.name);
                                    self.register_method_signature(method);
                                }
                            }
                        }
                    }
                    Hir::Const(c) => self.constants.insert(idx, c.name, c.value.clone()),
                    _ => {}
                }
            }
        }

        for &idx in compilation_order {
            for item in hir_modules[&idx].items {
                if let Hir::Stmt(HirStmt::Let {
                    name,
                    ty,
                    value,
                    is_static: true,
                    span,
                    ..
                }) = item
                {
                    self.register_static_def(idx, *name, ty, value, *span);
                }
            }
        }

        self.instantiate_default_methods(hir_modules, compilation_order);

        let owned_structs: Vec<StrId> = {
            let mut seen: HashSet<StrId> = HashSet::default();
            compilation_order
                .iter()
                .flat_map(|&idx| {
                    hir_modules[&idx]
                        .items
                        .iter()
                        .filter_map(|item| match item {
                            Hir::Struct(s) => Some(s.name),
                            _ => None,
                        })
                })
                .filter(|name| seen.insert(*name))
                .collect()
        };

        for (name, func) in DropGlueBuilder::build_all(
            &self.glue_registry,
            &self.module.structs,
            &self.module.enums,
            &self.struct_mangled_map,
            &self.struct_field_offsets,
            &self.allocator_kind,
            self.context.clone(),
            &owned_structs,
            self.instantiated_functions.clone(),
            self.instantiated_struct_methods.clone(),
            &self.bump,
            &self.constants,
        ) {
            self.module.functions.insert(name, func);
        }

        for &idx in compilation_order {
            self.module_idx = idx;
            for item in hir_modules[&idx].items {
                match item {
                    Hir::Func(func) => {
                        if func.generics.is_none() {
                            self.lower_function_body(func);
                        }
                    }
                    Hir::Impl(impl_block) => {
                        if impl_block.generics.is_none() {
                            if let Some(methods) = impl_block.methods {
                                for method in methods {
                                    if method.generics.is_none() {
                                        self.lower_function_body(method);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        for (idx, func) in std::mem::take(&mut self.iface_defaults) {
            self.module_idx = idx;
            self.lower_function_body(&func);
        }

        for (s, m) in &ambiguous {
            if let Some(map) = self.struct_mangled_map.get_mut(s) {
                map.remove(m);
            }
        }

        self.module
    }

    fn compute_allocator_kinds(&mut self) {
        let bare_allocator = StrId::from_static("Allocator");
        let bare_raw_allocator = StrId::from_static("RawAllocator");
        let known_allocator = self.registry.known_type_named(&self.context, "Allocator");
        let known_raw_allocator = self
            .registry
            .known_type_named(&self.context, "RawAllocator");

        for (&struct_name, ifaces) in self.struct_interfaces.iter() {
            let is_owning = ifaces.contains(&bare_allocator)
                || known_allocator.is_some_and(|k| ifaces.contains(&k));
            let is_raw = ifaces.contains(&bare_raw_allocator)
                || known_raw_allocator.is_some_and(|k| ifaces.contains(&k));
            if is_owning {
                self.allocator_kind
                    .insert(struct_name, AllocatorKind::Owning);
            } else if is_raw {
                self.allocator_kind
                    .insert(struct_name, AllocatorKind::RawOnly);
            }
        }
    }

    fn register_method_signature(&mut self, hir_method: &HirFunc<'a, 'bump>) {
        self.register_sig(hir_method);
        let func = Function::from_signature(
            hir_method,
            &self.module.structs,
            &self.module.enums,
            &self.module.interfaces,
            &self.context,
        );
        self.module.functions.insert(func.name, func);
    }

    fn register_struct(&mut self, hir_struct: &HirStruct<'a, 'bump>) {
        if hir_struct.generics.is_some() {
            return;
        }

        if self.module.structs.contains_key(&hir_struct.name) {
            return;
        }

        self.struct_mangled_map
            .entry(hir_struct.name)
            .or_insert_with(|| HashMap::default());

        self.module
            .structs
            .insert(hir_struct.name, hir_struct.clone());
    }

    fn lower_iface_ty(&self, t: &HirType<'a, 'bump>) -> SsaType {
        if hir_contains_this(t) {
            SsaType::Dyn // implementer-specific; erased in the vtable signature
        } else {
            lower_type_hir(t, &self.enums, &self.module.structs)
        }
    }

    fn lower_interface(&mut self, hir_iface: &HirInterface<'a, 'bump>) {
        let mut methods = Vec::new();

        for m in hir_iface.methods.unwrap_or(&[]).iter() {
            if m.generics.is_some() {
                continue;
            }

            let mut params = Vec::new();
            let mut has_this = false;
            let mut not_dispatchable = None;
            for p in m.params.unwrap_or_default().iter() {
                match p {
                    HirParam::Normal { param_type, .. } => {
                        if hir_contains_this(param_type) {
                            not_dispatchable = Some("a parameter mentions `This`");
                        }
                        params.push(self.lower_iface_ty(param_type));
                    }
                    HirParam::This { kind, .. } => {
                        has_this = true;
                        if matches!(kind, ThisPassingKind::Move | ThisPassingKind::MoveMut) {
                            not_dispatchable =
                                Some("it takes `this` by value, and interface values only borrow");
                        }
                    }
                }
            }
            if m.return_type.as_ref().is_some_and(|t| hir_contains_this(t)) {
                not_dispatchable = Some("it returns `This`");
            }
            if !has_this {
                not_dispatchable = Some("it has no `this` parameter");
            }

            let ret = m
                .return_type
                .as_ref()
                .map(|t| self.lower_iface_ty(t))
                .unwrap_or(SsaType::Void);

            self.register_sig(m);
            methods.push(IfaceMethod {
                name: m.name,
                unmangled_name: m.unmangled_name,
                params,
                ret,
                not_dispatchable,
            });
        }

        self.ifaces.insert(hir_iface.name, IfaceInfo { methods });
    }

    /// Give every implementer its own copy of each default method it doesn't
    /// override, with `this` typed as the implementer. The copy is then an
    /// ordinary method: callable directly and usable as a vtable entry.
    fn instantiate_default_methods(
        &mut self,
        hir_modules: &HashMap<ModuleId, HirModule<'a, 'bump>>,
        compilation_order: &[ModuleId],
    ) {
        for &idx in compilation_order {
            for item in hir_modules[&idx].items {
                let Hir::Interface(iface) = item else {
                    continue;
                };
                let implementers: Vec<StrId> = self
                    .struct_interfaces
                    .iter()
                    .filter(|(_, list)| list.contains(&iface.name))
                    .map(|(target, _)| *target)
                    .collect();

                for m in iface.methods.unwrap_or(&[]).iter() {
                    if m.generics.is_some() || m.body.is_none() {
                        continue;
                    }
                    for &target in &implementers {
                        let overridden = self
                            .struct_mangled_map
                            .get(&target)
                            .is_some_and(|map| map.contains_key(&m.unmangled_name));
                        if overridden {
                            continue;
                        }
                        // Only concrete structs for now. Upcasting anything else
                        // that relies on a default reports the missing method.
                        let Some(this_ty) = self.concrete_struct_type(target) else {
                            continue;
                        };

                        let mut copy: HirFunc<'a, 'bump> = *m;
                        copy.name = StrId(intern_fmt!(
                            self.context,
                            "{}_{}__default",
                            target,
                            m.unmangled_name
                        ));

                        let mut function = Function::from_signature(
                            m,
                            &self.module.structs,
                            &self.module.enums,
                            &self.module.interfaces,
                            &self.context,
                        );
                        function.name = copy.name;
                        for (hir_param, (_, ty)) in m
                            .params
                            .unwrap_or_default()
                            .iter()
                            .zip(function.params.iter_mut())
                        {
                            if let HirParam::This { kind, .. } = hir_param {
                                *ty = match kind {
                                    ThisPassingKind::Move | ThisPassingKind::MoveMut => {
                                        this_ty.clone()
                                    }
                                    _ => SsaType::Pointer(
                                        SsaPointerKind::UnsafeMut,
                                        Box::new(this_ty.clone()),
                                    ),
                                };
                            }
                        }

                        self.module.functions.insert(copy.name, function);
                        self.register_sig(&copy);
                        self.struct_mangled_map
                            .entry(target)
                            .or_insert_with(|| HashMap::default())
                            .insert(m.unmangled_name, copy.name);
                        self.iface_defaults.push((idx, copy));
                    }
                }
            }
        }
    }

    fn concrete_struct_type(&self, name: StrId) -> Option<SsaType> {
        let def = self.module.structs.get(&name)?;
        if def.generics.is_some() {
            return None;
        }
        let fields = def
            .fields
            .iter()
            .map(|f| lower_type_hir(&f.field_type, &self.enums, &self.module.structs))
            .collect();
        Some(SsaType::User(name, def.unmangled_name, fields))
    }

    fn register_static_def(
        &mut self,
        module: ModuleId,
        name: StrId,
        ty: &HirType<'a, 'bump>,
        value: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) {
        let target = ir::layout::TargetInfo { ptr_bytes: 8 };
        let ssa_ty = lower_type_hir(ty, &self.enums, &self.module.structs);
        let size = ir::layout::sizeof_ssa(&ssa_ty, target)
            .unwrap_or_else(|e| panic!("static `{name}`: unknown size at {span}: {e:?}"));

        let init = match value {
            HirExpr::Uninit { .. } | HirExpr::Undefined { .. } => StaticInit::Zero,
            _ => {
                let mut bytes = vec![0u8; size];
                let mut relocs: Vec<StaticRelocation> = Vec::new();
                if self.write_static_init(value, &ssa_ty, &mut bytes, 0, &mut relocs, module, 0) {
                    if relocs.is_empty() {
                        StaticInit::Bytes(bytes)
                    } else {
                        StaticInit::Relocated { bytes, relocs }
                    }
                } else {
                    // calls, enums (for now), unary minus, generic structs...: init at top of `main`
                    self.dynamic_static_inits.push((name, value.clone()));
                    StaticInit::Zero
                }
            }
        };
        // `undefined` is zeroed but initialized; only `uninit` starts uninitialized.
        let initialized = !matches!(value, HirExpr::Uninit { .. });

        let def = StaticDef {
            name,
            ty: ssa_ty,
            init,
            symbol: format!("__zeta_static_{}", name),
        };
        let flag_name = static_flag_name(&self.context, name);
        let flag = StaticDef {
            name: flag_name,
            ty: SsaType::U8,
            init: if initialized {
                StaticInit::Bytes(vec![1])
            } else {
                StaticInit::Zero
            },
            symbol: format!("__zeta_static_{}", flag_name),
        };

        for d in [def, flag] {
            self.registry
                .statics
                .write()
                .unwrap()
                .insert(d.name, d.clone());
            self.module.statics.insert(d.name, d);
        }
    }

    fn const_int(&self, e: &HirExpr<'a, 'bump>, module: ModuleId, depth: u32) -> Option<i64> {
        if depth > 16 {
            return None;
        }
        match e {
            HirExpr::Number(n, _) => Some(*n as i64),
            HirExpr::Cast { expr, .. } | HirExpr::Coerce { expr, .. } => {
                self.const_int(expr, module, depth + 1)
            }
            HirExpr::Ident(n, _) => {
                let (m, c) = self.constants.resolve_bare(module, *n)?;
                self.const_int(c, m, depth + 1)
            }
            HirExpr::ModuleAccess(acc) => {
                let dg = self.dep_graph.borrow();
                let (m, c) =
                    self.constants
                        .resolve_access(module, acc.path, acc.member, &dg.get_graph())?;
                self.const_int(c, m, depth + 1)
            }
            HirExpr::Binary {
                left, op, right, ..
            } => {
                let l = self.const_int(left, module, depth + 1)?;
                let r = self.const_int(right, module, depth + 1)?;
                match op {
                    Operator::Add => Some(l.wrapping_add(r)),
                    Operator::Subtract => Some(l.wrapping_sub(r)),
                    Operator::Multiply => Some(l.wrapping_mul(r)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn write_static_init(
        &self,
        e: &HirExpr<'a, 'bump>,
        ty: &SsaType,
        out: &mut [u8],
        base: usize,
        relocs: &mut Vec<StaticRelocation>,
        module: ModuleId,
        depth: u32,
    ) -> bool {
        if depth > 32 {
            return false;
        }
        let target = ir::layout::TargetInfo { ptr_bytes: 8 };
        match (ty, e) {
            (_, HirExpr::Undefined { .. }) | (_, HirExpr::Uninit { .. }) => true, // zeroed
            (SsaType::Nullable(_) | SsaType::Pointer(..), HirExpr::Null(_)) => true, // 0 / tag 0

            // str = { ptr, len }; ptr is a relocation to the raw bytes
            (SsaType::String, HirExpr::String(s, _)) if out.len() == 16 => {
                let len = s.as_bytes().len();
                out[8..16].copy_from_slice(&(len as u64).to_le_bytes());
                relocs.push(StaticRelocation {
                    offset: base,
                    string: *s,
                });
                true
            }

            (SsaType::F32, HirExpr::Decimal(d, _)) if out.len() == 4 => {
                out.copy_from_slice(&(d.get() as f32).to_le_bytes());
                true
            }
            (SsaType::F64, HirExpr::Decimal(d, _)) if out.len() == 8 => {
                out.copy_from_slice(&(d.get()).to_le_bytes());
                true
            }
            (SsaType::F32, _) if out.len() == 4 => match self.const_int(e, module, 0) {
                Some(i) => {
                    out.copy_from_slice(&(i as f32).to_le_bytes());
                    true
                }
                None => false,
            },
            (SsaType::F64, _) if out.len() == 8 => match self.const_int(e, module, 0) {
                Some(i) => {
                    out.copy_from_slice(&(i as f64).to_le_bytes());
                    true
                }
                None => false,
            },
            (SsaType::Bool, HirExpr::Boolean(b, _)) if !out.is_empty() => {
                out[0] = *b as u8;
                true
            }
            (SsaType::Char, HirExpr::Char(c, _)) if out.len() == 4 => {
                out.copy_from_slice(&(*c as u32).to_le_bytes());
                true
            }
            (t, _) if t.is_integer() && t != &SsaType::Char => match self.const_int(e, module, 0) {
                Some(i) if out.len() <= 16 => {
                    let b = (i as i128).to_le_bytes();
                    out.copy_from_slice(&b[..out.len()]);
                    true
                }
                _ => false,
            },
            (SsaType::Array(inner, n), HirExpr::ArrayLiteral { elements, .. }) => {
                let Ok(stride) = ir::layout::sizeof_ssa(inner, target) else {
                    return false;
                };
                if elements.len() > *n || stride * elements.len() > out.len() {
                    return false;
                }
                elements.iter().enumerate().all(|(i, el)| {
                    self.write_static_init(
                        el,
                        inner,
                        &mut out[i * stride..(i + 1) * stride],
                        base + i * stride,
                        relocs,
                        module,
                        depth + 1,
                    )
                })
            }
            (SsaType::User(sname, _, ftys), HirExpr::StructInit { args, .. }) => {
                let Some(def) = self.module.structs.get(sname) else {
                    return false;
                };
                let Some(offs) = self.struct_field_offsets.get(sname) else {
                    return false;
                };
                args.iter().all(|a| {
                    let Some(idx) = def.fields.iter().position(|f| f.name == a.name) else {
                        return false;
                    };
                    let Some(&off) = offs.get(&a.name) else {
                        return false;
                    };
                    let fty = &ftys[idx];
                    let Ok(sz) = ir::layout::sizeof_ssa(fty, target) else {
                        return false;
                    };
                    if off + sz > out.len() {
                        return false;
                    }
                    self.write_static_init(
                        &a.value,
                        fty,
                        &mut out[off..off + sz],
                        base + off,
                        relocs,
                        module,
                        depth + 1,
                    )
                })
            }
            (SsaType::Tuple(tys), HirExpr::Tuple(es, _)) if tys.len() == es.len() => {
                let mut cursor = 0usize;
                for (t, el) in tys.iter().zip(es.iter()) {
                    let Ok(l) = ir::layout::layout_of_ssa(t, target) else {
                        return false;
                    };
                    cursor = ir::layout::round_up_to_align(cursor, l.align);
                    if cursor + l.size > out.len() {
                        return false;
                    }
                    if !self.write_static_init(
                        el,
                        t,
                        &mut out[cursor..cursor + l.size],
                        base + cursor,
                        relocs,
                        module,
                        depth + 1,
                    ) {
                        return false;
                    }
                    cursor += l.size;
                }
                true
            }
            (_, HirExpr::Ident(n, _)) => {
                self.constants
                    .resolve_bare(module, *n)
                    .is_some_and(|(m, c)| {
                        self.write_static_init(c, ty, out, base, relocs, m, depth + 1)
                    })
            }
            (_, HirExpr::ModuleAccess(acc)) => {
                let dg = self.dep_graph.borrow();
                self.constants
                    .resolve_access(module, acc.path, acc.member, &dg.get_graph())
                    .is_some_and(|(m, c)| {
                        self.write_static_init(c, ty, out, base, relocs, m, depth + 1)
                    })
            }
            _ => false,
        }
    }

    fn compute_field_offsets(&mut self, hir_struct: &HirStruct<'a, 'bump>) {
        let mut offsets = HashMap::default();
        let mut current_offset = 0usize;

        for f in hir_struct.fields.iter() {
            let field_ssa_ty = lower_type_hir(&f.field_type, &self.enums, &self.module.structs);
            if let SsaType::User(n, _, fs) = &field_ssa_ty {
                if fs.is_empty() {
                    if let Some(def) = self.module.structs.get(n) {
                        assert!(
                            def.fields.is_empty(),
                            "struct `{n}` lowered as ZST but has fields"
                        );
                    }
                }
            }

            let layout =
                ir::layout::layout_of_ssa(&field_ssa_ty, ir::layout::TargetInfo { ptr_bytes: 8 })
                    .unwrap_or_else(|e| {
                        panic!("failed to compute alignment for field {}: {:?}", f.name, e)
                    });

            debug_assert!(
                layout.align > 0,
                "layout_of_ssa returned align=0 for field `{}` of struct `{}` (type {:?}); \
                 this would corrupt every subsequent field's offset",
                f.name,
                hir_struct.name,
                field_ssa_ty
            );

            current_offset = ir::layout::round_up_to_align(current_offset, layout.align);
            offsets.insert(f.name, current_offset);
            current_offset += layout.size;
        }

        self.struct_field_offsets.insert(hir_struct.name, offsets);
    }

    fn lower_function_body(&mut self, hir_fn: &HirFunc<'a, 'bump>) {
        let mut function: Function = self
            .module
            .functions
            .remove(&hir_fn.name)
            .expect("function signature should already be registered");

        let static_inits: Vec<(StrId, HirExpr<'a, 'bump>)> = if hir_fn.name.as_str() == "main" {
            self.dynamic_static_inits.clone()
        } else {
            Vec::new()
        };

        let mut fl = FunctionLowerer::new(
            &mut function,
            hir_fn,
            &self.module.functions,
            &self.module.functions,
            &self.struct_field_offsets,
            &self.struct_mangled_map,
            &self.ifaces,
            &self.module.structs,
            &self.enum_variant_tags,
            self.context.clone(),
            &self.extern_c_names,
            self.dep_graph,
            self.module_idx,
            &self.glue_registry,
            &self.allocator_kind,
            &self.bump,
            &self.enums,
            &self.module_import_aliases,
            &self.module_named_imports,
            &self.constants,
            self.instantiated_functions.clone(),
            self.instantiated_struct_methods.clone(),
            self.registry.clone(),
            &self.func_sigs,
        )
        .unwrap();
        for (name, value) in &static_inits {
            fl.lower_static_dynamic_init(*name, self.module_idx, value, SourceSpan::default());
        }

        fl.lower_body(hir_fn.body);
        let vtables = fl.finish();

        self.module.vtables.extend(vtables);
        self.module.functions.insert(hir_fn.name, function);
    }

    /// A hoisted closure fn is named `__closure_fn_N` and takes its env first:
    /// `&__closure_env_N` (Fn/FnMut) or `__closure_env_N` (FnOnce).
    fn closure_env_of(func: &HirFunc<'a, 'bump>) -> Option<StrId> {
        if !func.name.as_str().starts_with("__closure_fn_") {
            return None;
        }
        let Some(HirParam::Normal { param_type, .. }) = func.params?.first() else {
            return None;
        };
        let ty = match param_type.kind {
            HirTypeKind::Ref { inner, .. } => *inner,
            _ => *param_type,
        };
        match ty.kind {
            HirTypeKind::Struct { name, .. } if name.as_str().starts_with("__closure_env_") => {
                Some(name)
            }
            _ => None,
        }
    }
}
