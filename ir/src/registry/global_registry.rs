use crate::attributes::{AttrTarget, KnownKind};
use crate::graph_ids::{ItemKey, ModuleId};
use crate::hir::{HirEnum, HirExpr, HirFunc, HirInterface, HirStruct, HirType, StrId};
use crate::ir_hasher::FxHashMap;
use crate::ssa_ir::SsaType;
use std::sync::{Arc, PoisonError, RwLock};
use zetaruntime::string_pool::StringPool;

#[derive(Debug, Clone)]
pub struct StaticDef {
    pub name: StrId,
    pub ty: SsaType,
    pub init: StaticInit,
    pub symbol: String,
}

#[derive(Debug, Clone)]
pub struct StaticRelocation {
    /// byte offset inside the static where an 8-byte pointer is written
    pub offset: usize,
    /// the pointer targets this string's raw bytes
    pub string: StrId,
}

#[derive(Debug, Clone)]
pub enum StaticInit {
    Zero,
    Bytes(Vec<u8>),
    Relocated {
        bytes: Vec<u8>,
        relocs: Vec<StaticRelocation>,
    },
}

#[derive(Clone, Default)]
pub struct ModuleSymbols {
    pub structs: Vec<StrId>,
    pub enums: Vec<StrId>,
    pub interfaces: Vec<StrId>,
    pub functions: Vec<StrId>,
    pub consts: Vec<StrId>,
    pub type_aliases: Vec<StrId>,
    pub struct_interfaces: Vec<StrId>,
    pub struct_methods: Vec<(StrId, StrId)>, // (struct_name, method_name)
    pub items: Vec<ItemKey>,
}

#[derive(Debug, Clone, Copy)]
pub struct TypeAliasEntry<'a, 'bump> {
    pub generics: Option<&'bump [crate::ast::Generic<'a, 'bump>]>,
    pub ty: crate::ast::Type<'a, 'bump>,
}

/// Cloning this is very cheap as every field is shared via `Arc<RwLock<_>>`.
#[derive(Clone)]
pub struct GlobalRegistry<'a, 'bump> {
    pub structs: Arc<RwLock<FxHashMap<StrId, HirStruct<'a, 'bump>>>>,
    pub consts: Arc<RwLock<FxHashMap<StrId, HirExpr<'a, 'bump>>>>,
    pub enums: Arc<RwLock<FxHashMap<StrId, HirEnum<'a, 'bump>>>>,
    pub interfaces: Arc<RwLock<FxHashMap<StrId, HirInterface<'a, 'bump>>>>,
    pub functions: Arc<RwLock<FxHashMap<StrId, HirFunc<'a, 'bump>>>>,
    pub struct_interfaces: Arc<RwLock<FxHashMap<StrId, Vec<StrId>>>>,
    pub struct_methods: Arc<RwLock<FxHashMap<StrId, FxHashMap<StrId, StrId>>>>,
    /// (original_name, type_suffix) -> instantiated function name. Shared
    /// across every module's Monomorphizer so `push` for `DynamicArray<i32>`
    /// is specialized exactly once for the whole compilation, not once per
    /// module that happens to call it.
    pub instantiated_functions: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    /// (original_name, type_suffix) -> instantiated struct name.
    pub instantiated_structs: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    /// instantiated struct name -> (base struct name, concrete args it was
    /// built from). This is the reverse of instantiated_structs
    /// needed so a receiver's concrete type (`DynamicArray_..._i32`) can
    /// be traced back to "DynamicArray instantiated with [i32]" for method
    /// resolution.
    pub instantiated_struct_origins:
        Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    pub instantiated_enums: Arc<RwLock<FxHashMap<(StrId, StrId), StrId>>>,
    pub instantiated_enum_origins: Arc<RwLock<FxHashMap<StrId, (StrId, Vec<HirType<'a, 'bump>>)>>>,
    pub struct_owner_module: Arc<RwLock<FxHashMap<StrId, ModuleId>>>,
    pub enum_owner_module: Arc<RwLock<FxHashMap<StrId, ModuleId>>>,
    pub interface_owner_module: Arc<RwLock<FxHashMap<StrId, ModuleId>>>,
    owned_by_module: Arc<RwLock<FxHashMap<ModuleId, ModuleSymbols>>>,
    pub known: Arc<RwLock<FxHashMap<(KnownKind, StrId), AttrTarget>>>,
    pub statics: Arc<RwLock<FxHashMap<StrId, StaticDef>>>,
    pub type_aliases: Arc<RwLock<FxHashMap<StrId, TypeAliasEntry<'a, 'bump>>>>,
    pub module_consts: Arc<RwLock<FxHashMap<(ModuleId, StrId), HirExpr<'a, 'bump>>>>,
    pub item_mangled_names: Arc<RwLock<FxHashMap<ItemKey, StrId>>>,
    pub mangled_to_item: Arc<RwLock<FxHashMap<StrId, ItemKey>>>,
}

impl<'a, 'bump> Default for GlobalRegistry<'a, 'bump> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, 'bump> GlobalRegistry<'a, 'bump> {
    pub fn new() -> Self {
        Self {
            structs: Arc::new(RwLock::new(FxHashMap::default())),
            consts: Arc::new(RwLock::new(FxHashMap::default())),
            enums: Arc::new(RwLock::new(FxHashMap::default())),
            interfaces: Arc::new(RwLock::new(FxHashMap::default())),
            functions: Arc::new(RwLock::new(FxHashMap::default())),
            struct_interfaces: Arc::new(RwLock::new(FxHashMap::default())),
            struct_methods: Arc::new(RwLock::new(FxHashMap::default())),
            owned_by_module: Arc::new(RwLock::new(FxHashMap::default())),
            instantiated_struct_origins: Arc::new(RwLock::new(FxHashMap::default())),
            instantiated_structs: Arc::new(RwLock::new(FxHashMap::default())),
            instantiated_enums: Arc::new(RwLock::new(FxHashMap::default())),
            instantiated_enum_origins: Arc::new(RwLock::new(FxHashMap::default())),
            struct_owner_module: Arc::new(RwLock::new(FxHashMap::default())),
            enum_owner_module: Arc::new(RwLock::new(FxHashMap::default())),
            interface_owner_module: Arc::new(RwLock::new(FxHashMap::default())),
            instantiated_functions: Arc::new(RwLock::new(FxHashMap::default())),
            known: Arc::new(RwLock::new(FxHashMap::default())),
            statics: Arc::new(RwLock::new(FxHashMap::default())),
            type_aliases: Arc::new(RwLock::new(FxHashMap::default())),
            module_consts: Arc::new(RwLock::new(FxHashMap::default())),
            item_mangled_names: Arc::new(RwLock::new(FxHashMap::default())),
            mangled_to_item: Arc::new(RwLock::new(FxHashMap::default())),
        }
    }

    pub fn known_func(&self, pool: &StringPool, name: &str) -> Option<StrId> {
        let key = StrId(pool.intern(name));
        let known = self.known.read().unwrap_or_else(PoisonError::into_inner);
        match known.get(&(KnownKind::Func, key))? {
            AttrTarget::Func(m) => Some(*m),
            _ => None,
        }
    }

    pub fn known_type(&self, key: StrId) -> Option<StrId> {
        let known = self.known.read().unwrap_or_else(PoisonError::into_inner);
        match known.get(&(KnownKind::Type, key))? {
            AttrTarget::Struct(m) | AttrTarget::Enum(m) | AttrTarget::Interface(m) => Some(*m),
            _ => None,
        }
    }

    pub fn known_type_named(&self, pool: &StringPool, name: &str) -> Option<StrId> {
        self.known_type(StrId(pool.intern(name)))
    }

    pub fn register_item_name(&self, key: ItemKey, mangled: StrId) {
        self.item_mangled_names
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, mangled);
        self.mangled_to_item
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(mangled, key);
    }

    pub fn mangled_for_item(&self, key: ItemKey) -> Option<StrId> {
        self.item_mangled_names
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .copied()
    }

    pub fn item_for_mangled(&self, mangled: StrId) -> Option<ItemKey> {
        self.mangled_to_item
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&mangled)
            .copied()
    }

    pub fn unregister_module(&self, module: ModuleId) {
        let Some(owned) = self
            .owned_by_module
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&module)
        else {
            return;
        };
        {
            let mut structs = self.structs.write().unwrap_or_else(PoisonError::into_inner);
            let mut struct_owners = self
                .struct_owner_module
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            for k in owned.structs {
                structs.remove(&k);
                struct_owners.remove(&k);
            }
        }
        {
            let mut enums = self.enums.write().unwrap_or_else(PoisonError::into_inner);
            let mut enum_owners = self
                .enum_owner_module
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            for k in owned.enums {
                enums.remove(&k);
                enum_owners.remove(&k);
            }
        }
        {
            let mut interfaces = self
                .interfaces
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let mut iface_owners = self
                .interface_owner_module
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            for k in owned.interfaces {
                interfaces.remove(&k);
                iface_owners.remove(&k);
            }
        }
        {
            let mut functions = self
                .functions
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            for k in owned.functions {
                functions.remove(&k);
            }
        }
        {
            let mut consts = self.consts.write().unwrap_or_else(PoisonError::into_inner);
            for k in owned.consts {
                consts.remove(&k);
            }
        }
        {
            let mut aliases = self
                .type_aliases
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            for k in owned.type_aliases {
                aliases.remove(&k);
            }
        }
        self.module_consts
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|(m, _), _| *m != module);
        {
            let mut si = self
                .struct_interfaces
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            for k in owned.struct_interfaces {
                si.remove(&k);
            }
        }
        {
            let mut sm = self
                .struct_methods
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            for (struct_name, method_name) in owned.struct_methods {
                if let Some(methods) = sm.get_mut(&struct_name) {
                    methods.remove(&method_name);
                }
            }
        }
        {
            let mut by_item = self
                .item_mangled_names
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let mut by_mangled = self
                .mangled_to_item
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            for item in owned.items {
                if let Some(mangled) = by_item.remove(&item) {
                    by_mangled.remove(&mangled);
                }
            }
            by_item.retain(|k, _| k.module != module);
            by_mangled.retain(|_, v| v.module != module);
        }

        self.instantiated_functions
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.instantiated_structs
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.instantiated_struct_origins
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.instantiated_enums
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.instantiated_enum_origins
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    pub fn record_owned(&self, module: ModuleId, symbols: ModuleSymbols) {
        self.owned_by_module
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(module, symbols);
    }
}

pub fn static_flag_name(pool: &zetaruntime::string_pool::StringPool, name: StrId) -> StrId {
    StrId(pool.intern(&format!("{}__init", name)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_registry_is_send_and_sync_and_resolves_known_types() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GlobalRegistry<'static, 'static>>();

        let pool = StringPool::new().unwrap();
        let reg = GlobalRegistry::new();
        let mangled_alloc = StrId(pool.intern("_Z_zetaT4zeta5alloc9allocator9Allocator"));
        reg.known.write().unwrap().insert(
            (KnownKind::Type, StrId::from_static("Allocator")),
            AttrTarget::Interface(mangled_alloc),
        );
        assert_eq!(
            reg.known_type_named(&pool, "Allocator"),
            Some(mangled_alloc)
        );
    }
}
