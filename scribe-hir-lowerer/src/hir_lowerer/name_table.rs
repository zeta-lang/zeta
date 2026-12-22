use std::sync::Arc;

use ir::{graph_ids::ItemKey, hir::StrId, ir_hasher::FxHashMap};

#[derive(Clone, Copy, Debug)]
pub struct AdtName {
    pub mangled: StrId,
    pub unmangled: StrId,
    pub is_enum: bool,
}

/// What the graph calls things, in the lowerer's terms. Filled by the driver.
#[derive(Default)]
pub struct NameTable {
    pub adts: FxHashMap<ItemKey, AdtName>,
    /// `(mangled, unmangled)`
    pub interfaces: FxHashMap<ItemKey, (StrId, StrId)>,
    /// Generic parameter names by owner (type, interface, impl or function signature).
    pub generics: FxHashMap<ItemKey, Vec<StrId>>,
    pub consts: FxHashMap<ItemKey, StrId>,
}

impl NameTable {
    pub fn new() -> Self {
        Self {
            adts: FxHashMap::default(),
            interfaces: FxHashMap::default(),
            generics: FxHashMap::default(),
            consts: FxHashMap::default(),
        }
    }
}

pub type SharedNames = Arc<NameTable>;
