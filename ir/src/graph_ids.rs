use std::fmt;

use rkyv::Archive;
use serde::{Deserialize, Serialize};

use crate::ir_hasher::{FpHasher, HashCtx, StableHash};

macro_rules! define_id {
    ($($name:ident),+ $(,)?) => {
        $(
            /// Stable ID assigned by the graph.
            ///
            /// This should be a stable ID that doesn't change if its dependency order does not change.
            #[derive(
                Clone,
                Copy,
                PartialEq,
                Eq,
                Hash,
                Debug,
                PartialOrd,
                Ord,
                Default,
                Serialize,
                Deserialize,
                Archive,
                rkyv::Serialize,
                rkyv::Deserialize,
            )]
            pub struct $name(pub u32);

            impl fmt::Display for $name {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(f, "{}", self.0)
                }
            }

            impl StableHash for $name {
                #[inline]
                fn stable_hash(&self, _: &HashCtx<'_>, h: &mut FpHasher) {
                    h.u32(self.0);
                }
            }
        )+
    };
}

define_id!(ModuleId, ItemId);

/// Stable item ID assigned by the graph.
///
/// An item can be a type, function, constant, static, interface, implementation declaration, or another graph-relevant item.
#[derive(
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    Debug,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub struct ItemKey {
    /// The owner of this item.
    pub module: ModuleId,
    /// Persistent identity of the item inside that module.
    pub item: ItemId,
    /// The kind of item it is (static, const, type, function, etc.).
    pub role: ItemRole,
}

#[derive(
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    Debug,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    Default,
    Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum ItemRole {
    Module,
    Static,
    Const,
    #[default]
    Type,
    Interface,
    Impl,
    FuncSig,
    FuncBody,
}

impl ItemRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Module => "module",
            Self::Static => "static",
            Self::FuncSig => "func_sig",
            Self::FuncBody => "func_body",
            Self::Type => "type",
            Self::Interface => "interface",
            Self::Impl => "impl",
            Self::Const => "const",
        }
    }

    pub fn from_tag(s: &str) -> Option<Self> {
        match s {
            "module" => Some(Self::Module),
            "static" => Some(Self::Static),
            "func_sig" => Some(Self::FuncSig),
            "func_body" => Some(Self::FuncBody),
            "type" => Some(Self::Type),
            "interface" => Some(Self::Interface),
            "impl" => Some(Self::Impl),
            "const" => Some(Self::Const),
            _ => None,
        }
    }

    pub const fn symbol_priority(self) -> u8 {
        match self {
            Self::Module => 0,
            Self::FuncBody => 2,
            _ => 1,
        }
    }

    pub const fn is_function(self) -> bool {
        matches!(self, Self::FuncSig | Self::FuncBody)
    }
}

impl PartialEq<&str> for ItemRole {
    fn eq(&self, o: &&str) -> bool {
        self.as_str() == *o
    }
}

impl fmt::Display for ItemRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}
