use std::collections::HashMap;

use ir::ast::{RefKind, Type, TypeKind};

use crate::{
    graph_type::{GraphPrimitive, PtrKind},
    infer::Head,
    nodes::{ItemKey, ProbeKey},
};

/// The outermost shape of a type that isn't a named struct or enum.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum HeadKey {
    Prim(GraphPrimitive),
    Ref(RefKind),
    Ptr(PtrKind),
    Owned,
    Slice,
    Array,
    Tuple,
    Fn,
    Nullable,
    AnonStruct,
    AnonEnum,
}

impl HeadKey {
    pub fn of(head: &Head<'_>) -> Option<Self> {
        Some(match head {
            Head::Prim(p) => Self::Prim(*p),
            Head::Ref(k) => Self::Ref(*k),
            Head::Ptr(k) => Self::Ptr(*k),
            Head::Owned => Self::Owned,
            Head::Slice => Self::Slice,
            Head::Array => Self::Array,
            Head::Tuple => Self::Tuple,
            Head::Fn => Self::Fn,
            Head::Nullable => Self::Nullable,
            Head::AnonStruct => Self::AnonStruct,
            Head::AnonEnum => Self::AnonEnum,
            Head::Var(_)
            | Head::Adt(_)
            | Head::Param { .. }
            | Head::ReceiverTy(_)
            | Head::Dyn(_)
            | Head::Error => return None,
        })
    }
}

const PRIMS: [GraphPrimitive; 20] = [
    GraphPrimitive::I8,
    GraphPrimitive::I16,
    GraphPrimitive::I32,
    GraphPrimitive::I64,
    GraphPrimitive::I128,
    GraphPrimitive::U8,
    GraphPrimitive::U16,
    GraphPrimitive::U32,
    GraphPrimitive::U64,
    GraphPrimitive::U128,
    GraphPrimitive::Isize,
    GraphPrimitive::Usize,
    GraphPrimitive::F32,
    GraphPrimitive::F64,
    GraphPrimitive::Bool,
    GraphPrimitive::Char,
    GraphPrimitive::Str,
    GraphPrimitive::Void,
    GraphPrimitive::Never,
    GraphPrimitive::Type,
];

impl HeadKey {
    pub fn to_code(self) -> u16 {
        match self {
            Self::Prim(p) => 0x0100 | u16::from(p as u8),
            Self::Ref(RefKind::Shared) => 0x0200,
            Self::Ref(RefKind::Alias) => 0x0201,
            Self::Ref(RefKind::Unique) => 0x0202,
            Self::Ptr(k) => 0x0300 | u16::from(k as u8),
            Self::Owned => 0x0400,
            Self::Slice => 0x0500,
            Self::Array => 0x0600,
            Self::Tuple => 0x0700,
            Self::Fn => 0x0800,
            Self::Nullable => 0x0900,
            Self::AnonStruct => 0x0A00,
            Self::AnonEnum => 0x0B00,
        }
    }

    pub fn from_code(code: u16) -> Option<Self> {
        let payload = (code & 0xFF) as u8;
        Some(match (code >> 8, payload) {
            (0x01, n) => Self::Prim(*PRIMS.iter().find(|p| **p as u8 == n)?),
            (0x02, 0) => Self::Ref(RefKind::Shared),
            (0x02, 1) => Self::Ref(RefKind::Alias),
            (0x02, 2) => Self::Ref(RefKind::Unique),
            (0x03, 1) => Self::Ptr(PtrKind::Safe),
            (0x03, 2) => Self::Ptr(PtrKind::Unsafe),
            (0x04, 0) => Self::Owned,
            (0x05, 0) => Self::Slice,
            (0x06, 0) => Self::Array,
            (0x07, 0) => Self::Tuple,
            (0x08, 0) => Self::Fn,
            (0x09, 0) => Self::Nullable,
            (0x0A, 0) => Self::AnonStruct,
            (0x0B, 0) => Self::AnonEnum,
            _ => return None,
        })
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ImplHead<N> {
    /// A named struct or enum.
    Nominal(N),
    Builtin(HeadKey),
    /// A bare type parameter
    Blanket,
}

impl<N> ImplHead<N> {
    pub fn nominal(&self) -> Option<&N> {
        match self {
            Self::Nominal(n) => Some(n),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ImplSlot {
    Nominal(ItemKey),
    Builtin(HeadKey),
}

impl ImplSlot {
    pub fn of(head: &Head<'_>) -> Option<Self> {
        match head {
            Head::Adt(def) => Some(Self::Nominal(*def)),
            other => HeadKey::of(other).map(Self::Builtin),
        }
    }
}

#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct ImplTable {
    by_slot: HashMap<ImplSlot, Vec<ItemKey>>,
    blanket: Vec<ItemKey>,
}

impl ImplTable {
    pub fn file(&mut self, slot: ImplSlot, imp: ItemKey) {
        self.by_slot.entry(slot).or_default().push(imp);
    }

    pub fn file_blanket(&mut self, imp: ItemKey) {
        self.blanket.push(imp);
    }

    pub fn in_slot(&self, slot: ImplSlot) -> &[ItemKey] {
        self.by_slot.get(&slot).map_or(&[], Vec::as_slice)
    }

    pub fn get_blanket(&self) -> &[ItemKey] {
        &self.blanket
    }

    pub fn changed_probes(&self, newer: &Self) -> Vec<ProbeKey> {
        let mut changed: Vec<ProbeKey> = Vec::new();
        let slots = self.by_slot.keys().chain(newer.by_slot.keys());
        for &slot in slots {
            if self.in_slot(slot) != newer.in_slot(slot) {
                let key = ProbeKey::Impls(slot);
                if !changed.contains(&key) {
                    changed.push(key);
                }
            }
        }
        if self.blanket != newer.blanket {
            changed.push(ProbeKey::BlanketImpls);
        }
        changed
    }
}

pub fn classify_target<N>(
    ty: &Type<'_, '_>,
    nominal: impl FnOnce(&Type<'_, '_>) -> Option<N>,
    is_param: impl FnOnce(&Type<'_, '_>) -> bool,
) -> Option<ImplHead<N>> {
    use HeadKey::*;

    if ty.nullable {
        return Some(ImplHead::Builtin(Nullable));
    }

    let key = match &ty.kind {
        TypeKind::Struct { .. } => {
            return if is_param(ty) {
                Some(ImplHead::Blanket)
            } else {
                nominal(ty).map(ImplHead::Nominal)
            };
        }
        TypeKind::I8 => Prim(self::GraphPrimitive::I8),
        TypeKind::I16 => Prim(self::GraphPrimitive::I16),
        TypeKind::I32 => Prim(self::GraphPrimitive::I32),
        TypeKind::I64 => Prim(self::GraphPrimitive::I64),
        TypeKind::I128 => Prim(self::GraphPrimitive::I128),
        TypeKind::U8 => Prim(self::GraphPrimitive::U8),
        TypeKind::U16 => Prim(self::GraphPrimitive::U16),
        TypeKind::U32 => Prim(self::GraphPrimitive::U32),
        TypeKind::U64 => Prim(self::GraphPrimitive::U64),
        TypeKind::U128 => Prim(self::GraphPrimitive::U128),
        TypeKind::Isize => Prim(self::GraphPrimitive::Isize),
        TypeKind::Usize => Prim(self::GraphPrimitive::Usize),
        TypeKind::F32 => Prim(self::GraphPrimitive::F32),
        TypeKind::F64 => Prim(self::GraphPrimitive::F64),
        TypeKind::Boolean => Prim(self::GraphPrimitive::Bool),
        TypeKind::Char => Prim(self::GraphPrimitive::Char),
        TypeKind::String => Prim(self::GraphPrimitive::Str),
        TypeKind::Void => Prim(self::GraphPrimitive::Void),
        TypeKind::Never => Prim(self::GraphPrimitive::Never),
        TypeKind::SafePointer { .. } => Ptr(PtrKind::Safe),
        TypeKind::UnsafePointer { .. } => Ptr(PtrKind::Unsafe),
        TypeKind::Ref { ref_kind, .. } => Ref(*ref_kind),
        TypeKind::OwnedPointer { .. } => Owned,
        TypeKind::Slice { .. } => Slice,
        TypeKind::Array { .. } => Array,
        TypeKind::Tuple { .. } => Tuple,
        TypeKind::Lambda { .. } => Fn,
        TypeKind::AnonStruct { .. } => AnonStruct,
        TypeKind::AnonEnum { .. } => AnonEnum,
        TypeKind::This
        | TypeKind::Dyn { .. }
        | TypeKind::Infer
        | TypeKind::Type
        | TypeKind::UF32
        | TypeKind::UF64
        | TypeKind::AnySlice => return None,
    };
    Some(ImplHead::Builtin(key))
}

#[cfg(test)]
mod tests {
    use ir::{hir::StrId, span::SourceSpan};

    use super::*;
    use crate::graph_resolver::tests::{leak, leak_slice, named, ty};

    #[test]
    fn head_codes_round_trip() {
        let mut keys = vec![
            HeadKey::Ref(RefKind::Shared),
            HeadKey::Ref(RefKind::Alias),
            HeadKey::Ref(RefKind::Unique),
            HeadKey::Ptr(PtrKind::Safe),
            HeadKey::Ptr(PtrKind::Unsafe),
            HeadKey::Owned,
            HeadKey::Slice,
            HeadKey::Array,
            HeadKey::Tuple,
            HeadKey::Fn,
            HeadKey::Nullable,
            HeadKey::AnonStruct,
            HeadKey::AnonEnum,
        ];
        keys.extend(PRIMS.iter().map(|p| HeadKey::Prim(*p)));
        let mut seen = std::collections::HashSet::new();
        for k in keys {
            assert_eq!(HeadKey::from_code(k.to_code()), Some(k));
            assert!(seen.insert(k.to_code()), "codes are unique");
        }
        assert_eq!(HeadKey::from_code(0xFFFF), None);
        assert_eq!(HeadKey::from_code(0x0100), None);
    }

    #[test]
    fn changed_probes_name_exactly_the_slots_that_differ() {
        let key = |n: u32| ItemKey {
            module: crate::nodes::ModuleId(0),
            item: crate::nodes::ItemId(n),
            role: crate::nodes::ItemRole::Impl,
        };
        let (vec, other) = (key(1), key(2));
        let (vec_slot, i32_slot) = (
            ImplSlot::Nominal(vec),
            ImplSlot::Builtin(HeadKey::Prim(GraphPrimitive::I32)),
        );

        let mut before = ImplTable::default();
        before.file(vec_slot, key(10));
        before.file(i32_slot, key(11));
        before.file_blanket(key(12));
        assert!(before.changed_probes(&before.clone()).is_empty());

        let mut after = before.clone();
        after.file(vec_slot, key(13));
        assert_eq!(
            before.changed_probes(&after),
            vec![ProbeKey::Impls(vec_slot)]
        );

        let mut third = before.clone();
        third.file(ImplSlot::Nominal(other), key(14));
        assert_eq!(
            before.changed_probes(&third),
            vec![ProbeKey::Impls(ImplSlot::Nominal(other))]
        );
        assert_eq!(
            third.changed_probes(&before),
            vec![ProbeKey::Impls(ImplSlot::Nominal(other))]
        );

        let mut blanket = before.clone();
        blanket.file_blanket(key(15));
        assert_eq!(
            before.changed_probes(&blanket),
            vec![ProbeKey::BlanketImpls]
        );
    }

    fn classify(t: &Type<'static, 'static>, param: bool) -> Option<ImplHead<&'static str>> {
        classify_target(t, |_| Some("nominal"), |_| param)
    }

    #[test]
    fn builtin_shapes_are_filed_by_their_outer_shape() {
        let i32_ = ty(TypeKind::I32, 1);
        assert_eq!(
            classify(&i32_, false),
            Some(ImplHead::Builtin(HeadKey::Prim(GraphPrimitive::I32)))
        );

        let slice = ty(
            TypeKind::Slice {
                inner: leak(ty(TypeKind::U8, 1)),
            },
            1,
        );
        assert_eq!(
            classify(&slice, false),
            Some(ImplHead::Builtin(HeadKey::Slice))
        );

        let pair = ty(
            TypeKind::Tuple {
                values: leak_slice(vec![ty(TypeKind::U8, 1), ty(TypeKind::U8, 1)]),
            },
            1,
        );
        assert_eq!(
            classify(&pair, false),
            Some(ImplHead::Builtin(HeadKey::Tuple))
        );
    }

    #[test]
    fn a_named_type_is_nominal_unless_it_is_a_parameter() {
        let t = named("Vec", vec![], 1);
        assert_eq!(classify(&t, false), Some(ImplHead::Nominal("nominal")));
        assert_eq!(classify(&t, true), Some(ImplHead::Blanket));
    }

    #[test]
    fn a_nullable_type_is_filed_under_nullable_whatever_it_wraps() {
        let nullable = |mut t: Type<'static, 'static>| {
            t.nullable = true;
            t
        };
        let builtin = Some(ImplHead::Builtin(HeadKey::Nullable));
        assert_eq!(classify(&nullable(ty(TypeKind::I32, 1)), false), builtin);
        assert_eq!(
            classify(&ty(TypeKind::I32, 1), false),
            Some(ImplHead::Builtin(HeadKey::Prim(GraphPrimitive::I32)))
        );
        assert_eq!(classify(&nullable(named("Vec", vec![], 1)), false), builtin);
        assert_eq!(classify(&nullable(named("T", vec![], 1)), true), builtin);
    }

    #[test]
    fn nothing_can_be_implemented_on_dyn_or_self() {
        assert_eq!(classify(&ty(TypeKind::This, 1), false), None);
        assert_eq!(classify(&ty(TypeKind::Infer, 1), false), None);
        let _ = (StrId, SourceSpan::default);
    }

    #[test]
    fn heads_map_to_the_same_slot_the_scanner_files_them_under() {
        let key = |h: Head| ImplSlot::of(&h);
        assert_eq!(
            key(Head::Prim(GraphPrimitive::I32)),
            Some(ImplSlot::Builtin(HeadKey::Prim(GraphPrimitive::I32)))
        );
        assert_eq!(key(Head::Slice), Some(ImplSlot::Builtin(HeadKey::Slice)));
        assert_eq!(key(Head::Dyn(vec![])), None);
        assert_eq!(key(Head::Error), None);
    }
}
