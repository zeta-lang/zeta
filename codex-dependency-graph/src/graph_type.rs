use std::{
    fmt,
    hash::{Hash, Hasher},
    ops::BitOr,
    sync::{Arc, PoisonError, RwLock},
};

use ir::{
    ast::{MutabilityState, RefKind},
    hir::{StrId, Visibility},
    ir_hasher::{FpHasher, FxHashMap, HashCtx, StableHash},
};
use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool};

use crate::nodes::ItemKey;

mod tag {
    pub const PRIM: u8 = 1;
    pub const ADT: u8 = 2;
    pub const DYN: u8 = 3;
    pub const DYN_BOUND: u8 = 4;
    pub const PARAM: u8 = 5;
    pub const SELF_TY: u8 = 6;
    pub const REF: u8 = 7;
    pub const PTR: u8 = 8;
    pub const OWNED: u8 = 9;
    pub const SLICE: u8 = 10;
    pub const ARRAY: u8 = 11;
    pub const TUPLE: u8 = 12;
    pub const NULLABLE: u8 = 13;
    pub const FN: u8 = 14;
    pub const ANON_STRUCT: u8 = 15;
    pub const ANON_ENUM: u8 = 16;
    pub const ERROR: u8 = 17;

    pub const LEN_KNOWN: u8 = 32;
    pub const LEN_PARAM: u8 = 33;
    pub const LEN_CONST: u8 = 34;
}

pub trait StableIds {
    fn stable_id(&self, key: ItemKey) -> u128;
}

impl<F: Fn(ItemKey) -> u128> StableIds for F {
    fn stable_id(&self, key: ItemKey) -> u128 {
        self(key)
    }
}

#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
#[repr(u8)]
pub enum GraphPrimitive {
    I8 = 1,
    I16 = 2,
    I32 = 3,
    I64 = 4,
    I128 = 5,
    U8 = 6,
    U16 = 7,
    U32 = 8,
    U64 = 9,
    U128 = 10,
    Isize = 11,
    Usize = 12,
    F32 = 13,
    F64 = 14,
    Bool = 15,
    Char = 16,
    Str = 17,
    Void = 18,
    Never = 19,
    Type = 20,
}

#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
#[repr(u8)]
pub enum PtrKind {
    Safe = 1,
    Unsafe = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ArrayLength {
    /// [4]u8
    Known(u64),
    /// `Buf<const N: usize> :: [N]u8`.
    Param { owner: ItemKey, index: u32 },
    /// A named const that has not been evaluated yet.
    Const(ItemKey),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GraphField<'bump> {
    pub name: StrId,
    pub ty: GraphType<'bump>,
    pub visibility: Visibility,
    pub manual: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GraphVariant<'bump> {
    pub name: StrId,
    pub fields: &'bump [GraphField<'bump>],
}

#[derive(Clone, Copy)]
pub struct VariantSpec<'x, 'bump> {
    pub name: StrId,
    pub fields: &'x [GraphField<'bump>],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DynBound<'bump> {
    pub interface: ItemKey,
    pub args: &'bump [GraphType<'bump>],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GraphTypeKind<'bump> {
    Prim(GraphPrimitive),
    Adt {
        def: ItemKey,
        args: &'bump [GraphType<'bump>],
    },
    Dyn(&'bump [DynBound<'bump>]),
    GenericParam {
        owner: ItemKey,
        index: u32,
    },
    ReceiverTy {
        owner: ItemKey,
    },
    Ref {
        inner: GraphType<'bump>,
        kind: RefKind,
    },
    Ptr {
        inner: GraphType<'bump>,
        safety: PtrKind,
        mutability: MutabilityState,
    },
    Owned(GraphType<'bump>),
    Slice(GraphType<'bump>),
    Array {
        inner: GraphType<'bump>,
        len: ArrayLength,
    },
    Tuple(&'bump [GraphType<'bump>]),
    Nullable(GraphType<'bump>),
    FuncPtr {
        params: &'bump [GraphType<'bump>],
        ret: GraphType<'bump>,
    },
    AnonStruct(&'bump [GraphField<'bump>]),
    AnonEnum(&'bump [GraphVariant<'bump>]),
    /// A failed lookup or a cut cycle.
    Error,
}

/// Facts about a type
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct TypeFlags(u8);

impl TypeFlags {
    pub const EMPTY: Self = Self(0);
    pub const HAS_GENERIC_PARAM: Self = Self(1);
    pub const HAS_RECEIVER_TY: Self = Self(1 << 1);
    pub const HAS_ERROR: Self = Self(1 << 2);
    pub const HAS_CONST_LEN: Self = Self(1 << 3);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

impl BitOr for TypeFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

struct TypeNode<'bump> {
    kind: GraphTypeKind<'bump>,
    fp: u128,
    flags: TypeFlags,
}

#[derive(Clone, Copy)]
pub struct GraphType<'bump>(&'bump TypeNode<'bump>);

impl<'bump> GraphType<'bump> {
    pub fn get_kind(self) -> &'bump GraphTypeKind<'bump> {
        let node: &'bump TypeNode<'bump> = self.0;
        &node.kind
    }

    /// Persistent fingerprint that can be stored on disk
    pub fn get_fingerprint(self) -> u128 {
        self.0.fp
    }

    pub fn get_flags(self) -> TypeFlags {
        self.0.flags
    }

    pub fn has_generic_param(self) -> bool {
        self.get_flags().contains(TypeFlags::HAS_GENERIC_PARAM)
    }

    pub fn has_receiver_ty(self) -> bool {
        self.get_flags().contains(TypeFlags::HAS_RECEIVER_TY)
    }

    pub fn has_error(self) -> bool {
        self.get_flags().contains(TypeFlags::HAS_ERROR)
    }

    /// Anything left for [`GraphTypeInterner::substitute`] to fill in.
    pub fn needs_subst(self) -> bool {
        self.get_flags()
            .intersects(TypeFlags::HAS_GENERIC_PARAM | TypeFlags::HAS_RECEIVER_TY)
    }

    pub fn is_error(self) -> bool {
        matches!(self.get_kind(), GraphTypeKind::Error)
    }
}

impl PartialEq for GraphType<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for GraphType<'_> {}

impl Hash for GraphType<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.fp as u64);
    }
}

impl fmt::Debug for GraphType<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0.kind, f)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hole {
    Param { owner: ItemKey, index: u32 },
    ReceiverTy { owner: ItemKey },
    ArrayLengthParam { owner: ItemKey, index: u32 },
    ArrayConstLength(ItemKey),
}

#[derive(Clone, Copy)]
pub enum Fill<'bump> {
    Type(GraphType<'bump>),
    ArrayLength(ArrayLength),
}

struct FpBuilder<'c> {
    fp_hasher: FpHasher,
    cx: HashCtx<'c>,
    flags: TypeFlags,
}

impl<'c> FpBuilder<'c> {
    fn new(cx: HashCtx<'c>, node_tag: u8) -> Self {
        let mut fp_hasher = FpHasher::new();
        fp_hasher.u8(node_tag);
        Self {
            fp_hasher,
            cx,
            flags: TypeFlags::EMPTY,
        }
    }

    fn flag(&mut self, f: TypeFlags) {
        self.flags = self.flags | f;
    }

    fn stable<T: StableHash>(&mut self, v: &T) {
        v.stable_hash(&self.cx, &mut self.fp_hasher);
    }

    fn key(&mut self, ids: &dyn StableIds, key: ItemKey) {
        self.fp_hasher.u128(ids.stable_id(key));
    }

    fn ty(&mut self, t: GraphType<'_>) {
        self.fp_hasher.u128(t.get_fingerprint());
        self.flag(t.get_flags());
    }

    fn types(&mut self, ts: &[GraphType<'_>]) {
        self.fp_hasher.u64(ts.len() as u64);
        for &t in ts {
            self.ty(t);
        }
    }

    fn fields(&mut self, fields: &[GraphField<'_>]) {
        self.fp_hasher.u64(fields.len() as u64);
        for f in fields {
            self.stable(&f.name);
            self.ty(f.ty);
            self.stable(&f.visibility);
            self.fp_hasher.u8(f.manual as u8);
        }
    }

    fn len(&mut self, ids: &dyn StableIds, len: ArrayLength) {
        match len {
            ArrayLength::Known(n) => {
                self.fp_hasher.u8(tag::LEN_KNOWN);
                self.fp_hasher.u64(n);
            }
            ArrayLength::Param { owner, index } => {
                self.fp_hasher.u8(tag::LEN_PARAM);
                self.key(ids, owner);
                self.fp_hasher.u64(u64::from(index));
                self.flag(TypeFlags::HAS_GENERIC_PARAM);
            }
            ArrayLength::Const(key) => {
                self.fp_hasher.u8(tag::LEN_CONST);
                self.key(ids, key);
                self.flag(TypeFlags::HAS_CONST_LEN);
            }
        }
    }

    fn finish(self) -> (u128, TypeFlags) {
        (self.fp_hasher.finish(), self.flags)
    }
}

pub struct GraphTypeInterner<'bump> {
    bump: &'bump GrowableAtomicBump<'bump>,
    pool: Arc<StringPool>,
    table: RwLock<FxHashMap<u128, &'bump TypeNode<'bump>>>,
}

impl<'bump> GraphTypeInterner<'bump> {
    pub fn new(bump: &'bump GrowableAtomicBump<'bump>, pool: Arc<StringPool>) -> Self {
        Self {
            bump,
            pool,
            table: RwLock::new(FxHashMap::default()),
        }
    }

    pub fn len(&self) -> usize {
        self.table
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn alloc_node(&self, node: TypeNode<'bump>) -> &'bump TypeNode<'bump> {
        self.bump.alloc_value_immutable(node)
    }

    fn alloc_slice<T: Copy>(&self, items: &[T]) -> &'bump [T] {
        self.bump.alloc_slice(items)
    }

    fn fp(&self, node_tag: u8) -> FpBuilder<'_> {
        FpBuilder::new(HashCtx { pool: &self.pool }, node_tag)
    }

    fn intern(
        &self,
        fp: u128,
        flags: TypeFlags,
        make: impl FnOnce() -> GraphTypeKind<'bump>,
    ) -> GraphType<'bump> {
        if let Some(&node) = self
            .table
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&fp)
        {
            return GraphType(node);
        }

        let mut table = self.table.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(&node) = table.get(&fp) {
            return GraphType(node);
        }
        let node = self.alloc_node(TypeNode {
            kind: make(),
            fp,
            flags,
        });
        table.insert(fp, node);
        GraphType(node)
    }

    fn unary(
        &self,
        node_tag: u8,
        inner: GraphType<'bump>,
        make: impl FnOnce() -> GraphTypeKind<'bump>,
    ) -> GraphType<'bump> {
        let mut b = self.fp(node_tag);
        b.ty(inner);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, make)
    }

    pub fn alloc_graph_primitive(&self, prim: GraphPrimitive) -> GraphType<'bump> {
        let mut b = self.fp(tag::PRIM);
        b.fp_hasher.u8(prim as u8);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::Prim(prim))
    }

    pub fn error(&self) -> GraphType<'bump> {
        let mut b = self.fp(tag::ERROR);
        b.flag(TypeFlags::HAS_ERROR);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::Error)
    }

    pub fn alloc_adt(
        &self,
        ids: &dyn StableIds,
        def: ItemKey,
        args: &[GraphType<'bump>],
    ) -> GraphType<'bump> {
        let mut b = self.fp(tag::ADT);
        b.key(ids, def);
        b.types(args);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::Adt {
            def,
            args: self.alloc_slice(args),
        })
    }

    pub fn alloc_dyn_bounds(
        &self,
        ids: &dyn StableIds,
        bounds: &[(ItemKey, &[GraphType<'bump>])],
    ) -> GraphType<'bump> {
        debug_assert!(!bounds.is_empty(), "`dyn` needs at least one interface");

        let mut keyed: Vec<(u128, TypeFlags, ItemKey, &[GraphType<'bump>])> = bounds
            .iter()
            .map(|&(interface, args)| {
                let mut b = self.fp(tag::DYN_BOUND);
                b.key(ids, interface);
                b.types(args);
                let (fp, flags) = b.finish();
                (fp, flags, interface, args)
            })
            .collect();
        keyed.sort_by_key(|k| k.0);
        keyed.dedup_by_key(|k| k.0);

        let mut b = self.fp(tag::DYN);
        b.fp_hasher.u64(keyed.len() as u64);
        for &(bound_fp, bound_flags, ..) in &keyed {
            b.fp_hasher.u128(bound_fp);
            b.flag(bound_flags);
        }
        let (fp, flags) = b.finish();

        self.intern(fp, flags, || {
            let bounds: Vec<DynBound<'bump>> = keyed
                .iter()
                .map(|&(_, _, interface, args)| DynBound {
                    interface,
                    args: self.alloc_slice(args),
                })
                .collect();
            GraphTypeKind::Dyn(self.alloc_slice(&bounds))
        })
    }

    pub fn alloc_param(&self, ids: &dyn StableIds, owner: ItemKey, index: u32) -> GraphType<'bump> {
        let mut b = self.fp(tag::PARAM);
        b.key(ids, owner);
        b.fp_hasher.u64(u64::from(index));
        b.flag(TypeFlags::HAS_GENERIC_PARAM);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::GenericParam { owner, index })
    }

    pub fn self_ty(&self, ids: &dyn StableIds, owner: ItemKey) -> GraphType<'bump> {
        let mut b = self.fp(tag::SELF_TY);
        b.key(ids, owner);
        b.flag(TypeFlags::HAS_RECEIVER_TY);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::ReceiverTy { owner })
    }

    pub fn alloc_reference(&self, inner: GraphType<'bump>, kind: RefKind) -> GraphType<'bump> {
        let mut b = self.fp(tag::REF);
        b.ty(inner);
        b.stable(&kind);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::Ref { inner, kind })
    }

    pub fn ptr(
        &self,
        inner: GraphType<'bump>,
        safety: PtrKind,
        mutability: MutabilityState,
    ) -> GraphType<'bump> {
        let mut b = self.fp(tag::PTR);
        b.ty(inner);
        b.fp_hasher.u8(safety as u8);
        b.stable(&mutability);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::Ptr {
            inner,
            safety,
            mutability,
        })
    }

    pub fn owned(&self, inner: GraphType<'bump>) -> GraphType<'bump> {
        self.unary(tag::OWNED, inner, || GraphTypeKind::Owned(inner))
    }

    pub fn slice(&self, inner: GraphType<'bump>) -> GraphType<'bump> {
        self.unary(tag::SLICE, inner, || GraphTypeKind::Slice(inner))
    }

    pub fn nullable(&self, inner: GraphType<'bump>) -> GraphType<'bump> {
        self.unary(tag::NULLABLE, inner, || GraphTypeKind::Nullable(inner))
    }

    pub fn alloc_array(
        &self,
        ids: &dyn StableIds,
        inner: GraphType<'bump>,
        len: ArrayLength,
    ) -> GraphType<'bump> {
        let mut b = self.fp(tag::ARRAY);
        b.ty(inner);
        b.len(ids, len);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::Array { inner, len })
    }

    pub fn tuple(&self, elems: &[GraphType<'bump>]) -> GraphType<'bump> {
        let mut b = self.fp(tag::TUPLE);
        b.types(elems);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::Tuple(self.alloc_slice(elems)))
    }

    pub fn func(&self, params: &[GraphType<'bump>], ret: GraphType<'bump>) -> GraphType<'bump> {
        let mut b = self.fp(tag::FN);
        b.types(params);
        b.ty(ret);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || GraphTypeKind::FuncPtr {
            params: self.alloc_slice(params),
            ret,
        })
    }

    pub fn alloc_anon_struct(&self, fields: &[GraphField<'bump>]) -> GraphType<'bump> {
        let mut b = self.fp(tag::ANON_STRUCT);
        b.fields(fields);
        let (fp, flags) = b.finish();
        self.intern(fp, flags, || {
            GraphTypeKind::AnonStruct(self.alloc_slice(fields))
        })
    }

    pub fn alloc_anon_enum(&self, variants: &[VariantSpec<'_, 'bump>]) -> GraphType<'bump> {
        let mut fp_builder = self.fp(tag::ANON_ENUM);
        fp_builder.fp_hasher.u64(variants.len() as u64);
        for v in variants {
            fp_builder.stable(&v.name);
            fp_builder.fields(v.fields);
        }
        let (fp, flags) = fp_builder.finish();
        self.intern(fp, flags, || {
            let variants: Vec<GraphVariant<'bump>> = variants
                .iter()
                .map(|v| GraphVariant {
                    name: v.name,
                    fields: self.alloc_slice(v.fields),
                })
                .collect();
            GraphTypeKind::AnonEnum(self.alloc_slice(&variants))
        })
    }

    /// Idempotently replaces generic parameters and receiver types.
    pub fn substitute(
        &self,
        ids: &dyn StableIds,
        ty: GraphType<'bump>,
        mut fill: impl FnMut(Hole) -> Option<Fill<'bump>>,
    ) -> GraphType<'bump> {
        self.fold(
            ids,
            ty,
            TypeFlags::HAS_GENERIC_PARAM | TypeFlags::HAS_RECEIVER_TY,
            &mut fill,
        )
    }

    /// Replaces constant array lengths by the value `eval` gives for the const.
    ///
    /// Call this before comparing types that may contain `[N]u8`.
    pub fn normalize(
        &self,
        ids: &dyn StableIds,
        ty: GraphType<'bump>,
        mut eval: impl FnMut(ItemKey) -> Option<u64>,
    ) -> GraphType<'bump> {
        self.fold(ids, ty, TypeFlags::HAS_CONST_LEN, &mut |hole| match hole {
            Hole::ArrayConstLength(key) => {
                eval(key).map(|n| Fill::ArrayLength(ArrayLength::Known(n)))
            }
            _ => None,
        })
    }

    /// `visit` limits the walk to subtrees that have at least one of those flags.
    fn fold(
        &self,
        ids: &dyn StableIds,
        ty: GraphType<'bump>,
        visit: TypeFlags,
        fill: &mut dyn FnMut(Hole) -> Option<Fill<'bump>>,
    ) -> GraphType<'bump> {
        if !ty.get_flags().intersects(visit) {
            return ty;
        }

        macro_rules! m_fold {
            ($t:expr) => {
                self.fold(ids, $t, visit, &mut *fill)
            };
        }

        match *ty.get_kind() {
            GraphTypeKind::Prim(_) | GraphTypeKind::Error => ty,

            GraphTypeKind::GenericParam { owner, index } => {
                match fill(Hole::Param { owner, index }) {
                    Some(Fill::Type(t)) => t,
                    Some(Fill::ArrayLength(_)) => {
                        debug_assert!(false, "a type parameter was filled with a length");
                        ty
                    }
                    None => ty,
                }
            }
            GraphTypeKind::ReceiverTy { owner } => match fill(Hole::ReceiverTy { owner }) {
                Some(Fill::Type(t)) => t,
                Some(Fill::ArrayLength(_)) => {
                    debug_assert!(false, "`Self` was filled with a length");
                    ty
                }
                None => ty,
            },

            GraphTypeKind::Adt { def, args } => {
                let args: Vec<_> = args.iter().map(|&a| m_fold!(a)).collect();
                self.alloc_adt(ids, def, &args)
            }
            GraphTypeKind::Dyn(bounds) => {
                let folded: Vec<(ItemKey, Vec<GraphType<'bump>>)> = bounds
                    .iter()
                    .map(|b| (b.interface, b.args.iter().map(|&a| m_fold!(a)).collect()))
                    .collect();
                let specs: Vec<(ItemKey, &[GraphType<'bump>])> = folded
                    .iter()
                    .map(|(interface, args)| (*interface, args.as_slice()))
                    .collect();
                self.alloc_dyn_bounds(ids, &specs)
            }
            GraphTypeKind::Ref { inner, kind } => self.alloc_reference(m_fold!(inner), kind),
            GraphTypeKind::Ptr {
                inner,
                safety,
                mutability,
            } => self.ptr(m_fold!(inner), safety, mutability),
            GraphTypeKind::Owned(inner) => self.owned(m_fold!(inner)),
            GraphTypeKind::Slice(inner) => self.slice(m_fold!(inner)),
            GraphTypeKind::Nullable(inner) => self.nullable(m_fold!(inner)),
            GraphTypeKind::Array { inner, len } => {
                let inner = m_fold!(inner);
                let hole = match len {
                    ArrayLength::Known(_) => None,
                    ArrayLength::Param { owner, index } => {
                        Some(Hole::ArrayLengthParam { owner, index })
                    }
                    ArrayLength::Const(key) => Some(Hole::ArrayConstLength(key)),
                };
                let len = match hole.and_then(&mut *fill) {
                    Some(Fill::ArrayLength(new)) => new,
                    Some(Fill::Type(_)) => {
                        debug_assert!(false, "an array length was filled with a type");
                        len
                    }
                    None => len,
                };
                self.alloc_array(ids, inner, len)
            }
            GraphTypeKind::Tuple(elems) => {
                let elems: Vec<_> = elems.iter().map(|&e| m_fold!(e)).collect();
                self.tuple(&elems)
            }
            GraphTypeKind::FuncPtr { params, ret } => {
                let params: Vec<_> = params.iter().map(|&p| m_fold!(p)).collect();
                self.func(&params, m_fold!(ret))
            }
            GraphTypeKind::AnonStruct(fields) => {
                let fields: Vec<_> = fields
                    .iter()
                    .map(|f| GraphField {
                        ty: m_fold!(f.ty),
                        ..*f
                    })
                    .collect();
                self.alloc_anon_struct(&fields)
            }
            GraphTypeKind::AnonEnum(variants) => {
                let folded: Vec<(StrId, Vec<GraphField<'bump>>)> = variants
                    .iter()
                    .map(|v| {
                        let fields = v
                            .fields
                            .iter()
                            .map(|f| GraphField {
                                ty: m_fold!(f.ty),
                                ..*f
                            })
                            .collect();
                        (v.name, fields)
                    })
                    .collect();
                let specs: Vec<VariantSpec<'_, 'bump>> = folded
                    .iter()
                    .map(|(name, fields)| VariantSpec {
                        name: *name,
                        fields: fields.as_slice(),
                    })
                    .collect();
                self.alloc_anon_enum(&specs)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::nodes::{ItemId, ItemRole, ModuleId};

    fn new_bump() -> GrowableAtomicBump<'static> {
        GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap()
    }

    fn new_pool() -> Arc<StringPool> {
        Arc::new(StringPool::new().unwrap())
    }

    /// FNV-1a
    fn label_id(label: &str) -> u128 {
        let mut h: u128 = 0x6c62272e07bb014262b821756295c58d;
        for b in label.bytes() {
            h ^= u128::from(b);
            h = h.wrapping_mul(0x0000000001000000000000000000013b);
        }
        h
    }

    struct World {
        by_label: HashMap<&'static str, ItemKey>,
        by_key: HashMap<ItemKey, &'static str>,
    }

    impl World {
        fn new(items: &[(&'static str, u32, u32)]) -> Self {
            let mut w = World {
                by_label: HashMap::new(),
                by_key: HashMap::new(),
            };
            for &(label, module, item) in items {
                let key = ItemKey {
                    module: ModuleId(module),
                    item: ItemId(item),
                    role: ItemRole::Type,
                };
                w.by_label.insert(label, key);
                w.by_key.insert(key, label);
            }
            w
        }

        fn key(&self, label: &str) -> ItemKey {
            self.by_label[label]
        }
    }

    impl StableIds for World {
        fn stable_id(&self, key: ItemKey) -> u128 {
            label_id(self.by_key[&key])
        }
    }

    const LABELS: [&str; 7] = ["Vec", "Map", "Opt", "T", "N", "Show", "Eq"];

    fn world_a() -> World {
        let items: Vec<_> = LABELS
            .iter()
            .enumerate()
            .map(|(i, l)| (*l, 0, i as u32))
            .collect();
        World::new(&items)
    }

    fn world_b() -> World {
        let items: Vec<_> = LABELS
            .iter()
            .rev()
            .enumerate()
            .map(|(i, l)| (*l, 7 - i as u32, 100 + 3 * i as u32))
            .collect();
        World::new(&items)
    }

    fn name(pool: &StringPool, s: &str) -> StrId {
        StrId(pool.intern(s))
    }

    /// `Map<str, Vec<[N; T]>>` ish soup that touches every kind of node pls help me fix this i hate it -- Eyad 2026
    fn complex<'b>(
        interner: &GraphTypeInterner<'b>,
        world: &World,
        pool: &StringPool,
    ) -> GraphType<'b> {
        let int = interner.alloc_graph_primitive(GraphPrimitive::I32);
        let string = interner.alloc_graph_primitive(GraphPrimitive::Str);
        let t = interner.alloc_param(world, world.key("Map"), 0);
        let arr = interner.alloc_array(world, t, ArrayLength::Const(world.key("N")));
        let vec = interner.alloc_adt(world, world.key("Vec"), &[arr]);
        let map = interner.alloc_adt(world, world.key("Map"), &[string, vec]);
        let show = (world.key("Show"), &[][..]);
        let eq = (world.key("Eq"), &[int][..]);
        let dynamic = interner.alloc_dyn_bounds(world, &[show, eq]);
        let anon = interner.alloc_anon_struct(&[GraphField {
            name: name(pool, "x"),
            ty: interner.nullable(interner.alloc_reference(map, RefKind::Shared)),
            visibility: Visibility::Public,
            manual: false,
        }]);
        let f = interner.func(&[anon, interner.slice(int)], interner.owned(dynamic));
        interner.tuple(&[f, interner.ptr(int, PtrKind::Unsafe, MutabilityState::Mut)])
    }

    #[test]
    fn structurally_equal_types_are_the_same_node() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool);
        let w = world_a();

        let i32_ = it.alloc_graph_primitive(GraphPrimitive::I32);
        let a = it.alloc_adt(&w, w.key("Vec"), &[i32_]);
        let b = it.alloc_adt(
            &w,
            w.key("Vec"),
            &[it.alloc_graph_primitive(GraphPrimitive::I32)],
        );
        assert_eq!(a, b);
        assert_eq!(a.get_fingerprint(), b.get_fingerprint());

        let before = it.len();
        let _ = it.alloc_adt(&w, w.key("Vec"), &[i32_]);
        assert_eq!(
            it.len(),
            before,
            "a repeated lookup must not grow the table"
        );

        assert_ne!(
            a,
            it.alloc_adt(
                &w,
                w.key("Vec"),
                &[it.alloc_graph_primitive(GraphPrimitive::I64)]
            )
        );
        assert_ne!(a, it.alloc_adt(&w, w.key("Opt"), &[i32_]));
    }

    #[test]
    fn distinct_types_have_distinct_fingerprints() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool.clone());
        let w = world_a();
        let (i32_, u8_) = (
            it.alloc_graph_primitive(GraphPrimitive::I32),
            it.alloc_graph_primitive(GraphPrimitive::U8),
        );

        let all = vec![
            i32_,
            u8_,
            it.error(),
            it.alloc_adt(&w, w.key("Vec"), &[i32_]),
            it.alloc_adt(&w, w.key("Vec"), &[u8_]),
            it.alloc_adt(&w, w.key("Vec"), &[]),
            it.alloc_adt(&w, w.key("Map"), &[i32_, u8_]),
            it.alloc_adt(&w, w.key("Map"), &[u8_, i32_]),
            it.slice(i32_),
            it.nullable(i32_),
            it.owned(i32_),
            it.alloc_reference(i32_, RefKind::Shared),
            it.alloc_reference(i32_, RefKind::Unique),
            it.alloc_reference(i32_, RefKind::Alias),
            it.ptr(i32_, PtrKind::Safe, MutabilityState::Const),
            it.ptr(i32_, PtrKind::Safe, MutabilityState::Mut),
            it.ptr(i32_, PtrKind::Unsafe, MutabilityState::Const),
            it.tuple(&[]),
            it.tuple(&[i32_]),
            it.tuple(&[i32_, u8_]),
            it.tuple(&[u8_, i32_]),
            it.func(&[i32_], u8_),
            it.func(&[u8_], i32_),
            it.alloc_array(&w, i32_, ArrayLength::Known(4)),
            it.alloc_array(&w, i32_, ArrayLength::Known(5)),
            it.alloc_array(&w, i32_, ArrayLength::Const(w.key("N"))),
            it.alloc_array(
                &w,
                i32_,
                ArrayLength::Param {
                    owner: w.key("Vec"),
                    index: 0,
                },
            ),
            it.alloc_param(&w, w.key("Vec"), 0),
            it.alloc_param(&w, w.key("Vec"), 1),
            it.alloc_param(&w, w.key("Map"), 0),
            it.self_ty(&w, w.key("Show")),
            it.alloc_dyn_bounds(&w, &[(w.key("Show"), &[])]),
            it.alloc_dyn_bounds(&w, &[(w.key("Eq"), &[])]),
        ];
        let fps: std::collections::HashSet<u128> =
            all.iter().map(|t| t.get_fingerprint()).collect();
        assert_eq!(
            fps.len(),
            all.len(),
            "fingerprint collision between distinct types"
        );
        let nodes: std::collections::HashSet<*const ()> = all
            .iter()
            .map(|t| t.0 as *const TypeNode<'_> as *const ())
            .collect();
        assert_eq!(
            nodes.len(),
            all.len(),
            "distinct types must be distinct nodes"
        );
    }

    #[test]
    fn fingerprint_ignores_numbering_and_construction_order() {
        let (bump_a, pool_a) = (new_bump(), new_pool());
        let (bump_b, pool_b) = (new_bump(), new_pool());
        let it_a = GraphTypeInterner::new(&bump_a, pool_a.clone());
        let it_b = GraphTypeInterner::new(&bump_b, pool_b.clone());
        let (wa, wb) = (world_a(), world_b());
        assert_ne!(
            wa.key("Vec"),
            wb.key("Vec"),
            "the two worlds must number items differently"
        );

        for p in [
            GraphPrimitive::U128,
            GraphPrimitive::Char,
            GraphPrimitive::Never,
        ] {
            let t = it_b.alloc_graph_primitive(p);
            let _ = it_b.alloc_adt(&wb, wb.key("Eq"), &[t]);
        }

        let a = complex(&it_a, &wa, &pool_a);
        let b = complex(&it_b, &wb, &pool_b);
        assert_eq!(a.get_fingerprint(), b.get_fingerprint());
        assert_eq!(a.get_flags(), b.get_flags());
    }

    #[test]
    fn flags_propagate_bottom_up() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool.clone());
        let w = world_a();
        let int = it.alloc_graph_primitive(GraphPrimitive::I32);
        assert_eq!(int.get_flags(), TypeFlags::EMPTY);

        let p = it.alloc_param(&w, w.key("Vec"), 0);
        assert!(p.has_generic_param() && !p.has_receiver_ty() && !p.has_error());
        let nested = it.alloc_adt(&w, w.key("Map"), &[int, it.slice(it.nullable(p))]);
        assert!(nested.has_generic_param() && nested.needs_subst());

        let s = it.self_ty(&w, w.key("Show"));
        assert!(s.has_receiver_ty() && !s.has_generic_param() && s.needs_subst());

        let e = it.error();
        let wrapped = it.tuple(&[int, it.alloc_reference(e, RefKind::Shared)]);
        assert!(wrapped.has_error() && !wrapped.needs_subst());

        let const_len = it.alloc_array(&w, int, ArrayLength::Const(w.key("N")));
        assert!(const_len.get_flags().contains(TypeFlags::HAS_CONST_LEN));
        assert!(!const_len.has_generic_param());
        let len_param = it.alloc_array(
            &w,
            int,
            ArrayLength::Param {
                owner: w.key("Vec"),
                index: 0,
            },
        );
        assert!(
            len_param.has_generic_param(),
            "a const-generic length is an unresolved parameter"
        );

        let anon = it.alloc_anon_struct(&[GraphField {
            name: name(&pool, "f"),
            ty: p,
            visibility: Visibility::Public,
            manual: false,
        }]);
        assert!(anon.has_generic_param());
        let en = it.alloc_anon_enum(&[VariantSpec {
            name: name(&pool, "V"),
            fields: &[GraphField {
                name: name(&pool, "f"),
                ty: e,
                visibility: Visibility::Public,
                manual: false,
            }],
        }]);
        assert!(en.has_error());
    }

    #[test]
    fn dyn_bounds_ignore_order_and_duplicates() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool);
        let w = world_a();
        let int = it.alloc_graph_primitive(GraphPrimitive::I32);
        let show = (w.key("Show"), &[][..]);
        let eq = (w.key("Eq"), &[int][..]);

        let ab = it.alloc_dyn_bounds(&w, &[show, eq]);
        let ba = it.alloc_dyn_bounds(&w, &[eq, show]);
        let dup = it.alloc_dyn_bounds(&w, &[show, eq, show]);
        assert_eq!(ab, ba);
        assert_eq!(ab, dup);
        let GraphTypeKind::Dyn(bounds) = ab.get_kind() else {
            panic!("not a dyn")
        };
        assert_eq!(bounds.len(), 2);

        assert_ne!(ab, it.alloc_dyn_bounds(&w, &[show]));
        assert_ne!(
            it.alloc_dyn_bounds(&w, &[(w.key("Eq"), &[int])]),
            it.alloc_dyn_bounds(
                &w,
                &[(w.key("Eq"), &[it.alloc_graph_primitive(GraphPrimitive::U8)])]
            ),
            "interface arguments are part of a bound"
        );
    }

    #[test]
    fn anonymous_struct_identity() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool.clone());
        let (x, y) = (name(&pool, "x"), name(&pool, "y"));
        let (i, u) = (
            it.alloc_graph_primitive(GraphPrimitive::I32),
            it.alloc_graph_primitive(GraphPrimitive::U8),
        );
        let field = |n, ty, visibility, manual| GraphField {
            name: n,
            ty,
            visibility,
            manual,
        };
        let base = [
            field(x, i, Visibility::Public, false),
            field(y, u, Visibility::Public, false),
        ];
        let s = it.alloc_anon_struct(&base);
        assert_eq!(s, it.alloc_anon_struct(&base));

        let swapped = [base[1], base[0]];
        assert_ne!(s, it.alloc_anon_struct(&swapped), "field order is layout");
        assert_ne!(
            s,
            it.alloc_anon_struct(&[base[0], field(y, u, Visibility::Private, false)]),
            "visibility is part of the identity"
        );
        assert_ne!(
            s,
            it.alloc_anon_struct(&[base[0], field(y, u, Visibility::Public, true)]),
            "`manual` is part of the identity"
        );
        assert_ne!(
            s,
            it.alloc_anon_struct(&[
                base[0],
                field(name(&pool, "z"), u, Visibility::Public, false)
            ]),
            "field names are part of the identity"
        );

        let one = [VariantSpec {
            name: x,
            fields: &base[..1],
        }];
        let two = [VariantSpec {
            name: y,
            fields: &base[..1],
        }];
        assert_eq!(it.alloc_anon_enum(&one), it.alloc_anon_enum(&one));
        assert_ne!(it.alloc_anon_enum(&one), it.alloc_anon_enum(&two));
    }

    #[test]
    fn parameters_are_scoped_to_their_owner() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool);
        let w = world_a();
        let int = it.alloc_graph_primitive(GraphPrimitive::I32);

        let vec_t = it.alloc_param(&w, w.key("Vec"), 0);
        let map_t = it.alloc_param(&w, w.key("Map"), 0);
        assert_ne!(vec_t, map_t);

        // Instantiating `Vec` must leave `Map`'s parameter alone, and say so.
        let both = it.tuple(&[vec_t, map_t]);
        let out = it.substitute(&w, both, |hole| match hole {
            Hole::Param { owner, index: 0 } if owner == w.key("Vec") => Some(Fill::Type(int)),
            _ => None,
        });
        assert_eq!(out, it.tuple(&[int, map_t]));
        assert!(
            out.has_generic_param(),
            "the leaked parameter must stay visible"
        );
    }

    #[test]
    fn substitute_matches_direct_construction_and_is_idempotent() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool.clone());
        let w = world_a();
        let (int, string) = (
            it.alloc_graph_primitive(GraphPrimitive::I32),
            it.alloc_graph_primitive(GraphPrimitive::Str),
        );

        let t = it.alloc_param(&w, w.key("Map"), 0);
        let u = it.alloc_param(&w, w.key("Map"), 1);
        let this = it.self_ty(&w, w.key("Show"));
        let generic = it.alloc_adt(
            &w,
            w.key("Map"),
            &[
                it.alloc_reference(t, RefKind::Unique),
                it.alloc_dyn_bounds(&w, &[(w.key("Eq"), &[u])]),
            ],
        );
        let generic = it.tuple(&[
            generic,
            it.func(&[t], u),
            it.alloc_anon_struct(&[GraphField {
                name: name(&pool, "me"),
                ty: this,
                visibility: Visibility::Private,
                manual: true,
            }]),
        ]);

        let fill = |hole: Hole| match hole {
            Hole::Param { index: 0, .. } => Some(Fill::Type(int)),
            Hole::Param { index: 1, .. } => Some(Fill::Type(string)),
            Hole::ReceiverTy { .. } => Some(Fill::Type(int)),
            _ => None,
        };
        let done = it.substitute(&w, generic, fill);

        let expected = it.tuple(&[
            it.alloc_adt(
                &w,
                w.key("Map"),
                &[
                    it.alloc_reference(int, RefKind::Unique),
                    it.alloc_dyn_bounds(&w, &[(w.key("Eq"), &[string])]),
                ],
            ),
            it.func(&[int], string),
            it.alloc_anon_struct(&[GraphField {
                name: name(&pool, "me"),
                ty: int,
                visibility: Visibility::Private,
                manual: true,
            }]),
        ]);
        assert_eq!(done, expected);
        assert!(!done.needs_subst());

        let mut asked = 0;
        let again = it.substitute(&w, done, |_| {
            asked += 1;
            None
        });
        assert_eq!(again, done);
        assert_eq!(asked, 0, "a type without holes must not be walked");
    }

    #[test]
    fn partial_substitution_reports_what_is_left() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool);
        let w = world_a();
        let int = it.alloc_graph_primitive(GraphPrimitive::I32);
        let (t, u) = (
            it.alloc_param(&w, w.key("Map"), 0),
            it.alloc_param(&w, w.key("Map"), 1),
        );
        let pair = it.alloc_adt(&w, w.key("Map"), &[t, u]);

        let half = it.substitute(&w, pair, |hole| match hole {
            Hole::Param { index: 0, .. } => Some(Fill::Type(int)),
            _ => None,
        });
        assert_eq!(half, it.alloc_adt(&w, w.key("Map"), &[int, u]));
        assert!(half.has_generic_param());

        let full = it.substitute(&w, half, |_| Some(Fill::Type(int)));
        assert_eq!(full, it.alloc_adt(&w, w.key("Map"), &[int, int]));
        assert!(!full.has_generic_param());
    }

    #[test]
    fn const_length_normalization() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool);
        let w = world_a();
        let u8_ = it.alloc_graph_primitive(GraphPrimitive::U8);

        let named = it.alloc_array(&w, u8_, ArrayLength::Const(w.key("N")));
        let literal = it.alloc_array(&w, u8_, ArrayLength::Known(4));
        assert_ne!(named, literal, "before normalization they differ");
        assert!(named.get_flags().contains(TypeFlags::HAS_CONST_LEN));

        let nested = it.slice(it.alloc_adt(&w, w.key("Vec"), &[named]));
        let expected = it.slice(it.alloc_adt(&w, w.key("Vec"), &[literal]));

        assert_eq!(it.normalize(&w, nested, |_| None), nested);

        let n = w.key("N");
        let out = it.normalize(&w, nested, |key| (key == n).then_some(4));
        assert_eq!(out, expected);
        assert!(!out.get_flags().intersects(TypeFlags::HAS_CONST_LEN));

        let mut asked = 0;
        let _ = it.normalize(&w, expected, |_| {
            asked += 1;
            None
        });
        assert_eq!(asked, 0);
    }

    #[test]
    fn const_generic_length_is_substituted() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool);
        let w = world_a();
        let u8_ = it.alloc_graph_primitive(GraphPrimitive::U8);

        let buf = it.alloc_array(
            &w,
            u8_,
            ArrayLength::Param {
                owner: w.key("Vec"),
                index: 0,
            },
        );
        let out = it.substitute(&w, buf, |hole| match hole {
            Hole::ArrayLengthParam { index: 0, .. } => {
                Some(Fill::ArrayLength(ArrayLength::Known(16)))
            }
            _ => None,
        });
        assert_eq!(out, it.alloc_array(&w, u8_, ArrayLength::Known(16)));
        assert!(!out.has_generic_param());
    }

    #[test]
    fn error_is_its_own_type_and_substitution_keeps_it() {
        let (bump, pool) = (new_bump(), new_pool());
        let it = GraphTypeInterner::new(&bump, pool);
        let w = world_a();
        let int = it.alloc_graph_primitive(GraphPrimitive::I32);

        let e = it.error();
        assert!(e.is_error() && e.has_error());
        assert_ne!(e, it.alloc_graph_primitive(GraphPrimitive::Void));

        let t = it.alloc_param(&w, w.key("Vec"), 0);
        let mixed = it.tuple(&[t, e]);
        let out = it.substitute(&w, mixed, |_| Some(Fill::Type(int)));
        assert_eq!(out, it.tuple(&[int, e]));
        assert!(out.has_error());
    }
}
