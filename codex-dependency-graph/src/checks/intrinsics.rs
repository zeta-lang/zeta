use crate::graph_type::{GraphPrimitive, GraphType, GraphTypeInterner, PtrKind};
use ir::ast::MutabilityState;

/// How an intrinsic's result type is determined.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IntrinsicResult {
    Primitive(GraphPrimitive),
    /// The first explicit type argument (`$reinterpret<T>(x)`).
    FirstTypeArg,
    /// The first type argument, else the pointee of the first argument.
    PointeeOfFirstArg,
    /// The pointee of the first argument, which is `&place`.
    ReferentOfFirstArg,
    /// `^T` becomes `*mut T` (or `[]E` for `^[]E`).
    LeakOfFirstArg,
    /// `$own(p, alloc)` is `^T` and `$own(p, alloc, len, cap)` is `^[]T`, for `p: [*]mut T`.
    OwnOfFirstArg,
}

/// Methods every slice and array has without any impl: `xs.write_uninit(i, v)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SliceMethod {
    WriteUninit,
    WriteUninitAll,
    GetUnchecked,
}

impl SliceMethod {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "write_uninit" => Self::WriteUninit,
            "write_uninit_all" => Self::WriteUninitAll,
            "get_unchecked" => Self::GetUnchecked,
            _ => return None,
        })
    }

    pub fn arity(self) -> usize {
        match self {
            Self::WriteUninit => 2,
            Self::WriteUninitAll | Self::GetUnchecked => 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IntrinsicInfo {
    pub kind: IntrinsicKind,
    pub name: &'static str,
    pub doc: &'static str,
    pub result: IntrinsicResult,
    /// The number of value arguments, when it is fixed.
    pub arity: Option<usize>,
}

macro_rules! intrinsics {
    ($(
        $(#[doc = $doc:literal])+
        $kind:ident = $name:literal, result: $result:expr, arity: $arity:expr;
    )*) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum IntrinsicKind {
            $( $(#[doc = $doc])+ $kind, )*
        }

        pub static INTRINSICS: &[IntrinsicInfo] = &[
            $( IntrinsicInfo {
                kind: IntrinsicKind::$kind,
                name: $name,
                doc: concat!($($doc, "\n"),+),
                result: $result,
                arity: $arity,
            }, )*
        ];
    };
}

use IntrinsicResult::{
    FirstTypeArg, LeakOfFirstArg, OwnOfFirstArg, PointeeOfFirstArg, ReferentOfFirstArg,
};

intrinsics! {
    /// The size of `T` in bytes.
    SizeOf = "sizeof", result: IntrinsicResult::Primitive(GraphPrimitive::Usize), arity: Some(0);
    /// The alignment of `T` in bytes.
    AlignOf = "alignof", result: IntrinsicResult::Primitive(GraphPrimitive::Usize), arity: Some(0);
    /// Asserts that the pointer `p` is aligned for its pointee.
    AssertAlign = "assert_align", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(1);
    /// The name of `T` as a string.
    TypeName = "type_name", result: IntrinsicResult::Primitive(GraphPrimitive::Str), arity: Some(0);
    /// A spin-loop hint to the processor.
    CpuRelax = "cpu_relax", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(0);
    /// Never returns and reaching this statement will panic.
    Unreachable = "unreachable", result: IntrinsicResult::Primitive(GraphPrimitive::Never), arity: Some(0);
    /// The bits of `x` as a `T`.
    Reinterpret = "reinterpret", result: FirstTypeArg, arity: Some(1);
    /// Stores `value` in `place` and returns what was there.
    Replace = "replace", result: ReferentOfFirstArg, arity: Some(2);
    /// Gives up an owned pointer without freeing it, returning a mutable raw pointer (the slice itself for `^[]E`).
    Leak = "leak", result: LeakOfFirstArg, arity: Some(1);
    /// A function as a raw code pointer.
    FuncPtr = "func_ptr", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: None;
    /// Runs the destructor of the value `p` points to.
    DropInPlace = "drop_in_place", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(1);
    /// Consumes `x` without running its destructor.
    MemForget = "mem_forget", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(1);
    /// Marks the memory `p` points to as initialized.
    AssumeInit = "assume_init", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(1);
    /// An atomic read of `*p`.
    AtomicLoad = "atomic_load", result: FirstTypeArg, arity: None;
    /// An atomic write of `v` to `*p`.
    AtomicStore = "atomic_store", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: None;
    /// Atomically stores `v`, returning the old value.
    AtomicSwap = "atomic_swap", result: FirstTypeArg, arity: None;
    /// Compare-and-swap operation that returns the value that was in `*p`.
    AtomicCas = "atomic_cas", result: FirstTypeArg, arity: None;
    /// Atomically adds, returning the old value.
    AtomicFetchAdd = "atomic_fetch_add", result: FirstTypeArg, arity: None;
    /// Atomically subtracts, returning the old value.
    AtomicFetchSub = "atomic_fetch_sub", result: FirstTypeArg, arity: None;
    /// Atomic bitwise and, returning the old value.
    AtomicFetchAnd = "atomic_fetch_and", result: FirstTypeArg, arity: None;
    /// Atomic bitwise or, returning the old value.
    AtomicFetchOr = "atomic_fetch_or", result: FirstTypeArg, arity: None;
    /// Atomic bitwise xor, returning the old value.
    AtomicFetchXor = "atomic_fetch_xor", result: FirstTypeArg, arity: None;
    /// A memory fence, which is a barrier instruction that forces the CPU to enforce an ordering constraint on memory operations, ensuring operations before the fence complete before those after it.
    AtomicFence = "atomic_fence", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(0);
    /// Reads the value `p` points to.
    PtrRead = "ptr_read", result: PointeeOfFirstArg, arity: Some(1);
    /// Writes `v` to the place `p` points to.
    PtrWrite = "ptr_write", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(2);
    /// Copies `n` elements assuming the ranges can overlap.
    PtrCopy = "ptr_copy", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(3);
    /// Copies `n` elements assuming the ranges cannot overlap.
    PtrCopyNonoverlapping = "ptr_copy_nonoverlapping", result: IntrinsicResult::Primitive(GraphPrimitive::Void), arity: Some(3);
    /// Takes ownership of a pointer and its allocator and turns it into an owned pointer that's freed by the compiler.
    Own = "own", result: OwnOfFirstArg, arity: None;

}

pub fn lookup_intrinsic(name: &str) -> Option<IntrinsicKind> {
    INTRINSICS.iter().find(|i| i.name == name).map(|i| i.kind)
}

impl IntrinsicKind {
    pub fn info(self) -> &'static IntrinsicInfo {
        &INTRINSICS[self as usize]
    }

    pub fn name(self) -> &'static str {
        self.info().name
    }

    pub fn doc(self) -> &'static str {
        self.info().doc
    }

    pub fn result(self) -> IntrinsicResult {
        self.info().result
    }

    /// The number of value arguments, when the intrinsic has a fixed arity.
    pub fn arity(self) -> Option<usize> {
        self.info().arity
    }

    /// The index of the argument that must have the type the first argument refers to, such as a $replace(&place, value)
    pub fn matches_first_referent(self) -> Option<usize> {
        match self {
            Self::Replace => Some(1),
            _ => None,
        }
    }
}

pub fn leak_result<'bump>(
    it: &GraphTypeInterner<'bump>,
    inner: GraphType<'bump>,
) -> GraphType<'bump> {
    match inner.get_kind() {
        crate::graph_type::GraphTypeKind::Slice(_) => inner,
        _ => it.ptr(inner, PtrKind::Unsafe, MutabilityState::Mut),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalog_is_indexed_by_kind() {
        for (i, info) in INTRINSICS.iter().enumerate() {
            assert_eq!(info.kind as usize, i, "{} is out of order", info.name);
        }
    }

    #[test]
    fn names_are_unique_and_found_again() {
        for info in INTRINSICS {
            assert_eq!(lookup_intrinsic(info.name), Some(info.kind));
            assert_eq!(INTRINSICS.iter().filter(|o| o.name == info.name).count(), 1);
        }
        assert_eq!(lookup_intrinsic("sizeof"), Some(IntrinsicKind::SizeOf));
        assert_eq!(lookup_intrinsic("size_of"), None);
    }

    #[test]
    fn every_entry_is_documented() {
        for info in INTRINSICS {
            assert!(
                info.doc.contains(info.name),
                "{} lacks a doc line",
                info.name
            );
        }
    }
}
