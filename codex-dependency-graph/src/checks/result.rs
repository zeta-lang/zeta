use ir::{
    ast::{MutabilityState, RefKind},
    hir::StrId,
    ir_hasher::FxHashMap,
    span::SourceSpan,
};

use crate::{
    checks::{ContainerKind, GenericArg, env::ValueRes},
    graph_type::{GraphPrimitive, GraphType, PtrKind},
    nodes::ItemKey,
};

use super::{
    diag::InferDiag,
    ids::{ExprId, PatternId},
    intrinsics::IntrinsicKind,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct LocalId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LocalKind {
    FuncParam,
    This,
    Let,
    Pattern,
    ClosureParam,
}

#[derive(Clone, Copy, Debug)]
pub enum LocalName {
    Name(StrId),
    This,
}

#[derive(Clone, Debug)]
pub struct LocalInfo<'a, 'bump> {
    pub name: LocalName,
    pub span: SourceSpan<'a>,
    pub ty: GraphType<'bump>,
    pub mutable: bool,
    pub kind: LocalKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DerefKind {
    Ref,
    Owned,
    Ptr,
}

/// A conversion inserted between an expression and its use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Adjustment {
    /// Auto-dereference a reference or owned pointer.
    Deref(DerefKind),
    /// Take a reference to the (dereferenced) receiver.
    Autoref(RefKind),
    /// Take a raw pointer to the receiver, for a method that takes one.
    AutoPtr {
        safety: PtrKind,
        mutability: MutabilityState,
    },
    /// `&mut T` used as `&alias T` or `&T`, `&alias T` used as `&T`.
    Downgrade(RefKind),
    /// `&[N]T` used as `&[]T`.
    Unsize,
    /// A diverging expression used where a value is expected.
    NeverToAny,
    /// `T` used as `T?`.
    ToNullable,
    /// Field access through `T?`: inference lets it through and the flow-sensitive
    /// checker must prove the value is non-null here.
    AssumeNonNull,
    /// A smaller integer used as a larger one of the same signedness.
    WidenInt(GraphPrimitive),
    NullableOwnedToRef(RefKind),
    UnsizeDyn(crate::nodes::ItemKey),
}

/// Which field an access resolved to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FieldRef {
    Struct {
        adt: ItemKey,
        index: u32,
    },
    Anon {
        index: u32,
    },
    Tuple {
        index: u32,
    },
    /// The builtin `.len` of slices and arrays.
    Len,
    /// The builtin `.cap` of owned slices.
    Cap,
}

/// What a call or a function-valued name resolved to.
#[derive(Clone, Debug)]
pub enum Callee<'bump> {
    Func {
        func: ItemKey,
        /// The function's own generic arguments (types and const lengths).
        generic_args: Vec<GenericArg<'bump>>,
        /// The impl or interface it came from, with its arguments, if the function is a method.
        container: Option<CalleeContainer<'bump>>,
    },
    /// A call through a value of function type.
    Value,
    /// A struct literal.
    Struct {
        adt: ItemKey,
        args: Vec<GraphType<'bump>>,
    },
    /// `Enum.Variant(..)`.
    Variant {
        adt: ItemKey,
        variant: u32,
        args: Vec<GraphType<'bump>>,
    },
    Intrinsic {
        kind: IntrinsicKind,
        type_args: Vec<GraphType<'bump>>,
    },
    SliceMethod(super::intrinsics::SliceMethod),
}

#[derive(Clone, Debug)]
pub struct CalleeContainer<'bump> {
    pub owner: ItemKey,
    pub owner_args: Vec<GenericArg<'bump>>,
    pub container_kind: ContainerKind,
    pub receiver_ty: GraphType<'bump>,
}

/// The inferred types of one body.
#[derive(Debug)]
pub struct BodyTypes<'a, 'bump> {
    pub exprs: Vec<GraphType<'bump>>,
    pub patterns: Vec<GraphType<'bump>>,
    pub locals: Vec<LocalInfo<'a, 'bump>>,
    pub pat_locals: FxHashMap<PatternId, LocalId>,
    pub callees: FxHashMap<ExprId, Callee<'bump>>,
    pub adjustments: FxHashMap<ExprId, Vec<Adjustment>>,
    pub coerced_tys: FxHashMap<ExprId, GraphType<'bump>>,
    pub fields: FxHashMap<ExprId, FieldRef>,
    pub uses: FxHashMap<ExprId, LocalId>,
    pub ret: GraphType<'bump>,
    pub values: FxHashMap<ExprId, ValueRes>,
}

impl<'a, 'bump> BodyTypes<'a, 'bump> {
    pub fn get_ty(&self, e: ExprId) -> GraphType<'bump> {
        self.exprs[e.index()]
    }

    pub fn get_pattern_ty(&self, p: PatternId) -> GraphType<'bump> {
        self.patterns[p.index()]
    }

    pub fn get_local(&self, l: LocalId) -> &LocalInfo<'a, 'bump> {
        &self.locals[l.0 as usize]
    }

    pub fn get_adjustments_of(&self, e: ExprId) -> &[Adjustment] {
        self.adjustments.get(&e).map_or(&[], Vec::as_slice)
    }

    pub fn get_final_ty(&self, e: ExprId) -> GraphType<'bump> {
        self.coerced_tys
            .get(&e)
            .copied()
            .unwrap_or_else(|| self.exprs[e.index()])
    }

    pub fn find_local_at_span(&self, name: StrId, span: SourceSpan<'a>) -> Option<LocalId> {
        self.locals
            .iter()
            .position(|l| {
                if let LocalName::Name(local_name) = l.name
                    && local_name == name
                {
                    l.span == span
                } else {
                    false
                }
            })
            .map(|i| LocalId(i as u32))
    }
}

#[derive(Debug)]
pub struct InferredBodyResult<'a, 'bump> {
    pub types: BodyTypes<'a, 'bump>,
    pub diags: Vec<InferDiag<'a, GraphType<'bump>>>,
}
