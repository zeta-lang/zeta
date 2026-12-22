use std::sync::Arc;

use ir::{
    ast::{MutabilityState, RefKind, Type as AstType, Visibility},
    hir::StrId,
    span::SourceSpan,
};

use crate::{
    checks::{BodyTypes, ExprId, collect::InstanceId},
    graph_type::{GraphPrimitive, GraphType, GraphTypeInterner, PtrKind, StableIds},
    infer::Head,
    nodes::ItemKey,
};

use super::intrinsics::IntrinsicKind;

/// A written type's parameters `_` becomes:
///
/// `Param { owner, index: PLACEHOLDER_BASE + n }`
///
/// of the body's own item, and inference instantiates them as fresh
/// variables. No real generic parameter has an index this large.
pub const PLACEHOLDER_BASE: u32 = 1 << 24;

/// A type written in the body (`let x: Vec<_>`, `as T`, `f<T>(..)`), converted.
#[derive(Clone, Copy, Debug)]
pub struct LoweredType<'bump> {
    pub ty: GraphType<'bump>,
    /// How many `_` placeholders it contains, numbered from [`PLACEHOLDER_BASE`].
    pub placeholders: u32,
}

/// What a name refers to in value position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ValueRes {
    Func(ItemKey),
    Const(ItemKey),
    Static(ItemKey),
    Adt(ItemKey),
    Interface(ItemKey),
    Module,
    Missing,
    Ambiguous,
}

#[derive(Clone, Debug)]
pub struct GenericInfo<'bump> {
    pub owner: ItemKey,
    pub name: StrId,
    pub is_const: bool,
    pub default: Option<GraphType<'bump>>,
    pub bounds: Vec<GraphType<'bump>>,
}

#[derive(Clone, Debug)]
pub struct FieldInfo<'bump> {
    pub name: StrId,
    pub ty: GraphType<'bump>,
    pub visibility: Visibility,
}

#[derive(Clone, Debug)]
pub struct VariantInfo<'bump> {
    pub name: StrId,
    pub fields: Vec<FieldInfo<'bump>>,
}

#[derive(Clone, Debug)]
pub enum AdtShape<'bump> {
    Struct(Vec<FieldInfo<'bump>>),
    Enum(Vec<VariantInfo<'bump>>),
}

/// A struct or enum. Field types are in terms of `Param { owner: def, .. }`.
#[derive(Clone, Debug)]
pub struct AdtInfo<'bump> {
    pub def: ItemKey,
    pub generics: Vec<GenericInfo<'bump>>,
    pub shape: AdtShape<'bump>,
}

/// How a method takes `this`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThisMode {
    Value,
    Ref(RefKind),
    Ptr {
        safety: PtrKind,
        mutability: MutabilityState,
    },
}

#[derive(Clone, Debug)]
pub struct ParamInfo<'bump> {
    pub name: StrId,
    pub ty: GraphType<'bump>,
    pub has_default: bool,
}

/// A function's signature. Types are in terms of `Param { owner: self.owner, .. }`
/// (and, for a method, its container's parameters).
#[derive(Clone, Debug)]
pub struct FunctionSignature<'bump> {
    pub owner: ItemKey,
    pub generics: Vec<GenericInfo<'bump>>,
    pub this: Option<ThisMode>,
    pub params: Vec<ParamInfo<'bump>>,
    pub ret: GraphType<'bump>,
}

#[derive(Clone, Debug)]
pub struct ImplInfo<'bump> {
    pub item: ItemKey,
    pub generics: Vec<GenericInfo<'bump>>,
    pub target: GraphType<'bump>,
}

/// Where a method was found.
#[derive(Clone, Debug)]
pub enum Container<'bump> {
    ImplDecl(ImplInfo<'bump>),
    InterfaceDecl {
        interface: ItemKey,
        args: Vec<GraphType<'bump>>,
    },
    Default {
        impl_info: ImplInfo<'bump>,
        interface: ItemKey,
        args: Vec<GraphType<'bump>>,
    },
}

/// The result of a function lookup based on the name.
#[derive(Clone, Debug)]
pub struct MethodCandidate<'bump> {
    pub func: ItemKey,
    pub sig: Arc<FunctionSignature<'bump>>,
    pub container: Container<'bump>,
}

#[derive(Clone, Debug)]
pub struct InterfaceImpl<'bump> {
    pub impl_info: ImplInfo<'bump>,
    pub interface_args: Vec<GraphType<'bump>>,
}

#[derive(Clone, Debug)]
pub enum BoundSatisfactionCandidate<'bump> {
    Impl(InterfaceImpl<'bump>),
    Bound { args: Vec<GraphType<'bump>> },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LangItem {
    /// `a..<b` and excludes `b`
    Range,
    /// `a..=b` and includes `b`
    RangeInclusive,
}

/// What a field name means on a value that has no declared fields.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BuiltinField {
    /// A tuple position: `pair.0`.
    Index(usize),
    /// `.len`
    Len,
    /// `.cap`
    Cap,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AutoInterface {
    Send,
    Sync,
}

pub trait ProgramBodyQueries<'a, 'bump>: StableIds {
    fn get_interner(&self) -> &GraphTypeInterner<'bump>;

    /// The item whose body is being inferred.
    fn get_owner(&self) -> ItemKey;

    /// The impl's target type, aka, `This`
    fn get_receiver_type(&self) -> Option<GraphType<'bump>>;

    /// A type written in the body
    fn lower_type(&self, ty: &AstType<'a, 'a>) -> LoweredType<'bump>;

    /// Find where a type is with a name, path and location
    fn resolve_value(&self, path: &[StrId], name: StrId, at: SourceSpan<'a>) -> ValueRes;

    /// The type of a `const` or `static`
    fn value_type(&self, item: ItemKey) -> GraphType<'bump>;

    fn find_adt(&self, def: ItemKey) -> Option<Arc<AdtInfo<'bump>>>;

    fn get_func_signature(&self, func: ItemKey) -> Option<Arc<FunctionSignature<'bump>>>;

    fn find_methods_named(&self, head: &Head<'bump>, name: StrId) -> Vec<MethodCandidate<'bump>>;

    /// Every way a type with this head could implement `interface`
    fn find_implementations(
        &self,
        interface: ItemKey,
        head: &Head<'bump>,
    ) -> Vec<BoundSatisfactionCandidate<'bump>>;

    /// Classifies a field name that is not a declared field (`0`, `len`, `cap`).
    fn find_builtin_field(&self, name: StrId) -> BuiltinField;

    fn get_lang_item(&self, item: LangItem) -> Option<ItemKey>;

    fn get_intrinsic(&self, name: StrId) -> Option<IntrinsicKind>;

    fn get_auto_interface_kind(&self, interface: ItemKey) -> Option<AutoInterface>;

    fn get_auto_interface(&self, _kind: AutoInterface) -> Option<ItemKey> {
        None
    }

    fn find_generic_bounds(&self, _owner: ItemKey, _index: u32) -> Vec<GraphType<'bump>> {
        Vec::new()
    }

    fn this_name(&self) -> StrId {
        StrId::from_static("this")
    }

    fn is_auto_interface(&self, _interface: ItemKey) -> bool {
        false
    }
}

/// The primitives that are integers.
pub fn is_integer_prim(p: GraphPrimitive) -> bool {
    matches!(
        p,
        GraphPrimitive::I8
            | GraphPrimitive::I16
            | GraphPrimitive::I32
            | GraphPrimitive::I64
            | GraphPrimitive::I128
            | GraphPrimitive::U8
            | GraphPrimitive::U16
            | GraphPrimitive::U32
            | GraphPrimitive::U64
            | GraphPrimitive::U128
            | GraphPrimitive::Isize
            | GraphPrimitive::Usize
    )
}

pub fn is_float_prim(p: GraphPrimitive) -> bool {
    matches!(p, GraphPrimitive::F32 | GraphPrimitive::F64)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenericLayoutFrame {
    pub(crate) owner: ItemKey,
    pub(crate) param_count: u32,
}

/// How an item's flat argument list is laid out.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GenericLayout {
    pub owner: Option<ItemKey>,
    pub frames: Vec<GenericLayoutFrame>,
}

impl GenericLayout {
    pub fn len(&self) -> usize {
        usize::from(self.owner.is_some())
            + self
                .frames
                .iter()
                .map(|frame| frame.param_count as usize)
                .sum::<usize>()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get_receiver_ty_slot(&self, owner: ItemKey) -> Option<usize> {
        (self.owner == Some(owner)).then_some(0)
    }

    pub fn param_slot(&self, owner: ItemKey, index: u32) -> Option<usize> {
        let mut start = usize::from(self.owner.is_some());
        for frame in &self.frames {
            if frame.owner == owner {
                return (index < frame.param_count).then(|| start + index as usize);
            }
            start += frame.param_count as usize;
        }
        None
    }
}

/// Which function runs when an interface method is called on a concrete type.
#[derive(Clone, Debug)]
pub enum ImplMethod<'bump> {
    /// The implementation's own definition.
    Impl {
        func: ItemKey,
        impl_args: Vec<super::GenericArg<'bump>>,
    },
    /// The function has a default method which is not implemented by this implementation.
    Default,
    /// The type doesn't implement the interface.
    Missing,
}

pub trait ProgramInstanceQueries<'a, 'bump>: StableIds {
    fn get_interner(&self) -> &GraphTypeInterner<'bump>;

    fn get_layout(&self, item: ItemKey) -> Arc<GenericLayout>;

    /// The inferred body of `item` (if it exists)
    fn body_types(&self, item: ItemKey) -> Option<Arc<BodyTypes<'a, 'bump>>>;

    /// Picks the impl method an interface call reaches for a concrete receiver.
    fn resolve_interface_method(
        &self,
        interface: ItemKey,
        interface_args: &[GraphType<'bump>],
        self_ty: GraphType<'bump>,
        method: ItemKey,
    ) -> ImplMethod<'bump>;

    /// The methods callable on `dyn interface`.
    fn find_vtable_methods(&self, interface: ItemKey) -> Vec<ItemKey>;

    fn take_probes(&self) -> Vec<crate::nodes::ProbeKey> {
        Vec::new()
    }
}

/// An expression of an instance's body, for pointing diagnostics at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Site {
    pub instance: InstanceId,
    pub expr: ExprId,
}
