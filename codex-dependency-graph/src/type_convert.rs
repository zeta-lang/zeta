use ir::{
    ast::{Expr, Type, TypeKind},
    hir::StrId,
    span::SourceSpan,
};

use crate::{
    graph_type::{
        ArrayLength, Fill, GraphField, GraphPrimitive, GraphType, GraphTypeInterner, GraphTypeKind,
        Hole, PtrKind, StableIds, VariantSpec,
    },
    nodes::ItemKey,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeRes {
    Adt(ItemKey),
    Interface(ItemKey),
    Alias(ItemKey),
    ReceiverTy,
    GenericParam {
        owner: ItemKey,
        index: u32,
        is_const: bool,
    },
    Missing,
    Ambiguous(Vec<ItemKey>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueRes {
    Const(ItemKey),
    GenericParam { owner: ItemKey, index: u32 },
    Missing,
    Ambiguous(Vec<ItemKey>),
}

#[derive(Clone, Copy, Debug)]
pub enum ReceiverRes<'bump> {
    Type(GraphType<'bump>),
    Interface(ItemKey),
    None,
}

#[derive(Clone, Copy, Debug)]
pub struct GenericParam<'bump> {
    pub name: StrId,
    pub is_const: bool,
    pub default: Option<GraphType<'bump>>,
}

pub trait TypeResolver<'a, 'bump>: StableIds {
    /// Resolves `path::name` in the type and interface namespaces.
    fn resolve_type(&mut self, path: &[StrId], name: StrId) -> TypeRes;

    /// Resolves `path::name` as a constant. Const generic parameters win over items.
    fn resolve_value(&mut self, path: &[StrId], name: StrId) -> ValueRes;

    /// The declared generics of a struct, enum, interface or alias, in order.
    fn generics_of(&mut self, def: ItemKey, at: SourceSpan<'a>) -> Vec<GenericParam<'bump>>;

    /// What an alias expands to, in terms of its own parameters
    ///
    /// `Param { owner: alias, index }`
    fn find_alias_target(&mut self, alias: ItemKey, at: SourceSpan<'a>) -> GraphType<'bump>;

    fn get_receiver_ty(&mut self) -> ReceiverRes<'bump>;
}

/// A name the converter resolved, for go-to-definition, find-references and rename.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Occurrence<'a> {
    pub span: SourceSpan<'a>,
    pub target: OccurrenceTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OccurrenceTarget {
    Item(ItemKey),
    Param { owner: ItemKey, index: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeDiag<'a> {
    UnresolvedType {
        path: Vec<StrId>,
        name: StrId,
        span: SourceSpan<'a>,
    },
    UnresolvedValue {
        path: Vec<StrId>,
        name: StrId,
        span: SourceSpan<'a>,
    },
    Ambiguous {
        path: Vec<StrId>,
        name: StrId,
        candidates: Vec<ItemKey>,
        span: SourceSpan<'a>,
    },
    NotAnInterface {
        span: SourceSpan<'a>,
    },
    TooManyGenericArgs {
        expected: usize,
        found: usize,
        span: SourceSpan<'a>,
    },
    MissingGenericArgs {
        required: usize,
        found: usize,
        span: SourceSpan<'a>,
    },
    /// `T<i32>` where `T` is a generic parameter.
    GenericArgsOnParam {
        span: SourceSpan<'a>,
    },
    /// A const generic parameter written where a type is expected.
    ConstInTypePosition {
        span: SourceSpan<'a>,
    },
    ExpectedConstArg {
        span: SourceSpan<'a>,
    },
    ThisOutsideImpl {
        span: SourceSpan<'a>,
    },
    /// `_` nested inside a type.
    PlaceholderNotAllowed {
        span: SourceSpan<'a>,
    },
    /// Usage of `uf32`, `uf64`, `[]`
    Unsupported {
        what: &'static str,
        span: SourceSpan<'a>,
    },
    NegativeConst {
        value: i64,
        span: SourceSpan<'a>,
    },
    UnsupportedConstExpr {
        span: SourceSpan<'a>,
    },
    ConstEval {
        error: ConstEvalError,
        span: SourceSpan<'a>,
    },
}

/// Why a constant could not be evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstEvalError {
    Overflow,
    DivisionByZero,
    NotConstant,
}

pub fn len_arg<'bump>(
    it: &GraphTypeInterner<'bump>,
    ids: &dyn StableIds,
    len: ArrayLength,
) -> GraphType<'bump> {
    it.alloc_array(ids, it.alloc_graph_primitive(GraphPrimitive::Void), len)
}

pub fn as_len_arg(ty: GraphType<'_>) -> Option<ArrayLength> {
    match ty.get_kind() {
        GraphTypeKind::Array { inner, len }
            if matches!(inner.get_kind(), GraphTypeKind::Prim(GraphPrimitive::Void)) =>
        {
            Some(*len)
        }
        _ => None,
    }
}

pub fn fill_params<'bump>(
    owner: ItemKey,
    args: &[GraphType<'bump>],
    hole: Hole,
) -> Option<Fill<'bump>> {
    match hole {
        Hole::Param { owner: o, index } if o == owner => {
            args.get(index as usize).copied().map(Fill::Type)
        }
        Hole::ArrayLengthParam { owner: o, index } if o == owner => args
            .get(index as usize)
            .and_then(|&t| as_len_arg(t))
            .map(Fill::ArrayLength),
        _ => None,
    }
}

/// What a batch of conversions found besides the types themselves.
#[derive(Debug, Default)]
pub struct Converted<'a> {
    pub diags: Vec<TypeDiag<'a>>,
    pub occurrences: Vec<Occurrence<'a>>,
}

/// Converts any number of types in one scope, collecting their diagnostics and occurrences.
pub struct TypeConverter<'i, 'r, 'a, 'bump, R>
where
    R: TypeResolver<'a, 'bump>,
{
    it: &'i GraphTypeInterner<'bump>,
    resolver: &'r mut R,
    fallback: SourceSpan<'a>,
    placeholders: Option<Placeholders>,
    out: Converted<'a>,
}

struct Placeholders {
    owner: ItemKey,
    base: u32,
    count: u32,
}

impl<'i, 'r, 'a, 'bump, 't, R> TypeConverter<'i, 'r, 'a, 'bump, R>
where
    't: 'a,
    R: TypeResolver<'a, 'bump>,
{
    pub fn new(
        it: &'i GraphTypeInterner<'bump>,
        resolver: &'r mut R,
        fallback: SourceSpan<'a>,
    ) -> Self {
        Self {
            it,
            resolver,
            fallback,
            placeholders: None,
            out: Converted::default(),
        }
    }

    pub fn with_placeholders(mut self, owner: ItemKey, base: u32) -> Self {
        self.placeholders = Some(Placeholders {
            owner,
            base,
            count: 0,
        });
        self
    }

    pub fn placeholder_count(&self) -> u32 {
        self.placeholders.as_ref().map_or(0, |p| p.count)
    }

    pub fn finish(self) -> Converted<'a> {
        self.out
    }

    pub fn diags(&self) -> &[TypeDiag<'a>] {
        &self.out.diags
    }

    pub fn convert(&mut self, ty: &Type<'a, 't>) -> GraphType<'bump> {
        let inner = self.convert_kind(ty);
        if ty.nullable {
            self.it.nullable(inner)
        } else {
            inner
        }
    }

    /// Converts an annotation that may be `_`: `None` means "infer it".
    pub fn convert_annotation(&mut self, ty: &Type<'a, 't>) -> Option<GraphType<'bump>> {
        if matches!(ty.kind, TypeKind::Infer) && !ty.nullable {
            return None;
        }
        Some(self.convert(ty))
    }

    /// Converts an array length or other constant expression.
    ///
    /// A literal is a value, a name is a named const or a const generic parameter.
    /// Anything else isn't supported yet, it needs an anonymous const item that the
    /// const query can evaluate, such as `A :: [f(x.y())]u8` (the comptime engine would be responsible for evaluating this)
    ///
    /// `None` means a diagnostic was reported; the array type then becomes `Error`.
    pub fn convert_const_expr(&mut self, expr: &Expr<'a, 't>) -> Option<ArrayLength> {
        match expr {
            Expr::Number { value, span } => {
                if *value < 0 {
                    self.out.diags.push(TypeDiag::NegativeConst {
                        value: *value,
                        span: *span,
                    });
                    None
                } else {
                    Some(ArrayLength::Known(*value as u64))
                }
            }
            Expr::Ident { name, span } => self.convert_value_ref(&[], *name, *span),
            Expr::ModulePath { segments, span } => match segments.split_last() {
                Some((name, path)) => self.convert_value_ref(path, *name, *span),
                None => self.unsupported_const(*span),
            },
            Expr::ModuleAccess {
                segments,
                member,
                span,
            } => self.convert_value_ref(segments, *member, *span),
            other => self.unsupported_const(other.get_span()),
        }
    }

    fn unsupported_const(&mut self, span: SourceSpan<'a>) -> Option<ArrayLength> {
        self.out.diags.push(TypeDiag::UnsupportedConstExpr { span });
        None
    }

    fn span_of(&self, ty: &Type<'a, 't>) -> SourceSpan<'a> {
        if ty.span.line != 0 {
            ty.span
        } else {
            self.fallback
        }
    }

    fn error(&mut self, diag: TypeDiag<'a>) -> GraphType<'bump> {
        self.out.diags.push(diag);
        self.it.error()
    }

    fn occurrence(&mut self, span: SourceSpan<'a>, target: OccurrenceTarget) {
        self.out.occurrences.push(Occurrence { span, target });
    }

    fn convert_kind(&mut self, ty: &Type<'a, 't>) -> GraphType<'bump> {
        let it = self.it;
        let span = self.span_of(ty);

        match &ty.kind {
            TypeKind::I8 => it.alloc_graph_primitive(GraphPrimitive::I8),
            TypeKind::I16 => it.alloc_graph_primitive(GraphPrimitive::I16),
            TypeKind::I32 => it.alloc_graph_primitive(GraphPrimitive::I32),
            TypeKind::I64 => it.alloc_graph_primitive(GraphPrimitive::I64),
            TypeKind::I128 => it.alloc_graph_primitive(GraphPrimitive::I128),
            TypeKind::U8 => it.alloc_graph_primitive(GraphPrimitive::U8),
            TypeKind::U16 => it.alloc_graph_primitive(GraphPrimitive::U16),
            TypeKind::U32 => it.alloc_graph_primitive(GraphPrimitive::U32),
            TypeKind::U64 => it.alloc_graph_primitive(GraphPrimitive::U64),
            TypeKind::U128 => it.alloc_graph_primitive(GraphPrimitive::U128),
            TypeKind::Isize => it.alloc_graph_primitive(GraphPrimitive::Isize),
            TypeKind::Usize => it.alloc_graph_primitive(GraphPrimitive::Usize),
            TypeKind::F32 => it.alloc_graph_primitive(GraphPrimitive::F32),
            TypeKind::F64 => it.alloc_graph_primitive(GraphPrimitive::F64),
            TypeKind::Boolean => it.alloc_graph_primitive(GraphPrimitive::Bool),
            TypeKind::Char => it.alloc_graph_primitive(GraphPrimitive::Char),
            TypeKind::String => it.alloc_graph_primitive(GraphPrimitive::Str),
            TypeKind::Void => it.alloc_graph_primitive(GraphPrimitive::Void),
            TypeKind::Never => it.alloc_graph_primitive(GraphPrimitive::Never),
            TypeKind::Type => it.alloc_graph_primitive(GraphPrimitive::Type),

            TypeKind::UF32 => self.error(TypeDiag::Unsupported { what: "uf32", span }),
            TypeKind::UF64 => self.error(TypeDiag::Unsupported { what: "uf64", span }),
            TypeKind::AnySlice => self.error(TypeDiag::Unsupported {
                what: "anyslice",
                span,
            }),
            TypeKind::Infer => match self.placeholders.as_mut() {
                Some(p) => {
                    let index = p.base + p.count;
                    p.count += 1;
                    self.it.alloc_param(&*self.resolver, p.owner, index)
                }
                None => self.error(TypeDiag::PlaceholderNotAllowed { span }),
            },

            TypeKind::This => self.this_type(span),

            TypeKind::SafePointer {
                inner,
                mutability_state,
            } => {
                let inner = self.convert(inner);
                it.ptr(inner, PtrKind::Safe, *mutability_state)
            }
            TypeKind::UnsafePointer {
                inner,
                mutability_state,
            } => {
                let inner = self.convert(inner);
                it.ptr(inner, PtrKind::Unsafe, *mutability_state)
            }
            TypeKind::OwnedPointer { inner, .. } => {
                let inner = self.convert(inner);
                it.owned(inner)
            }
            TypeKind::Ref {
                inner, ref_kind, ..
            } => {
                let inner = self.convert(inner);
                if matches!(
                    inner.get_kind(),
                    crate::graph_type::GraphTypeKind::FuncPtr { .. }
                ) {
                    inner
                } else {
                    it.alloc_reference(inner, *ref_kind)
                }
            }
            TypeKind::Slice { inner } => {
                let inner = self.convert(inner);
                it.slice(inner)
            }
            TypeKind::Array { inner, length } => {
                let inner = self.convert(inner);
                match self.convert_const_expr(length) {
                    Some(len) => it.alloc_array(&*self.resolver, inner, len),
                    None => it.error(),
                }
            }
            TypeKind::Tuple { values } => {
                let elems: Vec<_> = values.iter().map(|v| self.convert(v)).collect();
                it.tuple(&elems)
            }
            TypeKind::Lambda {
                params,
                return_type,
            } => {
                let params: Vec<_> = params.iter().map(|p| self.convert(p)).collect();
                let ret = self.convert(return_type);
                it.func(&params, ret)
            }

            TypeKind::Dyn { bounds } => {
                let resolved: Vec<(ItemKey, Vec<GraphType<'bump>>)> = bounds
                    .iter()
                    .filter_map(|b| self.convert_interface_bound(b))
                    .collect();
                if resolved.is_empty() {
                    return it.error();
                }
                let specs: Vec<(ItemKey, &[GraphType<'bump>])> = resolved
                    .iter()
                    .map(|(interface, args)| (*interface, args.as_slice()))
                    .collect();
                it.alloc_dyn_bounds(&*self.resolver, &specs)
            }

            TypeKind::AnonStruct { fields } => {
                let fields: Vec<GraphField<'bump>> = fields
                    .iter()
                    .map(|f| GraphField {
                        name: f.name,
                        ty: self.convert(&f.field_type),
                        visibility: f.visibility,
                        manual: f.manual,
                    })
                    .collect();
                it.alloc_anon_struct(&fields)
            }
            TypeKind::AnonEnum { variants } => {
                let folded: Vec<(StrId, Vec<GraphField<'bump>>)> = variants
                    .iter()
                    .map(|v| {
                        let fields = v
                            .fields
                            .iter()
                            .map(|f| GraphField {
                                name: f.name,
                                ty: self.convert(&f.field_type),
                                visibility: f.visibility,
                                manual: f.manual,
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
                it.alloc_anon_enum(&specs)
            }

            TypeKind::Struct {
                name,
                path,
                generics,
            } => self.get_named(span, *name, path, generics),
        }
    }

    fn this_type(&mut self, span: SourceSpan<'a>) -> GraphType<'bump> {
        match self.resolver.get_receiver_ty() {
            ReceiverRes::Type(ty) => ty,
            ReceiverRes::Interface(owner) => self.it.self_ty(&*self.resolver, owner),
            ReceiverRes::None => self.error(TypeDiag::ThisOutsideImpl { span }),
        }
    }

    /// `path::name<args>`.
    fn get_named(
        &mut self,
        span: SourceSpan<'a>,
        name: StrId,
        path: &[StrId],
        args: &[Type<'a, 't>],
    ) -> GraphType<'bump> {
        let it = self.it;
        let res = self.resolver.resolve_type(path, name);

        match res {
            TypeRes::ReceiverTy => self.this_type(span),
            TypeRes::GenericParam {
                owner,
                index,
                is_const,
            } => {
                self.occurrence(span, OccurrenceTarget::Param { owner, index });
                if !args.is_empty() {
                    self.out.diags.push(TypeDiag::GenericArgsOnParam { span });
                }
                if is_const {
                    return self.error(TypeDiag::ConstInTypePosition { span });
                }
                it.alloc_param(&*self.resolver, owner, index)
            }
            TypeRes::Adt(def) => {
                self.occurrence(span, OccurrenceTarget::Item(def));
                let args = self.convert_generic_args(span, def, args);
                it.alloc_adt(&*self.resolver, def, &args)
            }
            TypeRes::Interface(def) => {
                self.occurrence(span, OccurrenceTarget::Item(def));
                let args = self.convert_generic_args(span, def, args);
                it.alloc_dyn_bounds(&*self.resolver, &[(def, args.as_slice())])
            }
            TypeRes::Alias(def) => {
                self.occurrence(span, OccurrenceTarget::Item(def));
                let args = self.convert_generic_args(span, def, args);
                let target = self.resolver.find_alias_target(def, span);
                it.substitute(&*self.resolver, target, |hole| {
                    fill_params(def, &args, hole)
                })
            }
            TypeRes::Missing => self.error(TypeDiag::UnresolvedType {
                path: path.to_vec(),
                name,
                span,
            }),
            TypeRes::Ambiguous(candidates) => self.error(TypeDiag::Ambiguous {
                path: path.to_vec(),
                name,
                candidates,
                span,
            }),
        }
    }

    /// Also fills from defaults if needed
    fn convert_generic_args(
        &mut self,
        span: SourceSpan<'a>,
        def: ItemKey,
        written: &[Type<'a, 't>],
    ) -> Vec<GraphType<'bump>> {
        let it = self.it;
        let declared = self.resolver.generics_of(def, span);

        if written.len() > declared.len() {
            self.out.diags.push(TypeDiag::TooManyGenericArgs {
                expected: declared.len(),
                found: written.len(),
                span,
            });
        }

        let mut out: Vec<GraphType<'bump>> = Vec::with_capacity(declared.len());
        for (param, arg) in declared.iter().zip(written) {
            out.push(if param.is_const {
                self.convert_const_arg(arg)
            } else {
                self.convert(arg)
            });
        }

        if out.len() < declared.len() {
            let required = declared.iter().take_while(|g| g.default.is_none()).count();
            let mut reported = false;
            for param in &declared[out.len()..] {
                let filled = match param.default {
                    // A default sees the arguments before it
                    Some(default) => it.substitute(&*self.resolver, default, |hole| {
                        fill_params(def, &out, hole)
                    }),
                    None => {
                        if !reported {
                            reported = true;
                            self.out.diags.push(TypeDiag::MissingGenericArgs {
                                required,
                                found: written.len(),
                                span,
                            });
                        }
                        it.error()
                    }
                };
                out.push(filled);
            }
        }
        out
    }

    fn convert_const_arg(&mut self, ty: &Type<'a, 't>) -> GraphType<'bump> {
        let span = self.span_of(ty);
        match &ty.kind {
            TypeKind::Struct {
                name,
                path,
                generics,
            } if generics.is_empty() && !ty.nullable => {
                match self.convert_value_ref(path, *name, span) {
                    Some(len) => len_arg(self.it, &*self.resolver, len),
                    None => self.it.error(),
                }
            }
            _ => self.error(TypeDiag::ExpectedConstArg { span }),
        }
    }

    fn convert_value_ref(
        &mut self,
        path: &[StrId],
        name: StrId,
        span: SourceSpan<'a>,
    ) -> Option<ArrayLength> {
        match self.resolver.resolve_value(path, name) {
            ValueRes::Const(key) => {
                self.occurrence(span, OccurrenceTarget::Item(key));
                Some(ArrayLength::Const(key))
            }
            ValueRes::GenericParam { owner, index } => {
                self.occurrence(span, OccurrenceTarget::Param { owner, index });
                Some(ArrayLength::Param { owner, index })
            }
            ValueRes::Missing => {
                self.out.diags.push(TypeDiag::UnresolvedValue {
                    path: path.to_vec(),
                    name,
                    span,
                });
                None
            }
            ValueRes::Ambiguous(candidates) => {
                self.out.diags.push(TypeDiag::Ambiguous {
                    path: path.to_vec(),
                    name,
                    candidates,
                    span,
                });
                None
            }
        }
    }

    fn convert_interface_bound(
        &mut self,
        bound: &Type<'a, 't>,
    ) -> Option<(ItemKey, Vec<GraphType<'bump>>)> {
        let span = self.span_of(bound);
        let TypeKind::Struct {
            name,
            path,
            generics,
        } = &bound.kind
        else {
            self.out.diags.push(TypeDiag::NotAnInterface { span });
            return None;
        };

        match self.resolver.resolve_type(path, *name) {
            TypeRes::Interface(def) => {
                self.occurrence(span, OccurrenceTarget::Item(def));
                Some((def, self.convert_generic_args(span, def, generics)))
            }
            TypeRes::Missing => {
                self.out.diags.push(TypeDiag::UnresolvedType {
                    path: path.to_vec(),
                    name: *name,
                    span,
                });
                None
            }
            TypeRes::Ambiguous(candidates) => {
                self.out.diags.push(TypeDiag::Ambiguous {
                    path: path.to_vec(),
                    name: *name,
                    candidates,
                    span,
                });
                None
            }
            _ => {
                self.out.diags.push(TypeDiag::NotAnInterface { span });
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use ir::{
        ast::{EnumVariant, Field, MutabilityState, RefKind},
        hir::Visibility,
    };
    use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool};

    use super::*;
    use crate::{
        graph_type::GraphTypeKind,
        nodes::{ItemId, ItemRole, ModuleId},
    };

    fn new_bump() -> GrowableAtomicBump<'static> {
        GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap()
    }

    fn pool() -> &'static StringPool {
        static POOL: std::sync::OnceLock<StringPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| StringPool::new().unwrap())
    }

    fn s(x: &str) -> StrId {
        StrId(pool().intern(x))
    }

    fn leak<T>(t: T) -> &'static T {
        Box::leak(Box::new(t))
    }

    fn leak_slice<T>(v: Vec<T>) -> &'static [T] {
        Box::leak(v.into_boxed_slice())
    }

    type T = Type<'static, 'static>;

    fn ty(kind: TypeKind<'static, 'static>) -> T {
        Type {
            kind,
            nullable: false,
            span: SourceSpan::default(),
        }
    }

    fn at(mut t: T, line: usize) -> T {
        t.span = SourceSpan {
            line,
            ..SourceSpan::default()
        };
        t
    }

    fn named(name: &str, args: Vec<T>) -> T {
        ty(TypeKind::Struct {
            name: s(name),
            path: &[],
            generics: leak_slice(args),
        })
    }

    fn pathed(path: &[&str], name: &str) -> T {
        ty(TypeKind::Struct {
            name: s(name),
            path: leak_slice(path.iter().map(|p| s(p)).collect()),
            generics: &[],
        })
    }

    fn nullable(mut t: T) -> T {
        t.nullable = true;
        t
    }

    fn array(inner: T, len: Expr<'static, 'static>) -> T {
        ty(TypeKind::Array {
            inner: leak(inner),
            length: leak(len),
        })
    }

    fn num(value: i64) -> Expr<'static, 'static> {
        Expr::Number {
            value,
            span: SourceSpan::default(),
        }
    }

    fn ident(name: &str) -> Expr<'static, 'static> {
        Expr::Ident {
            name: s(name),
            span: SourceSpan::default(),
        }
    }

    fn field(name: &str, t: T, visibility: Visibility) -> Field<'static, 'static> {
        Field {
            name: s(name),
            field_type: t,
            visibility,
            span: SourceSpan::default(),
            manual: false,
        }
    }

    #[derive(Default)]
    struct Fake<'bump> {
        keys: HashMap<&'static str, ItemKey>,
        labels: HashMap<ItemKey, &'static str>,
        types: HashMap<StrId, TypeRes>,
        values: HashMap<StrId, ValueRes>,
        generics: HashMap<ItemKey, Vec<GenericParam<'bump>>>,
        aliases: HashMap<ItemKey, GraphType<'bump>>,
        this: Option<ReceiverRes<'bump>>,
        probes: Vec<String>,
    }

    impl StableIds for Fake<'_> {
        fn stable_id(&self, key: ItemKey) -> u128 {
            let mut h: u128 = 0x6c62272e07bb014262b821756295c58d;
            for b in self.labels[&key].bytes() {
                h ^= u128::from(b);
                h = h.wrapping_mul(0x0000000001000000000000000000013b);
            }
            h
        }
    }

    impl<'bump> Fake<'bump> {
        fn item(&mut self, label: &'static str, role: ItemRole) -> ItemKey {
            let key = ItemKey {
                module: ModuleId(0),
                item: ItemId(self.keys.len() as u32),
                role,
            };
            self.keys.insert(label, key);
            self.labels.insert(key, label);
            key
        }

        fn adt(&mut self, label: &'static str) -> ItemKey {
            let k = self.item(label, ItemRole::Type);
            self.types.insert(s(label), TypeRes::Adt(k));
            k
        }

        fn interface(&mut self, label: &'static str) -> ItemKey {
            let k = self.item(label, ItemRole::Interface);
            self.types.insert(s(label), TypeRes::Interface(k));
            k
        }

        fn alias(&mut self, label: &'static str) -> ItemKey {
            let k = self.item(label, ItemRole::Type);
            self.types.insert(s(label), TypeRes::Alias(k));
            k
        }

        fn constant(&mut self, label: &'static str) -> ItemKey {
            let k = self.item(label, ItemRole::Const);
            self.values.insert(s(label), ValueRes::Const(k));
            k
        }

        fn key(&self, label: &str) -> ItemKey {
            self.keys[label]
        }
    }

    impl<'bump> TypeResolver<'static, 'bump> for Fake<'bump> {
        fn resolve_type(&mut self, path: &[StrId], name: StrId) -> TypeRes {
            self.probes.push(format!("type {}", path.len()));
            if !path.is_empty() {
                return TypeRes::Missing;
            }
            self.types.get(&name).cloned().unwrap_or(TypeRes::Missing)
        }

        fn resolve_value(&mut self, path: &[StrId], name: StrId) -> ValueRes {
            self.probes.push(format!("value {}", path.len()));
            if !path.is_empty() {
                return ValueRes::Missing;
            }
            self.values.get(&name).cloned().unwrap_or(ValueRes::Missing)
        }

        fn generics_of(
            &mut self,
            def: ItemKey,
            _at: SourceSpan<'static>,
        ) -> Vec<GenericParam<'bump>> {
            self.generics.get(&def).cloned().unwrap_or_default()
        }

        fn find_alias_target(
            &mut self,
            alias: ItemKey,
            _at: SourceSpan<'static>,
        ) -> GraphType<'bump> {
            self.aliases[&alias]
        }

        fn get_receiver_ty(&mut self) -> ReceiverRes<'bump> {
            self.this.unwrap_or(ReceiverRes::None)
        }
    }

    fn gp<'b>(name: &str, default: Option<GraphType<'b>>) -> GenericParam<'b> {
        GenericParam {
            name: s(name),
            is_const: false,
            default,
        }
    }

    fn cgp(name: &str) -> GenericParam<'static> {
        GenericParam {
            name: s(name),
            is_const: true,
            default: None,
        }
    }

    fn run<'bump>(
        it: &GraphTypeInterner<'bump>,
        fake: &mut Fake<'bump>,
        t: &T,
    ) -> (GraphType<'bump>, Converted<'static>) {
        let mut c = TypeConverter::new(it, fake, SourceSpan::default());
        let out = c.convert(t);
        (out, c.finish())
    }

    macro_rules! setup {
        ($bump:ident, $it:ident) => {
            let $bump = new_bump();
            let $it = GraphTypeInterner::new(&$bump, Arc::new(StringPool::new().unwrap()));
        };
    }

    #[test]
    fn primitives_and_nullable() {
        setup!(bump, it);
        let mut f = Fake::default();

        let (got, out) = run(&it, &mut f, &ty(TypeKind::Boolean));
        assert_eq!(got, it.alloc_graph_primitive(GraphPrimitive::Bool));
        let (got, _) = run(&it, &mut f, &ty(TypeKind::String));
        assert_eq!(got, it.alloc_graph_primitive(GraphPrimitive::Str));
        let (got, _) = run(&it, &mut f, &ty(TypeKind::Type));
        assert_eq!(got, it.alloc_graph_primitive(GraphPrimitive::Type));
        assert!(out.diags.is_empty());

        let (got, _) = run(&it, &mut f, &nullable(ty(TypeKind::I32)));
        assert_eq!(
            got,
            it.nullable(it.alloc_graph_primitive(GraphPrimitive::I32))
        );
        let (got, _) = run(
            &it,
            &mut f,
            &nullable(ty(TypeKind::SafePointer {
                inner: leak(nullable(ty(TypeKind::I32))),
                mutability_state: MutabilityState::Const,
            })),
        );
        let inner = it.nullable(it.alloc_graph_primitive(GraphPrimitive::I32));
        let ptr = it.ptr(inner, PtrKind::Safe, MutabilityState::Const);
        assert_eq!(got, it.nullable(ptr));
    }

    #[test]
    fn adt_with_arguments() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        f.generics.insert(vec, vec![gp("T", None)]);

        let (got, out) = run(&it, &mut f, &named("Vec", vec![ty(TypeKind::I32)]));
        assert_eq!(
            got,
            it.alloc_adt(&f, vec, &[it.alloc_graph_primitive(GraphPrimitive::I32)])
        );
        assert!(out.diags.is_empty());
        assert_eq!(
            out.occurrences,
            vec![Occurrence {
                span: SourceSpan::default(),
                target: OccurrenceTarget::Item(vec)
            }]
        );
    }

    #[test]
    fn nested_generics_convert_inside_out() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        let map = f.adt("Map");
        f.generics.insert(vec, vec![gp("T", None)]);
        f.generics.insert(map, vec![gp("K", None), gp("V", None)]);

        let t = named(
            "Map",
            vec![ty(TypeKind::String), named("Vec", vec![ty(TypeKind::U8)])],
        );
        let (got, out) = run(&it, &mut f, &t);
        let v = it.alloc_adt(&f, vec, &[it.alloc_graph_primitive(GraphPrimitive::U8)]);
        assert_eq!(
            got,
            it.alloc_adt(&f, map, &[it.alloc_graph_primitive(GraphPrimitive::Str), v])
        );
        assert!(out.diags.is_empty());
        assert_eq!(out.occurrences.len(), 2);
    }

    #[test]
    fn interface_name_is_a_dyn() {
        setup!(bump, it);
        let mut f = Fake::default();
        let show = f.interface("Show");
        let eq = f.interface("Eq");

        let (got, out) = run(&it, &mut f, &named("Show", vec![]));
        assert_eq!(got, it.alloc_dyn_bounds(&f, &[(show, &[])]));
        assert!(out.diags.is_empty());

        let a = ty(TypeKind::Dyn {
            bounds: leak_slice(vec![named("Show", vec![]), named("Eq", vec![])]),
        });
        let b = ty(TypeKind::Dyn {
            bounds: leak_slice(vec![named("Eq", vec![]), named("Show", vec![])]),
        });
        let (a, _) = run(&it, &mut f, &a);
        let (b, _) = run(&it, &mut f, &b);
        assert_eq!(a, b);
        assert_eq!(a, it.alloc_dyn_bounds(&f, &[(show, &[]), (eq, &[])]));
    }

    #[test]
    fn dyn_bound_must_be_an_interface() {
        setup!(bump, it);
        let mut fake = Fake::default();
        fake.adt("Vec");
        fake.interface("Show");

        let t = ty(TypeKind::Dyn {
            bounds: leak_slice(vec![at(named("Vec", vec![]), 3), named("Show", vec![])]),
        });
        let (got, out) = run(&it, &mut fake, &t);
        assert_eq!(got, it.alloc_dyn_bounds(&fake, &[(fake.key("Show"), &[])]));
        assert_eq!(out.diags.len(), 1);
        assert!(matches!(
            out.diags[0],
            TypeDiag::NotAnInterface { span } if span.line == 3
        ));

        let t = ty(TypeKind::Dyn {
            bounds: leak_slice(vec![ty(TypeKind::I32)]),
        });
        let (got, out) = run(&it, &mut fake, &t);
        assert!(got.is_error());
        assert_eq!(out.diags.len(), 1);
    }

    #[test]
    fn alias_is_expanded_with_its_arguments() {
        setup!(bump, it);
        let mut f = Fake::default();
        let pair = f.alias("Pair");
        f.generics.insert(pair, vec![gp("T", None)]);
        let p = it.alloc_param(&f, pair, 0);
        f.aliases.insert(pair, it.tuple(&[p, p]));

        let (got, out) = run(&it, &mut f, &named("Pair", vec![ty(TypeKind::I32)]));
        let i = it.alloc_graph_primitive(GraphPrimitive::I32);
        assert_eq!(got, it.tuple(&[i, i]));
        assert!(!got.has_generic_param());
        assert!(out.diags.is_empty());
    }

    #[test]
    fn alias_to_a_cycle_error_stays_an_error() {
        setup!(bump, it);
        let mut f = Fake::default();
        let a = f.alias("A");
        f.aliases.insert(a, it.error());

        let (got, out) = run(&it, &mut f, &named("A", vec![]));
        assert!(got.is_error());
        assert!(out.diags.is_empty());
    }

    #[test]
    fn alias_nested_in_alias_with_generic_alias_args() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        f.generics.insert(vec, vec![gp("T", None)]);
        let pair = f.alias("Pair");
        f.generics.insert(pair, vec![gp("T", None)]);
        let p = it.alloc_param(&f, pair, 0);
        f.aliases.insert(pair, it.tuple(&[p, p]));
        let row = f.alias("Row");
        f.generics.insert(row, vec![gp("U", None)]);
        let u = it.alloc_param(&f, row, 0);
        f.aliases
            .insert(row, it.alloc_adt(&f, vec, &[it.tuple(&[u, u])]));

        let (got, _) = run(&it, &mut f, &named("Row", vec![ty(TypeKind::U8)]));
        let b = it.alloc_graph_primitive(GraphPrimitive::U8);
        assert_eq!(got, it.alloc_adt(&f, vec, &[it.tuple(&[b, b])]));
    }

    #[test]
    fn defaults_fill_missing_arguments_in_order() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        f.generics.insert(vec, vec![gp("T", None)]);
        let map = f.adt("Map");
        let k = it.alloc_param(&f, map, 0);
        let vec_k = it.alloc_adt(&f, vec, &[k]);
        f.generics.insert(
            map,
            vec![
                gp("K", None),
                gp("V", Some(vec_k)),
                gp("N", Some(it.alloc_graph_primitive(GraphPrimitive::I32))),
            ],
        );

        let (got, out) = run(&it, &mut f, &named("Map", vec![ty(TypeKind::String)]));
        let s_ = it.alloc_graph_primitive(GraphPrimitive::Str);
        let v = it.alloc_adt(&f, vec, &[s_]);
        assert_eq!(
            got,
            it.alloc_adt(
                &f,
                map,
                &[s_, v, it.alloc_graph_primitive(GraphPrimitive::I32)]
            )
        );
        assert!(out.diags.is_empty());

        let t = named("Map", vec![ty(TypeKind::String), ty(TypeKind::U8)]);
        let (got, out) = run(&it, &mut f, &t);
        assert_eq!(
            got,
            it.alloc_adt(
                &f,
                map,
                &[
                    s_,
                    it.alloc_graph_primitive(GraphPrimitive::U8),
                    it.alloc_graph_primitive(GraphPrimitive::I32)
                ]
            )
        );
        assert!(out.diags.is_empty());
    }

    #[test]
    fn missing_required_arguments_are_one_diagnostic() {
        setup!(bump, it);
        let mut f = Fake::default();
        let map = f.adt("Map");
        f.generics.insert(map, vec![gp("K", None), gp("V", None)]);

        let (got, out) = run(&it, &mut f, &at(named("Map", vec![]), 7));
        assert_eq!(out.diags.len(), 1);
        assert!(matches!(
            out.diags[0],
            TypeDiag::MissingGenericArgs { required: 2, found: 0, span } if span.line == 7
        ));
        assert!(got.has_error());
        assert!(matches!(got.get_kind(), GraphTypeKind::Adt { def, .. } if *def == map));
    }

    #[test]
    fn too_many_arguments_are_dropped_with_a_diagnostic() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        f.generics.insert(vec, vec![gp("T", None)]);

        let t = named("Vec", vec![ty(TypeKind::I32), ty(TypeKind::U8)]);
        let (got, out) = run(&it, &mut f, &t);
        assert_eq!(
            got,
            it.alloc_adt(&f, vec, &[it.alloc_graph_primitive(GraphPrimitive::I32)])
        );
        assert!(matches!(
            out.diags[0],
            TypeDiag::TooManyGenericArgs {
                expected: 1,
                found: 2,
                ..
            }
        ));
    }

    #[test]
    fn ref_to_function_collapses() {
        setup!(bump, it);
        let mut f = Fake::default();
        let lambda = ty(TypeKind::Lambda {
            params: leak_slice(vec![ty(TypeKind::I32)]),
            return_type: leak(ty(TypeKind::Void)),
        });
        let r = ty(TypeKind::Ref {
            inner: leak(lambda),
            ref_kind: RefKind::Shared,
            provenance: None,
        });
        let (got, _) = run(&it, &mut f, &r);
        assert_eq!(
            got,
            it.func(
                &[it.alloc_graph_primitive(GraphPrimitive::I32)],
                it.alloc_graph_primitive(GraphPrimitive::Void)
            )
        );

        let r = ty(TypeKind::Ref {
            inner: leak(ty(TypeKind::I32)),
            ref_kind: RefKind::Unique,
            provenance: None,
        });
        let (got, _) = run(&it, &mut f, &r);
        assert_eq!(
            got,
            it.alloc_reference(
                it.alloc_graph_primitive(GraphPrimitive::I32),
                RefKind::Unique
            )
        );
    }

    #[test]
    fn owned_pointer_ignores_the_allocator() {
        setup!(bump, it);
        let mut f = Fake::default();
        let with = ty(TypeKind::OwnedPointer {
            inner: leak(ty(TypeKind::I32)),
            allocator: Some(ir::ast::ProvenanceAnnotation {
                root: ir::ast::ProvenanceRoot::Var(s("arena")),
                path: &[],
            }),
        });
        let without = ty(TypeKind::OwnedPointer {
            inner: leak(ty(TypeKind::I32)),
            allocator: None,
        });
        let (a, _) = run(&it, &mut f, &with);
        let (b, _) = run(&it, &mut f, &without);
        assert_eq!(a, b);
        assert_eq!(a, it.owned(it.alloc_graph_primitive(GraphPrimitive::I32)));
    }

    #[test]
    fn array_lengths_literal_named_and_param() {
        setup!(bump, it);
        let mut f = Fake::default();
        let n = f.constant("N");
        let owner = f.item("Buf", ItemRole::Type);
        f.values
            .insert(s("M"), ValueRes::GenericParam { owner, index: 0 });

        let u8_ = it.alloc_graph_primitive(GraphPrimitive::U8);
        let (lit, out) = run(&it, &mut f, &array(ty(TypeKind::U8), num(4)));
        assert_eq!(lit, it.alloc_array(&f, u8_, ArrayLength::Known(4)));
        assert!(out.diags.is_empty());

        let (named_, out) = run(&it, &mut f, &array(ty(TypeKind::U8), ident("N")));
        assert_eq!(named_, it.alloc_array(&f, u8_, ArrayLength::Const(n)));
        assert_ne!(named_, lit, "not normalized until the const is evaluated");
        assert!(
            named_
                .get_flags()
                .contains(crate::graph_type::TypeFlags::HAS_CONST_LEN)
        );
        assert!(!named_.needs_subst());
        assert_eq!(
            out.occurrences,
            vec![Occurrence {
                span: SourceSpan::default(),
                target: OccurrenceTarget::Item(n)
            }]
        );
        let norm = it.normalize(&f, named_, |k| (k == n).then_some(4));
        assert_eq!(norm, lit);

        let (param, _) = run(&it, &mut f, &array(ty(TypeKind::U8), ident("M")));
        assert_eq!(
            param,
            it.alloc_array(&f, u8_, ArrayLength::Param { owner, index: 0 })
        );
        assert!(param.has_generic_param());
    }

    #[test]
    fn array_length_through_a_path() {
        setup!(bump, it);
        let mut f = Fake::default();

        let len = Expr::ModulePath {
            segments: leak_slice(vec![s("config"), s("N")]),
            span: SourceSpan::default(),
        };
        let (got, out) = run(&it, &mut f, &array(ty(TypeKind::U8), len));
        assert!(got.has_error());
        assert!(matches!(
            &out.diags[0],
            TypeDiag::UnresolvedValue { path, .. } if path.len() == 1
        ));
        assert_eq!(f.probes, vec!["value 1"]);
    }

    #[test]
    fn bad_array_lengths() {
        setup!(bump, it);
        let mut f = Fake::default();

        let (got, out) = run(&it, &mut f, &array(ty(TypeKind::U8), num(-1)));
        assert!(got.has_error());
        assert!(matches!(
            out.diags[0],
            TypeDiag::NegativeConst { value: -1, .. }
        ));

        let b = Expr::Boolean {
            value: true,
            span: SourceSpan::default(),
        };
        let (got, out) = run(&it, &mut f, &array(ty(TypeKind::U8), b));
        assert!(got.has_error());
        assert!(matches!(
            out.diags[0],
            TypeDiag::UnsupportedConstExpr { .. }
        ));

        let (got, out) = run(&it, &mut f, &array(ty(TypeKind::U8), ident("nope")));
        assert!(got.has_error());
        assert!(matches!(out.diags[0], TypeDiag::UnresolvedValue { .. }));
    }

    #[test]
    fn const_generic_arguments() {
        setup!(bump, it);
        let mut f = Fake::default();
        let n = f.constant("N");
        let buf = f.adt("Buf");
        f.generics.insert(buf, vec![gp("T", None), cgp("LEN")]);

        let (got, out) = run(
            &it,
            &mut f,
            &named("Buf", vec![ty(TypeKind::U8), named("N", vec![])]),
        );
        assert_eq!(
            got,
            it.alloc_adt(
                &f,
                buf,
                &[
                    it.alloc_graph_primitive(GraphPrimitive::U8),
                    len_arg(&it, &f, ArrayLength::Const(n))
                ]
            )
        );
        assert!(out.diags.is_empty());

        let (got, out) = run(
            &it,
            &mut f,
            &named("Buf", vec![ty(TypeKind::U8), ty(TypeKind::I32)]),
        );
        assert!(got.has_error());
        assert!(matches!(out.diags[0], TypeDiag::ExpectedConstArg { .. }));
    }

    #[test]
    fn generic_parameters() {
        setup!(bump, it);
        let mut f = Fake::default();
        let owner = f.item("id", ItemRole::FuncSig);
        f.types.insert(
            s("T"),
            TypeRes::GenericParam {
                owner,
                index: 0,
                is_const: false,
            },
        );
        f.types.insert(
            s("N"),
            TypeRes::GenericParam {
                owner,
                index: 1,
                is_const: true,
            },
        );

        let (got, out) = run(&it, &mut f, &named("T", vec![]));
        assert_eq!(got, it.alloc_param(&f, owner, 0));
        assert!(out.diags.is_empty());
        assert_eq!(
            out.occurrences[0].target,
            OccurrenceTarget::Param { owner, index: 0 }
        );

        let (got, out) = run(&it, &mut f, &named("T", vec![ty(TypeKind::I32)]));
        assert_eq!(got, it.alloc_param(&f, owner, 0));
        assert!(matches!(out.diags[0], TypeDiag::GenericArgsOnParam { .. }));

        let (got, out) = run(&it, &mut f, &named("N", vec![]));
        assert!(got.is_error());
        assert!(matches!(out.diags[0], TypeDiag::ConstInTypePosition { .. }));
    }

    #[test]
    fn this_type() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        f.generics.insert(vec, vec![gp("T", None)]);
        f.types.insert(s("This"), TypeRes::ReceiverTy);

        let (got, out) = run(&it, &mut f, &ty(TypeKind::This));
        assert!(got.is_error());
        assert!(matches!(out.diags[0], TypeDiag::ThisOutsideImpl { .. }));

        let imp = it.alloc_adt(&f, vec, &[it.alloc_graph_primitive(GraphPrimitive::I32)]);
        f.this = Some(ReceiverRes::Type(imp));
        for t in [ty(TypeKind::This), named("This", vec![])] {
            let (got, out) = run(&it, &mut f, &t);
            assert_eq!(got, imp);
            assert!(out.diags.is_empty());
        }

        let show = f.interface("Show");
        f.this = Some(ReceiverRes::Interface(show));
        let (got, _) = run(&it, &mut f, &ty(TypeKind::This));
        assert_eq!(got, it.self_ty(&f, show));
        assert!(got.has_receiver_ty());
    }

    #[test]
    fn unresolved_and_ambiguous_names() {
        setup!(bump, it);
        let mut f = Fake::default();
        let a = f.adt("A");
        let b = f.adt("B");
        f.types.insert(s("Both"), TypeRes::Ambiguous(vec![a, b]));

        let t = at(named("Nope", vec![named("AlsoNope", vec![])]), 5);
        let (got, out) = run(&it, &mut f, &t);
        assert!(got.is_error());
        assert_eq!(out.diags.len(), 1);
        assert!(matches!(
            &out.diags[0],
            TypeDiag::UnresolvedType { path, span, .. } if path.is_empty() && span.line == 5
        ));
        assert!(out.occurrences.is_empty());

        let (got, out) = run(&it, &mut f, &pathed(&["m"], "X"));
        assert!(got.is_error());
        assert!(matches!(
            &out.diags[0],
            TypeDiag::UnresolvedType { path, .. } if path.len() == 1
        ));

        let (got, out) = run(&it, &mut f, &named("Both", vec![]));
        assert!(got.is_error());
        assert!(matches!(
            &out.diags[0],
            TypeDiag::Ambiguous { candidates, .. } if candidates == &vec![a, b]
        ));
    }

    #[test]
    fn errors_poison_the_whole_type_but_not_its_siblings() {
        setup!(bump, it);
        let mut f = Fake::default();
        let t = ty(TypeKind::Tuple {
            values: leak_slice(vec![ty(TypeKind::I32), named("Nope", vec![])]),
        });
        let (got, out) = run(&it, &mut f, &t);
        assert!(got.has_error());
        let GraphTypeKind::Tuple(elems) = got.get_kind() else {
            panic!("expected a tuple")
        };
        assert_eq!(elems[0], it.alloc_graph_primitive(GraphPrimitive::I32));
        assert!(elems[1].is_error());
        assert_eq!(out.diags.len(), 1);
    }

    #[test]
    fn placeholder_mode_numbers_underscores_in_reading_order() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        f.generics.insert(vec, vec![gp("T", None)]);
        let owner = f.adt("Owner");

        let infer = ty(TypeKind::Infer);
        let pair = ty(TypeKind::Tuple {
            values: leak_slice(vec![named("Vec", vec![infer]), infer]),
        });
        let mut c =
            TypeConverter::new(&it, &mut f, SourceSpan::default()).with_placeholders(owner, 100);
        let got = c.convert(&pair);
        assert_eq!(c.placeholder_count(), 2);
        assert!(c.diags().is_empty());
        let GraphTypeKind::Tuple(elems) = got.get_kind() else {
            panic!()
        };
        let GraphTypeKind::Adt { args, .. } = elems[0].get_kind() else {
            panic!()
        };
        assert!(matches!(
            args[0].get_kind(),
            GraphTypeKind::GenericParam { index: 100, .. }
        ));
        assert!(matches!(
            elems[1].get_kind(),
            GraphTypeKind::GenericParam { index: 101, .. }
        ));
    }

    #[test]
    fn placeholders() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        f.generics.insert(vec, vec![gp("T", None)]);

        let infer = ty(TypeKind::Infer);
        let mut c = TypeConverter::new(&it, &mut f, SourceSpan::default());
        assert!(c.convert_annotation(&infer).is_none());
        assert!(c.convert_annotation(&nullable(infer)).is_some());
        assert_eq!(c.diags().len(), 1);

        let nested = named("Vec", vec![infer]);
        let before = c.diags().len();
        let got = c.convert(&nested);
        assert!(got.has_error());
        assert_eq!(c.diags().len(), before + 1);
        assert!(matches!(
            c.diags().last(),
            Some(TypeDiag::PlaceholderNotAllowed { .. })
        ));
    }

    #[test]
    fn unsupported_primitives() {
        setup!(bump, it);
        let mut f = Fake::default();
        for (kind, what) in [
            (TypeKind::UF32, "uf32"),
            (TypeKind::UF64, "uf64"),
            (TypeKind::AnySlice, "anyslice"),
        ] {
            let (got, out) = run(&it, &mut f, &ty(kind));
            assert!(got.is_error());
            assert_eq!(
                out.diags,
                vec![TypeDiag::Unsupported {
                    what,
                    span: SourceSpan::default()
                }]
            );
        }
    }

    #[test]
    fn anonymous_types_are_structural() {
        setup!(bump, it);
        let mut f = Fake::default();

        let a = ty(TypeKind::AnonStruct {
            fields: leak_slice(vec![
                field("x", ty(TypeKind::I32), Visibility::Public),
                field("y", ty(TypeKind::String), Visibility::Private),
            ]),
        });
        let b = at(
            ty(TypeKind::AnonStruct {
                fields: leak_slice(vec![
                    field("x", at(ty(TypeKind::I32), 9), Visibility::Public),
                    field("y", ty(TypeKind::String), Visibility::Private),
                ]),
            }),
            12,
        );
        let (a, _) = run(&it, &mut f, &a);
        let (b, _) = run(&it, &mut f, &b);
        assert_eq!(a, b);

        let c = ty(TypeKind::AnonStruct {
            fields: leak_slice(vec![
                field("x", ty(TypeKind::I32), Visibility::Private),
                field("y", ty(TypeKind::String), Visibility::Private),
            ]),
        });
        let (c, _) = run(&it, &mut f, &c);
        assert_ne!(a, c);

        let e = |first: &str| {
            ty(TypeKind::AnonEnum {
                variants: leak_slice(vec![
                    EnumVariant {
                        name: s(first),
                        fields: &[],
                        span: SourceSpan::default(),
                    },
                    EnumVariant {
                        name: s("X"),
                        fields: leak_slice(vec![field("0", ty(TypeKind::U8), Visibility::Public)]),
                        span: SourceSpan::default(),
                    },
                ]),
            })
        };
        let (e1, out) = run(&it, &mut f, &e("Hello"));
        let (e2, _) = run(&it, &mut f, &e("Hello"));
        let (e3, _) = run(&it, &mut f, &e("World"));
        assert!(out.diags.is_empty());
        assert_eq!(e1, e2);
        assert_ne!(e1, e3);
    }

    #[test]
    fn fallback_span_is_used_when_a_type_has_none() {
        setup!(bump, it);
        let mut f = Fake::default();
        let fallback = SourceSpan {
            line: 40,
            column: 2,
            ..SourceSpan::default()
        };
        let mut c = TypeConverter::new(&it, &mut f, fallback);
        c.convert(&named("Nope", vec![]));
        c.convert(&at(named("Nope2", vec![]), 41));
        let out = c.finish();
        let lines: Vec<_> = out
            .diags
            .iter()
            .map(|d| match d {
                TypeDiag::UnresolvedType { span, .. } => span.line,
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(lines, vec![40, 41]);
    }

    #[test]
    fn converting_twice_gives_the_same_node() {
        setup!(bump, it);
        let mut f = Fake::default();
        let vec = f.adt("Vec");
        f.generics.insert(vec, vec![gp("T", None)]);
        let t = nullable(named("Vec", vec![array(ty(TypeKind::U8), num(8))]));
        let (a, _) = run(&it, &mut f, &t);
        let (b, _) = run(&it, &mut f, &t);
        assert_eq!(a, b);
        assert_eq!(a.get_fingerprint(), b.get_fingerprint());
    }
}
