use std::{collections::HashMap, sync::Arc};

use ir::{
    ast::{
        ConstStmt, EnumDecl, Expr, FuncDecl, Generic, ImplDecl, InterfaceDecl, LetStmt, Param,
        ParamPassingKind, Stmt, StructDecl, Type, TypeAliasDecl, TypeKind,
    },
    graph_ids::ModuleId,
    hir::StrId,
    span::SourceSpan,
};

use crate::{
    graph_type::{GraphField, GraphPrimitive, GraphType, GraphTypeInterner, StableIds},
    graph_view::{AstProvider, GraphView},
    impl_head::ImplSlot,
    nodes::{ItemKey, ItemRole, ProbeKey, RefTarget, SymbolKind, TypeDeclKind},
    program::ProgramAccess,
    type_convert::{
        ConstEvalError, Converted, GenericParam, Occurrence, OccurrenceTarget, ReceiverRes,
        TypeConverter, TypeDiag, TypeRes, TypeResolver, ValueRes,
    },
    type_query::{Queries, QueryDiag, QueryKey},
};
use ir::const_fold::{self, FoldError};

#[derive(Clone, Copy, Debug)]
pub enum DeclAst<'a> {
    Struct(&'a StructDecl<'a, 'a>),
    Enum(&'a EnumDecl<'a, 'a>),
    Alias(&'a TypeAliasDecl<'a, 'a>),
    Interface(&'a InterfaceDecl<'a, 'a>),
    Const(&'a ConstStmt<'a, 'a>),
    Static(&'a LetStmt<'a, 'a>),
    Func(&'a FuncDecl<'a, 'a>),
    Impl(&'a ImplDecl<'a, 'a>),
}

impl<'a> DeclAst<'a> {
    pub fn generics(&self) -> &'a [Generic<'a, 'a>] {
        match self {
            Self::Struct(d) => d.generics,
            Self::Enum(d) => d.generics,
            Self::Alias(d) => d.generics,
            Self::Interface(d) => d.generics,
            Self::Const(d) => d.generics,
            Self::Static(_) => None,
            Self::Func(d) => d.generics,
            Self::Impl(d) => d.generics,
        }
        .unwrap_or(&[])
    }

    pub fn span(&self) -> SourceSpan<'a> {
        match self {
            Self::Struct(d) => d.span,
            Self::Enum(d) => d.span,
            Self::Alias(d) => d.span,
            Self::Interface(d) => d.span,
            Self::Const(d) => d.span,
            Self::Static(d) => d.span,
            Self::Func(d) => d.span,
            Self::Impl(d) => d.span,
        }
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone, Copy, Debug, Default)]
pub enum ItemDeclKind {
    TypeAlias(TypeDeclKind),
    #[default]
    Direct,
}

/// The interface or the impl that holds a method.
pub type EnclosingItem = Option<ItemKey>;

/// What the scanner recorded about an item.
#[derive(Clone, Copy, Debug)]
pub struct ItemInfo<'a> {
    pub name: StrId,
    pub parent: EnclosingItem,
    pub decl_kind: ItemDeclKind,
    pub span: SourceSpan<'a>,
}

pub enum Found {
    Hits(Vec<ItemKey>),
    Ambiguous,
}

pub trait GraphAccess<'a>: StableIds {
    fn find_item(&self, key: ItemKey) -> Option<ItemInfo<'a>>;

    fn find_declaration(&self, key: ItemKey) -> Option<DeclAst<'a>>;

    fn lookup(&self, from: ItemKey, what: &RefTarget, probes: &mut Vec<ProbeKey>) -> Found;

    fn module_import_paths(&self, module: ModuleId, alias: StrId) -> Vec<Vec<StrId>>;

    fn auto_import_paths_for_alias(&self, alias: StrId) -> Vec<Vec<StrId>>;
}

pub fn find_decl<'a>(stmts: &'a [Stmt<'a, 'a>], span: SourceSpan<'a>) -> Option<DeclAst<'a>> {
    stmts.iter().find_map(|s| find_in_stmt(*s, span))
}

fn find_in_stmt<'a>(stmt: Stmt<'a, 'a>, span: SourceSpan<'a>) -> Option<DeclAst<'a>> {
    let in_funcs = |funcs: Option<&'a [FuncDecl<'a, 'a>]>| {
        funcs?.iter().find(|f| f.span == span).map(DeclAst::Func)
    };
    match stmt {
        Stmt::Attributed(a) => find_in_stmt(a.inner, span),
        Stmt::Const(c) => (c.span == span).then_some(DeclAst::Const(c)),
        Stmt::Let(l) if l.is_static => (l.span == span).then_some(DeclAst::Static(l)),
        Stmt::StructDecl(s) => (s.span == span).then_some(DeclAst::Struct(s)),
        Stmt::EnumDecl(e) => (e.span == span).then_some(DeclAst::Enum(e)),
        Stmt::TypeAliasDecl(a) => (a.span == span).then_some(DeclAst::Alias(a)),
        Stmt::FuncDecl(f) => (f.span == span).then_some(DeclAst::Func(f)),
        Stmt::InterfaceDecl(i) if i.span == span => Some(DeclAst::Interface(i)),
        Stmt::InterfaceDecl(i) => in_funcs(i.methods),
        Stmt::ImplDecl(i) if i.span == span => Some(DeclAst::Impl(i)),
        Stmt::ImplDecl(i) => in_funcs(i.methods).or_else(|| {
            i.constants?
                .iter()
                .find(|c| c.span == span)
                .map(DeclAst::Const)
        }),
        Stmt::Module(m) => find_decl(m.body, span),
        _ => None,
    }
}

pub type ConstantValue = Option<i64>;

#[derive(Clone)]
pub enum Value<'ty> {
    GraphType(GraphType<'ty>),
    Generics(Arc<[GenericParam<'ty>]>),
    Bounds(Arc<[Vec<GraphType<'ty>>]>),
    Impl(ImplHeader<'ty>),
    Fields(Arc<Fields<'ty>>),
    Signature(Arc<FuncSignature<'ty>>),
    Const(ConstantValue),
}

#[derive(Clone, Copy, Debug)]
pub struct ImplHeader<'ty> {
    pub self_ty: GraphType<'ty>,
    pub interface: Option<GraphType<'ty>>,
}

#[derive(Clone, Debug)]
pub enum Fields<'ty> {
    Struct(Vec<GraphField<'ty>>),
    Enum(Vec<(StrId, Vec<GraphField<'ty>>)>),
}

#[derive(Clone, Debug)]
pub struct FuncSignature<'ty> {
    pub this: Option<ParamPassingKind>,
    pub params: Vec<(StrId, GraphType<'ty>)>,
    pub defaults: Vec<bool>,
    pub ret: GraphType<'ty>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedDiag<'a> {
    pub owner: ItemKey,
    pub diag: TypeDiag<'a>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedOccurrence<'a> {
    pub owner: ItemKey,
    pub occurrence: Occurrence<'a>,
}

#[derive(Default)]
pub struct Sink<'a> {
    pub diags: Vec<OwnedDiag<'a>>,
    pub occurrences: Vec<OwnedOccurrence<'a>>,
    /// Probes each query read, for the graph to register on its owner.
    pub probes: HashMap<QueryKey, Vec<ProbeKey>>,
}

pub struct ResolverContext<'c, 'ty, Graph> {
    pub graph: &'c Graph,
    pub interner: &'c GraphTypeInterner<'ty>,
    pub this_name: StrId,
}

impl<Graph> Clone for ResolverContext<'_, '_, Graph> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Graph> Copy for ResolverContext<'_, '_, Graph> {}

struct GraphGenericParam {
    name: StrId,
    is_const: bool,
}

struct GraphGenericScope {
    owner: ItemKey,
    params: Vec<GraphGenericParam>,
}

enum SelfSrc<'ty> {
    None,
    Fixed(ReceiverRes<'ty>),
    ImplMethod(ItemKey),
}

pub struct GraphResolver<'c, 'a, 'ty, Graph> {
    resolver_context: ResolverContext<'c, 'ty, Graph>,
    queries: &'c mut Queries<'a, Value<'ty>>,
    sink: &'c mut Sink<'a>,
    owner: ItemKey,
    /// Stores the item key which item names are looked up, which can be from the owner, or the owner's body item.
    anchor: ItemKey,
    /// The owner's declaration span, for links that have no better one.
    owner_span: SourceSpan<'a>,
    scopes: Vec<GraphGenericScope>,
    this: SelfSrc<'ty>,
    probes: Vec<ProbeKey>,
}

impl<'c, 'a, 'ty, Graph> StableIds for GraphResolver<'c, 'a, 'ty, Graph>
where
    Graph: StableIds,
{
    fn stable_id(&self, key: ItemKey) -> u128 {
        self.resolver_context.graph.stable_id(key)
    }
}

impl<'c, 'a, 'ty, Graph> GraphResolver<'c, 'a, 'ty, Graph> {
    pub fn find_resolver_for_item(
        resolver_context: ResolverContext<'c, 'ty, Graph>,
        queries: &'c mut Queries<'a, Value<'ty>>,
        sink: &'c mut Sink<'a>,
        owner: ItemKey,
    ) -> Option<Self>
    where
        Graph: GraphAccess<'a>,
    {
        let info = resolver_context.graph.find_item(owner)?;
        let decl = resolver_context.graph.find_declaration(owner)?;

        let mut scopes: Vec<GraphGenericScope> = Vec::new();
        let mut parent = info.parent;
        let mut enclosing = Vec::new();
        while let Some(p) = parent {
            if matches!(p.role, ItemRole::Impl | ItemRole::Interface)
                && let Some(d) = resolver_context.graph.find_declaration(p)
            {
                enclosing.push((p, d));
            }
            parent = resolver_context.graph.find_item(p).and_then(|i| i.parent);
        }
        for (key, d) in enclosing.into_iter().rev() {
            scopes.push(scope_of(key, d.generics()));
        }
        scopes.push(scope_of(owner, decl.generics()));

        let this = match (owner.role, info.parent) {
            (ItemRole::Interface, _) => SelfSrc::Fixed(ReceiverRes::Interface(owner)),
            (_, Some(p)) if p.role == ItemRole::Impl => SelfSrc::ImplMethod(p),
            (_, Some(p)) if p.role == ItemRole::Interface => {
                SelfSrc::Fixed(ReceiverRes::Interface(p))
            }
            _ => SelfSrc::None,
        };

        Some(Self {
            resolver_context,
            queries,
            sink,
            owner,
            anchor: owner,
            owner_span: decl.span(),
            scopes,
            this,
            probes: Vec::new(),
        })
    }

    /// The receiver type inside a struct or enum is the type itself, with its own parameters.
    fn with_own_receiver_ty(mut self, decl: &DeclAst<'a>) -> Self
    where
        Graph: GraphAccess<'a>,
    {
        if matches!(decl, DeclAst::Struct(_) | DeclAst::Enum(_)) {
            let args: Vec<GraphType<'ty>> = (0..decl.generics().len())
                .map(|i| {
                    self.resolver_context.interner.alloc_param(
                        self.resolver_context.graph,
                        self.owner,
                        i as u32,
                    )
                })
                .collect();
            let me = self.resolver_context.interner.alloc_adt(
                self.resolver_context.graph,
                self.owner,
                &args,
            );
            self.this = SelfSrc::Fixed(ReceiverRes::Type(me));
        }
        self
    }

    fn convert(&mut self, ty: &Type<'a, 'a>) -> GraphType<'ty>
    where
        Graph: GraphAccess<'a>,
    {
        let (out, found) = {
            let (it, span) = (self.resolver_context.interner, self.owner_span);
            let mut conv = TypeConverter::new(it, &mut *self, span);
            let out = conv.convert(ty);
            (out, conv.finish())
        };
        self.report(found);
        out
    }

    fn report(&mut self, found: Converted<'a>) {
        let owner = self.owner;
        self.sink.diags.extend(
            found
                .diags
                .into_iter()
                .map(|diag| OwnedDiag { owner, diag }),
        );
        self.sink.occurrences.extend(
            found
                .occurrences
                .into_iter()
                .map(|occurrence| OwnedOccurrence { owner, occurrence }),
        );
    }

    /// Hands the probes this resolver read to the query that ran it.
    fn commit(&mut self, key: QueryKey) {
        let probes = std::mem::take(&mut self.probes);
        let slot = self.sink.probes.entry(key).or_default();
        for p in probes {
            if !slot.contains(&p) {
                slot.push(p);
            }
        }
    }

    fn lookup(&mut self, what: &RefTarget) -> Found
    where
        Graph: GraphAccess<'a>,
    {
        self.resolver_context
            .graph
            .lookup(self.anchor, what, &mut self.probes)
    }

    fn classify_types(&self, hits: Vec<ItemKey>) -> TypeRes
    where
        Graph: GraphAccess<'a>,
    {
        let mut found: Vec<TypeRes> = Vec::new();
        for k in hits {
            let res =
                match k.role {
                    ItemRole::Interface => TypeRes::Interface(k),
                    ItemRole::Type => match self.resolver_context.graph.find_item(k).and_then(|i| {
                        match i.decl_kind {
                            ItemDeclKind::TypeAlias(kind) => Some(kind),
                            ItemDeclKind::Direct => None,
                        }
                    }) {
                        Some(TypeDeclKind::Struct | TypeDeclKind::Enum) => TypeRes::Adt(k),
                        Some(TypeDeclKind::Alias) => TypeRes::Alias(k),
                        None => continue,
                    },
                    // `Pthread :: usize;` is scanned as a const
                    ItemRole::Const => match self.resolver_context.graph.find_declaration(k) {
                        Some(DeclAst::Const(c)) if compute_const_alias_type(c).is_some() => {
                            TypeRes::Alias(k)
                        }
                        _ => continue,
                    },
                    _ => continue,
                };
            if !found.contains(&res) {
                found.push(res);
            }
        }
        match found.len() {
            0 => TypeRes::Missing,
            1 => found.remove(0),
            _ => TypeRes::Ambiguous(
                found
                    .iter()
                    .filter_map(|r| match r {
                        TypeRes::Adt(k) | TypeRes::Interface(k) | TypeRes::Alias(k) => Some(*k),
                        _ => None,
                    })
                    .collect(),
            ),
        }
    }
}

fn scope_of(owner: ItemKey, generics: &[Generic<'_, '_>]) -> GraphGenericScope {
    GraphGenericScope {
        owner,
        params: generics
            .iter()
            .map(|g| GraphGenericParam {
                name: g.type_name,
                is_const: g.is_const,
            })
            .collect(),
    }
}

impl<'c, 'a, 'ty, G> TypeResolver<'a, 'ty> for GraphResolver<'c, 'a, 'ty, G>
where
    G: GraphAccess<'a>,
{
    fn resolve_type(&mut self, path: &[StrId], name: StrId) -> TypeRes {
        if path.is_empty() {
            // Innermost generic scope wins.
            for generic_scope in self.scopes.iter().rev() {
                if let Some(i) = generic_scope
                    .params
                    .iter()
                    .position(|param| param.name == name)
                {
                    return TypeRes::GenericParam {
                        owner: generic_scope.owner,
                        index: i as u32,
                        is_const: generic_scope.params[i].is_const,
                    };
                }
            }
            if name == self.resolver_context.this_name {
                return TypeRes::ReceiverTy;
            }
        }

        let hits = if path.is_empty() {
            let mut hits = Vec::new();
            for kind in [SymbolKind::Type, SymbolKind::Interface, SymbolKind::Const] {
                match self.lookup(&RefTarget::Name { name, kind }) {
                    Found::Ambiguous => return TypeRes::Ambiguous(Vec::new()),
                    Found::Hits(h) => {
                        for k in h {
                            if !hits.contains(&k) {
                                hits.push(k);
                            }
                        }
                    }
                }
            }
            hits
        } else {
            let mut full = path.to_vec();
            full.push(name);
            match self.lookup(&RefTarget::Path(full)) {
                Found::Ambiguous => return TypeRes::Ambiguous(Vec::new()),
                Found::Hits(h) => h,
            }
        };
        self.classify_types(hits)
    }

    fn resolve_value(&mut self, path: &[StrId], name: StrId) -> ValueRes {
        if path.is_empty() {
            for s in self.scopes.iter().rev() {
                if let Some(i) = s.params.iter().position(|p| p.name == name && p.is_const) {
                    return ValueRes::GenericParam {
                        owner: s.owner,
                        index: i as u32,
                    };
                }
            }
        }
        let what = if path.is_empty() {
            RefTarget::ValueName(name)
        } else {
            let mut full = path.to_vec();
            full.push(name);
            RefTarget::Path(full)
        };
        let hits = match self.lookup(&what) {
            Found::Ambiguous => return ValueRes::Ambiguous(Vec::new()),
            Found::Hits(h) => h,
        };
        let mut consts: Vec<ItemKey> = Vec::new();
        for k in hits {
            if k.role == ItemRole::Const && !consts.contains(&k) {
                consts.push(k);
            }
        }
        match consts.len() {
            0 => ValueRes::Missing,
            1 => ValueRes::Const(consts[0]),
            _ => ValueRes::Ambiguous(consts),
        }
    }

    fn generics_of(&mut self, def: ItemKey, at: SourceSpan<'a>) -> Vec<GenericParam<'ty>> {
        let cx = self.resolver_context;
        let Self {
            queries: q, sink, ..
        } = self;
        let key = QueryKey::Generics(def);
        let v = q.run(
            key,
            at,
            || Value::Generics(Arc::from(Vec::new())),
            |q| Value::Generics(compute_generics(cx, q, sink, def)),
        );
        match v {
            Value::Generics(g) => g.to_vec(),
            _ => unreachable!("Generics query returned another kind"),
        }
    }

    fn find_alias_target(&mut self, alias: ItemKey, at: SourceSpan<'a>) -> GraphType<'ty> {
        let cx = self.resolver_context;
        let Self {
            queries: q, sink, ..
        } = self;
        let key = QueryKey::AliasTarget(alias);
        let v = q.run(
            key,
            at,
            || Value::GraphType(cx.interner.error()),
            |q| Value::GraphType(compute_alias(cx, q, sink, alias)),
        );
        match v {
            Value::GraphType(t) => t,
            _ => unreachable!("AliasTarget query returned another kind"),
        }
    }

    fn get_receiver_ty(&mut self) -> ReceiverRes<'ty> {
        match self.this {
            SelfSrc::None => ReceiverRes::None,
            SelfSrc::Fixed(r) => r,
            SelfSrc::ImplMethod(imp) => {
                let cx = self.resolver_context;
                let span = self.owner_span;
                let Self {
                    queries: q, sink, ..
                } = self;
                let v = q.run(
                    QueryKey::Signature(imp),
                    span,
                    || {
                        Value::Impl(ImplHeader {
                            self_ty: cx.interner.error(),
                            interface: None,
                        })
                    },
                    |q| Value::Impl(compute_impl_header(cx, q, sink, imp)),
                );
                match v {
                    Value::Impl(h) => ReceiverRes::Type(h.self_ty),
                    _ => unreachable!("Sig(impl) returned another kind"),
                }
            }
        }
    }
}

impl<'c, 'a, 'ty, G: GraphAccess<'a>> GraphResolver<'c, 'a, 'ty, G> {
    fn const_leaf(&mut self, e: &Expr<'a, 'a>) -> Result<i64, FoldError> {
        let (path, name, span) = match e {
            Expr::Ident { name, span } => (&[][..], *name, *span),
            Expr::ModulePath { segments, span } => match segments.split_last() {
                Some((name, path)) => (path, *name, *span),
                None => return Err(FoldError::NotConstant),
            },
            Expr::ModuleAccess {
                segments,
                member,
                span,
            } => (*segments, *member, *span),
            _ => return Err(FoldError::NotConstant),
        };
        let owner = self.owner;
        match self.resolve_value(path, name) {
            ValueRes::Const(k) => {
                self.sink.occurrences.push(OwnedOccurrence {
                    owner,
                    occurrence: Occurrence {
                        span,
                        target: OccurrenceTarget::Item(k),
                    },
                });
                let cx = self.resolver_context;
                let Self {
                    queries: q, sink, ..
                } = self;
                match q.run(
                    QueryKey::ConstValue(k),
                    span,
                    || Value::Const(None),
                    |q| Value::Const(compute_const(cx, q, sink, k)),
                ) {
                    Value::Const(Some(v)) => Ok(v),
                    Value::Const(None) => Err(FoldError::Reported),
                    _ => unreachable!("ConstValue query returned another kind"),
                }
            }
            // A const generic parameter has no value until it is instantiated.
            ValueRes::GenericParam { .. } => Err(FoldError::NotConstant),
            ValueRes::Missing => {
                self.sink.diags.push(OwnedDiag {
                    owner,
                    diag: TypeDiag::UnresolvedValue {
                        path: path.to_vec(),
                        name,
                        span,
                    },
                });
                Err(FoldError::Reported)
            }
            ValueRes::Ambiguous(candidates) => {
                self.sink.diags.push(OwnedDiag {
                    owner,
                    diag: TypeDiag::Ambiguous {
                        path: path.to_vec(),
                        name,
                        candidates,
                        span,
                    },
                });
                Err(FoldError::Reported)
            }
        }
    }
}

fn compute_const<'c, 'a, 'ty, G>(
    cx: ResolverContext<'c, 'ty, G>,
    q: &mut Queries<'a, Value<'ty>>,
    sink: &mut Sink<'a>,
    item: ItemKey,
) -> Option<i64>
where
    G: GraphAccess<'a>,
{
    let Some(DeclAst::Const(decl)) = cx.graph.find_declaration(item) else {
        return None;
    };
    let mut r = find_resolver_for(cx, q, sink, item)?;
    let out = match const_fold::eval(decl.value, &mut |leaf| r.const_leaf(leaf)) {
        Ok(v) => Some(v),
        Err(f) => {
            let error = match f.error {
                FoldError::Overflow => Some(ConstEvalError::Overflow),
                FoldError::DivisionByZero => Some(ConstEvalError::DivisionByZero),
                FoldError::NotConstant => Some(ConstEvalError::NotConstant),
                FoldError::Reported => None,
            };
            if let Some(error) = error {
                let owner = r.owner;
                r.sink.diags.push(OwnedDiag {
                    owner,
                    diag: TypeDiag::ConstEval {
                        error,
                        span: f.at.get_span(),
                    },
                });
            }
            None
        }
    };
    r.commit(QueryKey::ConstValue(item));
    out
}

fn find_resolver_for<'c, 'a, 'ty, Graph>(
    cx: ResolverContext<'c, 'ty, Graph>,
    q: &'c mut Queries<'a, Value<'ty>>,
    sink: &'c mut Sink<'a>,
    item: ItemKey,
) -> Option<GraphResolver<'c, 'a, 'ty, Graph>>
where
    Graph: GraphAccess<'a>,
{
    let decl = cx.graph.find_declaration(item)?;
    Some(GraphResolver::find_resolver_for_item(cx, q, sink, item)?.with_own_receiver_ty(&decl))
}

fn compute_generics<'c, 'a, 'ty, Graph>(
    cx: ResolverContext<'c, 'ty, Graph>,
    q: &mut Queries<'a, Value<'ty>>,
    sink: &mut Sink<'a>,
    def: ItemKey,
) -> Arc<[GenericParam<'ty>]>
where
    Graph: GraphAccess<'a>,
{
    let Some(decl) = cx.graph.find_declaration(def) else {
        return Arc::from(Vec::new());
    };
    let Some(mut r) = find_resolver_for(cx, q, sink, def) else {
        return Arc::from(Vec::new());
    };
    let out: Vec<GenericParam<'ty>> = decl
        .generics()
        .iter()
        .map(|g| GenericParam {
            name: g.type_name,
            is_const: g.is_const,
            default: g.default_type.as_ref().map(|d| r.convert(d)),
        })
        .collect();
    r.commit(QueryKey::Generics(def));
    Arc::from(out)
}

fn compute_bounds<'c, 'a, 'ty, G>(
    cx: ResolverContext<'c, 'ty, G>,
    q: &mut Queries<'a, Value<'ty>>,
    sink: &mut Sink<'a>,
    def: ItemKey,
) -> Arc<[Vec<GraphType<'ty>>]>
where
    G: GraphAccess<'a>,
{
    let (Some(decl), Some(mut r)) = (
        cx.graph.find_declaration(def),
        find_resolver_for(cx, q, sink, def),
    ) else {
        return Arc::from(Vec::new());
    };
    let out: Vec<Vec<GraphType<'ty>>> = decl
        .generics()
        .iter()
        .map(|g| g.constraints.iter().map(|c| r.convert(c)).collect())
        .collect();
    r.commit(QueryKey::InterfaceBounds(def));
    Arc::from(out)
}

fn compute_alias<'c, 'a, 'ty, G>(
    cx: ResolverContext<'c, 'ty, G>,
    q: &mut Queries<'a, Value<'ty>>,
    sink: &mut Sink<'a>,
    alias: ItemKey,
) -> GraphType<'ty>
where
    G: GraphAccess<'a>,
{
    let owned;
    let target: &Type<'a, 'a> = match cx.graph.find_declaration(alias) {
        Some(DeclAst::Alias(d)) => &d.ty,
        Some(DeclAst::Const(c)) => match compute_const_alias_type(c) {
            Some(t) => {
                owned = t;
                &owned
            }
            None => return cx.interner.error(),
        },
        _ => return cx.interner.error(),
    };
    let Some(mut r) = find_resolver_for(cx, q, sink, alias) else {
        return cx.interner.error();
    };
    let out = r.convert(target);
    r.commit(QueryKey::AliasTarget(alias));
    out
}

fn compute_impl_header<'c, 'a, 'ty, G>(
    cx: ResolverContext<'c, 'ty, G>,
    q: &mut Queries<'a, Value<'ty>>,
    sink: &mut Sink<'a>,
    imp: ItemKey,
) -> ImplHeader<'ty>
where
    G: GraphAccess<'a>,
{
    let Some(DeclAst::Impl(decl)) = cx.graph.find_declaration(imp) else {
        return ImplHeader {
            self_ty: cx.interner.error(),
            interface: None,
        };
    };
    let Some(mut r) = find_resolver_for(cx, q, sink, imp) else {
        return ImplHeader {
            self_ty: cx.interner.error(),
            interface: None,
        };
    };
    let self_ty = r.convert(&decl.target);
    let interface = decl.interface.as_ref().map(|i| r.convert(i));
    r.commit(QueryKey::Signature(imp));
    ImplHeader { self_ty, interface }
}

#[derive(Debug, Default)]
pub struct Diagnostics<'a> {
    pub types: Vec<OwnedDiag<'a>>,
    pub cycles: Vec<crate::nodes::CycleChain<'a>>,
}

pub struct TypeQueries<'c, 'a, 'ty, G> {
    cx: ResolverContext<'c, 'ty, G>,
    q: Queries<'a, Value<'ty>>,
    sink: Sink<'a>,
}

impl<'c, 'a, 'ty, G> TypeQueries<'c, 'a, 'ty, G>
where
    G: GraphAccess<'a>,
{
    pub fn new(g: &'c G, it: &'c GraphTypeInterner<'ty>, this_name: StrId) -> Self {
        Self {
            cx: ResolverContext {
                graph: g,
                interner: it,
                this_name,
            },
            q: Queries::new(),
            sink: Sink::default(),
        }
    }

    pub fn compute_alias_target(&mut self, alias: ItemKey, at: SourceSpan<'a>) -> GraphType<'ty> {
        let cx = self.cx;
        let Self { q, sink, .. } = self;
        match q.run(
            QueryKey::AliasTarget(alias),
            at,
            || Value::GraphType(cx.interner.error()),
            |q| Value::GraphType(compute_alias(cx, q, sink, alias)),
        ) {
            Value::GraphType(t) => t,
            _ => unreachable!(),
        }
    }

    pub fn compute_generics_of(&mut self, def: ItemKey) -> Arc<[GenericParam<'ty>]> {
        let cx = self.cx;
        let at = cx.graph.find_item(def).map(|i| i.span).unwrap_or_default();
        let Self { q, sink, .. } = self;
        match q.run(
            QueryKey::Generics(def),
            at,
            || Value::Generics(Arc::from(Vec::new())),
            |q| Value::Generics(compute_generics(cx, q, sink, def)),
        ) {
            Value::Generics(g) => g,
            _ => unreachable!(),
        }
    }

    pub fn compute_impl_header(&mut self, imp: ItemKey) -> ImplHeader<'ty> {
        let cx = self.cx;
        let at = cx.graph.find_item(imp).map(|i| i.span).unwrap_or_default();
        let Self { q, sink, .. } = self;
        match q.run(
            QueryKey::Signature(imp),
            at,
            || {
                Value::Impl(ImplHeader {
                    self_ty: cx.interner.error(),
                    interface: None,
                })
            },
            |q| Value::Impl(compute_impl_header(cx, q, sink, imp)),
        ) {
            Value::Impl(h) => h,
            _ => unreachable!(),
        }
    }

    pub fn compute_const_value(&mut self, item: ItemKey, at: SourceSpan<'a>) -> Option<i64> {
        let cx = self.cx;
        let Self { q, sink, .. } = self;
        match q.run(
            QueryKey::ConstValue(item),
            at,
            || Value::Const(None),
            |q| Value::Const(compute_const(cx, q, sink, item)),
        ) {
            Value::Const(v) => v,
            _ => unreachable!(),
        }
    }

    /// Replaces every named constant in `ty` by its value, so `[N]u8` and `[4]u8` are the same type.
    pub fn normalize(&mut self, ty: GraphType<'ty>) -> GraphType<'ty> {
        let cx = self.cx;
        cx.interner.normalize(cx.graph, ty, |k| {
            let at = cx.graph.find_item(k).map(|i| i.span).unwrap_or_default();
            self.compute_const_value(k, at)
                .and_then(|v| u64::try_from(v).ok())
        })
    }

    /// The field types of a struct, or the variant types of an enum.
    pub fn compute_field_types(&mut self, def: ItemKey) -> Arc<Fields<'ty>> {
        let cx = self.cx;
        let at = cx.graph.find_item(def).map(|i| i.span).unwrap_or_default();
        let Self { q, sink, .. } = self;
        match q.run(
            QueryKey::FieldTypes(def),
            at,
            || Value::Fields(Arc::new(Fields::Struct(Vec::new()))),
            |q| Value::Fields(compute_fields(cx, q, sink, def)),
        ) {
            Value::Fields(f) => f,
            _ => unreachable!(),
        }
    }

    pub fn compute_generic_bounds(&mut self, def: ItemKey) -> Arc<[Vec<GraphType<'ty>>]> {
        let cx = self.cx;
        let at = cx.graph.find_item(def).map(|i| i.span).unwrap_or_default();
        let Self { q, sink, .. } = self;
        match q.run(
            QueryKey::InterfaceBounds(def),
            at,
            || Value::Bounds(Arc::from(Vec::new())),
            |q| Value::Bounds(compute_bounds(cx, q, sink, def)),
        ) {
            Value::Bounds(b) => b,
            _ => unreachable!(),
        }
    }

    pub fn lower_body_type(
        &mut self,
        owner: ItemKey,
        anchor: ItemKey,
        ty: &Type<'a, 'a>,
        base: u32,
    ) -> (GraphType<'ty>, u32) {
        let cx = self.cx;
        let Self { q, sink, .. } = self;
        let Some(mut r) = find_resolver_for(cx, q, sink, owner) else {
            return (cx.interner.error(), 0);
        };
        r.anchor = anchor;
        let (out, count, found) = {
            let span = r.owner_span;
            let mut type_converter =
                TypeConverter::new(cx.interner, &mut r, span).with_placeholders(owner, base);
            let out = type_converter.convert(ty);
            (
                out,
                type_converter.placeholder_count(),
                type_converter.finish(),
            )
        };
        r.report(found);
        r.commit(QueryKey::Body(owner));
        (out, count)
    }

    pub fn compute_func_signature(&mut self, func: ItemKey) -> Arc<FuncSignature<'ty>> {
        let cx = self.cx;
        let at = cx.graph.find_item(func).map(|i| i.span).unwrap_or_default();
        let Self { q, sink, .. } = self;
        match q.run(
            QueryKey::Signature(func),
            at,
            || Value::Signature(Arc::new(create_error_sig(cx.interner))),
            |q| Value::Signature(compute_func_signature(cx, q, sink, func)),
        ) {
            Value::Signature(s) => s,
            _ => unreachable!(),
        }
    }

    pub fn is_cached(&self, key: QueryKey) -> bool {
        self.q.is_cached(key)
    }

    pub fn get_probes(&self) -> &HashMap<QueryKey, Vec<ProbeKey>> {
        &self.sink.probes
    }

    pub fn get_occurrences(&self) -> &[OwnedOccurrence<'a>] {
        &self.sink.occurrences
    }

    pub fn take_diagnostics(&mut self) -> Diagnostics<'a> {
        let cycles = self
            .q
            .take_diags()
            .into_iter()
            .map(|d| match d {
                QueryDiag::Cycle(c) => c,
            })
            .collect();
        Diagnostics {
            types: std::mem::take(&mut self.sink.diags),
            cycles,
        }
    }
}

fn create_error_sig<'ty>(it: &GraphTypeInterner<'ty>) -> FuncSignature<'ty> {
    FuncSignature {
        this: None,
        params: Vec::new(),
        defaults: Vec::new(),
        ret: it.error(),
    }
}

fn compute_fields<'c, 'a, 'ty, G>(
    cx: ResolverContext<'c, 'ty, G>,
    q: &mut Queries<'a, Value<'ty>>,
    sink: &mut Sink<'a>,
    def: ItemKey,
) -> Arc<Fields<'ty>>
where
    G: GraphAccess<'a>,
{
    let decl = cx.graph.find_declaration(def);
    let (Some(decl), Some(mut r)) = (decl, find_resolver_for(cx, q, sink, def)) else {
        return Arc::new(Fields::Struct(Vec::new()));
    };

    let out = match decl {
        DeclAst::Struct(s) => {
            let mut fields = Vec::new();
            for p in s.params.unwrap_or(&[]) {
                if let Param::Normal(f) = *p {
                    fields.push(GraphField {
                        name: f.name,
                        ty: r.convert(&f.type_annotation),
                        visibility: f.visibility,
                        manual: f.manual,
                    });
                }
            }
            Fields::Struct(fields)
        }
        DeclAst::Enum(e) => Fields::Enum(
            e.variants
                .iter()
                .map(|v| {
                    let fields = v
                        .fields
                        .iter()
                        .map(|f| GraphField {
                            name: f.name,
                            ty: r.convert(&f.field_type),
                            visibility: f.visibility,
                            manual: f.manual,
                        })
                        .collect();
                    (v.name, fields)
                })
                .collect(),
        ),
        _ => Fields::Struct(Vec::new()),
    };
    r.commit(QueryKey::FieldTypes(def));
    Arc::new(out)
}

fn compute_func_signature<'c, 'a, 'ty, G>(
    cx: ResolverContext<'c, 'ty, G>,
    q: &mut Queries<'a, Value<'ty>>,
    sink: &mut Sink<'a>,
    func: ItemKey,
) -> Arc<FuncSignature<'ty>>
where
    G: GraphAccess<'a>,
{
    let Some(DeclAst::Func(decl)) = cx.graph.find_declaration(func) else {
        return Arc::new(create_error_sig(cx.interner));
    };
    let Some(mut r) = find_resolver_for(cx, q, sink, func) else {
        return Arc::new(create_error_sig(cx.interner));
    };

    let mut this = None;
    let mut params = Vec::new();
    let mut defaults = Vec::new();
    for p in decl.params.unwrap_or(&[]) {
        match *p {
            Param::Normal(p) => {
                params.push((p.name, r.convert(&p.type_annotation)));
                defaults.push(p.default_value.is_some());
            }
            Param::This(t) => this = Some(t.passing_kind),
        }
    }
    let ret = match &decl.return_type {
        Some(t) => r.convert(t),
        None => cx.interner.alloc_graph_primitive(GraphPrimitive::Void),
    };
    r.commit(QueryKey::Signature(func));
    Arc::new(FuncSignature {
        this,
        params,
        defaults,
        ret,
    })
}

impl<'a, P: AstProvider<'a>> ProgramAccess<'a> for GraphView<'_, 'a, '_, P> {
    fn find_func_body_of(&self, sig: ItemKey) -> Option<ItemKey> {
        let entry = self.entry(sig.module)?;
        let (name, ordinal, role) = entry.identities.describe(sig)?;
        if role != ItemRole::FuncSig {
            return None;
        }
        self.index_of(entry).bodies.get(&(name, ordinal)).copied()
    }

    fn find_methods(&self, container: ItemKey) -> Vec<ItemKey> {
        let Some(entry) = self.entry(container.module) else {
            return Vec::new();
        };
        self.index_of(entry)
            .members
            .get(&container)
            .cloned()
            .unwrap_or_default()
    }

    fn find_impls_in(&self, slot: ImplSlot) -> Vec<ItemKey> {
        self.impls().in_slot(slot).to_vec()
    }

    fn blanket_impls(&self) -> Vec<ItemKey> {
        self.impls().get_blanket().to_vec()
    }

    fn find_interface_by_name(&self, name: StrId) -> Option<ItemKey> {
        let sym = crate::nodes::SymbolName {
            name,
            kind: crate::nodes::SymbolKind::Interface,
        };
        for entry in self.graph.modules.iter().flatten() {
            if let Some(hits) = entry.resolved.symbols.items.get(&sym)
                && let Some(&first) = hits.first()
            {
                return Some(first);
            }
        }
        None
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use ir::{
        ast::{
            AttributedStmt, EnumVariant, Field, ModuleDecl, NormalParam, ParamPassingKind,
            ThisParam, TypeKind,
        },
        hir::{FuncModifiers, Visibility},
    };
    use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool};

    use super::*;
    use crate::{
        graph_type::{ArrayLength, GraphTypeKind},
        nodes::{ItemId, SymbolName},
    };

    pub(crate) type Ty = Type<'static, 'static>;

    pub(crate) fn pool() -> &'static StringPool {
        static POOL: std::sync::OnceLock<StringPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| StringPool::new().unwrap())
    }

    pub(crate) fn s(x: &str) -> StrId {
        StrId(pool().intern(x))
    }

    pub(crate) fn leak<T>(t: T) -> &'static T {
        Box::leak(Box::new(t))
    }

    pub(crate) fn leak_slice<T>(v: Vec<T>) -> &'static [T] {
        Box::leak(v.into_boxed_slice())
    }

    pub(crate) fn sp(line: usize) -> SourceSpan<'static> {
        SourceSpan {
            line,
            column: 1,
            end_line: line,
            end_column: 2,
            ..SourceSpan::default()
        }
    }

    pub(crate) fn ty(kind: TypeKind<'static, 'static>, line: usize) -> Ty {
        Type {
            kind,
            nullable: false,
            span: sp(line),
        }
    }

    pub(crate) fn named(name: &str, args: Vec<Ty>, line: usize) -> Ty {
        ty(
            TypeKind::Struct {
                name: s(name),
                path: &[],
                generics: leak_slice(args),
            },
            line,
        )
    }

    pub(crate) fn generic(name: &str, default: Option<Ty>) -> Generic<'static, 'static> {
        Generic {
            type_name: s(name),
            span: sp(0),
            is_const: false,
            is_static: false,
            constraints: &[],
            default_type: default,
            min_provenance: None,
        }
    }

    pub(crate) fn generics(
        g: Vec<Generic<'static, 'static>>,
    ) -> Option<&'static [Generic<'static, 'static>]> {
        (!g.is_empty()).then(|| leak_slice(g))
    }

    pub(crate) fn param(name: &str, t: Ty) -> Param<'static, 'static> {
        Param::Normal(leak(NormalParam {
            is_mut: false,
            name: s(name),
            type_annotation: t,
            visibility: Visibility::Public,
            span: sp(0),
            manual: false,
            default_value: None,
            multi_place: None,
        }))
    }

    pub(crate) fn struct_decl(
        name: &str,
        g: Vec<Generic<'static, 'static>>,
        fields: Vec<(&str, Ty)>,
        line: usize,
    ) -> &'static StructDecl<'static, 'static> {
        leak(StructDecl {
            visibility: Visibility::Public,
            name: s(name),
            generics: generics(g),
            params: Some(leak_slice(
                fields.into_iter().map(|(n, t)| param(n, t)).collect(),
            )),
            name_span: sp(line),
            span: sp(line),
        })
    }

    pub(crate) fn alias_decl(
        name: &str,
        g: Vec<Generic<'static, 'static>>,
        target: Ty,
        line: usize,
    ) -> &'static TypeAliasDecl<'static, 'static> {
        leak(TypeAliasDecl {
            visibility: Visibility::Public,
            name: s(name),
            generics: generics(g),
            ty: target,
            name_span: sp(line),
            span: sp(line),
        })
    }

    pub(crate) fn func_decl(
        name: &str,
        params: Vec<Param<'static, 'static>>,
        ret: Option<Ty>,
        line: usize,
    ) -> FuncDecl<'static, 'static> {
        FuncDecl {
            name: s(name),
            generics: None,
            params: Some(leak_slice(params)),
            return_type: ret,
            name_span: sp(line),
            span: sp(line),
            function_metadata: FuncModifiers::default(),
            body: None,
            return_binders: &[],
            ensures: &[],
            attrs: &[],
        }
    }

    pub(crate) struct Rec {
        name: StrId,
        parent: Option<ItemKey>,
        decl_kind: ItemDeclKind,
        decl: DeclAst<'static>,
    }

    #[derive(Default)]
    pub(crate) struct World {
        pub(crate) items: HashMap<ItemKey, Rec>,
        pub(crate) by_name: HashMap<SymbolName, Vec<ItemKey>>,
    }

    impl StableIds for World {
        fn stable_id(&self, key: ItemKey) -> u128 {
            let mut h: u128 = 0x6c62272e07bb014262b821756295c58d;
            for b in self.items[&key]
                .name
                .as_str()
                .bytes()
                .chain([key.item.0 as u8])
            {
                h ^= u128::from(b);
                h = h.wrapping_mul(0x0000000001000000000000000000013b);
            }
            h
        }
    }

    impl World {
        pub(crate) fn add(
            &mut self,
            name: &str,
            role: ItemRole,
            kind: ItemDeclKind,
            parent: Option<ItemKey>,
            decl: DeclAst<'static>,
        ) -> ItemKey {
            let key = ItemKey {
                module: crate::nodes::ModuleId(0),
                item: ItemId(self.items.len() as u32),
                role,
            };
            self.items.insert(
                key,
                Rec {
                    name: s(name),
                    parent,
                    decl_kind: kind,
                    decl,
                },
            );
            let sym = match role {
                ItemRole::Type => Some(SymbolKind::Type),
                ItemRole::Interface => Some(SymbolKind::Interface),
                ItemRole::Const => Some(SymbolKind::Const),
                _ => None,
            };
            if let (Some(kind), None) = (sym, parent) {
                self.by_name
                    .entry(SymbolName {
                        name: s(name),
                        kind,
                    })
                    .or_default()
                    .push(key);
            }
            key
        }

        pub(crate) fn strukt(&mut self, d: &'static StructDecl<'static, 'static>) -> ItemKey {
            self.add(
                d.name.as_str(),
                ItemRole::Type,
                ItemDeclKind::TypeAlias(TypeDeclKind::Struct),
                None,
                DeclAst::Struct(d),
            )
        }

        pub(crate) fn alias(&mut self, d: &'static TypeAliasDecl<'static, 'static>) -> ItemKey {
            self.add(
                d.name.as_str(),
                ItemRole::Type,
                ItemDeclKind::TypeAlias(TypeDeclKind::Alias),
                None,
                DeclAst::Alias(d),
            )
        }
    }

    impl GraphAccess<'static> for World {
        fn find_item(&self, key: ItemKey) -> Option<ItemInfo<'static>> {
            let r = self.items.get(&key)?;
            Some(ItemInfo {
                name: r.name,
                parent: r.parent,
                decl_kind: r.decl_kind,
                span: r.decl.span(),
            })
        }

        fn find_declaration(&self, key: ItemKey) -> Option<DeclAst<'static>> {
            self.items.get(&key).map(|r| r.decl)
        }

        fn lookup(&self, from: ItemKey, what: &RefTarget, probes: &mut Vec<ProbeKey>) -> Found {
            let sym = match what {
                RefTarget::Name { name, kind } => SymbolName {
                    name: *name,
                    kind: *kind,
                },
                RefTarget::ValueName(name) => SymbolName {
                    name: *name,
                    kind: SymbolKind::Const,
                },
                RefTarget::Path(_) => return Found::Hits(Vec::new()),
                RefTarget::Method { .. } => todo!(),
                RefTarget::TypeMethod { .. } => todo!(),
            };
            probes.push(ProbeKey::Symbol {
                module: from.module,
                sym,
            });
            Found::Hits(self.by_name.get(&sym).cloned().unwrap_or_default())
        }

        fn module_import_paths(&self, _module: ModuleId, _alias: StrId) -> Vec<Vec<StrId>> {
            Vec::new()
        }

        fn auto_import_paths_for_alias(&self, _alias: StrId) -> Vec<Vec<StrId>> {
            Vec::new()
        }
    }

    macro_rules! setup {
        ($bump:ident, $it:ident) => {
            let $bump = GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap();
            let $it =
                GraphTypeInterner::new(&$bump, std::sync::Arc::new(StringPool::new().unwrap()));
        };
    }

    #[test]
    pub(crate) fn generics_with_defaults_in_terms_of_their_own_params() {
        setup!(bump, it);
        let mut w = World::default();
        let vec = w.strukt(struct_decl("Vec", vec![generic("T", None)], vec![], 1));
        let map = w.strukt(struct_decl(
            "Map",
            vec![
                generic("K", None),
                generic("V", Some(named("Vec", vec![named("K", vec![], 3)], 3))),
            ],
            vec![],
            2,
        ));

        let mut tq = TypeQueries::new(&w, &it, s("This"));
        let g = tq.compute_generics_of(map);
        assert_eq!(g.len(), 2);
        assert!(g[0].default.is_none());
        let k = it.alloc_param(&w, map, 0);
        assert_eq!(g[1].default, Some(it.alloc_adt(&w, vec, &[k])));
        assert!(tq.take_diagnostics().types.is_empty());

        assert!(tq.is_cached(QueryKey::Generics(map)));
    }

    #[test]
    pub(crate) fn alias_expands_and_field_types_see_through_it() {
        setup!(bump, it);
        let mut w = World::default();
        let pair = w.alias(alias_decl(
            "Pair",
            vec![generic("T", None)],
            ty(
                TypeKind::Tuple {
                    values: leak_slice(vec![named("T", vec![], 1), named("T", vec![], 1)]),
                },
                1,
            ),
            1,
        ));
        let holder = w.strukt(struct_decl(
            "Holder",
            vec![],
            vec![("p", named("Pair", vec![ty(TypeKind::I32, 5)], 5))],
            2,
        ));

        let mut tq = TypeQueries::new(&w, &it, s("This"));
        let target = tq.compute_alias_target(pair, sp(0));
        let p = it.alloc_param(&w, pair, 0);
        assert_eq!(target, it.tuple(&[p, p]));

        let fields = tq.compute_field_types(holder);
        let Fields::Struct(fields) = &*fields else {
            panic!("a struct")
        };
        let i = it.alloc_graph_primitive(GraphPrimitive::I32);
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].ty, it.tuple(&[i, i]));

        let d = tq.take_diagnostics();
        assert!(d.types.is_empty() && d.cycles.is_empty());
        assert!(tq.get_occurrences().iter().any(|o| o.owner == holder
            && o.occurrence.target == crate::type_convert::OccurrenceTarget::Item(pair)));
        assert!(
            tq.get_probes()[&QueryKey::FieldTypes(holder)].contains(&ProbeKey::Symbol {
                module: holder.module,
                sym: SymbolName {
                    name: s("Pair"),
                    kind: SymbolKind::Type
                }
            })
        );
    }

    #[test]
    pub(crate) fn alias_cycle_is_a_diagnostic_with_spans() {
        setup!(bump, it);
        let mut w = World::default();
        let a = w.alias(alias_decl("A", vec![], named("B", vec![], 11), 10));
        let b = w.alias(alias_decl("B", vec![], named("A", vec![], 21), 20));

        let mut tq = TypeQueries::new(&w, &it, s("This"));
        let got = tq.compute_alias_target(a, sp(99));
        assert!(got.is_error());

        let d = tq.take_diagnostics();
        assert_eq!(d.cycles.len(), 1);
        let links: Vec<_> = d.cycles[0]
            .links
            .iter()
            .map(|l| (l.from, l.to, l.span.line))
            .collect();
        assert_eq!(links, vec![(a, b, 11), (b, a, 21)]);
        assert_eq!(d.cycles[0].kind, crate::nodes::CycleKind::Alias);

        assert!(tq.is_cached(QueryKey::AliasTarget(a)));
        assert!(!tq.is_cached(QueryKey::AliasTarget(b)));
        assert!(tq.compute_alias_target(a, sp(99)).is_error());
        assert!(tq.take_diagnostics().cycles.is_empty());
    }

    #[test]
    pub(crate) fn a_default_that_names_its_own_type_is_a_cycle() {
        setup!(bump, it);
        let mut w = World::default();
        let st = w.strukt(struct_decl(
            "S",
            vec![generic("T", Some(named("S", vec![], 4)))],
            vec![],
            3,
        ));
        let mut tq = TypeQueries::new(&w, &it, s("This"));
        tq.compute_generics_of(st);
        let d = tq.take_diagnostics();
        assert_eq!(d.cycles.len(), 1);
        assert_eq!(d.cycles[0].links.len(), 1);
        assert_eq!(d.cycles[0].links[0].span.line, 4);
    }

    #[test]
    pub(crate) fn struct_by_value_recursion_is_not_a_query_cycle() {
        setup!(bump, it);
        let mut w = World::default();
        let a = w.strukt(struct_decl(
            "A",
            vec![],
            vec![("b", named("B", vec![], 2))],
            1,
        ));
        let b = w.strukt(struct_decl(
            "B",
            vec![],
            vec![("a", named("A", vec![], 4))],
            3,
        ));
        let mut tq = TypeQueries::new(&w, &it, s("This"));
        tq.compute_field_types(a);
        tq.compute_field_types(b);
        let d = tq.take_diagnostics();
        assert!(d.cycles.is_empty() && d.types.is_empty());
    }

    #[test]
    pub(crate) fn method_sees_impl_generics_and_this() {
        setup!(bump, it);
        let mut w = World::default();
        let vec = w.strukt(struct_decl("Vec", vec![generic("T", None)], vec![], 1));

        let first = leak(func_decl(
            "first",
            vec![
                Param::This(leak(ThisParam {
                    passing_kind: ParamPassingKind::RefConst,
                    span: sp(0),
                    multi_place: None,
                })),
                param("i", ty(TypeKind::Usize, 11)),
            ],
            Some(named("T", vec![], 11)),
            11,
        ));
        let me = leak(func_decl("me", vec![], Some(ty(TypeKind::This, 12)), 12));
        let imp = leak(ImplDecl {
            generics: generics(vec![generic("T", None)]),
            target: named("Vec", vec![named("T", vec![], 10)], 10),
            interface: None,
            methods: Some(leak_slice(vec![*first, *me])),
            span: sp(10),
            constants: None,
            is_unsafe: false,
        });
        let imp_key = w.add(
            "Vec",
            ItemRole::Impl,
            ItemDeclKind::Direct,
            None,
            DeclAst::Impl(imp),
        );
        let first_key = w.add(
            "first",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            Some(imp_key),
            DeclAst::Func(first),
        );
        let me_key = w.add(
            "me",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            Some(imp_key),
            DeclAst::Func(me),
        );

        let mut tq = TypeQueries::new(&w, &it, s("This"));
        let t = it.alloc_param(&w, imp_key, 0);
        let vec_t = it.alloc_adt(&w, vec, &[t]);

        let hdr = tq.compute_impl_header(imp_key);
        assert_eq!(hdr.self_ty, vec_t);
        assert!(hdr.interface.is_none());

        let sig = tq.compute_func_signature(first_key);
        assert_eq!(sig.this, Some(ParamPassingKind::RefConst));
        assert_eq!(
            sig.params,
            vec![(s("i"), it.alloc_graph_primitive(GraphPrimitive::Usize))]
        );
        assert_eq!(sig.ret, t);

        let sig = tq.compute_func_signature(me_key);
        assert_eq!(sig.ret, vec_t);
        assert!(tq.take_diagnostics().types.is_empty());
    }

    #[test]
    pub(crate) fn missing_return_type_is_void_and_unknown_names_are_reported_once() {
        setup!(bump, it);
        let mut w = World::default();
        let f = leak(func_decl(
            "f",
            vec![param("x", named("Nope", vec![], 7))],
            None,
            6,
        ));
        let f_key = w.add(
            "f",
            ItemRole::FuncSig,
            ItemDeclKind::Direct,
            None,
            DeclAst::Func(f),
        );

        let mut tq = TypeQueries::new(&w, &it, s("This"));
        let sig = tq.compute_func_signature(f_key);
        assert_eq!(sig.ret, it.alloc_graph_primitive(GraphPrimitive::Void));
        assert!(sig.params[0].1.is_error());
        tq.compute_func_signature(f_key);

        let d = tq.take_diagnostics();
        assert_eq!(d.types.len(), 1);
        assert_eq!(d.types[0].owner, f_key);
        assert!(matches!(
            &d.types[0].diag,
            TypeDiag::UnresolvedType { span, .. } if span.line == 7
        ));
    }

    #[test]
    pub(crate) fn enum_variants() {
        setup!(bump, it);
        let mut w = World::default();
        let variants = leak_slice(vec![
            EnumVariant {
                name: s("None"),
                fields: &[],
                span: sp(0),
            },
            EnumVariant {
                name: s("Some"),
                fields: leak_slice(vec![Field {
                    name: s("0"),
                    field_type: ty(TypeKind::U8, 2),
                    visibility: Visibility::Public,
                    span: sp(0),
                    manual: false,
                }]),
                span: sp(0),
            },
        ]);
        let e = leak(EnumDecl {
            name: s("Opt"),
            visibility: Visibility::Public,
            generics: None,
            variants,
            name_span: sp(1),
            span: sp(1),
        });
        let key = w.add(
            "Opt",
            ItemRole::Type,
            ItemDeclKind::TypeAlias(TypeDeclKind::Enum),
            None,
            DeclAst::Enum(e),
        );
        let mut tq = TypeQueries::new(&w, &it, s("This"));
        let f = tq.compute_field_types(key);
        let Fields::Enum(vs) = &*f else {
            panic!("an enum")
        };
        assert_eq!(vs.len(), 2);
        assert!(vs[0].1.is_empty());
        assert_eq!(vs[1].1[0].ty, it.alloc_graph_primitive(GraphPrimitive::U8));
    }

    #[test]
    pub(crate) fn this_in_a_struct_is_the_struct_with_its_own_params() {
        setup!(bump, it);
        let mut w = World::default();
        let node = w.strukt(struct_decl(
            "Node",
            vec![generic("T", None)],
            vec![(
                "next",
                ty(
                    TypeKind::SafePointer {
                        inner: leak(ty(TypeKind::This, 2)),
                        mutability_state: ir::ast::MutabilityState::Const,
                    },
                    2,
                ),
            )],
            1,
        ));
        let mut tq = TypeQueries::new(&w, &it, s("This"));
        let Fields::Struct(f) = &*tq.compute_field_types(node) else {
            panic!()
        };
        let me = it.alloc_adt(&w, node, &[it.alloc_param(&w, node, 0)]);
        assert_eq!(
            f[0].ty,
            it.ptr(
                me,
                crate::graph_type::PtrKind::Safe,
                ir::ast::MutabilityState::Const
            )
        );
        assert!(matches!(f[0].ty.get_kind(), GraphTypeKind::Ptr { .. }));
    }

    pub(crate) fn num(n: i64, line: usize) -> &'static Expr<'static, 'static> {
        leak(Expr::Number {
            value: n,
            span: sp(line),
        })
    }

    pub(crate) fn name(n: &str, line: usize) -> &'static Expr<'static, 'static> {
        leak(Expr::Ident {
            name: s(n),
            span: sp(line),
        })
    }

    pub(crate) fn const_item(
        w: &mut World,
        n: &str,
        value: &'static Expr<'static, 'static>,
        line: usize,
    ) -> ItemKey {
        let decl = leak(ConstStmt {
            ident: s(n),
            generics: None,
            type_annotation: ty(TypeKind::Usize, line),
            value,
            span: sp(line),
            visibility: Visibility::Public,
        });
        w.add(
            n,
            ItemRole::Const,
            ItemDeclKind::Direct,
            None,
            DeclAst::Const(decl),
        )
    }

    #[test]
    pub(crate) fn const_values_follow_names_and_normalize_array_lengths() {
        setup!(bump, it);
        let mut w = World::default();
        let n = const_item(&mut w, "N", num(4, 1), 1);
        let m = const_item(&mut w, "M", name("N", 12), 2);

        let mut tq = TypeQueries::new(&w, &it, s("This"));
        assert_eq!(tq.compute_const_value(m, sp(0)), Some(4));
        assert!(tq.is_cached(QueryKey::ConstValue(n)));

        let u8t = it.alloc_graph_primitive(GraphPrimitive::U8);
        let by_name = it.alloc_array(&w, u8t, ArrayLength::Const(m));
        let literal = it.alloc_array(&w, u8t, ArrayLength::Known(4));
        assert_ne!(by_name, literal);
        assert_eq!(tq.normalize(by_name), literal);
        assert_eq!(tq.normalize(literal), literal);

        let d = tq.take_diagnostics();
        assert!(d.types.is_empty() && d.cycles.is_empty());
        assert!(
            tq.get_probes()[&QueryKey::ConstValue(m)].contains(&ProbeKey::Symbol {
                module: m.module,
                sym: SymbolName {
                    name: s("N"),
                    kind: SymbolKind::Const
                },
            })
        );
        assert!(tq.get_occurrences().iter().any(|o| o.owner == m
            && o.occurrence.target == OccurrenceTarget::Item(n)
            && o.occurrence.span.line == 12));
    }

    #[test]
    pub(crate) fn const_cycle_is_a_diagnostic_with_spans_and_values_are_none() {
        setup!(bump, it);
        let mut w = World::default();
        let a = const_item(&mut w, "A", name("B", 11), 10);
        let b = const_item(&mut w, "B", name("A", 21), 20);

        let mut tq = TypeQueries::new(&w, &it, s("This"));
        assert_eq!(tq.compute_const_value(a, sp(99)), None);

        let d = tq.take_diagnostics();
        assert_eq!(d.cycles.len(), 1);
        let links: Vec<_> = d.cycles[0]
            .links
            .iter()
            .map(|l| (l.from, l.to, l.span.line))
            .collect();
        assert_eq!(links, vec![(a, b, 11), (b, a, 21)]);
        assert_eq!(d.cycles[0].kind, crate::nodes::CycleKind::ConstEval);
        assert!(d.types.is_empty());

        let t = it.alloc_array(
            &w,
            it.alloc_graph_primitive(GraphPrimitive::U8),
            ArrayLength::Const(a),
        );
        assert_eq!(tq.normalize(t), t);
        assert!(tq.take_diagnostics().cycles.is_empty());
    }

    #[test]
    pub(crate) fn unresolved_and_non_constant_consts_are_reported_once() {
        setup!(bump, it);
        let mut w = World::default();
        let x = const_item(&mut w, "X", name("Nope", 5), 4);
        let y = const_item(
            &mut w,
            "Y",
            leak(Expr::Boolean {
                value: true,
                span: sp(8),
            }),
            8,
        );
        let z = const_item(&mut w, "Z", name("Y", 9), 9);

        let mut tq = TypeQueries::new(&w, &it, s("This"));
        assert_eq!(tq.compute_const_value(x, sp(0)), None);
        assert_eq!(tq.compute_const_value(x, sp(0)), None);
        assert_eq!(tq.compute_const_value(z, sp(0)), None);
        assert_eq!(tq.compute_const_value(y, sp(0)), None);

        let d = tq.take_diagnostics();
        assert_eq!(d.types.len(), 2);
        assert!(matches!(
            &d.types[0].diag,
            TypeDiag::UnresolvedValue { span, .. } if span.line == 5
        ));
        assert_eq!(d.types[0].owner, x);
        assert!(matches!(
            &d.types[1].diag,
            TypeDiag::ConstEval { error: ConstEvalError::NotConstant, span } if span.line == 8
        ));
        assert_eq!(d.types[1].owner, y);
    }

    #[test]
    pub(crate) fn find_decl_reaches_modules_impls_and_attributes() {
        let st = struct_decl("S", vec![], vec![], 1);
        let inner = struct_decl("Inner", vec![], vec![], 3);
        let m_fn = leak(func_decl("m", vec![], None, 5));
        let imp = leak(ImplDecl {
            generics: None,
            target: named("S", vec![], 4),
            interface: None,
            methods: Some(leak_slice(vec![*m_fn])),
            span: sp(4),
            constants: None,
            is_unsafe: false,
        });
        let module = leak(ModuleDecl {
            name: s("m"),
            visibility: Visibility::Public,
            body: leak_slice(vec![Stmt::StructDecl(inner)]),
            span: sp(2),
        });
        let attributed = leak(AttributedStmt {
            inner: Stmt::StructDecl(leak(*st)),
            attrs: &[],
        });
        let stmts = leak_slice(vec![
            Stmt::Attributed(attributed),
            Stmt::Module(module),
            Stmt::ImplDecl(imp),
        ]);

        assert!(matches!(find_decl(stmts, sp(1)), Some(DeclAst::Struct(d)) if d.name == s("S")));
        assert!(
            matches!(find_decl(stmts, sp(3)), Some(DeclAst::Struct(d)) if d.name == s("Inner"))
        );
        assert!(matches!(find_decl(stmts, sp(4)), Some(DeclAst::Impl(_))));
        assert!(matches!(find_decl(stmts, sp(5)), Some(DeclAst::Func(f)) if f.name == s("m")));
        assert!(find_decl(stmts, sp(99)).is_none());
    }
}

fn prim_kind<'a>(name: &str) -> Option<TypeKind<'a, 'a>> {
    Some(match name {
        "u8" => TypeKind::U8,
        "i8" => TypeKind::I8,
        "u16" => TypeKind::U16,
        "i16" => TypeKind::I16,
        "u32" => TypeKind::U32,
        "i32" => TypeKind::I32,
        "u64" => TypeKind::U64,
        "i64" => TypeKind::I64,
        "u128" => TypeKind::U128,
        "i128" => TypeKind::I128,
        "f32" => TypeKind::F32,
        "f64" => TypeKind::F64,
        "usize" => TypeKind::Usize,
        "isize" => TypeKind::Isize,
        "bool" => TypeKind::Boolean,
        "char" => TypeKind::Char,
        "str" => TypeKind::String,
        "void" => TypeKind::Void,
        "never" => TypeKind::Never,
        _ => return None,
    })
}

pub fn compute_const_alias_type<'a>(c: &ConstStmt<'a, 'a>) -> Option<Type<'a, 'a>> {
    if !matches!(c.type_annotation.kind, TypeKind::Infer) {
        return None;
    }
    let (kind, span) = match c.value {
        Expr::Ident { name, span } => (prim_kind(name.as_str())?, *span),
        Expr::GenericIdent {
            name,
            generic_args,
            span,
        } => (
            TypeKind::Struct {
                name: *name,
                path: &[],
                generics: generic_args,
            },
            *span,
        ),
        _ => return None,
    };
    Some(Type {
        kind,
        nullable: false,
        span,
    })
}
