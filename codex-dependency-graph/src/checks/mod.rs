//! Body inference: the types of every expression, local and pattern in one body.
//!
//! This replaces the type rules that were spread over the HIR lowerer, the type
//! checker and the monomorphizer's `unify_generic`. One pass walks the AST,
//! unifying against the types the graph already knows (signatures, fields,
//! methods: see [`BodyEnv`]) and produces a [`BodyTypes`] keyed by stable
//! [`ExprId`]s plus the diagnostics found.
//!
//! # Shape of the pass
//!
//! * **Bidirectional.** `check_expr(e, expect)` gets the type the context wants as
//!   a *hint* (never an error by itself) and returns the type it found; the caller
//!   decides whether the two must be equal ([`BodyInfer::coerce`]).
//! * **Variables, not guesses.** `1` is an integer-literal variable, `Vec.new()`
//!   is `Vec<?T>`; later uses decide them. What is still open at the end is
//!   defaulted (literals) or reported (everything else).
//! * **Deferred checks.** Whether `a + b` is legal depends on types that may not
//!   be known when it is visited, so operator and cast legality are checked at the
//!   end, over resolved types ([`finish`]).
//! * **Recovery.** A failed expression gets the `Error` type, which unifies with
//!   everything and is never reported again.
//!
//! # What is *not* here
//!
//! Flow-sensitive rules stay in the checker: moves, borrows, initialization,
//! null refinement, `unsafe` requirements, mutability of places, field
//! visibility. Where inference lets something through that one of those must
//! confirm, it leaves a marker ([`Adjustment::AssumeNonNull`]).
//!
//! # Files
//!
//! * [`ids`]: `ExprId`/`PatId` and the pointer index.
//! * [`env`]: what inference asks the rest of the program.
//! * [`result`], [`diag`]: the output.
//! * `stmt`, `expr`, `call`, `ops`, `pattern`, `coerce`, `cast`: the rules.
//! * `finish`: defaults, deferred checks, zonking.

pub mod diag;
pub mod env;
pub mod ids;
pub mod intrinsics;
pub mod result;

mod call;
mod cast;
mod coerce;
mod expr;
mod finish;
mod ops;
mod pattern;
mod solve;
mod stmt;

pub mod collect;
pub mod nullables;
pub mod subst;
#[cfg(test)]
mod tests;

use std::rc::Rc;

use ir::{
    ast,
    hir::StrId,
    ir_hasher::{FxHashMap, HashSet},
    span::SourceSpan,
};

use crate::{
    checks::{env::ValueRes, result::LocalName},
    graph_type::{ArrayLength, GraphPrimitive, GraphType, GraphTypeInterner, StableIds},
    infer::{Arg, GraphTypeId, InferContext, Substitution, VarKind},
    nodes::ItemKey,
};

pub use self::{
    diag::{DiagKind, InferDiag},
    env::ProgramBodyQueries,
    ids::{ExprId, ExprIndex, PatternId},
    result::{Adjustment, BodyTypes, Callee, FieldRef, InferredBodyResult, LocalId},
};

use self::{
    env::{GenericInfo, LoweredType, PLACEHOLDER_BASE},
    finish::Deferred,
    result::LocalKind,
};

pub(crate) type GraphExpr<'a> = ast::Expr<'a, 'a>;
pub(crate) type GraphStmt<'a> = ast::Stmt<'a, 'a>;
pub(crate) type GraphBlock<'a> = ast::Block<'a, 'a>;
pub(crate) type GraphPattern<'a> = ast::Pattern<'a, 'a>;
pub(crate) type AstType<'a> = ast::Type<'a, 'a>;
pub(crate) type GraphFuncDecl<'a> = ast::FuncDecl<'a, 'a>;

pub(crate) type Expect = Option<GraphTypeId>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Position {
    Value,
    Statement,
}

/// Origins of variables are raw ids and patterns set this bit to tell them apart.
const PAT_ORIGIN_BIT: u32 = 1 << 31;

#[derive(Clone, Debug)]
pub(crate) enum UnfinishedCallee {
    Func {
        func: ItemKey,
        args: Vec<Arg>,
        container: Option<UnfinishedContainer>,
    },
    /// A valid function, but an unknown location, such as an externally provided function pointer.
    DynamicFunc,
    Variant {
        adt: ItemKey,
        variant: u32,
        args: Vec<GraphTypeId>,
    },
    Struct {
        adt: ItemKey,
        args: Vec<GraphTypeId>,
    },
    Intrinsic {
        kind: intrinsics::IntrinsicKind,
        type_args: Vec<GraphTypeId>,
    },
    SliceMethod(intrinsics::SliceMethod),
}

#[derive(Clone, Copy, Debug, Hash, PartialOrd, Ord, Eq, PartialEq)]
pub enum ContainerKind {
    Impl,
    Interface,
}

/// Where a method was found.
#[derive(Clone, Debug)]
pub(crate) struct UnfinishedContainer {
    pub owner: ItemKey,
    pub owner_args: Vec<Arg>,
    pub container_kind: ContainerKind,
    pub receiver_ty: GraphTypeId,
}

#[derive(Clone, Debug)]
pub(crate) struct Obligation<'a> {
    pub ty: GraphTypeId,
    pub interface: ItemKey,
    pub args: Vec<GraphTypeId>,
    pub span: SourceSpan<'a>,
}

struct LocalData<'a> {
    name: LocalName,
    span: SourceSpan<'a>,
    ty: GraphTypeId,
    mutable: bool,
    kind: LocalKind,
}

/// One function or closure body being walked.
pub(crate) struct ReturnCtx {
    pub ty: GraphTypeId,
    /// A `return` statement was seen.
    pub explicit: bool,
}

pub type NonNullMap = FxHashMap<StrId, HashSet<Vec<StrId>>>;

/// Copy-on-write flow state
pub type NonNullState = Rc<NonNullMap>;

pub struct BodyInfer<'e, 'a, 'bump, E: ProgramBodyQueries<'a, 'bump>> {
    body_queries: &'e E,
    it: &'e GraphTypeInterner<'bump>,
    infer_context: InferContext<'e, 'bump>,
    index: &'e ExprIndex<'a>,

    expr_tys: Vec<Option<GraphTypeId>>,
    pat_tys: Vec<Option<GraphTypeId>>,
    locals: Vec<LocalData<'a>>,
    scopes: Vec<FxHashMap<StrId, LocalId>>,
    pat_locals: FxHashMap<PatternId, LocalId>,
    uses: FxHashMap<ExprId, LocalId>,
    callees: FxHashMap<ExprId, UnfinishedCallee>,
    adjustments: FxHashMap<ExprId, Vec<Adjustment>>,
    coerced_tys: FxHashMap<ExprId, GraphTypeId>,
    fields: FxHashMap<ExprId, FieldRef>,

    obligations: Vec<Obligation<'a>>,
    deferred: Vec<Deferred<'a>>,
    diags: Vec<InferDiag<'a, GraphTypeId>>,

    returns: Vec<ReturnCtx>,
    this_local: Option<LocalId>,
    /// The expression being checked
    cursor: u32,
    /// Set while checking the alternatives after the first of an or-pattern since they must bind the same names as the first.
    rebind: Option<pattern::Rebind>,
    /// The function's return type, or an initializer's value type.
    result: Option<GraphTypeId>,
    defaults: Vec<(GraphTypeId, GraphTypeId)>,
    auto_visiting: HashSet<(ItemKey, GraphTypeId)>,
    pub(crate) non_null_state: NonNullState,
    values: FxHashMap<ExprId, env::ValueRes>,
}

pub fn infer_func<'e, 'a, 'bump, Q: ProgramBodyQueries<'a, 'bump>>(
    body_queries: &'e Q,
    decl: &'a GraphFuncDecl<'a>,
    index: &'e ExprIndex<'a>,
) -> InferredBodyResult<'a, 'bump> {
    let mut b = BodyInfer::new(body_queries, index);
    b.run_func(decl);
    b.finish()
}

/// Infers a `const` or `static` initializer against its declared type, if any.
pub fn infer_initializer<'e, 'a, 'bump, Q: ProgramBodyQueries<'a, 'bump>>(
    body_queries: &'e Q,
    value: &'a GraphExpr<'a>,
    annotation: Option<&AstType<'a>>,
    index: &'e ExprIndex<'a>,
) -> InferredBodyResult<'a, 'bump> {
    let mut b = BodyInfer::new(body_queries, index);
    b.run_initializer(value, annotation);
    b.finish()
}

impl<'e, 'a, 'bump, Q: ProgramBodyQueries<'a, 'bump>> BodyInfer<'e, 'a, 'bump, Q> {
    fn new(body_queries: &'e Q, index: &'e ExprIndex<'a>) -> Self {
        let it = body_queries.get_interner();
        Self {
            body_queries,
            it,
            infer_context: InferContext::new(it, body_queries),
            index,
            expr_tys: vec![None; index.get_expr_count()],
            pat_tys: vec![None; index.get_pattern_count()],
            locals: Vec::new(),
            scopes: Vec::new(),
            pat_locals: FxHashMap::default(),
            uses: FxHashMap::default(),
            callees: FxHashMap::default(),
            adjustments: FxHashMap::default(),
            coerced_tys: FxHashMap::default(),
            fields: FxHashMap::default(),
            obligations: Vec::new(),
            deferred: Vec::new(),
            diags: Vec::new(),
            returns: Vec::new(),
            this_local: None,
            cursor: u32::MAX,
            rebind: None,
            result: None,
            defaults: Vec::new(),
            auto_visiting: HashSet::default(),
            non_null_state: Rc::new(FxHashMap::default()),
            values: FxHashMap::default(),
        }
    }

    fn set_value(&mut self, e: &GraphExpr<'a>, res: ValueRes) {
        let id = self.id(e);
        self.values.insert(id, res);
    }

    fn run_func(&mut self, decl: &'a GraphFuncDecl<'a>) {
        let env = self.body_queries;
        let Some(sig) = env.get_func_signature(env.get_owner()) else {
            return;
        };
        let ret = self.infer_context.lift(sig.ret);
        self.result = Some(ret);
        self.returns.push(ReturnCtx {
            ty: ret,
            explicit: false,
        });
        self.push_scope();

        let mut normal = sig.params.iter();
        for param in decl.params.unwrap_or(&[]) {
            match param {
                ast::Param::This(this) => self.declare_this(this, &sig),
                ast::Param::Normal(p) => {
                    let Some(info) = normal.next() else { break };
                    let ty = self.infer_context.lift(info.ty);
                    self.declare(p.name, p.span, ty, p.is_mut, LocalKind::FuncParam);
                    if let Some(default) = &p.default_value {
                        self.check_expr_coerce(default, ty);
                    }
                }
            }
        }

        if let Some(body) = decl.body {
            self.check_block(body, Position::Statement, None);
        }
        self.check_ensures(decl, ret);

        self.pop_scope();
    }

    fn run_initializer(&mut self, value: &'a GraphExpr<'a>, annotation: Option<&AstType<'a>>) {
        let origin = self.origin_of(value);
        let declared = annotation.and_then(|t| self.lower_type_annotation(t, origin));
        let ty = match declared {
            Some(ty) => self.check_expr_coerce(value, ty),
            None => self.check_expr(value, None),
        };
        self.result = Some(ty);
    }

    fn lower_type_annotation(&mut self, ty: &AstType<'a>, origin: u32) -> Option<GraphTypeId> {
        if matches!(ty.kind, ast::TypeKind::Infer) && !ty.nullable {
            return None;
        }
        Some(self.lower_type(ty, origin))
    }

    fn lower_type(&mut self, ty: &AstType<'a>, origin: u32) -> GraphTypeId {
        if matches!(ty.kind, ast::TypeKind::Infer) && !ty.nullable {
            return self.infer_context.fresh_var(VarKind::General, origin);
        }
        let lowered = self.body_queries.lower_type(ty);
        self.instantiate_lowered(lowered, origin)
    }

    fn instantiate_lowered(&mut self, lowered: LoweredType<'bump>, origin: u32) -> GraphTypeId {
        if lowered.placeholders == 0 {
            return self.infer_context.lift(lowered.ty);
        }
        let args: Vec<Arg> = (0..lowered.placeholders)
            .map(|_| Arg::ArgType(self.infer_context.fresh_var(VarKind::General, origin)))
            .collect();
        let subst = Substitution::new().with_args_from(
            self.body_queries.get_owner(),
            PLACEHOLDER_BASE,
            args,
        );
        self.infer_context.instantiate(lowered.ty, &subst)
    }

    fn origin_of(&self, e: &GraphExpr<'a>) -> u32 {
        self.index.get_expr(e).0
    }

    fn void(&mut self) -> GraphTypeId {
        self.infer_context.get_graph_primitive(GraphPrimitive::Void)
    }

    fn never(&mut self) -> GraphTypeId {
        self.infer_context
            .get_graph_primitive(GraphPrimitive::Never)
    }

    fn bool_ty(&mut self) -> GraphTypeId {
        self.infer_context.get_graph_primitive(GraphPrimitive::Bool)
    }

    fn usize_ty(&mut self) -> GraphTypeId {
        self.infer_context
            .get_graph_primitive(GraphPrimitive::Usize)
    }

    fn error_ty(&self) -> GraphTypeId {
        self.infer_context.error()
    }

    fn id(&self, e: &GraphExpr<'a>) -> ExprId {
        self.index.get_expr(e)
    }

    fn set_ty(&mut self, e: &GraphExpr<'a>, ty: GraphTypeId) -> GraphTypeId {
        let id = self.id(e);
        self.expr_tys[id.index()] = Some(ty);
        ty
    }

    fn set_pat_ty(&mut self, p: &GraphPattern<'a>, ty: GraphTypeId) {
        let id = self.index.get_pattern(p);
        self.pat_tys[id.index()] = Some(ty);
    }

    fn adjust(&mut self, e: &GraphExpr<'a>, adjustments: impl IntoIterator<Item = Adjustment>) {
        let id = self.id(e);
        self.adjustments.entry(id).or_default().extend(adjustments);
    }

    fn set_callee(&mut self, e: &GraphExpr<'a>, callee: UnfinishedCallee) {
        let id = self.id(e);
        self.callees.insert(id, callee);
    }

    fn report(&mut self, span: SourceSpan<'a>, kind: DiagKind<GraphTypeId>) {
        if kind
            .types()
            .into_iter()
            .any(|t| self.infer_context.contains_error(t))
        {
            return;
        }
        self.diags.push(InferDiag { span, kind });
    }

    fn push_scope(&mut self) {
        self.scopes.push(FxHashMap::default());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn declare(
        &mut self,
        name: StrId,
        span: SourceSpan<'a>,
        ty: GraphTypeId,
        mutable: bool,
        kind: LocalKind,
    ) -> LocalId {
        let id = self.new_local(LocalName::Name(name), span, ty, mutable, kind);
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, id);
        }
        id
    }

    fn new_local(
        &mut self,
        name: LocalName,
        span: SourceSpan<'a>,
        ty: GraphTypeId,
        mutable: bool,
        kind: LocalKind,
    ) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(LocalData {
            name,
            span,
            ty,
            mutable,
            kind,
        });
        id
    }

    fn lookup_local(&self, name: StrId) -> Option<LocalId> {
        self.scopes.iter().rev().find_map(|s| s.get(&name).copied())
    }

    fn local_ty(&self, id: LocalId) -> GraphTypeId {
        self.locals[id.0 as usize].ty
    }

    fn declare_this(&mut self, this: &ast::ThisParam<'a, 'a>, sig: &env::FunctionSignature<'bump>) {
        let Some(self_ty) = self.body_queries.get_receiver_type() else {
            return;
        };
        let base = self.infer_context.lift(self_ty);
        let ty = match sig.this {
            Some(env::ThisMode::Ref(kind)) => self.infer_context.make_reference(base, kind),
            Some(env::ThisMode::Ptr { safety, mutability }) => {
                self.infer_context.make_pointer(base, safety, mutability)
            }
            Some(env::ThisMode::Value) | None => base,
        };
        let mutable = matches!(this.passing_kind, ast::ParamPassingKind::MoveMut);
        let id = self.new_local(LocalName::This, this.span, ty, mutable, LocalKind::This);
        self.this_local = Some(id);
    }

    fn generic_args_inner(
        &mut self,
        generics: &[GenericInfo<'bump>],
        explicit: &[GraphTypeId],
        span: SourceSpan<'a>,
        origin: u32,
    ) -> Vec<Arg> {
        let is_const: Vec<bool> = generics.iter().map(|g| g.is_const).collect();
        let mut args = self.infer_context.fresh_args(&is_const, origin);
        if explicit.is_empty() {
            return args;
        }
        let type_params: Vec<usize> = generics
            .iter()
            .enumerate()
            .filter(|(_, g)| !g.is_const)
            .map(|(i, _)| i)
            .collect();
        if explicit.len() != type_params.len() {
            self.report(
                span,
                DiagKind::WrongGenericCount {
                    expected: type_params.len(),
                    found: explicit.len(),
                },
            );
            return args;
        }
        for (&i, &ty) in type_params.iter().zip(explicit) {
            args[i] = Arg::ArgType(ty);
        }
        args
    }

    fn find_generic_args(
        &mut self,
        generics: &[GenericInfo<'bump>],
        explicit: &[GraphTypeId],
        span: SourceSpan<'a>,
        origin: u32,
    ) -> Vec<Arg> {
        let args = self.generic_args_inner(generics, explicit, span, origin);
        self.register_defaults(generics, &args);
        args
    }

    fn register_defaults(&mut self, generics: &[GenericInfo<'bump>], args: &[Arg]) {
        let Some(owner) = generics.first().map(|g| g.owner) else {
            return;
        };
        if generics.iter().all(|g| g.default.is_none()) {
            return;
        }
        let subst = Substitution::new().with_args(owner, args.to_vec());
        for (info, arg) in generics.iter().zip(args) {
            let (Some(default), Arg::ArgType(var)) = (info.default, *arg) else {
                continue;
            };
            let want = self.infer_context.instantiate(default, &subst);
            self.defaults.push((var, want));
        }
    }

    fn apply_generic_bounds(
        &mut self,
        generics: &[GenericInfo<'bump>],
        args: &[Arg],
        subst: &Substitution,
        span: SourceSpan<'a>,
    ) {
        use crate::graph_type::GraphTypeKind;
        for (info, arg) in generics.iter().zip(args) {
            let Arg::ArgType(ty) = *arg else { continue };
            for bound in &info.bounds {
                match bound.get_kind() {
                    GraphTypeKind::FuncPtr { .. } => {
                        let shape = self.infer_context.instantiate(*bound, subst);
                        // A conflicting argument is reported where it is passed.
                        let _ = self.infer_context.unify(ty, shape);
                    }
                    GraphTypeKind::Dyn(bounds) => {
                        for b in bounds.iter() {
                            let args = b
                                .args
                                .iter()
                                .map(|&a| self.infer_context.instantiate(a, subst))
                                .collect();
                            self.obligations.push(Obligation {
                                ty,
                                interface: b.interface,
                                args,
                                span,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GenericArg<'bump> {
    Type(GraphType<'bump>),
    Len(ArrayLength),
}

impl<'bump> GenericArg<'bump> {
    pub fn as_type(self) -> Option<GraphType<'bump>> {
        match self {
            Self::Type(t) => Some(t),
            Self::Len(_) => None,
        }
    }

    pub fn is_generic(self) -> bool {
        match self {
            Self::Type(t) => t.has_generic_param() || t.has_receiver_ty(),
            Self::Len(crate::graph_type::ArrayLength::Param { .. }) => true,
            Self::Len(_) => false,
        }
    }

    pub fn has_error(self) -> bool {
        matches!(self, Self::Type(t) if t.has_error())
    }
}

/// An item with the full, flat list of arguments its [`crate::checks::env::GenericLayout`] describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance<'bump> {
    pub item: ItemKey,
    pub args: Vec<GenericArg<'bump>>,
}

impl<'bump> Instance<'bump> {
    pub fn new(item: ItemKey, args: Vec<GenericArg<'bump>>) -> Self {
        Self { item, args }
    }

    /// An instance of an item with no generics.
    pub fn plain(item: ItemKey) -> Self {
        Self::new(item, Vec::new())
    }

    pub fn key(&self, it: &GraphTypeInterner<'bump>, ids: &dyn StableIds) -> InstanceKey {
        InstanceKey {
            item: self.item,
            args: args_fingerprint(it, ids, &self.args),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct InstanceKey {
    pub item: ItemKey,
    pub args: u128,
}

pub fn args_fingerprint<'bump>(
    it: &GraphTypeInterner<'bump>,
    ids: &dyn StableIds,
    args: &[GenericArg<'bump>],
) -> u128 {
    let void = it.alloc_graph_primitive(crate::graph_type::GraphPrimitive::Void);
    let encoded: Vec<GraphType<'bump>> = args
        .iter()
        .map(|&arg| match arg {
            GenericArg::Type(t) => t,
            GenericArg::Len(len) => it.alloc_array(ids, void, len),
        })
        .collect();
    it.tuple(&encoded).get_fingerprint()
}
