use std::rc::Rc;

use ir::{
    ast::{MutabilityState, RefKind},
    ir_hasher::FxHashMap,
};

use crate::{
    graph_type::{
        ArrayLength, DynBound, GraphPrimitive, GraphType, GraphTypeInterner, GraphTypeKind,
        PtrKind, StableIds,
    },
    nodes::ItemKey,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GraphTypeId(u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TyVar(u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LenVar(u32);

/// What a variable may become.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VarKind {
    General,
    Int,
    Float,
}

/// An array length during inference.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ILen {
    Fixed(ArrayLength),
    Var(LenVar),
}

/// An opaque tag for "where did this variable come from"
pub type Origin = u32;

/// One generic argument of an instantiation, by parameter index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arg {
    ArgType(GraphTypeId),
    ArgLength(ILen),
}

#[derive(Clone)]
enum Node<'bump> {
    Known(GraphType<'bump>),
    Var(TyVar),
    Ref {
        inner: GraphTypeId,
        kind: RefKind,
    },
    Ptr {
        inner: GraphTypeId,
        safety: PtrKind,
        mutability: MutabilityState,
    },
    Owned(GraphTypeId),
    Slice(GraphTypeId),
    Nullable(GraphTypeId),
    Array {
        inner: GraphTypeId,
        len: ILen,
    },
    Tuple(Rc<[GraphTypeId]>),
    Fn {
        params: Rc<[GraphTypeId]>,
        ret: GraphTypeId,
    },
    Adt {
        def: ItemKey,
        args: Rc<[GraphTypeId]>,
    },
}

#[derive(Clone, Copy)]
struct VarData {
    parent: u32,
    rank: u8,
    kind: VarKind,
    value: Option<GraphTypeId>,
    origin: Origin,
}

#[derive(Clone, Copy)]
struct LenData {
    value: Option<ILen>,
    origin: Origin,
}

enum Undo {
    Var(u32, VarData),
    Len(u32, LenData),
}

/// A point to roll back to which must be rolled back or committed in LIFO order.
#[must_use]
pub struct Snapshot(usize);

/// Why two types didn't unify.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MismatchReason {
    /// Different shapes (`&T` vs `[T]`, two different structs, ...).
    Shape,
    /// Same shape, different reference kind or pointer.
    Qualifier,
    /// An integer literal against a non-integer type, or the same for decimals.
    Literal,
    /// Different array lengths.
    Length,
    /// Different arity (tuple or function parameter lists).
    Arity,
    /// Binding would make an infinite type (`?T := Vec<?T>`).
    InfiniteOccurs,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mismatch {
    pub expected: GraphTypeId,
    pub found: GraphTypeId,
    pub at: (GraphTypeId, GraphTypeId),
    pub reason: MismatchReason,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnresolvedVariable {
    pub origin: Origin,
    pub what: UnresolvedKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UnresolvedKind {
    Type,
    Len,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LiteralDefaults {
    pub int: GraphPrimitive,
    pub float: GraphPrimitive,
}

impl Default for LiteralDefaults {
    fn default() -> Self {
        Self {
            int: GraphPrimitive::I32,
            float: GraphPrimitive::F64,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Substitution {
    frames: Vec<Frame>,
    receivers: Vec<(ItemKey, GraphTypeId)>,
}

#[derive(Clone, Debug)]
struct Frame {
    owner: ItemKey,
    base: u32,
    args: Vec<Arg>,
}

impl Substitution {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_args(self, owner: ItemKey, args: Vec<Arg>) -> Self {
        self.with_args_from(owner, 0, args)
    }

    pub fn with_args_from(mut self, owner: ItemKey, base: u32, args: Vec<Arg>) -> Self {
        self.frames.push(Frame { owner, base, args });
        self
    }

    /// `ReceiverTy { owner }` becomes `ty`.
    pub fn with_receiver(mut self, owner: ItemKey, ty: GraphTypeId) -> Self {
        self.receivers.push((owner, ty));
        self
    }

    fn find_arg(&self, owner: ItemKey, index: u32) -> Option<Arg> {
        self.frames
            .iter()
            .filter(|f| f.owner == owner && index >= f.base)
            .find_map(|f| f.args.get((index - f.base) as usize).copied())
    }

    fn find_receiver_ty_for(&self, owner: ItemKey) -> Option<GraphTypeId> {
        self.receivers
            .iter()
            .find(|(o, _)| *o == owner)
            .map(|&(_, t)| t)
    }
}

pub struct InferContext<'c, 'bump> {
    interner: &'c GraphTypeInterner<'bump>,
    ids: &'c dyn StableIds,
    nodes: Vec<Node<'bump>>,
    known: FxHashMap<GraphType<'bump>, GraphTypeId>,
    vars: Vec<VarData>,
    var_tys: Vec<GraphTypeId>,
    lens: Vec<LenData>,
    undo: Vec<Undo>,
    open_snapshots: usize,
    unresolved: Vec<UnresolvedVariable>,
    defaults: LiteralDefaults,
    error: GraphTypeId,
}

fn is_int_prim(p: GraphPrimitive) -> bool {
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

fn is_float_prim(p: GraphPrimitive) -> bool {
    matches!(p, GraphPrimitive::F32 | GraphPrimitive::F64)
}

impl<'c, 'bump> InferContext<'c, 'bump> {
    pub fn new(interner: &'c GraphTypeInterner<'bump>, ids: &'c dyn StableIds) -> Self {
        let mut cx = Self {
            interner,
            ids,
            nodes: Vec::new(),
            known: FxHashMap::default(),
            vars: Vec::new(),
            var_tys: Vec::new(),
            lens: Vec::new(),
            undo: Vec::new(),
            open_snapshots: 0,
            unresolved: Vec::new(),
            defaults: LiteralDefaults::default(),
            error: GraphTypeId(0),
        };
        cx.error = cx.lift(interner.error());
        cx
    }

    pub fn with_defaults(mut self, defaults: LiteralDefaults) -> Self {
        self.defaults = defaults;
        self
    }

    pub fn interner(&self) -> &'c GraphTypeInterner<'bump> {
        self.interner
    }

    fn push(&mut self, node: Node<'bump>) -> GraphTypeId {
        let ty = GraphTypeId(self.nodes.len() as u32);
        self.nodes.push(node);
        ty
    }

    /// A fully resolved type as an inference type.
    pub fn lift(&mut self, ty: GraphType<'bump>) -> GraphTypeId {
        if let Some(&t) = self.known.get(&ty) {
            return t;
        }
        let t = self.push(Node::Known(ty));
        self.known.insert(ty, t);
        t
    }

    pub fn get_graph_primitive(&mut self, p: GraphPrimitive) -> GraphTypeId {
        let g = self.interner.alloc_graph_primitive(p);
        self.lift(g)
    }

    pub fn error(&self) -> GraphTypeId {
        self.error
    }

    pub fn fresh_var(&mut self, kind: VarKind, origin: Origin) -> GraphTypeId {
        let id = self.vars.len() as u32;
        self.vars.push(VarData {
            parent: id,
            rank: 0,
            kind,
            value: None,
            origin,
        });
        let ty = self.push(Node::Var(TyVar(id)));
        self.var_tys.push(ty);
        ty
    }

    pub fn fresh_int(&mut self, origin: Origin) -> GraphTypeId {
        self.fresh_var(VarKind::Int, origin)
    }

    pub fn fresh_float(&mut self, origin: Origin) -> GraphTypeId {
        self.fresh_var(VarKind::Float, origin)
    }

    pub fn fresh_len(&mut self, origin: Origin) -> ILen {
        let id = self.lens.len() as u32;
        self.lens.push(LenData {
            value: None,
            origin,
        });
        ILen::Var(LenVar(id))
    }

    pub fn make_reference(&mut self, inner: GraphTypeId, kind: RefKind) -> GraphTypeId {
        self.push(Node::Ref { inner, kind })
    }

    pub fn make_pointer(
        &mut self,
        inner: GraphTypeId,
        safety: PtrKind,
        mutability: MutabilityState,
    ) -> GraphTypeId {
        self.push(Node::Ptr {
            inner,
            safety,
            mutability,
        })
    }

    pub fn make_owned(&mut self, inner: GraphTypeId) -> GraphTypeId {
        self.push(Node::Owned(inner))
    }

    pub fn make_slice(&mut self, inner: GraphTypeId) -> GraphTypeId {
        self.push(Node::Slice(inner))
    }

    pub fn make_nullable(&mut self, inner: GraphTypeId) -> GraphTypeId {
        self.push(Node::Nullable(inner))
    }

    pub fn make_array(&mut self, inner: GraphTypeId, len: ILen) -> GraphTypeId {
        self.push(Node::Array { inner, len })
    }

    pub fn make_tuple(&mut self, elems: &[GraphTypeId]) -> GraphTypeId {
        self.push(Node::Tuple(elems.into()))
    }

    pub fn make_func(&mut self, params: &[GraphTypeId], ret: GraphTypeId) -> GraphTypeId {
        self.push(Node::Fn {
            params: params.into(),
            ret,
        })
    }

    pub fn make_adt(&mut self, def: ItemKey, args: &[GraphTypeId]) -> GraphTypeId {
        self.push(Node::Adt {
            def,
            args: args.into(),
        })
    }

    fn root(&self, mut v: u32) -> u32 {
        while self.vars[v as usize].parent != v {
            v = self.vars[v as usize].parent;
        }
        v
    }

    /// Follows bound variables until a non-variable or an unbound root.
    pub fn shallow(&self, mut ty: GraphTypeId) -> GraphTypeId {
        loop {
            match self.nodes[ty.0 as usize] {
                Node::Var(v) => {
                    let r = self.root(v.0);
                    match self.vars[r as usize].value {
                        Some(next) => ty = next,
                        None => return self.var_tys[r as usize],
                    }
                }
                _ => return ty,
            }
        }
    }

    fn shallow_len(&self, mut len: ILen) -> ILen {
        while let ILen::Var(v) = len {
            match self.lens[v.0 as usize].value {
                Some(next) => len = next,
                None => break,
            }
        }
        len
    }

    pub fn as_var(&self, ty: GraphTypeId) -> Option<(TyVar, VarKind)> {
        let ty = self.shallow(ty);
        match self.nodes[ty.0 as usize] {
            Node::Var(v) => Some((v, self.vars[self.root(v.0) as usize].kind)),
            _ => None,
        }
    }

    pub fn is_integer(&self, ty: GraphTypeId) -> bool {
        let ty = self.shallow(ty);
        match &self.nodes[ty.0 as usize] {
            Node::Var(v) => self.vars[self.root(v.0) as usize].kind == VarKind::Int,
            Node::Known(g) => matches!(g.get_kind(), GraphTypeKind::Prim(p) if is_int_prim(*p)),
            _ => false,
        }
    }

    pub fn is_float(&self, ty: GraphTypeId) -> bool {
        let ty = self.shallow(ty);
        match &self.nodes[ty.0 as usize] {
            Node::Var(v) => self.vars[self.root(v.0) as usize].kind == VarKind::Float,
            Node::Known(g) => matches!(g.get_kind(), GraphTypeKind::Prim(p) if is_float_prim(*p)),
            _ => false,
        }
    }

    pub fn is_error(&self, ty: GraphTypeId) -> bool {
        let ty = self.shallow(ty);
        matches!(&self.nodes[ty.0 as usize], Node::Known(g) if g.is_error())
    }

    /// The shape of `ty` one level down, with every child as a `GraphTypeId`.
    pub fn view(&mut self, ty: GraphTypeId) -> Option<View> {
        let ty = self.shallow(ty);
        let node = self.expand(ty)?;
        Some(match node {
            Node::Ref { inner, kind } => View::Ref { inner, kind },
            Node::Ptr {
                inner,
                safety,
                mutability,
            } => View::Ptr {
                inner,
                safety,
                mutability,
            },
            Node::Owned(i) => View::Owned(i),
            Node::Slice(i) => View::Slice(i),
            Node::Nullable(i) => View::Nullable(i),
            Node::Array { inner, len } => View::Array {
                inner,
                len: self.shallow_len(len),
            },
            Node::Tuple(e) => View::Tuple(e),
            Node::Fn { params, ret } => View::Fn { params, ret },
            Node::Adt { def, args } => View::Adt { def, args },
            Node::Known(_) | Node::Var(_) => return None,
        })
    }

    /// A structured view of `ty`, decomposing a known type if needed, returning `None` for leaves.
    fn expand(&mut self, ty: GraphTypeId) -> Option<Node<'bump>> {
        match self.nodes[ty.0 as usize].clone() {
            Node::Var(_) => None,
            Node::Known(g) => match *g.get_kind() {
                GraphTypeKind::Ref { inner, kind } => {
                    let inner = self.lift(inner);
                    Some(Node::Ref { inner, kind })
                }
                GraphTypeKind::Ptr {
                    inner,
                    safety,
                    mutability,
                } => {
                    let inner = self.lift(inner);
                    Some(Node::Ptr {
                        inner,
                        safety,
                        mutability,
                    })
                }
                GraphTypeKind::Owned(i) => Some(Node::Owned(self.lift(i))),
                GraphTypeKind::Slice(i) => Some(Node::Slice(self.lift(i))),
                GraphTypeKind::Nullable(i) => Some(Node::Nullable(self.lift(i))),
                GraphTypeKind::Array { inner, len } => {
                    let inner = self.lift(inner);
                    Some(Node::Array {
                        inner,
                        len: ILen::Fixed(len),
                    })
                }
                GraphTypeKind::Tuple(elems) => {
                    let elems: Rc<[GraphTypeId]> = elems.iter().map(|&e| self.lift(e)).collect();
                    Some(Node::Tuple(elems))
                }
                GraphTypeKind::FuncPtr { params, ret } => {
                    let params: Rc<[GraphTypeId]> = params.iter().map(|&p| self.lift(p)).collect();
                    let ret = self.lift(ret);
                    Some(Node::Fn { params, ret })
                }
                GraphTypeKind::Adt { def, args } => {
                    let args: Rc<[GraphTypeId]> = args.iter().map(|&a| self.lift(a)).collect();
                    Some(Node::Adt { def, args })
                }
                GraphTypeKind::Prim(_)
                | GraphTypeKind::Dyn(_)
                | GraphTypeKind::GenericParam { .. }
                | GraphTypeKind::ReceiverTy { .. }
                | GraphTypeKind::AnonStruct(_)
                | GraphTypeKind::AnonEnum(_)
                | GraphTypeKind::Error => None,
            },
            structured => Some(structured),
        }
    }

    /// The outermost constructor of `ty` right now.
    pub fn head(&self, ty: GraphTypeId) -> Head<'bump> {
        let ty = self.shallow(ty);
        match &self.nodes[ty.0 as usize] {
            Node::Var(v) => Head::Var(self.vars[self.root(v.0) as usize].kind),
            Node::Known(g) => match g.get_kind() {
                GraphTypeKind::Prim(p) => Head::Prim(*p),
                GraphTypeKind::Adt { def, .. } => Head::Adt(*def),
                GraphTypeKind::Dyn(bounds) => Head::Dyn(bounds.to_vec()),
                GraphTypeKind::GenericParam { owner, index } => Head::Param {
                    owner: *owner,
                    index: *index,
                },
                GraphTypeKind::ReceiverTy { owner } => Head::ReceiverTy(*owner),
                GraphTypeKind::Ref { kind, .. } => Head::Ref(*kind),
                GraphTypeKind::Ptr { safety, .. } => Head::Ptr(*safety),
                GraphTypeKind::Owned(_) => Head::Owned,
                GraphTypeKind::Slice(_) => Head::Slice,
                GraphTypeKind::Array { .. } => Head::Array,
                GraphTypeKind::Tuple(_) => Head::Tuple,
                GraphTypeKind::Nullable(_) => Head::Nullable,
                GraphTypeKind::FuncPtr { .. } => Head::Fn,
                GraphTypeKind::AnonStruct(_) => Head::AnonStruct,
                GraphTypeKind::AnonEnum(_) => Head::AnonEnum,
                GraphTypeKind::Error => Head::Error,
            },
            Node::Ref { kind, .. } => Head::Ref(*kind),
            Node::Ptr { safety, .. } => Head::Ptr(*safety),
            Node::Owned(_) => Head::Owned,
            Node::Slice(_) => Head::Slice,
            Node::Nullable(_) => Head::Nullable,
            Node::Array { .. } => Head::Array,
            Node::Tuple(_) => Head::Tuple,
            Node::Fn { .. } => Head::Fn,
            Node::Adt { def, .. } => Head::Adt(*def),
        }
    }

    // 2 * 1.5

    pub fn promote_int_literal(&mut self, int_side: GraphTypeId, float_side: GraphTypeId) -> bool {
        let int_side = self.shallow(int_side);
        let Node::Var(v) = self.nodes[int_side.0 as usize] else {
            return false;
        };
        let root = self.root(v.0);
        let data = self.vars[root as usize];
        if data.kind != VarKind::Int || !self.is_float(float_side) {
            return false;
        }
        self.set_var(
            root,
            VarData {
                value: Some(self.shallow(float_side)),
                ..data
            },
        );
        true
    }

    pub fn contains_error(&self, ty: GraphTypeId) -> bool {
        let ty = self.shallow(ty);
        match &self.nodes[ty.0 as usize] {
            Node::Known(g) => g.has_error(),
            Node::Var(_) => false,
            Node::Ref { inner, .. } | Node::Ptr { inner, .. } | Node::Array { inner, .. } => {
                self.contains_error(*inner)
            }
            Node::Owned(i) | Node::Slice(i) | Node::Nullable(i) => self.contains_error(*i),
            Node::Tuple(es) => es.iter().any(|&e| self.contains_error(e)),
            Node::Fn { params, ret } => {
                params.iter().any(|&p| self.contains_error(p)) || self.contains_error(*ret)
            }
            Node::Adt { args, .. } => args.iter().any(|&a| self.contains_error(a)),
        }
    }

    pub fn resolve_len(&mut self, len: ILen) -> Option<ArrayLength> {
        match self.shallow_len(len) {
            ILen::Fixed(l) => Some(l),
            ILen::Var(v) => {
                let origin = self.lens[v.0 as usize].origin;
                self.note_unresolved(UnresolvedVariable {
                    origin,
                    what: UnresolvedKind::Len,
                });
                None
            }
        }
    }

    pub fn fallback_literal(&mut self, ty: GraphTypeId) {
        let ty = self.shallow(ty);
        let Node::Var(v) = self.nodes[ty.0 as usize] else {
            return;
        };
        let root = self.root(v.0);
        let data = self.vars[root as usize];
        let prim = match data.kind {
            VarKind::General => return,
            VarKind::Int => self.defaults.int,
            VarKind::Float => self.defaults.float,
        };
        let t = self.get_graph_primitive(prim);
        self.set_var(
            root,
            VarData {
                value: Some(t),
                ..data
            },
        );
    }

    pub fn get_snapshot(&mut self) -> Snapshot {
        self.open_snapshots += 1;
        Snapshot(self.undo.len())
    }

    pub fn commit(&mut self, snap: Snapshot) {
        debug_assert!(self.open_snapshots > 0);
        self.open_snapshots -= 1;
        if self.open_snapshots == 0 {
            self.undo.clear();
        }
        let _ = snap;
    }

    pub fn rollback_to(&mut self, snap: Snapshot) {
        debug_assert!(self.open_snapshots > 0);
        while self.undo.len() > snap.0 {
            match self.undo.pop().expect("length checked") {
                Undo::Var(i, d) => self.vars[i as usize] = d,
                Undo::Len(i, d) => self.lens[i as usize] = d,
            }
        }
        self.open_snapshots -= 1;
    }

    fn set_var(&mut self, i: u32, new: VarData) {
        if self.open_snapshots > 0 {
            self.undo.push(Undo::Var(i, self.vars[i as usize]));
        }
        self.vars[i as usize] = new;
    }

    fn set_len(&mut self, i: u32, new: LenData) {
        if self.open_snapshots > 0 {
            self.undo.push(Undo::Len(i, self.lens[i as usize]));
        }
        self.lens[i as usize] = new;
    }

    /// Makes `expected` and `found` the same type, or fails without changing anything.
    pub fn unify(&mut self, expected: GraphTypeId, found: GraphTypeId) -> Result<(), Mismatch> {
        let snap = self.get_snapshot();
        match self.unify_inner(expected, found) {
            Ok(()) => {
                self.commit(snap);
                Ok(())
            }
            Err(mut m) => {
                self.rollback_to(snap);
                m.expected = expected;
                m.found = found;
                Err(m)
            }
        }
    }

    /// Whether the two could be unified, without unifying them.
    pub fn can_unify(&mut self, a: GraphTypeId, b: GraphTypeId) -> bool {
        let snap = self.get_snapshot();
        let ok = self.unify_inner(a, b).is_ok();
        self.rollback_to(snap);
        ok
    }

    fn mismatch(a: GraphTypeId, b: GraphTypeId, reason: MismatchReason) -> Mismatch {
        Mismatch {
            expected: a,
            found: b,
            at: (a, b),
            reason,
        }
    }

    fn unify_inner(&mut self, a: GraphTypeId, b: GraphTypeId) -> Result<(), Mismatch> {
        let a = self.shallow(a);
        let b = self.shallow(b);
        if a == b {
            return Ok(());
        }
        if self.is_error(a) || self.is_error(b) {
            return Ok(());
        }

        let (na, nb) = (&self.nodes[a.0 as usize], &self.nodes[b.0 as usize]);
        match (na, nb) {
            (Node::Var(x), Node::Var(y)) => {
                let (x, y) = (*x, *y);
                return self.union(x, y, a, b);
            }
            (Node::Var(x), _) => {
                let x = *x;
                return self.bind(x, b, a, b);
            }
            (_, Node::Var(y)) => {
                let y = *y;
                return self.bind(y, a, a, b);
            }
            (Node::Known(g), Node::Known(h)) => {
                let leniency = g.has_error() || h.has_error();
                return if leniency {
                    Ok(())
                } else {
                    Err(Self::mismatch(a, b, MismatchReason::Shape))
                };
            }
            _ => {}
        }

        let (Some(xa), Some(xb)) = (self.expand(a), self.expand(b)) else {
            return Err(Self::mismatch(a, b, MismatchReason::Shape));
        };

        match (xa, xb) {
            (Node::Ref { inner: i, kind: k }, Node::Ref { inner: j, kind: l }) => {
                if k != l {
                    return Err(Self::mismatch(a, b, MismatchReason::Qualifier));
                }
                self.unify_inner(i, j)
            }
            (
                Node::Ptr {
                    inner: i,
                    safety: s,
                    mutability: m,
                },
                Node::Ptr {
                    inner: j,
                    safety: t,
                    mutability: n,
                },
            ) => {
                if s != t || m != n {
                    return Err(Self::mismatch(a, b, MismatchReason::Qualifier));
                }
                self.unify_inner(i, j)
            }
            (Node::Owned(i), Node::Owned(j))
            | (Node::Slice(i), Node::Slice(j))
            | (Node::Nullable(i), Node::Nullable(j)) => self.unify_inner(i, j),
            (Node::Array { inner: i, len: l }, Node::Array { inner: j, len: m }) => {
                self.unify_inner(i, j)?;
                self.unify_len(l, m)
                    .map_err(|_| Self::mismatch(a, b, MismatchReason::Length))
            }
            (Node::Tuple(xs), Node::Tuple(ys)) => {
                if xs.len() != ys.len() {
                    return Err(Self::mismatch(a, b, MismatchReason::Arity));
                }
                for (&x, &y) in xs.iter().zip(ys.iter()) {
                    self.unify_inner(x, y)?;
                }
                Ok(())
            }
            (Node::Fn { params: ps, ret: r }, Node::Fn { params: qs, ret: s }) => {
                if ps.len() != qs.len() {
                    return Err(Self::mismatch(a, b, MismatchReason::Arity));
                }
                for (&p, &q) in ps.iter().zip(qs.iter()) {
                    self.unify_inner(p, q)?;
                }
                self.unify_inner(r, s)
            }
            (Node::Adt { def: d, args: xs }, Node::Adt { def: e, args: ys }) => {
                if d != e || xs.len() != ys.len() {
                    return Err(Self::mismatch(a, b, MismatchReason::Shape));
                }
                for (&x, &y) in xs.iter().zip(ys.iter()) {
                    self.unify_inner(x, y)?;
                }
                Ok(())
            }
            _ => Err(Self::mismatch(a, b, MismatchReason::Shape)),
        }
    }

    fn union(
        &mut self,
        x: TyVar,
        y: TyVar,
        a: GraphTypeId,
        b: GraphTypeId,
    ) -> Result<(), Mismatch> {
        let (rx, ry) = (self.root(x.0), self.root(y.0));
        if rx == ry {
            return Ok(());
        }
        let (dx, dy) = (self.vars[rx as usize], self.vars[ry as usize]);
        let kind = match (dx.kind, dy.kind) {
            (VarKind::General, k) | (k, VarKind::General) => k,
            (k, l) if k == l => k,
            _ => return Err(Self::mismatch(a, b, MismatchReason::Literal)),
        };
        let (child, parent) = if dx.rank < dy.rank {
            (rx, ry)
        } else {
            (ry, rx)
        };
        let (dc, dp) = (self.vars[child as usize], self.vars[parent as usize]);
        self.set_var(child, VarData { parent, ..dc });
        self.set_var(
            parent,
            VarData {
                kind,
                rank: if dc.rank == dp.rank {
                    dp.rank + 1
                } else {
                    dp.rank
                },
                origin: dp.origin.min(dc.origin),
                ..dp
            },
        );
        Ok(())
    }

    /// Binds the unbound variable `v` to the non-variable `target`.
    fn bind(
        &mut self,
        v: TyVar,
        target: GraphTypeId,
        a: GraphTypeId,
        b: GraphTypeId,
    ) -> Result<(), Mismatch> {
        let r = self.root(v.0);
        let data = self.vars[r as usize];
        match data.kind {
            VarKind::General => {}
            VarKind::Int | VarKind::Float => {
                let ok = match &self.nodes[target.0 as usize] {
                    Node::Known(g) => match g.get_kind() {
                        GraphTypeKind::Prim(p) => {
                            if data.kind == VarKind::Int {
                                is_int_prim(*p)
                            } else {
                                is_float_prim(*p)
                            }
                        }
                        _ => false,
                    },
                    _ => false,
                };
                if !ok {
                    return Err(Self::mismatch(a, b, MismatchReason::Literal));
                }
            }
        }
        if self.occurs(r, target) {
            return Err(Self::mismatch(a, b, MismatchReason::InfiniteOccurs));
        }
        self.set_var(
            r,
            VarData {
                value: Some(target),
                ..data
            },
        );
        Ok(())
    }

    fn occurs(&self, root: u32, ty: GraphTypeId) -> bool {
        let ty = self.shallow(ty);
        match &self.nodes[ty.0 as usize] {
            Node::Known(_) => false,
            Node::Var(v) => self.root(v.0) == root,
            Node::Ref { inner, .. } | Node::Ptr { inner, .. } => self.occurs(root, *inner),
            Node::Owned(i) | Node::Slice(i) | Node::Nullable(i) => self.occurs(root, *i),
            Node::Array { inner, .. } => self.occurs(root, *inner),
            Node::Tuple(es) => es.iter().any(|&e| self.occurs(root, e)),
            Node::Fn { params, ret } => {
                params.iter().any(|&p| self.occurs(root, p)) || self.occurs(root, *ret)
            }
            Node::Adt { args, .. } => args.iter().any(|&a| self.occurs(root, a)),
        }
    }

    fn unify_len(&mut self, a: ILen, b: ILen) -> Result<(), ()> {
        let (a, b) = (self.shallow_len(a), self.shallow_len(b));
        match (a, b) {
            (x, y) if x == y => Ok(()),
            (ILen::Var(v), other) | (other, ILen::Var(v)) => {
                let d = self.lens[v.0 as usize];
                self.set_len(
                    v.0,
                    LenData {
                        value: Some(other),
                        ..d
                    },
                );
                Ok(())
            }
            _ => Err(()),
        }
    }

    pub fn fresh_args(&mut self, is_const: &[bool], origin: Origin) -> Vec<Arg> {
        is_const
            .iter()
            .map(|&c| {
                if c {
                    Arg::ArgLength(self.fresh_len(origin))
                } else {
                    Arg::ArgType(self.fresh_var(VarKind::General, origin))
                }
            })
            .collect()
    }

    pub fn len_marker(&mut self, len: ILen) -> GraphTypeId {
        let void = self.interner.alloc_graph_primitive(GraphPrimitive::Void);
        let void = self.lift(void);
        self.make_array(void, len)
    }

    pub fn find_adt_type_args(&mut self, args: &[Arg]) -> Vec<GraphTypeId> {
        args.iter()
            .map(|&arg| match arg {
                Arg::ArgType(t) => t,
                Arg::ArgLength(l) => self.len_marker(l),
            })
            .collect()
    }

    pub fn find_arg_list(&mut self, is_const: &[bool], tys: &[GraphTypeId]) -> Vec<Arg> {
        tys.iter()
            .enumerate()
            .map(|(i, &ty)| {
                if !is_const.get(i).copied().unwrap_or(false) {
                    return Arg::ArgType(ty);
                }
                match self.view(ty) {
                    Some(View::Array { len, .. }) => Arg::ArgLength(len),
                    _ => Arg::ArgLength(self.fresh_len(0)),
                }
            })
            .collect()
    }

    pub fn instantiate(&mut self, ty: GraphType<'bump>, subst: &Substitution) -> GraphTypeId {
        if !(ty.has_generic_param() || ty.has_receiver_ty()) {
            return self.lift(ty);
        }
        match *ty.get_kind() {
            GraphTypeKind::GenericParam { owner, index } => match subst.find_arg(owner, index) {
                Some(Arg::ArgType(t)) => t,
                _ => self.lift(ty),
            },
            GraphTypeKind::ReceiverTy { owner } => match subst.find_receiver_ty_for(owner) {
                Some(t) => t,
                None => self.lift(ty),
            },
            GraphTypeKind::Ref { inner, kind } => {
                let inner = self.instantiate(inner, subst);
                self.make_reference(inner, kind)
            }
            GraphTypeKind::Ptr {
                inner,
                safety,
                mutability,
            } => {
                let inner = self.instantiate(inner, subst);
                self.make_pointer(inner, safety, mutability)
            }
            GraphTypeKind::Owned(i) => {
                let i = self.instantiate(i, subst);
                self.make_owned(i)
            }
            GraphTypeKind::Slice(i) => {
                let i = self.instantiate(i, subst);
                self.make_slice(i)
            }
            GraphTypeKind::Nullable(i) => {
                let i = self.instantiate(i, subst);
                self.make_nullable(i)
            }
            GraphTypeKind::Array { inner, len } => {
                let inner = self.instantiate(inner, subst);
                let len = match len {
                    ArrayLength::Param { owner, index } => match subst.find_arg(owner, index) {
                        Some(Arg::ArgLength(l)) => l,
                        _ => ILen::Fixed(len),
                    },
                    other => ILen::Fixed(other),
                };
                self.make_array(inner, len)
            }
            GraphTypeKind::Tuple(elems) => {
                let elems: Vec<GraphTypeId> =
                    elems.iter().map(|&e| self.instantiate(e, subst)).collect();
                self.make_tuple(&elems)
            }
            GraphTypeKind::FuncPtr { params, ret } => {
                let params: Vec<GraphTypeId> =
                    params.iter().map(|&p| self.instantiate(p, subst)).collect();
                let ret = self.instantiate(ret, subst);
                self.make_func(&params, ret)
            }
            GraphTypeKind::Adt { def, args } => {
                let args: Vec<GraphTypeId> =
                    args.iter().map(|&a| self.instantiate(a, subst)).collect();
                self.make_adt(def, &args)
            }
            GraphTypeKind::Prim(_) | GraphTypeKind::Error => self.lift(ty),
            GraphTypeKind::Dyn(_) | GraphTypeKind::AnonStruct(_) | GraphTypeKind::AnonEnum(_) => {
                self.instantiate_through_interner(ty, subst)
            }
        }
    }

    fn instantiate_through_interner(
        &mut self,
        ty: GraphType<'bump>,
        subst: &Substitution,
    ) -> GraphTypeId {
        use crate::graph_type::{Fill, Hole};

        let interner = self.interner;
        let ids = self.ids;
        let mut types: FxHashMap<(ItemKey, u32), GraphType<'bump>> = FxHashMap::default();
        let mut lens: FxHashMap<(ItemKey, u32), ArrayLength> = FxHashMap::default();
        for frame in &subst.frames {
            for (i, arg) in frame.args.iter().enumerate() {
                let index = frame.base + i as u32;
                match *arg {
                    Arg::ArgType(t) => {
                        let g = self.resolve_to_graph_type(t);
                        types.insert((frame.owner, index), g);
                    }
                    Arg::ArgLength(l) => {
                        if let ILen::Fixed(f) = self.shallow_len(l) {
                            lens.insert((frame.owner, index), f);
                        }
                    }
                }
            }
        }
        let selves: Vec<(ItemKey, GraphType<'bump>)> = subst
            .receivers
            .iter()
            .map(|&(owner, t)| (owner, self.resolve_to_graph_type(t)))
            .collect();

        let g = interner.substitute(ids, ty, |hole| match hole {
            Hole::Param { owner, index } => types.get(&(owner, index)).map(|&t| Fill::Type(t)),
            Hole::ReceiverTy { owner } => selves
                .iter()
                .find(|(o, _)| *o == owner)
                .map(|&(_, t)| Fill::Type(t)),
            Hole::ArrayLengthParam { owner, index } => {
                lens.get(&(owner, index)).map(|&l| Fill::ArrayLength(l))
            }
            Hole::ArrayConstLength(_) => None,
        });
        self.lift(g)
    }

    pub fn apply_literal_defaults(&mut self) {
        for i in 0..self.vars.len() as u32 {
            let r = self.root(i);
            if r != i {
                continue;
            }
            let d = self.vars[r as usize];
            if d.value.is_some() {
                continue;
            }
            let prim = match d.kind {
                VarKind::General => continue,
                VarKind::Int => self.defaults.int,
                VarKind::Float => self.defaults.float,
            };
            let t = self.get_graph_primitive(prim);
            self.set_var(
                r,
                VarData {
                    value: Some(t),
                    ..d
                },
            );
        }
    }

    pub fn resolve_to_graph_type(&mut self, ty: GraphTypeId) -> GraphType<'bump> {
        self.resolve_to_graph_type_with(ty, true)
    }

    fn resolve_to_graph_type_with(&mut self, ty: GraphTypeId, record: bool) -> GraphType<'bump> {
        let ty = self.shallow(ty);
        let interner = self.interner;
        let ids = self.ids;
        match self.nodes[ty.0 as usize].clone() {
            Node::Known(g) => g,
            Node::Var(v) => {
                if record {
                    let r = self.root(v.0);
                    let origin = self.vars[r as usize].origin;
                    self.note_unresolved(UnresolvedVariable {
                        origin,
                        what: UnresolvedKind::Type,
                    });
                }
                interner.error()
            }
            Node::Ref { inner, kind } => {
                let i = self.resolve_to_graph_type_with(inner, record);
                interner.alloc_reference(i, kind)
            }
            Node::Ptr {
                inner,
                safety,
                mutability,
            } => {
                let i = self.resolve_to_graph_type_with(inner, record);
                interner.ptr(i, safety, mutability)
            }
            Node::Owned(i) => {
                let i = self.resolve_to_graph_type_with(i, record);
                interner.owned(i)
            }
            Node::Slice(i) => {
                let i = self.resolve_to_graph_type_with(i, record);
                interner.slice(i)
            }
            Node::Nullable(i) => {
                let i = self.resolve_to_graph_type_with(i, record);
                interner.nullable(i)
            }
            Node::Array { inner, len } => {
                let i = self.resolve_to_graph_type_with(inner, record);
                match self.shallow_len(len) {
                    ILen::Fixed(l) => interner.alloc_array(ids, i, l),
                    ILen::Var(v) => {
                        if record {
                            let origin = self.lens[v.0 as usize].origin;
                            self.note_unresolved(UnresolvedVariable {
                                origin,
                                what: UnresolvedKind::Len,
                            });
                        }
                        interner.error()
                    }
                }
            }
            Node::Tuple(es) => {
                let es: Vec<_> = es
                    .iter()
                    .map(|&e| self.resolve_to_graph_type_with(e, record))
                    .collect();
                interner.tuple(&es)
            }
            Node::Fn { params, ret } => {
                let ps: Vec<_> = params
                    .iter()
                    .map(|&p| self.resolve_to_graph_type_with(p, record))
                    .collect();
                let r = self.resolve_to_graph_type_with(ret, record);
                interner.func(&ps, r)
            }
            Node::Adt { def, args } => {
                let args: Vec<_> = args
                    .iter()
                    .map(|&a| self.resolve_to_graph_type_with(a, record))
                    .collect();
                interner.alloc_adt(ids, def, &args)
            }
        }
    }

    fn note_unresolved(&mut self, u: UnresolvedVariable) {
        if !self.unresolved.contains(&u) {
            self.unresolved.push(u);
        }
    }

    /// Variables found open by `resolve_to_graph_type` since the last call, in discovery order.
    pub fn take_unresolved(&mut self) -> Vec<UnresolvedVariable> {
        std::mem::take(&mut self.unresolved)
    }
}

/// The outermost constructor of a type, with all its arguments dropped.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Head<'bump> {
    /// An unbound variable (of any kind).
    Var(VarKind),
    Prim(GraphPrimitive),
    Adt(ItemKey),
    Param {
        owner: ItemKey,
        index: u32,
    },
    ReceiverTy(ItemKey),
    Dyn(Vec<DynBound<'bump>>),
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
    Error,
}

/// One level of structure, as returned by [`InferContext::view`].
#[derive(Clone, Debug)]
pub enum View {
    Ref {
        inner: GraphTypeId,
        kind: RefKind,
    },
    Ptr {
        inner: GraphTypeId,
        safety: PtrKind,
        mutability: MutabilityState,
    },
    Owned(GraphTypeId),
    Slice(GraphTypeId),
    Nullable(GraphTypeId),
    Array {
        inner: GraphTypeId,
        len: ILen,
    },
    Tuple(Rc<[GraphTypeId]>),
    Fn {
        params: Rc<[GraphTypeId]>,
        ret: GraphTypeId,
    },
    Adt {
        def: ItemKey,
        args: Rc<[GraphTypeId]>,
    },
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool};

    use super::*;
    use crate::nodes::{ItemId, ItemRole, ModuleId};

    fn key(n: u32) -> ItemKey {
        ItemKey {
            module: ModuleId(0),
            item: ItemId(n),
            role: ItemRole::Type,
        }
    }

    const VEC: u32 = 1;
    const OPT: u32 = 2;
    const FUNC: u32 = 3;

    fn ids(k: ItemKey) -> u128 {
        u128::from(k.item.0) + 1000
    }

    fn with_cx<R>(
        f: impl for<'c, 'b> FnOnce(&mut InferContext<'c, 'b>, &'c GraphTypeInterner<'b>) -> R,
    ) -> R {
        let bump = GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap();
        let pool = Arc::new(StringPool::new().unwrap());
        let interner = GraphTypeInterner::new(&bump, pool);
        let mut cx = InferContext::new(&interner, &ids);
        f(&mut cx, &interner)
    }

    #[test]
    fn int_var_takes_any_integer_once() {
        with_cx(|cx, _| {
            let v = cx.fresh_int(1);
            let i64_ = cx.get_graph_primitive(GraphPrimitive::I64);
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            assert!(cx.unify(v, i64_).is_ok());
            let e = cx.unify(v, u8_).unwrap_err();
            assert_eq!(e.reason, MismatchReason::Shape);
            assert!(cx.unify(v, i64_).is_ok());
        });
    }

    #[test]
    fn literal_kinds_reject_the_wrong_primitives() {
        with_cx(|cx, _| {
            let i = cx.fresh_int(1);
            let f = cx.get_graph_primitive(GraphPrimitive::F64);
            assert_eq!(cx.unify(i, f).unwrap_err().reason, MismatchReason::Literal);
            let b = cx.get_graph_primitive(GraphPrimitive::Bool);
            assert_eq!(cx.unify(i, b).unwrap_err().reason, MismatchReason::Literal);
            let d = cx.fresh_float(2);
            assert!(cx.unify(d, f).is_ok());
            let i32_ = cx.get_graph_primitive(GraphPrimitive::I32);
            assert!(cx.unify(d, i32_).is_err());
            let r = cx.make_reference(i32_, RefKind::Shared);
            assert_eq!(cx.unify(i, r).unwrap_err().reason, MismatchReason::Literal);
        });
    }

    #[test]
    fn variable_kinds_merge() {
        with_cx(|cx, _| {
            let g = cx.fresh_var(VarKind::General, 1);
            let i = cx.fresh_int(2);
            let f = cx.fresh_float(3);
            assert!(cx.unify(g, i).is_ok());
            assert_eq!(cx.as_var(g).map(|(_, k)| k), Some(VarKind::Int));
            assert_eq!(cx.unify(i, f).unwrap_err().reason, MismatchReason::Literal);
            assert_eq!(cx.as_var(f).map(|(_, k)| k), Some(VarKind::Float));
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            assert!(cx.unify(g, u8_).is_ok());
            assert!(cx.is_integer(i));
        });
    }

    #[test]
    fn known_types_decompose_against_structure() {
        with_cx(|cx, it| {
            let i32_g = it.alloc_graph_primitive(GraphPrimitive::I32);
            let known = it.alloc_reference(i32_g, RefKind::Shared);
            let known = cx.lift(known);
            let t = cx.fresh_var(VarKind::General, 1);
            let open = cx.make_reference(t, RefKind::Shared);
            cx.unify(open, known).unwrap();
            assert_eq!(cx.resolve_to_graph_type(t), i32_g);
            assert_eq!(
                cx.resolve_to_graph_type(open),
                it.alloc_reference(i32_g, RefKind::Shared)
            );
            assert!(cx.take_unresolved().is_empty());
        });
    }

    #[test]
    fn reference_kind_is_not_unified_away() {
        with_cx(|cx, _| {
            let i32_ = cx.get_graph_primitive(GraphPrimitive::I32);
            let shared = cx.make_reference(i32_, RefKind::Shared);
            let unique = cx.make_reference(i32_, RefKind::Unique);
            assert_eq!(
                cx.unify(shared, unique).unwrap_err().reason,
                MismatchReason::Qualifier
            );
            let p1 = cx.make_pointer(i32_, PtrKind::Safe, MutabilityState::Const);
            let p2 = cx.make_pointer(i32_, PtrKind::Safe, MutabilityState::Mut);
            assert_eq!(
                cx.unify(p1, p2).unwrap_err().reason,
                MismatchReason::Qualifier
            );
        });
    }

    #[test]
    fn nested_placeholders() {
        with_cx(|cx, it| {
            let u8_g = it.alloc_graph_primitive(GraphPrimitive::U8);
            let inner_known = it.alloc_adt(&ids, key(VEC), &[u8_g]);
            let known = it.alloc_adt(&ids, key(VEC), &[inner_known]);
            let known = cx.lift(known);
            let a = cx.fresh_var(VarKind::General, 1);
            let inner = cx.make_adt(key(VEC), &[a]);
            let outer = cx.make_adt(key(VEC), &[inner]);
            cx.unify(outer, known).unwrap();
            assert_eq!(
                cx.resolve_to_graph_type(outer),
                it.alloc_adt(&ids, key(VEC), &[inner_known])
            );
            assert_eq!(cx.resolve_to_graph_type(a), u8_g);
        });
    }

    #[test]
    fn different_definitions_dont_unify() {
        with_cx(|cx, _| {
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let v = cx.make_adt(key(VEC), &[u8_]);
            let o = cx.make_adt(key(OPT), &[u8_]);
            assert_eq!(cx.unify(v, o).unwrap_err().reason, MismatchReason::Shape);
            let v2 = cx.make_adt(key(VEC), &[u8_, u8_]);
            assert!(cx.unify(v, v2).is_err());
        });
    }

    #[test]
    fn mismatch_reports_the_outer_and_the_inner_pair() {
        with_cx(|cx, _| {
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let i8_ = cx.get_graph_primitive(GraphPrimitive::I8);
            let a = cx.make_adt(key(VEC), &[u8_]);
            let b = cx.make_adt(key(VEC), &[i8_]);
            let e = cx.unify(a, b).unwrap_err();
            assert_eq!((e.expected, e.found), (a, b));
            assert_eq!(e.at, (u8_, i8_));
        });
    }

    #[test]
    fn occurs_check() {
        with_cx(|cx, _| {
            let t = cx.fresh_var(VarKind::General, 1);
            let v = cx.make_adt(key(VEC), &[t]);
            assert_eq!(
                cx.unify(t, v).unwrap_err().reason,
                MismatchReason::InfiniteOccurs
            );
            assert!(cx.as_var(t).is_some(), "failed unification leaves `t` open");
            let u = cx.fresh_var(VarKind::General, 2);
            let tu = cx.make_tuple(&[u]);
            cx.unify(t, tu).unwrap();
            assert_eq!(
                cx.unify(u, t).unwrap_err().reason,
                MismatchReason::InfiniteOccurs
            );
        });
    }

    #[test]
    fn failed_unification_is_atomic() {
        with_cx(|cx, _| {
            let a = cx.fresh_var(VarKind::General, 1);
            let b = cx.fresh_var(VarKind::General, 2);
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let i8_ = cx.get_graph_primitive(GraphPrimitive::I8);
            let left = cx.make_tuple(&[a, b]);
            let right = cx.make_tuple(&[u8_, i8_]);
            let third = cx.make_tuple(&[u8_, u8_]);
            cx.unify(left, right).unwrap();
            let c = cx.fresh_var(VarKind::General, 3);
            let l2 = cx.make_tuple(&[c, b]);
            assert!(cx.unify(l2, third).is_err());
            assert!(cx.as_var(c).is_some(), "the binding of `c` was rolled back");
        });
    }

    #[test]
    fn snapshots_roll_back_bindings() {
        with_cx(|cx, _| {
            let t = cx.fresh_var(VarKind::General, 1);
            let u = cx.fresh_var(VarKind::General, 2);
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let snap = cx.get_snapshot();
            cx.unify(t, u8_).unwrap();
            cx.unify(u, t).unwrap();
            assert!(cx.as_var(t).is_none());
            cx.rollback_to(snap);
            assert!(cx.as_var(t).is_some());
            assert!(cx.as_var(u).is_some());
            let snap = cx.get_snapshot();
            cx.unify(t, u).unwrap();
            cx.rollback_to(snap);
            cx.unify(t, u8_).unwrap();
            assert!(cx.as_var(u).is_some(), "`u` was not merged with `t`");
        });
    }

    #[test]
    fn can_unify_does_not_bind() {
        with_cx(|cx, _| {
            let t = cx.fresh_var(VarKind::General, 1);
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            assert!(cx.can_unify(t, u8_));
            assert!(cx.as_var(t).is_some());
        });
    }

    #[test]
    fn commit_keeps_bindings_and_nested_snapshots_work() {
        with_cx(|cx, _| {
            let t = cx.fresh_var(VarKind::General, 1);
            let u = cx.fresh_var(VarKind::General, 2);
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let outer = cx.get_snapshot();
            cx.unify(t, u8_).unwrap();
            let inner = cx.get_snapshot();
            cx.unify(u, u8_).unwrap();
            cx.rollback_to(inner);
            assert!(cx.as_var(u).is_some());
            assert!(cx.as_var(t).is_none());
            cx.commit(outer);
            assert!(cx.as_var(t).is_none());
        });
    }

    #[test]
    fn error_unifies_with_everything_and_binds_nothing() {
        with_cx(|cx, it| {
            let t = cx.fresh_var(VarKind::General, 1);
            let err = cx.error();
            assert!(cx.unify(t, err).is_ok());
            assert!(cx.as_var(t).is_some(), "an error doesn't pin a variable");
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let v = cx.make_adt(key(VEC), &[u8_]);
            assert!(cx.unify(err, v).is_ok());
            let nested = it.alloc_adt(&ids, key(VEC), &[it.error()]);
            let nested = cx.lift(nested);
            assert!(cx.unify(nested, v).is_ok());
        });
    }

    #[test]
    fn tuple_and_function_arity() {
        with_cx(|cx, _| {
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let t1 = cx.make_tuple(&[u8_]);
            let t2 = cx.make_tuple(&[u8_, u8_]);
            assert_eq!(cx.unify(t1, t2).unwrap_err().reason, MismatchReason::Arity);
            let f1 = cx.make_func(&[u8_], u8_);
            let f2 = cx.make_func(&[u8_, u8_], u8_);
            assert_eq!(cx.unify(f1, f2).unwrap_err().reason, MismatchReason::Arity);
        });
    }

    #[test]
    fn literal_defaults_and_unresolved_variables() {
        with_cx(|cx, it| {
            let i = cx.fresh_int(1);
            let f = cx.fresh_float(2);
            let g = cx.fresh_var(VarKind::General, 7);
            let pair = cx.make_tuple(&[i, f, g]);
            cx.apply_literal_defaults();
            let z = cx.resolve_to_graph_type(pair);
            let expect = it.tuple(&[
                it.alloc_graph_primitive(GraphPrimitive::I32),
                it.alloc_graph_primitive(GraphPrimitive::F64),
                it.error(),
            ]);
            assert_eq!(z, expect);
            assert_eq!(
                cx.take_unresolved(),
                vec![UnresolvedVariable {
                    origin: 7,
                    what: UnresolvedKind::Type
                }]
            );
            assert!(cx.take_unresolved().is_empty());
        });
    }

    #[test]
    fn defaults_dont_override_a_decided_literal() {
        with_cx(|cx, it| {
            let i = cx.fresh_int(1);
            let u16_ = cx.get_graph_primitive(GraphPrimitive::U16);
            cx.unify(i, u16_).unwrap();
            cx.apply_literal_defaults();
            assert_eq!(
                cx.resolve_to_graph_type(i),
                it.alloc_graph_primitive(GraphPrimitive::U16)
            );
        });
    }

    #[test]
    fn two_literals_unified_default_together() {
        with_cx(|cx, it| {
            let a = cx.fresh_int(1);
            let b = cx.fresh_int(2);
            cx.unify(a, b).unwrap();
            cx.apply_literal_defaults();
            assert_eq!(
                cx.resolve_to_graph_type(a),
                it.alloc_graph_primitive(GraphPrimitive::I32)
            );
            assert_eq!(
                cx.resolve_to_graph_type(b),
                it.alloc_graph_primitive(GraphPrimitive::I32)
            );
        });
    }

    #[test]
    fn custom_literal_defaults() {
        let bump = GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap();
        let pool = Arc::new(StringPool::new().unwrap());
        let it = GraphTypeInterner::new(&bump, pool);
        let mut cx = InferContext::new(&it, &ids).with_defaults(LiteralDefaults {
            int: GraphPrimitive::I64,
            float: GraphPrimitive::F32,
        });
        let i = cx.fresh_int(1);
        let f = cx.fresh_float(1);
        cx.apply_literal_defaults();
        assert_eq!(
            cx.resolve_to_graph_type(i),
            it.alloc_graph_primitive(GraphPrimitive::I64)
        );
        assert_eq!(
            cx.resolve_to_graph_type(f),
            it.alloc_graph_primitive(GraphPrimitive::F32)
        );
    }

    #[test]
    fn instantiate_a_generic_signature() {
        with_cx(|cx, it| {
            let f = key(FUNC);
            let t = it.alloc_param(&ids, f, 0);
            let vec_t = it.alloc_adt(&ids, key(VEC), &[t]);
            let args = cx.fresh_args(&[false], 5);
            let v_param = cx.instantiate(vec_t, &Substitution::new().with_args(f, args.clone()));
            let d_param = cx.instantiate(t, &Substitution::new().with_args(f, args.clone()));
            let u8_g = it.alloc_graph_primitive(GraphPrimitive::U8);
            let given = it.alloc_adt(&ids, key(VEC), &[u8_g]);
            let given = cx.lift(given);
            cx.unify(v_param, given).unwrap();
            let lit = cx.fresh_int(9);
            cx.unify(d_param, lit).unwrap();
            assert_eq!(cx.resolve_to_graph_type(d_param), u8_g);
            assert_eq!(cx.resolve_to_graph_type(lit), u8_g);
            assert!(cx.take_unresolved().is_empty());
        });
    }

    #[test]
    fn instantiate_leaves_foreign_parameters_rigid() {
        with_cx(|cx, it| {
            let outer = key(FUNC);
            let other = key(OPT);
            let rigid = it.alloc_param(&ids, outer, 0);
            let args = cx.fresh_args(&[false], 1);
            let t = cx.instantiate(rigid, &Substitution::new().with_args(other, args.clone()));
            assert_eq!(cx.resolve_to_graph_type(t), rigid);
            let u8_g = it.alloc_graph_primitive(GraphPrimitive::U8);
            let u = cx.instantiate(u8_g, &Substitution::new().with_args(other, args.clone()));
            assert_eq!(cx.resolve_to_graph_type(u), u8_g);
        });
    }

    #[test]
    fn instantiate_self() {
        with_cx(|cx, it| {
            let iface = key(OPT);
            let s = it.self_ty(&ids, iface);
            let sig = it.func(&[s], s);
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let ty = cx.instantiate(sig, &Substitution::new().with_receiver(iface, u8_));
            let u8_g = it.alloc_graph_primitive(GraphPrimitive::U8);
            assert_eq!(cx.resolve_to_graph_type(ty), it.func(&[u8_g], u8_g));
        });
    }

    #[test]
    fn array_lengths_unify_and_instantiate() {
        with_cx(|cx, it| {
            let u8_g = it.alloc_graph_primitive(GraphPrimitive::U8);
            let u8_ = cx.lift(u8_g);
            let len = cx.fresh_len(3);
            let open = cx.make_array(u8_, len);
            let known = it.alloc_array(&ids, u8_g, ArrayLength::Known(4));
            let known_ty = cx.lift(known);
            cx.unify(open, known_ty).unwrap();
            assert_eq!(cx.resolve_to_graph_type(open), known);

            let buf = key(VEC);
            let sig = it.alloc_array(
                &ids,
                u8_g,
                ArrayLength::Param {
                    owner: buf,
                    index: 0,
                },
            );
            let args = cx.fresh_args(&[true], 4);
            let arr = cx.instantiate(sig, &Substitution::new().with_args(buf, args.clone()));
            let five = it.alloc_array(&ids, u8_g, ArrayLength::Known(5));
            let five = cx.lift(five);
            cx.unify(arr, five).unwrap();
            assert_eq!(
                cx.resolve_to_graph_type(arr),
                it.alloc_array(&ids, u8_g, ArrayLength::Known(5))
            );

            let six = it.alloc_array(&ids, u8_g, ArrayLength::Known(6));
            let six = cx.lift(six);
            assert_eq!(
                cx.unify(arr, six).unwrap_err().reason,
                MismatchReason::Length
            );
        });
    }

    #[test]
    fn open_length_is_reported_and_poisons_the_type() {
        with_cx(|cx, it| {
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            let len = cx.fresh_len(11);
            let arr = cx.make_array(u8_, len);
            assert_eq!(cx.resolve_to_graph_type(arr), it.error());
            assert_eq!(
                cx.take_unresolved(),
                vec![UnresolvedVariable {
                    origin: 11,
                    what: UnresolvedKind::Len
                }]
            );
        });
    }

    #[test]
    fn array_length_failed_unify_rolls_back_the_element() {
        with_cx(|cx, it| {
            let t = cx.fresh_var(VarKind::General, 1);
            let len = cx.fresh_len(2);
            let open = cx.make_array(t, len);
            let u8_g = it.alloc_graph_primitive(GraphPrimitive::U8);
            let known = it.alloc_array(&ids, u8_g, ArrayLength::Known(4));
            let known = cx.lift(known);
            let other_len = it.alloc_array(
                &ids,
                u8_g,
                ArrayLength::Param {
                    owner: key(FUNC),
                    index: 0,
                },
            );
            let other_len = cx.lift(other_len);
            cx.unify(open, known).unwrap();
            assert!(cx.unify(open, other_len).is_err());
            assert_eq!(cx.resolve_to_graph_type(open), known_for(it, u8_g, 4));
        });
    }

    fn known_for<'b>(it: &GraphTypeInterner<'b>, e: GraphType<'b>, n: u64) -> GraphType<'b> {
        it.alloc_array(&ids, e, ArrayLength::Known(n))
    }

    #[test]
    fn view_decomposes_known_types() {
        with_cx(|cx, it| {
            let u8_g = it.alloc_graph_primitive(GraphPrimitive::U8);
            let v = it.alloc_adt(&ids, key(VEC), &[u8_g]);
            let v = cx.lift(v);
            match cx.view(v) {
                Some(View::Adt { def, args }) => {
                    assert_eq!(def, key(VEC));
                    assert_eq!(args.len(), 1);
                    assert_eq!(cx.resolve_to_graph_type(args[0]), u8_g);
                }
                other => panic!("{other:?}"),
            }
            let p = cx.get_graph_primitive(GraphPrimitive::U8);
            assert!(cx.view(p).is_none());
            let t = cx.fresh_var(VarKind::General, 1);
            assert!(cx.view(t).is_none());
            let r = cx.make_reference(t, RefKind::Unique);
            cx.unify(t, p).unwrap();
            assert!(matches!(
                cx.view(r),
                Some(View::Ref {
                    kind: RefKind::Unique,
                    ..
                })
            ));
        });
    }

    #[test]
    fn lifting_is_canonical() {
        with_cx(|cx, it| {
            let g = it.alloc_graph_primitive(GraphPrimitive::U8);
            assert_eq!(cx.lift(g), cx.lift(g));
            assert_eq!(cx.get_graph_primitive(GraphPrimitive::U8), cx.lift(g));
        });
    }

    #[test]
    fn chain_of_variables_resolves() {
        with_cx(|cx, it| {
            let vars: Vec<GraphTypeId> =
                (0..50).map(|i| cx.fresh_var(VarKind::General, i)).collect();
            for w in vars.windows(2) {
                cx.unify(w[0], w[1]).unwrap();
            }
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            cx.unify(vars[49], u8_).unwrap();
            for &v in &vars {
                assert_eq!(
                    cx.resolve_to_graph_type(v),
                    it.alloc_graph_primitive(GraphPrimitive::U8)
                );
            }
        });
    }

    #[test]
    fn instantiate_dyn_with_resolved_argument() {
        with_cx(|cx, it| {
            let f = key(FUNC);
            let t = it.alloc_param(&ids, f, 0);
            let d = it.alloc_dyn_bounds(&ids, &[(key(OPT), &[t])]);
            let args = cx.fresh_args(&[false], 1);
            let Arg::ArgType(arg) = args[0] else {
                unreachable!()
            };
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            cx.unify(arg, u8_).unwrap();
            let got = cx.instantiate(d, &Substitution::new().with_args(f, args.clone()));
            let u8_g = it.alloc_graph_primitive(GraphPrimitive::U8);
            assert_eq!(
                cx.resolve_to_graph_type(got),
                it.alloc_dyn_bounds(&ids, &[(key(OPT), &[u8_g])])
            );
        });
    }

    #[test]
    fn instantiate_mixes_owners() {
        with_cx(|cx, it| {
            let imp = key(VEC);
            let func = key(FUNC);
            let sig = it.tuple(&[it.alloc_param(&ids, imp, 0), it.alloc_param(&ids, func, 0)]);
            let t = cx.fresh_var(VarKind::General, 1);
            let u = cx.fresh_var(VarKind::General, 2);
            let subst = Substitution::new()
                .with_args(imp, vec![Arg::ArgType(t)])
                .with_args(func, vec![Arg::ArgType(u)]);
            let got = cx.instantiate(sig, &subst);
            let (u8_, i8_) = (
                cx.get_graph_primitive(GraphPrimitive::U8),
                cx.get_graph_primitive(GraphPrimitive::I8),
            );
            cx.unify(t, u8_).unwrap();
            cx.unify(u, i8_).unwrap();
            assert_eq!(
                cx.resolve_to_graph_type(got),
                it.tuple(&[
                    it.alloc_graph_primitive(GraphPrimitive::U8),
                    it.alloc_graph_primitive(GraphPrimitive::I8)
                ])
            );
        });
    }

    #[test]
    fn int_literals_promote_next_to_floats() {
        with_cx(|cx, it| {
            let i = cx.fresh_int(1);
            let f = cx.get_graph_primitive(GraphPrimitive::F32);
            assert!(cx.promote_int_literal(i, f));
            assert_eq!(
                cx.resolve_to_graph_type(i),
                it.alloc_graph_primitive(GraphPrimitive::F32)
            );
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            assert!(!cx.promote_int_literal(u8_, f));
            let j = cx.fresh_int(2);
            assert!(!cx.promote_int_literal(j, u8_));
            let k = cx.fresh_int(3);
            let fl = cx.fresh_float(4);
            assert!(cx.promote_int_literal(k, fl));
            cx.apply_literal_defaults();
            assert_eq!(
                cx.resolve_to_graph_type(k),
                it.alloc_graph_primitive(GraphPrimitive::F64)
            );
        });
    }

    #[test]
    fn heads() {
        with_cx(|cx, it| {
            let t = cx.fresh_var(VarKind::General, 1);
            assert_eq!(cx.head(t), Head::Var(VarKind::General));
            let r = cx.make_reference(t, RefKind::Unique);
            assert_eq!(cx.head(r), Head::Ref(RefKind::Unique));
            let v = it.alloc_adt(
                &ids,
                key(VEC),
                &[it.alloc_graph_primitive(GraphPrimitive::U8)],
            );
            let v = cx.lift(v);
            assert_eq!(cx.head(v), Head::Adt(key(VEC)));
            let known_ref = it.alloc_reference(
                it.alloc_graph_primitive(GraphPrimitive::U8),
                RefKind::Shared,
            );
            let known_ref = cx.lift(known_ref);
            assert_eq!(cx.head(known_ref), Head::Ref(RefKind::Shared));
            let i = cx.fresh_int(2);
            assert_eq!(cx.head(i), Head::Var(VarKind::Int));
            let u8_ = cx.get_graph_primitive(GraphPrimitive::U8);
            cx.unify(i, u8_).unwrap();
            assert_eq!(cx.head(i), Head::Prim(GraphPrimitive::U8));
        });
    }

    #[test]
    fn const_arguments_round_trip_through_an_adt_node() {
        with_cx(|infer_context, it| {
            let u8_ = infer_context.get_graph_primitive(GraphPrimitive::U8);
            let n = infer_context.fresh_len(1);
            let args = vec![Arg::ArgType(u8_), Arg::ArgLength(n)];
            let tys = infer_context.find_adt_type_args(&args);
            let node = infer_context.make_adt(key(VEC), &tys);

            let four = it.alloc_array(
                &ids,
                it.alloc_graph_primitive(GraphPrimitive::Void),
                ArrayLength::Known(4),
            );
            let want = it.alloc_adt(
                &ids,
                key(VEC),
                &[it.alloc_graph_primitive(GraphPrimitive::U8), four],
            );
            let want = infer_context.lift(want);
            infer_context.unify(node, want).unwrap();

            let Some(View::Adt { args: stored, .. }) = infer_context.view(node) else {
                panic!()
            };
            let back = infer_context.find_arg_list(&[false, true], &stored);
            let Arg::ArgLength(len) = back[1] else {
                panic!("length expected")
            };
            assert_eq!(infer_context.resolve_len(len), Some(ArrayLength::Known(4)));
            assert_eq!(back[0], Arg::ArgType(u8_));
        });
    }
}
