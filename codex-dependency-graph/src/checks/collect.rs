//! Finds all the concrete function instance the program needs and what each call in those instances resolve to
//!
//! An [`Instance`] can resolve to an item plus its generic arguments, such as a `DynamicArray<u8>.push`

use std::{collections::VecDeque, marker::PhantomData};

use ir::ir_hasher::FxHashMap;

use crate::{
    checks::{
        Adjustment, ContainerKind, ExprId,
        intrinsics::{self, IntrinsicKind},
        result::Callee,
    },
    graph_type::{GraphType, GraphTypeKind},
    nodes::{ItemKey, ProbeKey},
};

use super::{
    GenericArg, Instance, InstanceKey,
    env::{ImplMethod, ProgramInstanceQueries, Site},
    subst::Substituter,
};

/// Deepest chain of instance requests before giving up.
pub const MAX_DEPTH: u32 = 128;

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct InstanceId(pub u32);

/// What a call or function reference in an instance's body reaches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CallTarget {
    FuncInstance(InstanceId),
    IndirectFuncValue,
    Constructor,
    Intrinsic(IntrinsicKind),
    Skipped,
    SliceMethod(intrinsics::SliceMethod),
    Virtual { interface: ItemKey, method: ItemKey },
}

/// The methods behind one `&T` -> `&dyn I` coercion.
#[derive(Clone, Debug)]
pub struct VTable {
    pub expr: ExprId,
    pub interface: ItemKey,
    pub methods: Vec<(ItemKey, CallTarget)>,
}

#[derive(Clone, Debug)]
pub struct InstanceRecord<'bump> {
    pub instance: Instance<'bump>,
    /// Requests between a root and this instance.
    pub depth: u32,
    /// The first instance whose body asked for this one which is `None` for roots.
    pub requested_by: Option<InstanceId>,
    pub calls: Vec<(ExprId, CallTarget)>,
    pub probes: Vec<ProbeKey>,
    pub vtables: Vec<VTable>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstanceDiagKind<'bump> {
    /// A callee's arguments still mention parameters after substitution, which means the
    /// root was not concrete, or the layout is wrong.
    NotConcrete { callee: ItemKey },
    /// Instances nest deeper than [`MAX_DEPTH`] (polymorphic recursion).
    TooDeep { item: ItemKey },
    /// An interface call whose receiver does not implement the interface.
    NoImpl {
        interface: ItemKey,
        method: ItemKey,
        receiver_ty: GraphType<'bump>,
    },
    /// The arguments don't match the callee's generics.
    ArgCount {
        item: ItemKey,
        expected: usize,
        found: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceDiag<'bump> {
    /// The call that could not be resolved.
    pub at: Site,
    pub kind: InstanceDiagKind<'bump>,
}

/// Every instance reachable from the roots, and what each one calls.
#[derive(Debug)]
pub struct Plan<'bump> {
    /// Indexed by [`InstanceId`], in discovery order, ordered by the roots.
    pub instances: Vec<InstanceRecord<'bump>>,
    pub diags: Vec<InstanceDiag<'bump>>,
    index: FxHashMap<InstanceKey, InstanceId>,
}

impl<'bump> Plan<'bump> {
    fn new() -> Self {
        Self {
            instances: Vec::new(),
            diags: Vec::new(),
            index: FxHashMap::default(),
        }
    }

    pub fn get(&self, id: InstanceId) -> &InstanceRecord<'bump> {
        &self.instances[id.0 as usize]
    }

    pub fn id_of(&self, key: &InstanceKey) -> Option<InstanceId> {
        self.index.get(key).copied()
    }

    /// The requests that led to `id`, root first.
    pub fn chain(&self, id: InstanceId) -> Vec<InstanceId> {
        let mut chain = vec![id];
        let mut cur = id;
        while let Some(parent) = self.get(cur).requested_by {
            chain.push(parent);
            cur = parent;
        }
        chain.reverse();
        chain
    }
}

/// Collects every instance reachable from the roots
pub fn collect<'e, 'a, 'bump, E: ProgramInstanceQueries<'a, 'bump>>(
    env: &'e E,
    roots: &[Instance<'bump>],
) -> Plan<'bump> {
    let mut c = Collector {
        env,
        plan: Plan::new(),
        queue: VecDeque::new(),
        _body: PhantomData,
    };
    for root in roots {
        c.request(root.clone(), 0, None);
    }
    while let Some(id) = c.queue.pop_front() {
        c.process(id);
    }
    c.plan
}

struct Collector<'e, 'a, 'bump, E: ProgramInstanceQueries<'a, 'bump>> {
    env: &'e E,
    plan: Plan<'bump>,
    queue: VecDeque<InstanceId>,
    _body: PhantomData<&'a ()>,
}

impl<'e, 'a, 'bump, E: ProgramInstanceQueries<'a, 'bump>> Collector<'e, 'a, 'bump, E> {
    fn request(
        &mut self,
        instance: Instance<'bump>,
        depth: u32,
        parent: Option<InstanceId>,
    ) -> InstanceId {
        let key = instance.key(self.env.get_interner(), self.env);
        if let Some(id) = self.plan.id_of(&key) {
            return id;
        }
        let id = InstanceId(self.plan.instances.len() as u32);
        self.plan.instances.push(InstanceRecord {
            instance,
            depth,
            requested_by: parent,
            calls: Vec::new(),
            probes: Vec::new(),
            vtables: Vec::new(),
        });
        self.plan.index.insert(key, id);
        self.queue.push_back(id);
        id
    }

    /// Requests every method that a `&T` -> `&dyn I` coercion puts in the vtable.
    fn vtable(
        &mut self,
        site: Site,
        sub: &Substituter<'_, 'bump>,
        found: GraphType<'bump>,
        interface: ItemKey,
    ) -> Option<VTable> {
        let GraphTypeKind::Ref { inner, .. } = *found.get_kind() else {
            return None;
        };
        let self_ty = sub.ty(inner);
        let methods = self
            .env
            .find_vtable_methods(interface)
            .into_iter()
            .map(|method| {
                let container = ConcreteContainer {
                    owner: interface,
                    owner_args: Vec::new(), // TODO: non-generic interfaces only, for now
                    container_kind: ContainerKind::Interface,
                    receiver_ty: self_ty,
                };
                (
                    method,
                    self.resolve_func(site, method, Vec::new(), Some(container)),
                )
            })
            .collect();
        Some(VTable {
            expr: site.expr,
            interface,
            methods,
        })
    }

    fn process(&mut self, id: InstanceId) {
        let instance = self.plan.get(id).instance.clone();
        let Some(body) = self.env.body_types(instance.item) else {
            return;
        };
        let layout = self.env.get_layout(instance.item);
        let _ = self.env.take_probes();
        let sub = Substituter::new(self.env.get_interner(), self.env, &layout, &instance.args);

        let mut exprs: Vec<ExprId> = body.callees.keys().copied().collect();
        exprs.sort();
        let calls = exprs
            .into_iter()
            .map(|expr| {
                let site = Site { instance: id, expr };
                (expr, self.resolve(site, &sub, &body.callees[&expr]))
            })
            .collect();
        let mut coercions: Vec<(ExprId, ItemKey)> = body
            .adjustments
            .iter()
            .flat_map(|(&expr, list)| {
                list.iter().filter_map(move |a| match *a {
                    Adjustment::UnsizeDyn(interface) => Some((expr, interface)),
                    _ => None,
                })
            })
            .collect();
        coercions.sort_by_key(|&(expr, _)| expr);
        let vtables = coercions
            .into_iter()
            .filter_map(|(expr, interface)| {
                let site = Site { instance: id, expr };
                self.vtable(site, &sub, body.get_ty(expr), interface)
            })
            .collect();
        let record: &mut InstanceRecord<'bump> = &mut self.plan.instances[id.0 as usize];
        record.calls = calls;
        record.vtables = vtables;
        record.probes = self.env.take_probes();
    }

    fn resolve(
        &mut self,
        site: Site,
        sub: &Substituter<'_, 'bump>,
        callee: &Callee<'bump>,
    ) -> CallTarget {
        match callee {
            Callee::Value => CallTarget::IndirectFuncValue,
            Callee::Variant { .. } | Callee::Struct { .. } => CallTarget::Constructor,
            Callee::Intrinsic { kind, .. } => CallTarget::Intrinsic(*kind),
            Callee::Func {
                func,
                generic_args,
                container,
            } => {
                let own: Vec<_> = generic_args.iter().map(|&a| sub.arg(a)).collect();
                let container = container.as_ref().map(|c| ConcreteContainer {
                    owner: c.owner,
                    owner_args: c.owner_args.iter().map(|&a| sub.arg(a)).collect(),
                    container_kind: c.container_kind,
                    receiver_ty: sub.ty(c.receiver_ty),
                });
                self.resolve_func(site, *func, own, container)
            }
            Callee::SliceMethod(m) => CallTarget::SliceMethod(*m),
        }
    }

    fn resolve_func(
        &mut self,
        site: Site,
        func: ItemKey,
        own: Vec<GenericArg<'bump>>,
        container: Option<ConcreteContainer<'bump>>,
    ) -> CallTarget {
        let mentioned = |pred: fn(GenericArg<'bump>) -> bool| {
            own.iter().any(|&a| pred(a))
                || container.as_ref().is_some_and(|c| {
                    c.owner_args.iter().any(|&a| pred(a)) || pred(GenericArg::Type(c.receiver_ty))
                })
        };
        if mentioned(GenericArg::has_error) {
            return CallTarget::Skipped;
        }
        if mentioned(GenericArg::is_generic) {
            self.diag(site, InstanceDiagKind::NotConcrete { callee: func });
            return CallTarget::Skipped;
        }
        if let Some(c) = container
            .as_ref()
            .filter(|c| matches!(c.container_kind, ContainerKind::Interface))
            && let GraphTypeKind::Dyn(bounds) = c.receiver_ty.get_kind()
            && bounds.iter().any(|b| b.interface == c.owner)
        {
            return CallTarget::Virtual {
                interface: c.owner,
                method: func,
            };
        }
        let Some((target, flat)) = self.target_of(site, func, own, container) else {
            return CallTarget::Skipped;
        };
        self.request_checked(site, target, flat)
    }

    /// The function that runs and its flat argument list.
    fn target_of(
        &mut self,
        site: Site,
        func: ItemKey,
        own: Vec<GenericArg<'bump>>,
        container: Option<ConcreteContainer<'bump>>,
    ) -> Option<(ItemKey, Vec<GenericArg<'bump>>)> {
        let Some(c) = container else {
            return Some((func, own));
        };
        if matches!(c.container_kind, ContainerKind::Impl) {
            let mut flat = c.owner_args;
            flat.extend(own);
            return Some((func, flat));
        }
        let interface_args: Vec<GraphType<'bump>> =
            c.owner_args.iter().filter_map(|a| a.as_type()).collect();
        match self
            .env
            .resolve_interface_method(c.owner, &interface_args, c.receiver_ty, func)
        {
            ImplMethod::Impl {
                func: impl_func,
                impl_args,
            } => {
                let mut flat = impl_args;
                flat.extend(own);
                Some((impl_func, flat))
            }
            ImplMethod::Default => {
                // `Self`, the interface's arguments, then the method's own.
                let mut flat = vec![GenericArg::Type(c.receiver_ty)];
                flat.extend(c.owner_args);
                flat.extend(own);
                Some((func, flat))
            }
            ImplMethod::Missing => {
                self.diag(
                    site,
                    InstanceDiagKind::NoImpl {
                        interface: c.owner,
                        method: func,
                        receiver_ty: c.receiver_ty,
                    },
                );
                None
            }
        }
    }

    fn request_checked(
        &mut self,
        site: Site,
        item: ItemKey,
        flat: Vec<GenericArg<'bump>>,
    ) -> CallTarget {
        let expected = self.env.get_layout(item).len();
        if flat.len() != expected {
            self.diag(
                site,
                InstanceDiagKind::ArgCount {
                    item,
                    expected,
                    found: flat.len(),
                },
            );
            return CallTarget::Skipped;
        }
        let depth = self.plan.get(site.instance).depth + 1;
        if depth > MAX_DEPTH {
            self.diag(site, InstanceDiagKind::TooDeep { item });
            return CallTarget::Skipped;
        }
        let id = self.request(Instance::new(item, flat), depth, Some(site.instance));
        CallTarget::FuncInstance(id)
    }

    fn diag(&mut self, at: Site, kind: InstanceDiagKind<'bump>) {
        self.plan.diags.push(InstanceDiag { at, kind });
    }
}

/// A callee's container with the instance's arguments substituted in.
struct ConcreteContainer<'bump> {
    owner: ItemKey,
    owner_args: Vec<GenericArg<'bump>>,
    container_kind: ContainerKind,
    receiver_ty: GraphType<'bump>,
}
