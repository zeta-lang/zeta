use std::sync::Arc;

use rayon::prelude::*;

use ir::{
    hir::StrId,
    ir_hasher::{FxHashMap, HashSet},
};

use crate::{
    call_layer::CallReport,
    checks::{
        ExprId, InferDiag, Instance, InstanceKey,
        collect::{CallTarget, Plan, collect},
    },
    graph_env::{BodyEntry, Session},
    graph_resolver::{Diagnostics, GraphAccess},
    graph_type::{GraphType, GraphTypeInterner},
    nodes::{
        DepGraphCompilation, Fingerprint, GraphDiagnostic, GraphDiagnosticKind, ItemKey, ModuleId,
        Owner, ProbeKey, Record,
    },
    primitives::Slot,
    program::{LangDiag, ProgramAccess},
    report::{Printer, ProgramDiag, ProgramDiagKind, RenderedDiag},
};

use crate::{
    checks::result::Callee,
    incremental::GraphDb,
    nodes::{EdgeKind, ReportedCall},
};

pub struct Analysis<'a, 'ty> {
    pub bodies: Vec<(ItemKey, Arc<BodyEntry<'a, 'ty>>)>,
    pub type_diagnostics: Diagnostics<'a>,
    pub plan: Plan<'ty>,
    pub lang_usage_diagnostics: Vec<LangDiag<'a>>,
}

pub struct BodyDiag<'s, 'a, 'ty> {
    pub func: ItemKey,
    pub diag: &'s InferDiag<'a, GraphType<'ty>>,
}

pub enum OwnerRecord<'s> {
    Body {
        func: ItemKey,
        probes: &'s [ProbeKey],
    },
    FuncInstance {
        key: InstanceKey,
        body: ItemKey,
        probes: Vec<ProbeKey>,
    },
}

impl<'a, 'ty> Analysis<'a, 'ty> {
    fn bodies_by_item(&self) -> FxHashMap<ItemKey, &BodyEntry<'a, 'ty>> {
        self.bodies.iter().map(|(f, b)| (*f, &**b)).collect()
    }

    pub fn body_diags(&self) -> impl Iterator<Item = BodyDiag<'_, 'a, 'ty>> {
        self.bodies.iter().flat_map(|(func, b)| {
            b.diags
                .iter()
                .map(move |diag| BodyDiag { func: *func, diag })
        })
    }

    pub fn with_lang_diags(mut self, diags: Vec<LangDiag<'a>>) -> Self {
        self.lang_usage_diagnostics = diags;
        self
    }

    pub fn has_errors(&self) -> bool {
        !self.lang_usage_diagnostics.is_empty()
            || !self.type_diagnostics.types.is_empty()
            || !self.type_diagnostics.cycles.is_empty()
            || !self.plan.diags.is_empty()
            || self.bodies.iter().any(|(_, b)| !b.diags.is_empty())
    }

    pub fn owners<'s>(
        &'s self,
        it: &GraphTypeInterner<'ty>,
        sess: &Session<'_, 'a, 'ty, impl ProgramAccess<'a>>,
    ) -> Vec<OwnerRecord<'s>> {
        let mut owners: Vec<OwnerRecord<'s>> = self
            .bodies
            .iter()
            .map(|(func, b)| OwnerRecord::Body {
                func: *func,
                probes: &b.probes,
            })
            .collect();
        let bodies = self.bodies_by_item();
        owners.extend(self.plan.instances.iter().map(|r| {
            let mut probes = r.probes.clone();
            if let Some(body) = bodies.get(&r.instance.item) {
                let mut seen: HashSet<&ProbeKey> = r.probes.iter().collect();
                probes.extend(body.probes.iter().filter(|p| seen.insert(*p)).cloned());
            }
            OwnerRecord::FuncInstance {
                key: r.instance.key(it, sess),
                body: r.instance.item,
                probes,
            }
        }));
        owners
    }

    pub fn diagnostics<G: GraphAccess<'a>>(&self, g: &G) -> Vec<ProgramDiag<'a, 'ty>> {
        let mut all: Vec<ProgramDiag<'a, 'ty>> = Vec::new();
        all.extend(
            self.lang_usage_diagnostics
                .iter()
                .map(ProgramDiag::from_lang),
        );
        all.extend(
            self.type_diagnostics
                .types
                .iter()
                .map(ProgramDiag::from_type),
        );
        all.extend(
            self.type_diagnostics
                .cycles
                .iter()
                .filter_map(ProgramDiag::from_cycle),
        );
        all.extend(
            self.body_diags()
                .map(|d| ProgramDiag::from_infer(d.func, d.diag)),
        );
        let bodies = if self.plan.diags.is_empty() {
            FxHashMap::default()
        } else {
            self.bodies_by_item()
        };
        for d in &self.plan.diags {
            let item = self.plan.get(d.at.instance).instance.item;
            let span = bodies
                .get(&item)
                .map(|b| b.index.get_expr_span(d.at.expr))
                .or_else(|| g.find_item(item).map(|i| i.span))
                .unwrap_or_default();
            all.push(ProgramDiag {
                owner: item,
                span,
                kind: ProgramDiagKind::Instance(d.kind.clone()),
            });
        }
        all
    }

    pub fn diagnostics_by_module<G: GraphAccess<'a>>(
        &self,
        g: &G,
    ) -> Vec<(ModuleId, Vec<ProgramDiag<'a, 'ty>>)> {
        let mut all = self.diagnostics(g);
        all.sort_by_key(|d| (d.module().0, d.span.line, d.span.column));

        let mut grouped: Vec<(ModuleId, Vec<ProgramDiag<'a, 'ty>>)> = Vec::new();
        for d in all {
            let module = d.module();
            match grouped.last_mut() {
                Some((last, v)) if *last == module => v.push(d),
                _ => grouped.push((module, vec![d])),
            }
        }
        grouped
    }

    pub fn rendered<G: GraphAccess<'a>>(&self, g: &G) -> Vec<RenderedDiag> {
        let printer = Printer::new(g);
        self.diagnostics_by_module(g)
            .iter()
            .flat_map(|(_, v)| v.iter().map(|d| printer.render(d)))
            .collect()
    }

    pub fn calls_of(&self, instance: usize) -> &[(ExprId, CallTarget)] {
        &self.plan.instances[instance].calls
    }
}

pub fn derive_calls<'a, 'ty>(
    graph: &DepGraphCompilation<'a, '_>,
    sig: ItemKey,
    entry: &BodyEntry<'a, 'ty>,
) -> Option<(ItemKey, Vec<ReportedCall<'a>>)> {
    if !entry.diags.is_empty() {
        return None;
    }
    let body = *graph
        .get_entry(sig.module)?
        .resolved
        .sig_to_body
        .get(&sig)?;

    let mut sites: Vec<_> = entry.types.callees.iter().collect();
    sites.sort_by_key(|(id, _)| **id);

    let mut out: Vec<ReportedCall<'a>> = Vec::new();
    for (id, callee) in sites {
        let Callee::Func {
            func, container, ..
        } = callee
        else {
            continue;
        };

        let Some(&target) = graph
            .get_entry(func.module)
            .and_then(|e| e.resolved.sig_to_body.get(func))
        else {
            continue;
        };
        let call = ReportedCall {
            target,
            kind: if container.is_some() {
                EdgeKind::MethodCall
            } else {
                EdgeKind::Call
            },
            span: entry.index.get_expr_span(*id),
        };
        if !out.contains(&call) {
            out.push(call);
        }
    }
    Some((body, out))
}

pub fn report_inferred_calls<'a, 'bump, 'ty>(
    db: &mut GraphDb<'a, 'bump>,
    bodies: &[(ItemKey, Arc<BodyEntry<'a, 'ty>>)],
) -> CallReport {
    let graph = db.get_snapshot();
    let batch: Vec<_> = bodies
        .iter()
        .filter_map(|(sig, e)| derive_calls(&graph, *sig, e))
        .collect();
    db.report_calls(batch)
}

pub fn entry_points<'a, G: GraphAccess<'a>>(
    g: &G,
    functions: &[ItemKey],
    main: StrId,
) -> Vec<ItemKey> {
    functions
        .iter()
        .copied()
        .filter(|&f| {
            g.find_item(f)
                .is_some_and(|i| i.name == main && i.parent.is_none())
        })
        .collect()
}

pub fn prefill<'c, 'a, 'ty, G: ProgramAccess<'a> + Sync>(
    sess: &Session<'c, 'a, 'ty, G>,
    functions: &[ItemKey],
) {
    functions.par_iter().for_each(|&f| {
        sess.infer_body(f);
    });
}

/// Infers every function in `functions`, then collects the instances `roots` reach.
pub fn analyze<'c, 'a, 'ty, G: ProgramAccess<'a> + Sync>(
    session: &Session<'c, 'a, 'ty, G>,
    functions: &[ItemKey],
    roots: &[ItemKey],
) -> Analysis<'a, 'ty> {
    let bodies = functions
        .par_iter()
        .filter_map(|&f| session.infer_body(f).map(|b| (f, b)))
        .collect();
    let roots: Vec<Instance<'ty>> = roots.iter().map(|&f| Instance::plain(f)).collect();
    let plan = collect(session, &roots);

    let type_diags = session.take_diagnostics();
    Analysis {
        bodies,
        type_diagnostics: type_diags,
        plan,
        lang_usage_diagnostics: Vec::new(),
    }
}

/// Collects from `roots` first, then keeps only the candidates that were reached.
pub fn analyze_reachable<'c, 'a, 'ty, G: ProgramAccess<'a> + Sync>(
    session: &Session<'c, 'a, 'ty, G>,
    candidates: &[ItemKey],
    roots: &[ItemKey],
    also: impl Fn(&ItemKey) -> bool + Sync,
) -> Analysis<'a, 'ty> {
    let roots: Vec<Instance<'ty>> = roots.iter().map(|&f| Instance::plain(f)).collect();
    let plan = collect(session, &roots);
    let reached: HashSet<ItemKey> = plan.instances.iter().map(|r| r.instance.item).collect();

    let bodies = candidates
        .par_iter()
        .filter(|f| reached.contains(f) || also(f))
        .filter_map(|&f| session.infer_body(f).map(|b| (f, b)))
        .collect();

    Analysis {
        bodies,
        type_diagnostics: session.take_diagnostics(),
        plan,
        lang_usage_diagnostics: Vec::new(),
    }
}

/// Swap the analysis diagnostics of every module for `fresh`, leaving structural ones alone.
pub fn publish_analysis(graph: &mut DepGraphCompilation<'_, '_>, fresh: Vec<RenderedDiag>) {
    let mut by_module: FxHashMap<ModuleId, Vec<GraphDiagnostic>> = FxHashMap::default();
    for d in fresh {
        let module = d.module();
        by_module.entry(module).or_default().push(GraphDiagnostic {
            module,
            kind: GraphDiagnosticKind::Analysis(Arc::new(d)),
        });
    }

    for m in &graph.modules {
        let Some(m) = m else { continue };
        let added = by_module.remove(&m.id);
        let old = graph.diagnostics.get(&m.id);
        let stale = old.is_some_and(|v| {
            v.iter()
                .any(|d| matches!(d.kind, GraphDiagnosticKind::Analysis(_)))
        });
        if !stale && added.is_none() {
            continue;
        }
        let mut next: Vec<GraphDiagnostic> = old.cloned().unwrap_or_default();
        next.retain(|d| !matches!(d.kind, GraphDiagnosticKind::Analysis(_)));
        next.extend(added.into_iter().flatten());
        graph.diagnostics.insert(m.id, next);
    }

    for (module, added) in by_module {
        let mut next = graph.diagnostics.get(&module).cloned().unwrap_or_default();
        next.extend(added);
        graph.diagnostics.insert(module, next);
    }
}

/// Stores what an analysis run read, so a later commit can find the results it invalidates.
pub fn publish_owners(graph: &mut DepGraphCompilation<'_, '_>, owners: &[OwnerRecord<'_>]) {
    graph.clear_analysis();
    record_owners(graph, owners);
}

/// Stores `owners` without forgetting any other.
pub(crate) fn record_owners(graph: &mut DepGraphCompilation<'_, '_>, owners: &[OwnerRecord<'_>]) {
    for record in owners {
        let (owner, probes) = match record {
            OwnerRecord::Body { func, probes } => (Owner::Item(*func), probes.to_vec()),
            OwnerRecord::FuncInstance { key, probes, .. } => (
                Owner::Instance {
                    item: key.item,
                    args: Fingerprint(key.args),
                },
                probes.clone(),
            ),
        };
        graph.swap_record(
            owner,
            Slot::Analysis,
            Record {
                probes,
                ..Record::default()
            },
        );
    }
}
