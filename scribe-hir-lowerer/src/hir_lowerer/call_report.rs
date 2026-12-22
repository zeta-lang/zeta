use codex_dependency_graph::nodes::{ItemKey, ReportedCall};
use ir::{hir::StrId, ir_hasher::FxHashMap};

use super::context::HirLowerer;

/// Calls found while lowering, grouped by the body being lowered. The lowerer
/// only collects; the driver hands the result to `GraphDb::report_calls`.
#[derive(Default)]
pub struct CallSink<'a> {
    /// Mangled function name -> graph item. Filled by the driver.
    func_items: FxHashMap<StrId, ItemKey>,
    current: Option<ItemKey>,
    calls: FxHashMap<ItemKey, Vec<ReportedCall<'a>>>,
}

impl<'a, 'bump> HirLowerer<'a, 'bump> {
    pub fn register_function_item(&self, mangled: StrId, item: ItemKey) {
        self.ctx
            .call_sink
            .borrow_mut()
            .func_items
            .insert(mangled, item);
    }

    /// Call when lowering of a function body starts (`None` when it ends, or
    /// for code outside any body). A body with no calls still gets an empty
    /// entry, so its stale edges are cleared.
    pub fn begin_body(&self, body: Option<ItemKey>) {
        let mut sink = self.ctx.call_sink.borrow_mut();
        sink.current = body;
        if let Some(b) = body {
            sink.calls.entry(b).or_default();
        }
    }

    pub fn begin_body_by_name(&self, mangled: StrId) {
        let item = self
            .ctx
            .call_sink
            .borrow()
            .func_items
            .get(&mangled)
            .copied();
        self.begin_body(item);
    }

    pub fn take_reported_calls(&self) -> Vec<(ItemKey, Vec<ReportedCall<'a>>)> {
        let mut sink = self.ctx.call_sink.borrow_mut();
        sink.current = None;
        let mut v: Vec<_> = std::mem::take(&mut sink.calls).into_iter().collect();
        v.sort_by_key(|(k, _)| *k);
        v
    }
}
