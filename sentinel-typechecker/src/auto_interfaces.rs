use std::borrow::Cow;

use codex_dependency_graph::mangle::demangle;
use ir::{
    errors::type_error::TypeErrorKind,
    hir::{HirExpr, HirType, HirTypeKind, RefKind, StrId},
    ir_hasher::{FxHashMap, HashSet},
};

use crate::{
    TypeChecker,
    closures::{capture_mode_text, required_for_capture},
    naming::type_to_string,
    type_checker::ImplCondition,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AutoInterface {
    Send,
    Sync,
}

impl AutoInterface {
    pub fn name(self) -> &'static str {
        match self {
            AutoInterface::Send => "Send",
            AutoInterface::Sync => "Sync",
        }
    }

    /// Accepts bare, path-qualified, or mangled names (`Send`, `traits::Send`, `_Z_zeta...`).
    pub fn from_interface_name(name: &str) -> Option<Self> {
        match last_segment(name).as_ref() {
            "Send" => Some(AutoInterface::Send),
            "Sync" => Some(AutoInterface::Sync),
            _ => None,
        }
    }
}

/// Interfaces that may (and must) be implemented with `unsafe impl`.
pub fn is_unsafe_marker_interface(name: &str) -> bool {
    AutoInterface::from_interface_name(name).is_some()
}

fn last_segment(name: &str) -> Cow<'_, str> {
    let name = name.trim();
    let name = name.strip_prefix("interface ").unwrap_or(name);
    if let Some(demangled) = demangle(name)
        && let Some(last) = demangled.segments.last()
    {
        return Cow::Owned(last.clone());
    }
    Cow::Borrowed(name.rsplit("::").next().unwrap_or(name))
}

impl<'a, 'bump> TypeChecker<'a, 'bump> {
    pub fn implements_auto(&mut self, ty: &HirType<'a, 'bump>, tr: AutoInterface) -> bool {
        let mut visiting: HashSet<(StrId, AutoInterface)> = HashSet::default();
        self.auto_in(ty, tr, &FxHashMap::default(), &mut visiting)
    }

    fn auto_in(
        &mut self,
        ty: &HirType<'a, 'bump>,
        tr: AutoInterface,
        env: &FxHashMap<StrId, HirType<'a, 'bump>>,
        visiting: &mut HashSet<(StrId, AutoInterface)>,
    ) -> bool {
        match &ty.kind {
            HirTypeKind::Ref {
                inner, ref_kind, ..
            } => match ref_kind {
                // &T: Send <-> T: Sync, and &T: Sync <-> T: Sync
                RefKind::Shared => self.auto_in(inner, AutoInterface::Sync, env, visiting),
                // &mut T: Send <-> T: Send, &mut T: Sync <-> T: Sync
                RefKind::Unique => self.auto_in(inner, tr, env, visiting),
                // &alias T needs Send + Sync for either trait: invariant of `&alias`.
                RefKind::Alias => {
                    self.auto_in(inner, AutoInterface::Send, env, visiting)
                        && self.auto_in(inner, AutoInterface::Sync, env, visiting)
                }
            },

            // Raw pointers opt in through `unsafe impl` on the wrapping type.
            HirTypeKind::SafePointer { .. } | HirTypeKind::UnsafePointer { .. } => false,

            // ^T: Send <-> T: Send, ^T: Sync <-> T: Sync.
            HirTypeKind::OwnedPointer { inner, .. } => self.auto_in(inner, tr, env, visiting),

            HirTypeKind::Nullable(inner)
            | HirTypeKind::Array(inner, _)
            | HirTypeKind::Slice(inner) => self.auto_in(inner, tr, env, visiting),

            HirTypeKind::Tuple(elems) => {
                for e in elems.iter() {
                    if !self.auto_in(e, tr, env, visiting) {
                        return false;
                    }
                }
                true
            }

            HirTypeKind::Struct {
                name, type_args, ..
            } => self.auto_adt(*name, type_args, tr, env, visiting),

            HirTypeKind::Enum {
                name, type_args, ..
            } => self.auto_adt(*name, type_args, tr, env, visiting),

            HirTypeKind::Generic(name) => match env.get(name).copied() {
                Some(t) => self.auto_in(&t, tr, &FxHashMap::default(), visiting),
                None => self.generic_has_bound(*name, tr),
            },

            HirTypeKind::Dyn { .. } => {
                let s = type_to_string(ty, &self.context.string_pool);
                s.as_str()
                    .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .any(|w| w == tr.name())
            }
            HirTypeKind::DynInterface { name, .. } => name == tr.name(),

            HirTypeKind::I8
            | HirTypeKind::I16
            | HirTypeKind::I32
            | HirTypeKind::I64
            | HirTypeKind::I128
            | HirTypeKind::U8
            | HirTypeKind::U16
            | HirTypeKind::U32
            | HirTypeKind::U64
            | HirTypeKind::U128
            | HirTypeKind::Usize
            | HirTypeKind::Isize
            | HirTypeKind::F32
            | HirTypeKind::F64
            | HirTypeKind::Boolean
            | HirTypeKind::Char => true,

            _ => true,
        }
    }

    fn auto_adt(
        &mut self,
        name: StrId,
        type_args: &[HirType<'a, 'bump>],
        tr: AutoInterface,
        env: &FxHashMap<StrId, HirType<'a, 'bump>>,
        visiting: &mut HashSet<(StrId, AutoInterface)>,
    ) -> bool {
        // Explicit `unsafe impl X by Send/Sync` replaces structural derivation (as in Rust):
        // if its bounds don't hold the type is simply not Send/Sync.
        if self.context.struct_interfaces.get(name).is_some_and(|s| {
            s.iter()
                .any(|iface| AutoInterface::from_interface_name(iface.as_str()) == Some(tr))
        }) {
            return self.explicit_impl_holds(name, name.as_str(), type_args, tr, env, visiting);
        }

        // Coinductive: a recursive type (`struct Node { next: ^Node }`) is Send if its
        // other fields are.
        if !visiting.insert((name, tr)) {
            return true;
        }

        let (generic_names, fields): (Vec<StrId>, Vec<HirType<'a, 'bump>>) =
            if let Some(def) = self.context.get_struct(name) {
                (
                    def.generics.unwrap_or(&[]).iter().map(|g| g.name).collect(),
                    def.fields.iter().map(|f| f.field_type).collect(),
                )
            } else if let Some(def) = self.context.get_enum(name) {
                (
                    def.generics.unwrap_or(&[]).iter().map(|g| g.name).collect(),
                    def.variants
                        .iter()
                        .flat_map(|v| v.fields)
                        .map(|f| f.field_type)
                        .collect(),
                )
            } else {
                visiting.remove(&(name, tr));
                return true;
            };

        let mut new_env: FxHashMap<StrId, HirType<'a, 'bump>> = FxHashMap::default();
        for (g, a) in generic_names.iter().zip(type_args.iter()) {
            let resolved = match &a.kind {
                HirTypeKind::Generic(n) => env.get(n).copied().unwrap_or(*a),
                _ => *a,
            };
            new_env.insert(*g, resolved);
        }

        let mut ok = true;
        for f in fields.iter() {
            if !self.auto_in(f, tr, &new_env, visiting) {
                ok = false;
                break;
            }
        }
        visiting.remove(&(name, tr));
        ok
    }

    /// Does any registered `unsafe impl ... by tr` for `name` apply to these type arguments?
    fn explicit_impl_holds(
        &mut self,
        name: StrId,
        name_str: &str,
        type_args: &[HirType<'a, 'bump>],
        tr: AutoInterface,
        env: &FxHashMap<StrId, HirType<'a, 'bump>>,
        visiting: &mut HashSet<(StrId, AutoInterface)>,
    ) -> bool {
        let conds = self.context.conditional_impls_for(name_str, tr.name());
        if conds.is_empty() {
            return true; // registered without conditions
        }
        if !visiting.insert((name, tr)) {
            return true;
        }

        let actual: Vec<HirType<'a, 'bump>> = type_args
            .iter()
            .map(|a| match &a.kind {
                HirTypeKind::Generic(n) => env.get(n).copied().unwrap_or(*a),
                _ => *a,
            })
            .collect();

        let mut holds = false;
        for c in conds.iter() {
            if self.impl_condition_holds(c, &actual, visiting) {
                holds = true;
                break;
            }
        }
        visiting.remove(&(name, tr));
        holds
    }

    fn impl_condition_holds(
        &mut self,
        c: &ImplCondition<'a, 'bump>,
        actual: &[HirType<'a, 'bump>],
        visiting: &mut HashSet<(StrId, AutoInterface)>,
    ) -> bool {
        // Bind the impl's generics to the concrete type arguments.
        let mut binding: FxHashMap<StrId, HirType<'a, 'bump>> = FxHashMap::default();

        if c.target_generic_args.is_empty() {
            // Target args weren't lowered: assume impl generics line up with the struct's.
            for (i, (gname, _)) in c.generics.iter().enumerate() {
                if let Some(act) = actual.get(i) {
                    binding.insert(*gname, *act);
                }
            }
        } else {
            for (i, formal) in c.target_generic_args.iter().enumerate() {
                let Some(act) = actual.get(i) else { continue };
                match &formal.kind {
                    HirTypeKind::Generic(g) if c.generics.iter().any(|(n, _)| n == g) => {
                        binding.entry(*g).or_insert(*act);
                    }
                    // Specialised impl (`unsafe impl Wrapper<i32> by Send`): must match exactly.
                    _ => {
                        if !matches!(act.kind, HirTypeKind::Unknown)
                            && !self.types_structurally_equal(formal, act)
                        {
                            return false;
                        }
                    }
                }
            }
        }

        // Evaluate the bounds on each impl generic against what it was bound to.
        for (gname, bounds) in c.generics.iter() {
            let Some(act) = binding.get(gname).copied() else {
                continue;
            };
            for b in bounds {
                let ok = match AutoInterface::from_interface_name(b.as_str()) {
                    Some(t) => self.auto_in(&act, t, &FxHashMap::default(), visiting),
                    None => self.satisfies_interface_bound(&act, b.as_str()),
                };
                if !ok {
                    return false;
                }
            }
        }
        true
    }

    /// Non-auto bounds on an impl generic (`unsafe impl<T: Clone + Send> ...`). Lenient:
    /// only nominal types and bounded generics are checked.
    fn satisfies_interface_bound(&self, ty: &HirType<'a, 'bump>, bound: &str) -> bool {
        let short = last_segment(bound);
        match &ty.kind {
            HirTypeKind::Struct { name, .. } | HirTypeKind::Enum { name, .. } => {
                self.context.struct_implements(name, bound)
                    || self.context.struct_implements(name, short.as_ref())
                    || self
                        .context
                        .known_type(short.as_ref())
                        .is_some_and(|id| self.context.struct_implements(name, id))
                    || self
                        .context
                        .get_struct_interfaces(name)
                        .is_some_and(|ifaces| {
                            ifaces
                                .iter()
                                .any(|iface| last_segment(iface.as_str()) == short)
                        })
            }
            HirTypeKind::Generic(n) => self
                .current_fn_bounds
                .get(n)
                .is_some_and(|bs| bs.iter().any(|b| last_segment(b) == short)),
            _ => true,
        }
    }

    fn generic_has_bound(&self, name: StrId, tr: AutoInterface) -> bool {
        self.current_fn_bounds.get(&name).is_some_and(|bounds| {
            bounds
                .iter()
                .any(|b| AutoInterface::from_interface_name(b) == Some(tr))
        })
    }

    /// `impl X by Send` must be `unsafe impl`, and `unsafe impl` is only for unsafe interfaces.
    pub fn check_unsafe_marker_impl(&mut self, target: &str, interface: &str, is_unsafe: bool) {
        let resolved_iface: Option<ir::hir::HirInterface<'_, '_>> = self
            .context
            .get_interface(interface)
            .or_else(|| {
                self.context
                    .known_type(interface)
                    .and_then(|id| self.context.get_interface(id.as_str()))
            })
            .or_else(|| {
                self.context
                    .interfaces
                    .values()
                    .find(|iface| iface.unmangled_name.as_str() == interface)
                    .copied()
            });

        let Some(iface_def) = resolved_iface else {
            // Interface not yet registered in `self.context`; defer or skip until all modules are registered.
            return;
        };

        let marker = iface_def.is_unsafe;
        let iface = iface_def.unmangled_name;
        match (marker, is_unsafe) {
            (true, false) => self.record(TypeErrorKind::Generic(format!(
                "implementing `{iface}` for `{target}` is unsafe: write `unsafe impl {target} by {iface}` or reconsider the implementation of this interface."
            ))),
            (false, true) => self.record(TypeErrorKind::Generic(format!(
                "`unsafe impl` is only allowed for unsafe interfaces: \
                 `{iface}` is safe to implement"
            ))),
            _ => {}
        }
    }

    /// Registers an `impl ... by Interface` (replaces the bare `add_struct_interface` call in
    /// `register_module`). `generics` are the impl's own generic params with their bound
    /// names; `target_args` are the impl target's type arguments.
    pub fn register_interface_impl(
        &mut self,
        target: &str,
        interface: &str,
        is_unsafe: bool,
        generics: Vec<(StrId, Vec<StrId>)>,
        target_args: &[HirType<'a, 'bump>],
    ) {
        self.check_unsafe_marker_impl(target, interface, is_unsafe);
        for a in target_args {
            self.record_type_occurrences(a);
        }

        self.context
            .add_struct_interface(target, interface.to_string());
        if let Some(auto) = AutoInterface::from_interface_name(interface) {
            self.context.add_conditional_impl(
                target,
                auto.name(),
                ImplCondition {
                    generics,
                    target_generic_args: target_args.to_vec(),
                },
            );
        }
    }

    pub fn check_closure_auto_bounds(
        &mut self,
        lambda: &HirExpr<'a, 'bump>,
        interfaces: &[AutoInterface],
    ) {
        let captures = self.infer_closure_captures(lambda);
        for cap in captures {
            for &tr in interfaces {
                for &need in required_for_capture(cap.mode, tr) {
                    if !self.implements_auto(&cap.ty, need) {
                        self.record(TypeErrorKind::Generic(format!(
                            "closure must be `{}`, but it captures `{}` {} and `{}` is not `{}`",
                            tr.name(),
                            cap.name,
                            capture_mode_text(cap.mode),
                            cap.ty,
                            need.name(),
                        )));
                    }
                }
            }
        }

        if let HirExpr::Lambda { body, span, .. } = lambda {
            if !interfaces.is_empty() {
                if let Some(uses) = self.closure_static_uses.get(&Self::stmt_key(body)).cloned() {
                    self.check_static_thread_bounds(&uses, *span);
                }
            }
        }
    }

    pub fn check_arg_auto_bounds(
        &mut self,
        arg: &HirExpr<'a, 'bump>,
        interfaces: &[AutoInterface],
    ) {
        if matches!(arg, HirExpr::Lambda { .. }) {
            self.check_closure_auto_bounds(arg, interfaces);
            return;
        }
        let ty = self.peek_type(arg);
        // A closure stored in a variable can't be re-analysed here.
        if matches!(ty.kind, HirTypeKind::Lambda { .. }) {
            return;
        }
        for &tr in interfaces {
            if !self.implements_auto(&ty, tr) {
                self.record(TypeErrorKind::Generic(format!(
                    "`{}` cannot be used here: it is not `{}`",
                    type_to_string(&ty, &self.context.string_pool),
                    tr.name()
                )));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_bare_qualified_and_mangled_auto_interface_names() {
        assert_eq!(
            AutoInterface::from_interface_name("Send"),
            Some(AutoInterface::Send)
        );
        assert_eq!(
            AutoInterface::from_interface_name("Sync"),
            Some(AutoInterface::Sync)
        );
        assert_eq!(
            AutoInterface::from_interface_name("traits::Send"),
            Some(AutoInterface::Send)
        );
        assert_eq!(
            AutoInterface::from_interface_name("_Z_zetaT4zeta4lang6traits4Send"),
            Some(AutoInterface::Send)
        );
        assert_eq!(
            AutoInterface::from_interface_name("_Z_zetaT4zeta4lang6traits4Sync"),
            Some(AutoInterface::Sync)
        );
        assert!(is_unsafe_marker_interface("_Z_zetaT4zeta4lang6traits4Send"));
        assert!(is_unsafe_marker_interface("_Z_zetaT4zeta4lang6traits4Sync"));
        assert!(!is_unsafe_marker_interface("_Z_zetaT4zeta5alloc9Allocator"));
        assert_eq!(
            last_segment("_Z_zetaT4zeta5alloc9Allocator").as_ref(),
            "Allocator"
        );
    }
}
