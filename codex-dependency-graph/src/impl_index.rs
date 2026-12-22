use crate::{
    impl_head::{ImplHead, ImplSlot, ImplTable},
    lookup::{Lookup, Recorder, lookup_target},
    nodes::{DepGraphCompilation, ItemKey, ItemRole, ModuleEntry, ScanItemKey, ScanRefTarget},
};

pub fn build(graph: &DepGraphCompilation<'_, '_>) -> ImplTable {
    let mut table = ImplTable::default();
    for entry in graph.modules.iter().flatten() {
        add_module(&mut table, graph, entry);
    }
    table
}

fn add_module(
    table: &mut ImplTable,
    graph: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
) {
    for imp in &entry.decl.impls {
        let Ok(key) = entry.identities.item_key(imp.item) else {
            continue;
        };
        match &imp.head {
            ImplHead::Blanket => table.file_blanket(key),
            ImplHead::Builtin(head) => table.file(ImplSlot::Builtin(*head), key),
            ImplHead::Nominal(target) => {
                for ty in nominal_targets(graph, entry, imp.item, target) {
                    table.file(ImplSlot::Nominal(ty), key);
                }
            }
        }
    }
}

fn nominal_targets(
    graph: &DepGraphCompilation<'_, '_>,
    entry: &ModuleEntry<'_, '_>,
    from: ScanItemKey,
    target: &ScanRefTarget,
) -> Vec<ItemKey> {
    let Ok(what) = entry.identities.target(target) else {
        return Vec::new();
    };
    let mut probes = Recorder::default();
    match lookup_target(graph, entry, Some(from), &what, &mut probes) {
        Lookup::Hits(hits) => hits
            .into_iter()
            .filter(|key| key.role == ItemRole::Type)
            .collect(),
        Lookup::AmbiguousOwner => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use ir::{
        ast::{Param, Stmt, StructDecl, Type, TypeKind},
        hir::Visibility,
        ir_hasher::HashMap,
    };

    use crate::{
        graph_resolver::{
            ItemDeclKind,
            tests::{leak, leak_slice, pool, s, sp, ty},
        },
        graph_type::GraphPrimitive,
        graph_view::{GraphView, LazyAst},
        impl_head::{HeadKey, ImplHead, ImplSlot},
        nodes::{
            DepGraphCompilation, ImplFacts, ItemFacts, ItemId, ItemIdx, ItemKey, ItemRole,
            ModuleEntry, ModuleFacts, ModuleId, ModuleIdentityMap, ResolvedModule, ScanItemKey,
            ScanKey, ScanRefTarget, SymbolKind, SymbolName, TypeDeclKind,
        },
        program::ProgramAccess,
    };

    struct ImplIds {
        show: ItemKey,
        show_sig: ItemKey,
        inherent: ItemKey,
        get_sig: ItemKey,
        get_body: ItemKey,
        prim_impl: ItemKey,
        blanket: ItemKey,
    }

    pub struct Fixture {
        graph: DepGraphCompilation<'static, 'static>,
        stmts: &'static [Stmt<'static, 'static>],
        wrap: ItemKey,
        holder: ItemKey,
    }

    pub fn fixture() -> Fixture {
        let module = ModuleId(0);
        let field = |name: &str, t: Type<'static, 'static>| {
            Param::Normal(leak(ir::ast::NormalParam {
                is_mut: false,
                name: s(name),
                type_annotation: t,
                visibility: Visibility::Public,
                span: sp(0),
                manual: false,
                default_value: None,
                multi_place: None,
            }))
        };
        let wrap_decl = leak(StructDecl {
            visibility: Visibility::Public,
            name: s("Wrap"),
            generics: Some(leak_slice(vec![ir::ast::Generic {
                type_name: s("T"),
                span: sp(0),
                is_const: false,
                is_static: false,
                constraints: &[],
                default_type: None,
                min_provenance: None,
            }])),
            params: Some(leak_slice(vec![field(
                "value",
                ty(
                    TypeKind::Struct {
                        name: s("T"),
                        path: &[],
                        generics: &[],
                    },
                    1,
                ),
            )])),
            name_span: sp(1),
            span: sp(1),
        });
        let holder_decl = leak(StructDecl {
            visibility: Visibility::Public,
            name: s("Holder"),
            generics: None,
            params: Some(leak_slice(vec![field(
                "w",
                ty(
                    TypeKind::Struct {
                        name: s("Wrap"),
                        path: &[],
                        generics: leak_slice(vec![ty(TypeKind::I32, 2)]),
                    },
                    2,
                ),
            )])),
            name_span: sp(2),
            span: sp(2),
        });
        let stmts = leak_slice(vec![
            Stmt::StructDecl(wrap_decl),
            Stmt::StructDecl(holder_decl),
        ]);

        let scan = |i: usize| ScanItemKey {
            item: ItemIdx(i),
            role: ItemRole::Type,
        };
        let (wrap, holder) = (
            ItemKey {
                module,
                item: ItemId(40),
                role: ItemRole::Type,
            },
            ItemKey {
                module,
                item: ItemId(7),
                role: ItemRole::Type,
            },
        );
        let mut decls = HashMap::default();
        decls.insert(wrap.item, (s("Wrap"), 0, ItemRole::Type));
        decls.insert(holder.item, (s("Holder"), 0, ItemRole::Type));
        let mut items = HashMap::default();
        items.insert(scan(0), wrap.item);
        items.insert(scan(1), holder.item);
        let identities = ModuleIdentityMap {
            module,
            items,
            decls,
        };
        let facts = ModuleFacts {
            path: PathBuf::from("src/a.zeta"),
            items: vec![
                ItemFacts {
                    key: ScanKey {
                        name: s("Wrap"),
                        item_key: scan(0),
                        ordinal: 0,
                    },
                    parent: None,
                    decl_kind: ItemDeclKind::TypeAlias(TypeDeclKind::Struct),
                    span: sp(1),
                    ..Default::default()
                },
                ItemFacts {
                    key: ScanKey {
                        name: s("Holder"),
                        item_key: scan(1),
                        ordinal: 0,
                    },
                    parent: None,
                    decl_kind: ItemDeclKind::TypeAlias(TypeDeclKind::Struct),
                    span: sp(2),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut resolved = ResolvedModule::default();
        for (name, key) in [("Wrap", wrap), ("Holder", holder)] {
            resolved.symbols.items.insert(
                SymbolName {
                    name: s(name),
                    kind: SymbolKind::Type,
                },
                vec![key],
            );
        }
        let entry = ModuleEntry {
            id: module,
            decl: Arc::new(facts),
            resolved,
            identities,
            ..Default::default()
        };
        Fixture {
            graph: DepGraphCompilation {
                modules: vec![Some(Arc::new(entry))],
                ..Default::default()
            },
            stmts,
            wrap,
            holder,
        }
    }

    fn with_impls() -> (Fixture, ImplIds) {
        let mut f = fixture();
        let module = ModuleId(0);
        let scan = |i: usize, role| ScanItemKey {
            item: ItemIdx(i),
            role,
        };
        let key = |id: u32, role| ItemKey {
            module,
            item: ItemId(id),
            role,
        };

        let rows = [
            (2, 50, ItemRole::Impl, "impl Wrap", None),
            (
                3,
                51,
                ItemRole::FuncSig,
                "get",
                Some(scan(2, ItemRole::Impl)),
            ),
            (
                4,
                52,
                ItemRole::FuncBody,
                "get",
                Some(scan(2, ItemRole::Impl)),
            ),
            (5, 53, ItemRole::Impl, "impl Show for i32", None),
            (6, 54, ItemRole::Impl, "impl Describe for T", None),
            (7, 55, ItemRole::Interface, "Show", None),
            (
                8,
                56,
                ItemRole::FuncSig,
                "show",
                Some(scan(7, ItemRole::Interface)),
            ),
        ];
        let ids = ImplIds {
            show: key(55, ItemRole::Interface),
            show_sig: key(56, ItemRole::FuncSig),
            inherent: key(50, ItemRole::Impl),
            get_sig: key(51, ItemRole::FuncSig),
            get_body: key(52, ItemRole::FuncBody),
            prim_impl: key(53, ItemRole::Impl),
            blanket: key(54, ItemRole::Impl),
        };

        let entry = Arc::get_mut(f.graph.modules[0].as_mut().unwrap()).unwrap();
        for (i, id, role, name, _) in &rows {
            entry.identities.items.insert(scan(*i, *role), ItemId(*id));
            entry
                .identities
                .decls
                .insert(ItemId(*id), (s(name), 0, *role));
        }
        let decl = Arc::get_mut(&mut entry.decl).unwrap();
        for (i, _, role, name, parent) in &rows {
            decl.items.push(ItemFacts {
                key: ScanKey {
                    name: s(name),
                    item_key: scan(*i, *role),
                    ordinal: 0,
                },
                parent: *parent,
                span: sp(20 + *i),
                ..Default::default()
            });
        }
        let iface = |name: &str| {
            Some(ScanRefTarget::Name {
                name: s(name),
                kind: SymbolKind::Interface,
            })
        };
        decl.impls.push(ImplFacts {
            item: scan(2, ItemRole::Impl),
            head: ImplHead::Nominal(ScanRefTarget::Name {
                name: s("Wrap"),
                kind: SymbolKind::Type,
            }),
            interface_type: None,
            methods: vec![scan(3, ItemRole::FuncSig)],
            span: sp(22),
        });
        decl.impls.push(ImplFacts {
            item: scan(5, ItemRole::Impl),
            head: ImplHead::Builtin(HeadKey::Prim(GraphPrimitive::I32)),
            interface_type: iface("Show"),
            methods: vec![],
            span: sp(25),
        });
        decl.impls.push(ImplFacts {
            item: scan(6, ItemRole::Impl),
            head: ImplHead::Blanket,
            interface_type: iface("Describe"),
            methods: vec![],
            span: sp(26),
        });
        (f, ids)
    }

    #[test]
    fn program_access_answers_from_the_impl_index() {
        let (f, ids) = with_impls();
        let view = GraphView::new(&f.graph, LazyAst::new(|_| Some(f.stmts)), pool());

        assert_eq!(
            view.find_impls_in(ImplSlot::Nominal(f.wrap)),
            vec![ids.inherent]
        );
        assert_eq!(
            view.find_impls_in(ImplSlot::Builtin(HeadKey::Prim(GraphPrimitive::I32))),
            vec![ids.prim_impl]
        );
        assert!(
            view.find_impls_in(ImplSlot::Builtin(HeadKey::Slice))
                .is_empty()
        );
        assert!(view.find_impls_in(ImplSlot::Nominal(f.holder)).is_empty());
        assert_eq!(view.blanket_impls(), vec![ids.blanket]);

        assert_eq!(view.find_methods(ids.inherent), vec![ids.get_sig]);
        assert_eq!(view.find_methods(ids.show), vec![ids.show_sig]);
        assert!(view.find_methods(f.wrap).is_empty());

        assert_eq!(view.find_func_body_of(ids.get_sig), Some(ids.get_body));
        assert_eq!(
            view.find_func_body_of(ids.show_sig),
            None,
            "an interface method has no body"
        );
        assert_eq!(
            view.find_func_body_of(f.holder),
            None,
            "only signatures have bodies"
        );
    }
}
