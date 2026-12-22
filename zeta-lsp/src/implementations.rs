use codex_dependency_graph::nodes::SymbolKind as GraphSymbolKind;
use ir::{
    ast::Stmt,
    graph_ids::{ItemKey, ItemRole, ModuleId},
    hir::StrId,
    span::SourceSpan,
};
use lsp_types::{GotoDefinitionParams, GotoDefinitionResponse, Location};
use sentinel_typechecker::type_checker::SymbolId;

use crate::{
    dispatch::{
        definition_location, find_ident_range_on_line, push_unique, resolve_visible_item,
        symbol_under_cursor,
    },
    state::ServerState,
    text_utils::{ident_at_column, line_at, span_to_range},
    urls::path_to_uri,
};

struct ImplSite<'a, 'bump> {
    span: SourceSpan<'a>,
    target_name: Option<StrId>,
    target_span: SourceSpan<'a>,
    iface: Option<(StrId, &'bump [StrId])>,
    methods: Vec<(StrId, SourceSpan<'a>)>,
}

fn collect_impl_sites<'a, 'bump>(stmts: &[Stmt<'a, 'bump>], out: &mut Vec<ImplSite<'a, 'bump>>) {
    for stmt in stmts {
        let (_, stmt) = stmt.peel();
        match stmt {
            Stmt::ImplDecl(i) => {
                let target_name = match i.target.kind {
                    ir::ast::TypeKind::Struct { name, .. } => Some(name),
                    _ => None,
                };
                let iface = i.interface.and_then(|t| match t.kind {
                    ir::ast::TypeKind::Struct { name, path, .. } => Some((name, path)),
                    _ => None,
                });
                let target_span = if i.target.span.line != 0 {
                    i.target.span
                } else {
                    i.span
                };
                let methods = i
                    .methods
                    .unwrap_or(&[])
                    .iter()
                    .map(|m| {
                        (
                            m.name,
                            if m.name_span.line != 0 {
                                m.name_span
                            } else {
                                m.span
                            },
                        )
                    })
                    .collect();
                out.push(ImplSite {
                    span: i.span,
                    target_name,
                    target_span,
                    iface,
                    methods,
                });
            }
            Stmt::Module(md) => collect_impl_sites(md.body, out),
            _ => {}
        }
    }
}

pub(crate) fn all_modules<'a, 'bump>(
    checker: &sentinel_typechecker::TypeChecker<'a, 'bump>,
) -> Vec<ModuleId> {
    checker
        .context()
        .dep_graph
        .borrow()
        .get_graph()
        .get_all_module_ids()
}

/// Which interface declaration does an `impl .. by Name` refer to?
fn resolve_interface_ref<'a, 'bump>(
    state: &ServerState<'a, 'bump>,
    ctx: &sentinel_typechecker::TypeContext<'a, 'bump>,
    from_module: ModuleId,
    name: StrId,
    path: &[StrId],
) -> Option<ItemKey> {
    if !path.is_empty() {
        let dep = state.compiler.dep_graph_ref().borrow();
        let g = dep.get_graph();
        if let Some(target) = g.resolve_module_path(path) {
            if let Some(key) = g
                .resolve_item_in_module(target, name, GraphSymbolKind::Interface)
                .into_iter()
                .next()
            {
                return Some(key);
            }
        }
    }
    if let Some(key) =
        resolve_visible_item(state, from_module, name).filter(|k| k.role == ItemRole::Interface)
    {
        return Some(key);
    }

    let mut owners = ctx
        .interfaces
        .iter()
        .filter(|(_, i)| i.unmangled_name == name)
        .filter_map(|(k, _)| ctx.interface_owner_module.get(k.as_str()).copied());
    let owner = owners.next()?;
    if owners.next().is_some() {
        return None;
    }
    let stmts = state.compiler.module_stmts(owner)?;
    let span = stmts.iter().find_map(|s| match s.peel().1 {
        Stmt::InterfaceDecl(d) if d.name == name => Some(d.span),
        _ => None,
    })?;
    state
        .compiler
        .dep_graph_ref()
        .borrow()
        .get_graph()
        .get_item_key_for_span(owner, span, Some(ItemRole::Interface))
}

/// Returns [`None`] if the symbol is not an interface (method) and [`Some`] if it is,
/// if it's a Some(vec![]) then that means it is an interface or an interface method but no implementations exist.
pub fn implementations_of<'a, 'bump>(
    state: &ServerState<'a, 'bump>,
    checker: &sentinel_typechecker::TypeChecker<'a, 'bump>,
    symbol: SymbolId,
) -> Option<Vec<Location>> {
    let ctx = checker.context();

    let (iface_key, method_name) = {
        let dep = state.compiler.dep_graph_ref().borrow();
        let g = dep.get_graph();
        match symbol {
            SymbolId::Item(item_key) if item_key.role == ItemRole::Interface => (item_key, None),
            SymbolId::Method(method_key) => {
                let parent = g.get_item_parent(method_key)?;
                if parent.role != ItemRole::Interface {
                    return None;
                }
                let facts = g.get_item_facts(method_key)?;
                (parent, Some(facts.key.name))
            }
            _ => return None,
        }
    };

    let mut locations = Vec::new();
    for m in all_modules(checker) {
        let Some(stmts) = state.compiler.module_stmts(m) else {
            continue;
        };
        let mut sites = Vec::new();
        collect_impl_sites(stmts, &mut sites);
        if sites.is_empty() {
            continue;
        }
        let Some(source) = state.compiler.source_text(m) else {
            continue;
        };
        let Some(path) = state.compiler.path_for_module(m) else {
            continue;
        };
        let Ok(uri) = path_to_uri(path) else { continue };

        for site in sites {
            let Some((iname, ipath)) = site.iface else {
                continue;
            };
            if resolve_interface_ref(state, ctx, m, iname, ipath) != Some(iface_key) {
                continue;
            }
            match method_name {
                None => {
                    let range = match site.target_name {
                        Some(n) => find_ident_range_on_line(
                            &source,
                            site.target_span.line,
                            n.as_str(),
                            site.target_span,
                        ),
                        None => span_to_range(
                            &source,
                            site.span.line,
                            site.span.column,
                            site.span.end_line,
                            site.span.end_column,
                        ),
                    };
                    push_unique(
                        &mut locations,
                        Location {
                            uri: uri.clone(),
                            range,
                        },
                    );
                }
                // an interface method: point at each implementing method of that name
                Some(name) => {
                    for (_, mspan) in site.methods.iter().filter(|(n, _)| *n == name) {
                        let range =
                            find_ident_range_on_line(&source, mspan.line, name.as_str(), *mspan);
                        push_unique(
                            &mut locations,
                            Location {
                                uri: uri.clone(),
                                range,
                            },
                        );
                    }
                }
            }
        }
    }
    Some(locations)
}

pub fn go_to_implementation<'a, 'bump>(
    state: &ServerState<'a, 'bump>,
    params: &GotoDefinitionParams,
) -> Option<GotoDefinitionResponse> {
    let uri = &params.text_document_position_params.text_document.uri;
    let position = params.text_document_position_params.position;

    let doc = state.documents.get(uri)?;
    let module_idx = state.compiler.module_idx_for_path(&doc.path)?;
    let source = state.compiler.source_text(module_idx)?;
    let word = ident_at_column(line_at(&source, position.line)?, position.character)?;

    let checker_rc = state.compiler.type_checker();
    let checker = checker_rc.borrow();
    let symbol = symbol_under_cursor(state, &checker, module_idx, &source, position, word)?;

    match implementations_of(state, &checker, symbol) {
        Some(locations) if locations.is_empty() => None,
        Some(locations) => Some(GotoDefinitionResponse::Array(locations)),
        // not an interface: the symbol is its own implementation
        None => definition_location(state, &checker, symbol, word)
            .map(|(_, l)| GotoDefinitionResponse::Scalar(l)),
    }
}
