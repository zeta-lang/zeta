use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use std::time::{Duration, Instant};

use codex_dependency_graph::ItemRole;
use codex_dependency_graph::analysis::{
    analyze, analyze_reachable, entry_points, prefill, report_inferred_calls,
};
use codex_dependency_graph::diag_store::DiagStore;
use codex_dependency_graph::file_loader::FileLoader;
use codex_dependency_graph::graph_env::{BodyEntry, Session};
use codex_dependency_graph::graph_resolver::{DeclAst, GraphAccess, ItemDeclKind};
use codex_dependency_graph::graph_type::GraphTypeInterner;
use codex_dependency_graph::graph_view::{AstProvider, GraphView};
use codex_dependency_graph::incremental::{ChangeSet, CommitReport, GraphDb};
use codex_dependency_graph::load_support::{ImportResolver, SourceArena};
use codex_dependency_graph::nodes::{
    CanonicalPath, DepScope, EdgeKind, ModuleFacts, ReportedCall, TypeDeclKind, UnitDecl, UnitDep,
};
use codex_dependency_graph::program::{LangDiag, LangItems, Names};
use codex_dependency_graph::project_scanner::{LexedFile, ParsedModule, lex_all, walk_imports};
use codex_dependency_graph::report::{Printer, RenderedDiag};
use codex_dependency_graph::scope::FunctionScope;
use codex_dependency_graph::stamps::FunctionStamp;
use codex_dependency_graph::walk_state::WalkState;
use engraver_assembly_emit::backend::Backend;
use engraver_assembly_emit::cranelift::cranelift_backend::CraneliftBackend;
use ir::analysis_context::CopyAnalysisCtx;
use ir::ast::Stmt;
use ir::attributes::KnownKind;
use ir::auto_imports::AutoImportRegistry;
use ir::errors::reporter::ErrorReporter;
use ir::errors::type_error::{TypeError, TypeErrorKind};
use ir::graph_ids::{ItemKey, ModuleId};
use ir::hir::{Hir, HirEnum, HirModule, HirStruct, StrId};
use ir::ir_hasher::{FxHashMap, HashMap, HashSet};
use ir::registry::global_registry::GlobalRegistry;
use ir::span::SourceSpan;
use scribe_hir_lowerer::hir_lowerer::HirLowerer;
use scribe_hir_lowerer::hir_lowerer::context::FxHashSet;
use scribe_hir_lowerer::hir_lowerer::dce::{DceConfig, DeadCodeEliminator};
use scribe_hir_lowerer::hir_lowerer::lambda_hoisting::LambdaHoister;
use scribe_hir_lowerer::hir_lowerer::monomorphization::Monomorphizer;
use scribe_hir_lowerer::hir_lowerer::name_table::{AdtName, NameTable};
use scribe_parser::when_eval::CompileConfig;
use sentinel_typechecker::TypeChecker;
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::string_pool::StringPool;
use zetaruntime::target::spec::Target;

pub mod build_cache;
pub mod build_gc;
mod codegen_units;
pub mod file_handling;
pub mod function_cache;
pub mod link;
pub mod main_structs;

use crate::build_cache::CheckedModule;
use crate::function_cache::{FunctionCache, Record, Saved};
use crate::main_structs::CompilerError as BuildError;

struct MapAst<'m, 'a>(&'m HashMap<ModuleId, &'a [Stmt<'a, 'a>]>);

impl<'a> AstProvider<'a> for MapAst<'_, 'a> {
    fn find_stmts(&self, module: ModuleId) -> Option<&'a [Stmt<'a, 'a>]> {
        self.0.get(&module).copied()
    }
}

struct StampIndex {
    hash_by_id: HashMap<String, u64>,
    body_of: HashMap<String, ItemKey>,
    id_of: HashMap<ItemKey, (String, u64)>,
}

impl StampIndex {
    fn new(stamps: &[FunctionStamp<'_>]) -> Self {
        let mut ix = Self {
            hash_by_id: HashMap::default(),
            body_of: HashMap::default(),
            id_of: HashMap::default(),
        };
        for s in stamps {
            ix.hash_by_id.insert(s.id.clone(), s.hash);
            if let Some(&b) = s.keys.iter().find(|k| k.role == ItemRole::FuncBody) {
                ix.body_of.insert(s.id.clone(), b);
            }
            for &k in &s.keys {
                ix.id_of.insert(k, (s.id.clone(), s.hash));
            }
        }
        ix
    }
}

#[derive(Default)]
pub struct CompilerTimings {
    import_scan: Duration,
    frontend: Duration,
    analysis: Duration,
    typecheck_borrowck: Duration,
    monomorphization: Duration,
    codegen: Duration,
    linking: Duration,
    pub total_general: Duration,
}

impl CompilerTimings {
    pub fn report_check(&self) {
        let stages: [(&str, Duration); 4] = [
            ("Import scan", self.import_scan),
            ("Frontend", self.frontend),
            ("Graph analysis", self.analysis),
            ("Type & borrow checking", self.typecheck_borrowck),
        ];
        let total = self.shared_total();
        Self::display_report(&stages, total, self.total_general);
    }

    pub fn report_with_linking(&self) {
        let stages: [(&str, Duration); 7] = [
            ("Import scan", self.import_scan),
            ("Frontend", self.frontend),
            ("Graph analysis", self.analysis),
            ("Type & borrow checking", self.typecheck_borrowck),
            ("Monomorphization", self.monomorphization),
            ("Codegen", self.codegen),
            ("Linking", self.linking),
        ];

        let total = self.shared_total() + self.monomorphization + self.codegen + self.linking;

        Self::display_report(&stages, total, self.total_general);
    }

    pub fn report(&self) {
        let stages: [(&str, Duration); 6] = [
            ("Import scan", self.import_scan),
            ("Frontend", self.frontend),
            ("Graph analysis", self.analysis),
            ("Type & borrow checking", self.typecheck_borrowck),
            ("Monomorphization", self.monomorphization),
            ("Codegen", self.codegen),
        ];

        let total = self.shared_total() + self.monomorphization + self.codegen;

        Self::display_report(&stages, total, self.total_general);
    }

    fn shared_total(&self) -> Duration {
        self.import_scan + self.frontend + self.analysis + self.typecheck_borrowck
    }

    fn display_report(stages: &[(&str, Duration)], total: Duration, total_general: Duration) {
        let total_secs = total.as_secs_f64();
        let total_general_secs = total_general.as_secs_f64();

        let rows: Vec<String> = stages
            .iter()
            .map(|(name, elapsed)| {
                let ms = elapsed.as_secs_f64() * 1_000.0;
                let percentage = if total_secs > 0.0 {
                    elapsed.as_secs_f64() / total_secs * 100.0
                } else {
                    0.0
                };

                format!("{name:<28} {ms:>10.3} ms  {percentage:>5.1}%")
            })
            .collect();

        let total_row = format!("{:<28} {:>10.3} ms", "Total measured", total_secs * 1_000.0);
        let total_general_row = format!(
            "{:<28} {:>10.3} ms",
            "Total in general",
            total_general_secs * 1_000.0
        );

        let title = "Zeta Compiler Timings";
        let content_width = rows
            .iter()
            .map(String::len)
            .chain([total_row.len(), title.len()])
            .max()
            .unwrap_or(0)
            + 4;

        let border = "─".repeat(content_width);

        eprintln!();
        eprintln!("┌{border}┐");
        eprintln!("│{:^content_width$}│", title);
        eprintln!("├{border}┤");

        for row in &rows {
            eprintln!("│  {row:<width$}  │", width = content_width - 4);
        }

        eprintln!("├{border}┤");
        eprintln!("│  {total_row:<width$}  │", width = content_width - 4);
        eprintln!(
            "│  {total_general_row:<width$}  │",
            width = content_width - 4
        );
        eprintln!("└{border}┘");
        eprintln!();
    }
}

struct FunctionPlan<'a> {
    scope: FunctionScope,
    stamps: Vec<FunctionStamp<'a>>,
    files: Vec<u64>,
    reused: Vec<Option<Record>>,
    found: Vec<Option<Vec<TypeError<'a>>>>,
    by_key: HashMap<ItemKey, usize>,
}

impl<'a> FunctionPlan<'a> {
    fn replay(&self, module: ModuleId, reporter: &mut ErrorReporter<'a>) {
        for (stamp, old) in self.stamps.iter().zip(&self.reused) {
            let Some(old) = old.as_ref().filter(|_| stamp.module == module) else {
                continue;
            };
            for saved in &old.errors {
                reporter.add_type_error(TypeError {
                    kind: TypeErrorKind::Generic(saved.message.clone()),
                    span: SourceSpan {
                        file_name: stamp.span.file_name,
                        line: saved.line,
                        column: saved.column,
                        end_line: saved.end_line,
                        end_column: saved.end_column,
                    },
                });
            }
        }
    }
}

fn save_error(error: &TypeError<'_>, file_name: &str) -> Option<Saved> {
    let TypeErrorKind::Generic(message) = &error.kind else {
        return None;
    };
    (error.span.file_name == file_name).then(|| Saved {
        line: error.span.line,
        column: error.span.column,
        end_line: error.span.end_line,
        end_column: error.span.end_column,
        message: message.clone(),
    })
}

struct OverlayLoader<'a, L: FileLoader + ?Sized> {
    target: PathBuf,
    source: String,
    fallback: &'a L,
}

impl<L: FileLoader + ?Sized> FileLoader for OverlayLoader<'_, L> {
    fn load_file(&self, path: &Path) -> std::io::Result<String> {
        if path == self.target {
            Ok(self.source.clone())
        } else {
            self.fallback.load_file(path)
        }
    }
}

#[derive(Clone, Copy)]
pub enum ReachableStatus {
    Reachable,
    Unreachable,
}

struct Staged<'a, 'bump> {
    path: CanonicalPath,
    stmts: Vec<Stmt<'a, 'bump>>,
    is_stdlib: bool,
}

pub struct Compiler<'a, 'bump> {
    pool: Arc<StringPool>,
    registry: GlobalRegistry<'a, 'bump>,
    auto_imports: Rc<RefCell<AutoImportRegistry>>,

    dep_graph: &'a RefCell<GraphDb<'a, 'bump>>,
    type_checker: Rc<RefCell<TypeChecker<'a, 'bump>>>,
    cpy_ctx: Rc<RefCell<CopyAnalysisCtx<'a, 'bump>>>,

    stdlib_module_ids: HashSet<ModuleId>,
    module_paths: HashMap<ModuleId, PathBuf>,
    module_stmts: HashMap<ModuleId, &'a [Stmt<'a, 'a>]>,
    pre_mono_hir_modules: HashMap<ModuleId, HirModule<'a, 'bump>>,
    post_mono_hir_modules: HashMap<ModuleId, HirModule<'a, 'bump>>,
    loaded_sources: HashMap<String, String>,
    lowerer_bump: &'bump GrowableAtomicBump<'bump>,
    parsed_ahead: HashMap<CanonicalPath, ParsedModule<'a, 'bump>>,
    source_roots: Vec<PathBuf>,
    env_structs: FxHashMap<StrId, StrId>,
    pending_mono: Vec<ModuleId>,
    deferred_lowerers: Vec<HirLowerer<'a, 'bump>>,
    deferred_lowerer_slot: FxHashMap<ModuleId, usize>,
    dce_enabled: bool,
    std_unit_name: StrId,
    main_unit_name: StrId,
    function_cache: Option<FunctionCache>,
    reuse_checks: bool,
    graph_results: HashMap<String, (u64, bool)>,
    reused_functions: usize,
    function_scope: Option<FunctionScope>,
    checked: HashSet<ModuleId>,
    graph_diags:
        DiagStore<ModuleId, ItemKey, (RenderedDiag, TypeError<'a>), Option<SourceSpan<'a>>>,
    check_diags: DiagStore<ModuleId, ItemKey, TypeError<'a>, SourceSpan<'a>>,

    inferred_by_decl: HashMap<usize, Arc<BodyEntry<'a, 'bump>>>,
    stamp_hashes: HashMap<String, u64>,
    names: Arc<NameTable>,
    func_names: Rc<RefCell<FxHashMap<ItemKey, StrId>>>,
    decl_sigs: Rc<RefCell<FxHashMap<usize, ItemKey>>>,
    sources: SourceArena<'a>,
    staged: Vec<Staged<'a, 'bump>>,
    staged_facts: Vec<ModuleFacts<'a, 'bump>>,
    staged_reporter: ErrorReporter<'a>,

    pub timings: CompilerTimings,
    reachable_only: bool,

    lexed: HashMap<CanonicalPath, LexedFile<'a, 'bump>>,
    config: Arc<CompileConfig>,
}

impl<'a, 'bump> Compiler<'a, 'bump>
where
    'bump: 'a,
    'a: 'bump,
{
    pub fn new_graph_db() -> GraphDb<'a, 'bump> {
        GraphDb::new(UnitDecl {
            name: StrId::from_static("main"),
            roots: Vec::new(),
            deps: Vec::new(),
            origin: Arc::from("default"),
            mangle_prefix: None,
        })
    }

    pub fn new(
        bump: &'bump GrowableAtomicBump<'bump>,
        dep_graph: &'a RefCell<GraphDb<'a, 'bump>>,
    ) -> Result<Self, BuildError<'a>> {
        let pool = Arc::new(StringPool::new().map_err(|_| BuildError::FailedToAllocateStringPool)?);
        let registry = GlobalRegistry::new();

        let auto_imports = Rc::new(RefCell::new(AutoImportRegistry::new()));

        let cpy_ctx = Rc::new(RefCell::new(CopyAnalysisCtx::new(&[], registry.clone())));
        let type_checker = Rc::new(RefCell::new(TypeChecker::new(
            dep_graph,
            bump,
            cpy_ctx.clone(),
            pool.clone(),
            auto_imports.clone(),
            registry.known.clone(),
        )));

        let std_unit_name = StrId(pool.intern("std"));
        let main_unit_name = StrId(pool.intern("main"));

        Ok(Self {
            pool,
            registry,
            auto_imports,
            dep_graph,
            type_checker,
            cpy_ctx,
            lowerer_bump: bump,
            parsed_ahead: HashMap::default(),
            stdlib_module_ids: HashSet::default(),
            module_paths: HashMap::default(),
            module_stmts: HashMap::default(),
            pre_mono_hir_modules: HashMap::default(),
            post_mono_hir_modules: HashMap::default(),
            loaded_sources: HashMap::default(),
            source_roots: Vec::default(),
            env_structs: FxHashMap::default(),
            pending_mono: Vec::new(),
            deferred_lowerers: Vec::new(),
            deferred_lowerer_slot: FxHashMap::default(),
            dce_enabled: true,
            timings: CompilerTimings::default(),
            std_unit_name,
            main_unit_name,
            function_cache: None,
            reuse_checks: false,
            graph_results: Default::default(),
            reused_functions: 0,
            function_scope: None,
            checked: HashSet::default(),
            graph_diags: DiagStore::default(),
            check_diags: DiagStore::default(),
            inferred_by_decl: HashMap::default(),
            names: Arc::new(NameTable::new()),
            stamp_hashes: HashMap::default(),
            func_names: Rc::default(),
            decl_sigs: Rc::default(),
            sources: SourceArena::default(),
            staged: Vec::new(),
            staged_facts: Vec::new(),
            staged_reporter: ErrorReporter::new(),
            reachable_only: false,
            lexed: HashMap::default(),
            config: Arc::default(),
        })
    }

    fn index_decls<G: GraphAccess<'a>>(&self, view: &G, functions: &[ItemKey]) {
        let mut m = self.decl_sigs.borrow_mut();
        for &sig in functions.iter().filter(|k| k.role == ItemRole::FuncSig) {
            if let Some(DeclAst::Func(f)) = view.find_declaration(sig) {
                m.insert(f as *const _ as usize, sig);
            }
        }
    }

    pub fn report_check_timings(&self) {
        self.timings.report_check();
    }

    pub fn set_dead_code_elimination(&mut self, enabled: bool) {
        self.dce_enabled = enabled;
    }

    pub fn dep_graph(&self) -> &'a RefCell<GraphDb<'a, 'bump>> {
        self.dep_graph
    }

    pub fn module_idx_for_path(&self, path: &Path) -> Option<ModuleId> {
        let canon = self.canonical_path(path);
        self.dep_graph
            .borrow()
            .get_graph()
            .get_module_by_path(&canon)
    }

    pub fn type_checker(&self) -> Rc<RefCell<TypeChecker<'a, 'bump>>> {
        self.type_checker.clone()
    }

    pub fn dep_graph_ref(&self) -> &'a RefCell<GraphDb<'a, 'bump>> {
        self.dep_graph
    }

    pub fn path_for_module(&self, module_id: ModuleId) -> Option<&Path> {
        self.module_paths.get(&module_id).map(PathBuf::as_path)
    }

    pub fn module_stmts(&self, module_id: ModuleId) -> Option<&'a [Stmt<'a, 'a>]> {
        self.module_stmts.get(&module_id).copied()
    }

    pub fn source_text(&self, module_id: ModuleId) -> Option<String> {
        let path = self.path_for_module(module_id)?;
        let key = path.to_string_lossy();

        self.loaded_sources.get(key.as_ref()).cloned()
    }

    fn configure_unit_root(&self, dir: &Path, is_stdlib: bool) {
        let canon_dir =
            CanonicalPath::new(std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));
        let mut db = self.dep_graph.borrow_mut();
        if is_stdlib {
            db.ensure_unit(UnitDecl {
                name: self.std_unit_name,
                roots: vec![canon_dir],
                deps: Vec::new(),
                origin: Arc::from(format!("stdlib:{}", dir.display())),
                mangle_prefix: None,
            });
            db.add_unit_dep(
                self.main_unit_name,
                UnitDep {
                    unit: self.std_unit_name,
                    scope: DepScope::Implicit,
                },
            );
        } else {
            db.ensure_unit(UnitDecl {
                name: self.main_unit_name,
                roots: vec![canon_dir],
                deps: Vec::new(),
                origin: Arc::from(format!("path:{}", dir.display())),
                mangle_prefix: None,
            });
        }
    }

    fn collect_lang_items(
        &self,
        _view: &GraphView<'_, 'a, 'bump, MapAst<'_, 'a>>,
    ) -> (LangItems, Vec<LangDiag<'a>>) {
        let graph = self.dep_graph.borrow().get_snapshot();
        let mut declared: Vec<(StrId, ir::graph_ids::ItemKey, SourceSpan<'a>)> = Vec::new();
        for entry in graph.modules.iter().flatten() {
            for f in &entry.decl.items {
                if let Some(name) = f.lang
                    && let Ok(key) = entry.identities.declaration_key(f.key)
                {
                    declared.push((name, key, f.span));
                }
            }
        }
        LangItems::collect(declared)
    }

    pub fn set_function_cache(&mut self, cache: FunctionCache) {
        self.function_cache = Some(cache);
        self.reuse_checks = true;
    }

    pub fn set_analysis_cache(&mut self, cache: FunctionCache) {
        self.function_cache = Some(cache);
        self.reuse_checks = false;
    }

    pub fn take_function_cache(&mut self) -> Option<FunctionCache> {
        self.function_cache.take()
    }

    pub fn get_reused_functions(&self) -> usize {
        self.reused_functions
    }

    pub fn set_reachable_only(&mut self, enabled: bool) {
        self.reachable_only = enabled;
    }

    pub fn find_checked_modules(&self) -> Vec<CheckedModule> {
        let graph = self.dep_graph.borrow().get_snapshot();
        graph
            .modules
            .iter()
            .flatten()
            .map(|entry| CheckedModule {
                path: entry.decl.path.clone(),
                global: !entry.decl.impls.is_empty()
                    || entry.decl.items.iter().any(|item| item.lang.is_some()),
            })
            .collect()
    }

    fn run_graph_analysis(
        &mut self,
        reporter: &mut ErrorReporter<'a>,
        only_modules: Option<&HashSet<ModuleId>>,
        batch_only: bool,
    ) -> bool {
        let graph = self.dep_graph.borrow().get_snapshot();
        let view = GraphView::new(&graph, MapAst(&self.module_stmts), &self.pool);
        let interner = GraphTypeInterner::new(self.lowerer_bump, self.pool.clone());
        let (lang, lang_diags) = self.collect_lang_items(&view);
        let sess = Session::new(
            &view,
            &interner,
            Names::new(&self.pool),
            lang,
            StrId(self.pool.intern("This")),
        );
        let functions = view.functions();
        self.index_decls(&view, &functions);
        let mut roots = entry_points(&view, &functions, StrId(self.pool.intern("main")));
        let demand = self.reachable_only && !roots.is_empty();
        let (stamps, idx, clean) = {
            let graph = self.dep_graph.borrow().get_snapshot();
            match (&self.function_cache, only_modules) {
                (Some(cache), Some(batch)) => {
                    let all: HashSet<ModuleId> =
                        graph.modules.iter().flatten().map(|e| e.id).collect();
                    let all_stamps = graph.function_stamps(&all);
                    let idx = StampIndex::new(&all_stamps);
                    let stamps: Vec<_> = all_stamps
                        .into_iter()
                        .filter(|s| batch.contains(&s.module))
                        .collect();

                    let mut clean: HashSet<ItemKey> = HashSet::default();
                    let mut replay = Vec::new();
                    for s in &stamps {
                        let now = |c: &str| idx.hash_by_id.get(c).copied();
                        if s.always
                            || !cache.graph_clean(&s.id, s.hash)
                            || cache.is_callee_stale(&s.id, s.hash, &now)
                        {
                            continue;
                        }
                        clean.extend(s.keys.iter().copied());
                        let (Some(&body), Some(edges)) = (
                            idx.body_of.get(&s.id),
                            cache.get_recorded_calls_of(&s.id, s.hash),
                        ) else {
                            continue;
                        };
                        let calls: Vec<ReportedCall<'a>> = edges
                            .iter()
                            .filter_map(|(c, _)| idx.body_of.get(c))
                            .map(|&target| ReportedCall {
                                target,
                                kind: EdgeKind::Call,
                                span: s.span,
                            })
                            .collect();
                        replay.push((body, calls));
                    }
                    if !replay.is_empty() {
                        self.dep_graph.borrow_mut().report_calls(replay);
                    }
                    (stamps, Some(idx), clean)
                }
                _ => (Vec::new(), None, HashSet::default()),
            }
        };
        if let Some(ix) = &idx {
            self.stamp_hashes = ix.hash_by_id.clone();
        }
        let graph = self.dep_graph.borrow().get_snapshot();
        let eager: Vec<_> = functions
            .iter()
            .copied()
            .filter(|f| !clean.contains(f))
            .filter(|f| !batch_only || only_modules.is_none_or(|batch| batch.contains(&f.module)))
            .filter(|&f| {
                self.function_scope
                    .as_ref()
                    .is_none_or(|s| s.report.contains(&f))
            })
            .collect();
        let reachable = self
            .dep_graph
            .borrow()
            .compute_scope_of(roots.iter().copied().collect());

        let walk_tool = crate::build_cache::tool_id();
        let walk = self
            .function_cache
            .as_ref()
            .filter(|_| !roots.is_empty())
            .map(|cache| {
                let dir = cache.get_cache_dir().to_path_buf();
                let previous = WalkState::load(&dir, walk_tool);
                let state = WalkState::of(&graph, &sess, &interner, previous.as_ref(), &|k| {
                    reachable.needed.contains(k)
                });
                let same = previous.is_some_and(|p| state.is_same_walk(&p));
                (dir, state, same)
            });
        if walk.as_ref().is_some_and(|(_, _, same)| *same) {
            roots.clear();
        }
        let walk_same = walk.as_ref().is_some_and(|(_, _, same)| *same);
        if walk_same {
            roots.clear();
        }
        let ahead: Vec<_> = functions
            .iter()
            .copied()
            .filter(|f| !walk_same && reachable.needed.contains(f))
            .collect();

        prefill(&sess, &ahead);

        let analysis = if demand {
            analyze_reachable(&sess, &eager, &roots, |f| reachable.needed.contains(f))
        } else {
            analyze(&sess, &eager, &roots)
        }
        .with_lang_diags(lang_diags);

        if let (Some(cache), Some(ix)) = (&mut self.function_cache, &idx) {
            for (sig, entry) in &analysis.bodies {
                let Some((body, calls)) =
                    codex_dependency_graph::analysis::derive_calls(&graph, *sig, entry)
                else {
                    continue;
                };
                let Some((id, hash)) = ix.id_of.get(&body) else {
                    continue;
                };
                let edges: Vec<(String, u64)> = calls
                    .iter()
                    .filter_map(|c| ix.id_of.get(&c.target).cloned())
                    .collect();
                cache.record_calls(id.clone(), *hash, edges);
            }
        }

        for (sig, body) in &analysis.bodies {
            if let Some(DeclAst::Func(f)) = view.find_declaration(*sig) {
                self.inferred_by_decl
                    .insert(f as *const _ as usize, body.clone());
            }
        }
        {
            let mut db = self.dep_graph.borrow_mut();
            report_inferred_calls(&mut db, &analysis.bodies);
        }

        let mut names = NameTable::default();
        for entry in graph.modules.iter().flatten() {
            for key in entry.identities.owned_keys() {
                let Some(info) = view.find_item(key) else {
                    continue;
                };
                match key.role {
                    ItemRole::Type => {
                        if let ItemDeclKind::TypeAlias(
                            kind @ (TypeDeclKind::Struct | TypeDeclKind::Enum),
                        ) = info.decl_kind
                        {
                            names.adts.insert(
                                key,
                                AdtName {
                                    mangled: graph
                                        .mangle_type_name_id(entry.id, info.name, &self.pool),
                                    unmangled: info.name,
                                    is_enum: kind == TypeDeclKind::Enum,
                                },
                            );
                            names.generics.insert(key, sess.compute_generic_names(key));
                        }
                    }
                    ItemRole::Interface => {
                        let builtin = self
                            .registry
                            .known
                            .read()
                            .unwrap()
                            .contains_key(&(KnownKind::Type, info.name));
                        let mangled = if builtin {
                            info.name
                        } else {
                            graph.mangle_free_function_id(entry.id, info.name, false, &self.pool)
                        };
                        names.interfaces.insert(key, (mangled, info.name));
                        names.generics.insert(key, sess.compute_generic_names(key));
                    }
                    ItemRole::Impl | ItemRole::FuncSig => {
                        names.generics.insert(key, sess.compute_generic_names(key));
                    }
                    ItemRole::Const => {
                        names.consts.insert(key, info.name);
                    }
                    _ => {}
                }
            }
        }
        self.names = Arc::new(names);

        for entry in graph.modules.iter().flatten() {
            for key in entry.identities.owned_keys() {
                if !matches!(key.role, ItemRole::Const | ItemRole::Static) {
                    continue;
                }
                let Some(e) = sess.find_const_entry(key) else {
                    continue;
                };
                let addr = match view.find_declaration(key) {
                    Some(DeclAst::Const(c)) => c.value as *const _ as usize,
                    Some(DeclAst::Static(l)) => l.value as *const _ as usize,
                    _ => continue,
                };
                self.inferred_by_decl.insert(addr, e);
            }
        }

        let mut failed = false;
        let printer = Printer::new(&view);
        let mut fresh = std::collections::BTreeMap::<(ModuleId, ItemKey), Vec<_>>::new();
        for diag in analysis.diagnostics(&view) {
            let error = TypeError {
                kind: TypeErrorKind::Generic(printer.message(&diag.kind)),
                span: diag.span,
            };
            if self.function_scope.is_none()
                && only_modules.is_none_or(|only| only.contains(&diag.module()))
            {
                failed = true;
                reporter.add_type_error(error.clone());
            }
            fresh
                .entry((diag.module(), diag.owner))
                .or_default()
                .push((printer.render(&diag), error));
        }

        let ok = fresh.is_empty();
        if ok
            && let Some((dir, state, _)) = &walk
            && let Err(e) = state.save(dir, walk_tool)
        {
            eprintln!("warning: could not save the walk state: {e}");
        }
        let inferred: HashSet<ItemKey> = analysis.bodies.iter().map(|(k, _)| *k).collect();
        for s in stamps {
            if demand
                && !s
                    .keys
                    .iter()
                    .any(|k| clean.contains(k) || inferred.contains(k))
            {
                continue;
            }
            if self.reuse_checks {
                self.graph_results.insert(s.id, (s.hash, ok));
            } else if let Some(cache) = &mut self.function_cache {
                let record = Record {
                    graph_hash: s.hash,
                    graph_clean: ok,
                    ..Record::default()
                };
                cache.record(s.id, record);
            }
        }

        match &self.function_scope {
            None if batch_only => {
                for &m in only_modules.into_iter().flatten() {
                    self.graph_diags.remove_module(m);
                }
            }
            None => self.graph_diags = DiagStore::default(),
            Some(scope) => {
                for &f in scope.report.iter().chain(&eager) {
                    self.graph_diags.set(f.module, f, None, Vec::new());
                }
            }
        }
        for ((module, owner), diags) in fresh {
            let anchor = view.find_item(owner).map(|i| i.span);
            self.graph_diags.set(module, owner, anchor, diags);
        }

        if self.function_scope.is_some() {
            for (module, owner, stored) in self.graph_diags.iter() {
                if only_modules.is_some_and(|only| !only.contains(&module)) {
                    continue;
                }
                let now = view.find_item(owner).map(|i| i.span);
                for (_, error) in &stored.diags {
                    let mut error = error.clone();
                    if let (Some(then), Some(now)) = (stored.anchor, now) {
                        error.span.line = error.span.line.saturating_sub(then.line) + now.line;
                    }
                    failed = true;
                    reporter.add_type_error(error);
                }
            }
        }

        if self.function_cache.is_some() {
            return failed;
        }

        let all: Vec<RenderedDiag> = self
            .graph_diags
            .iter()
            .flat_map(|(_, _, d)| d.diags.iter().map(|(rendered, _)| rendered.clone()))
            .collect();
        let owners = analysis.owners(&interner, &sess);
        let mut db = self.dep_graph.borrow_mut();
        match &self.function_scope {
            None if !batch_only => db.publish_analysis_results(all, &owners),
            _ => db.publish_analysis_for(&eager.iter().copied().collect(), all, &owners),
        }

        failed
    }

    pub fn configure_units(&self, stdlib_dir: &Path, user_dir: &Path) {
        self.configure_unit_root(stdlib_dir, true);
        self.configure_unit_root(user_dir, false);
    }

    pub fn prescan<L: FileLoader>(
        &mut self,
        loader: &L,
        dirs: &[&Path],
        target: &Target,
        defines: &[String],
    ) -> Result<(), BuildError<'a>> {
        let start = Instant::now();
        let mut files: Vec<PathBuf> = Vec::new();
        for dir in dirs {
            for file in crate::file_handling::collect_zeta_files(dir)? {
                files.push(std::fs::canonicalize(&file).unwrap_or(file));
            }
        }
        files.sort();
        files.dedup();

        self.lexed = lex_all(&files, loader, &self.sources, &self.pool, self.lowerer_bump)
            .map_err(|e| BuildError::CompilationAborted {
                reason: e.to_string(),
            })?;

        let decls = files
            .iter()
            .filter_map(|p| self.lexed.get(&CanonicalPath::new(p.clone())))
            .flat_map(|f| f.decls.iter());
        let config = CompileConfig::build(target, &self.pool, decls, defines).map_err(|e| {
            BuildError::CompilationAborted {
                reason: format!("invalid configuration: {e:?}"),
            }
        })?;
        self.config = Arc::new(config);

        self.timings.import_scan += start.elapsed();
        Ok(())
    }

    pub fn reachable_files<L: FileLoader>(
        &mut self,
        mk_loader: impl Fn() -> L,
        entry: &Path,
        seeds: &[PathBuf],
    ) -> Result<(), codex_dependency_graph::load_support::LoadError> {
        let scan_start = Instant::now();
        let mut units: Vec<UnitDecl> = self
            .dep_graph
            .borrow()
            .get_graph()
            .units
            .iter()
            .map(|u| u.decl.clone())
            .collect();

        let std_name = self.std_unit_name;
        if units.iter().any(|u| u.name == std_name) {
            for u in &mut units {
                if u.name == self.main_unit_name && !u.deps.iter().any(|d| d.unit == std_name) {
                    u.deps.push(UnitDep {
                        unit: std_name,
                        scope: DepScope::Implicit,
                    });
                }
            }
        }

        let starts: Vec<PathBuf> = std::iter::once(entry.to_path_buf())
            .chain(seeds.iter().cloned())
            .map(|start| std::fs::canonicalize(&start).unwrap_or(start))
            .collect();

        let walked = codex_dependency_graph::project_scanner::walk_imports(
            starts,
            &units,
            mk_loader(),
            &self.sources,
            &self.pool,
            self.lowerer_bump,
            &mut self.lexed,
            &self.config,
        )?;

        for parsed_module in walked {
            self.parsed_ahead
                .insert(parsed_module.path.clone(), parsed_module);
        }
        self.timings.import_scan += scan_start.elapsed();
        Ok(())
    }

    pub fn load_directory<L: FileLoader + Copy>(
        &mut self,
        loader: &L,
        dir: &Path,
        is_stdlib: bool,
        only: ReachableStatus,
    ) -> Result<ErrorReporter<'a>, BuildError<'a>> {
        self.stage_directory(loader, dir, is_stdlib, only)?;
        self.compile_staged()
    }

    pub fn stage_directory<L: FileLoader + Copy>(
        &mut self,
        loader: &L,
        dir: &Path,
        is_stdlib: bool,
        only: ReachableStatus,
    ) -> Result<(), BuildError<'a>> {
        let start = Instant::now();

        let canon_dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        if !self.source_roots.contains(&canon_dir) {
            self.source_roots.push(canon_dir.clone());
        }
        self.configure_unit_root(dir, is_stdlib);

        let in_dir = |p: &CanonicalPath| p.as_path().starts_with(&canon_dir);

        let ahead: Vec<CanonicalPath> = self
            .parsed_ahead
            .keys()
            .filter(|p| in_dir(p))
            .cloned()
            .collect();
        let mut parsed_modules: Vec<ParsedModule<'a, 'bump>> = ahead
            .iter()
            .filter_map(|p| self.parsed_ahead.remove(p))
            .collect();

        if let ReachableStatus::Unreachable = only {
            let have: HashSet<CanonicalPath> =
                parsed_modules.iter().map(|m| m.path.clone()).collect();
            let starts: Vec<PathBuf> = crate::file_handling::collect_zeta_files(dir)?
                .into_iter()
                .filter(|f| {
                    let p = std::fs::canonicalize(f).unwrap_or_else(|_| f.clone());
                    !have.contains(&CanonicalPath::new(p))
                })
                .collect();
            if !starts.is_empty() {
                let units: Vec<UnitDecl> = self
                    .dep_graph
                    .borrow()
                    .get_graph()
                    .units
                    .iter()
                    .map(|u| u.decl.clone())
                    .collect();
                let walked = walk_imports(
                    starts,
                    &units,
                    *loader,
                    &self.sources,
                    &self.pool,
                    self.lowerer_bump,
                    &mut self.lexed,
                    &self.config,
                )
                .map_err(|e| BuildError::CompilationAborted {
                    reason: e.to_string(),
                })?;
                parsed_modules.extend(
                    walked
                        .into_iter()
                        .filter(|m| in_dir(&m.path) && !have.contains(&m.path)),
                );
            }
        }

        parsed_modules.sort_by(|a, b| a.path.as_path().cmp(b.path.as_path()));

        for parsed in parsed_modules {
            if let Some(errors) = parsed.loaded.parse_errors() {
                for perr in &errors.errors {
                    self.staged_reporter.add_parser_error(perr.clone());
                }
            }
            let key = parsed.path.as_path().to_string_lossy().into_owned();
            self.loaded_sources.insert(key, parsed.source.to_string());

            self.staged_facts.push(parsed.loaded.into_facts());
            self.staged.push(Staged {
                path: parsed.path,
                stmts: parsed.stmts,
                is_stdlib,
            });
        }

        self.timings.frontend += start.elapsed();
        Ok(())
    }

    pub fn compile_staged(&mut self) -> Result<ErrorReporter<'a>, BuildError<'a>> {
        let frontend_start = Instant::now();

        let staged = std::mem::take(&mut self.staged);
        let upserts = std::mem::take(&mut self.staged_facts);
        let mut reporter = std::mem::replace(&mut self.staged_reporter, ErrorReporter::new());
        if staged.is_empty() {
            return Ok(reporter);
        }

        let resolver = ImportResolver::new(self.source_roots.clone());
        self.dep_graph
            .borrow_mut()
            .commit(
                &resolver,
                ChangeSet {
                    upserts,
                    removed: Vec::new(),
                },
            )
            .map_err(|e| BuildError::CompilationAborted {
                reason: e.to_string(),
            })?;

        let mut pending_stmts: FxHashMap<ModuleId, &'bump [Stmt<'a, 'bump>]> = FxHashMap::default();
        let mut batch_ids: HashSet<ModuleId> = HashSet::default();
        {
            let graph = self.dep_graph.borrow().get_snapshot();
            for s in staged {
                let module_id = graph
                    .get_module_by_path(&s.path)
                    .expect("committed module must have a ModuleId");

                if s.is_stdlib {
                    self.stdlib_module_ids.insert(module_id);
                }

                let stmts = self.lowerer_bump.alloc_slice(&s.stmts);

                self.module_paths
                    .insert(module_id, s.path.as_path().to_path_buf());
                self.module_stmts.insert(module_id, stmts);
                batch_ids.insert(module_id);
                pending_stmts.insert(module_id, stmts);
            }
        }

        let order = self
            .dep_graph
            .borrow()
            .get_graph()
            .find_module_compilation_order();

        self.timings.frontend += frontend_start.elapsed();

        for (path, source) in &self.loaded_sources {
            reporter.add_source_file(path.clone(), source.clone());
        }

        let analysis_start = Instant::now();
        let analysis_failed = self.run_graph_analysis(&mut reporter, Some(&batch_ids), true);
        self.timings.analysis += analysis_start.elapsed();

        self.compile_pending_grouped(&order, &mut pending_stmts, &mut reporter, analysis_failed);

        for (module_id, stmts) in pending_stmts {
            reporter.merge(self.lower_and_check_module(module_id, stmts));
        }

        let graph = self.dep_graph.borrow().get_snapshot();
        let mismatches = graph.check_package_paths();
        for m in &mismatches {
            eprintln!("error: {}", m);
        }

        let unresolved = graph.get_unresolved_import_messages();
        for msg in &unresolved {
            eprintln!("error: {}", msg);
        }

        if !mismatches.is_empty() || !unresolved.is_empty() {
            return Err(BuildError::InvalidModuleStructure {
                package_mismatches: mismatches.len(),
                unresolved_imports: unresolved.len(),
            });
        }

        Ok(reporter)
    }

    fn make_lowerer(&self) -> HirLowerer<'a, 'bump> {
        let module_auto_imports = self.auto_imports.clone();
        HirLowerer::new(
            self.pool.clone(),
            self.lowerer_bump,
            self.dep_graph,
            self.registry.clone(),
            module_auto_imports,
        )
    }

    fn install_inference(&self, lowerer: &mut HirLowerer<'a, 'bump>) {
        lowerer.ctx.func_names = self.func_names.clone();
        lowerer.ctx.decl_sigs = self.decl_sigs.clone();
        lowerer.set_name_table(self.names.clone());
        for (&addr, entry) in &self.inferred_by_decl {
            lowerer.register_body_entry(addr, entry.clone());
        }
    }

    fn lower_module_bodies_phase(
        &mut self,
        module_id: ModuleId,
        mut lowerer: HirLowerer<'a, 'bump>,
        stmts: &[Stmt<'a, 'bump>],
        reporter: &mut ErrorReporter<'a>,
    ) -> Option<HirLowerer<'a, 'bump>> {
        self.install_inference(&mut lowerer);
        let hir = lowerer.lower_module_bodies(stmts, module_id);

        let calls = lowerer.take_reported_calls();
        if !calls.is_empty() {
            self.dep_graph.borrow_mut().report_calls(calls);
        }

        for err in lowerer.lowering_errors().iter() {
            reporter.add_type_error(TypeError {
                kind: TypeErrorKind::Generic(err.0.clone()),
                span: err.1,
            });
        }

        self.pre_mono_hir_modules.insert(module_id, hir);

        if reporter.has_errors() {
            None
        } else {
            Some(lowerer)
        }
    }

    fn finalize_monomorphization(&mut self) {
        let mut emitted: HashSet<StrId> = HashSet::default();
        let mut by_module: FxHashMap<ModuleId, Vec<Hir<'a, 'bump>>> = FxHashMap::default();

        loop {
            let before = self.registry.instantiated_functions.read().unwrap().len()
                + self.registry.instantiated_structs.read().unwrap().len()
                + self.registry.instantiated_enums.read().unwrap().len();

            self.force_instantiate_drops();
            self.force_instantiate_allocator_frees();

            let after = self.registry.instantiated_functions.read().unwrap().len()
                + self.registry.instantiated_structs.read().unwrap().len()
                + self.registry.instantiated_enums.read().unwrap().len();
            if before == after {
                break;
            }
        }

        let inst_funcs: Vec<StrId> = self
            .registry
            .instantiated_functions
            .read()
            .unwrap()
            .values()
            .copied()
            .collect();
        for new_name in inst_funcs {
            if !emitted.insert(new_name) {
                continue;
            }

            if let Some(func) = self.registry.functions.read().unwrap().get(&new_name) {
                by_module
                    .entry(func.declaring_module_idx)
                    .or_default()
                    .push(Hir::Func(
                        self.lowerer_bump.alloc_value_immutable(func.clone()),
                    ));
            }
        }

        let inst_structs: Vec<StrId> = self
            .registry
            .instantiated_structs
            .read()
            .unwrap()
            .values()
            .copied()
            .collect();
        for new_struct_name in inst_structs {
            if !emitted.insert(new_struct_name) {
                continue;
            }
            let Some(new_struct) = self.first_ctx_structs_lookup(&new_struct_name) else {
                continue;
            };
            let Some((origin_name, _)) = self
                .registry
                .instantiated_struct_origins
                .read()
                .unwrap()
                .get(&new_struct_name)
                .cloned()
            else {
                continue;
            };
            let Some(&owner) = self
                .registry
                .struct_owner_module
                .read()
                .unwrap()
                .get(&origin_name)
            else {
                continue;
            };
            by_module.entry(owner).or_default().push(Hir::Struct(
                self.lowerer_bump.alloc_value_immutable(new_struct),
            ));
        }

        let inst_enums: Vec<StrId> = self
            .registry
            .instantiated_enums
            .read()
            .unwrap()
            .values()
            .copied()
            .collect();
        for new_enum_name in inst_enums {
            if !emitted.insert(new_enum_name) {
                continue;
            }
            let Some(new_enum) = self.first_ctx_enums_lookup(&new_enum_name) else {
                continue;
            };
            let Some((origin_name, _)) = self
                .registry
                .instantiated_enum_origins
                .read()
                .unwrap()
                .get(&new_enum_name)
                .cloned()
            else {
                continue;
            };
            let Some(&owner) = self
                .registry
                .enum_owner_module
                .read()
                .unwrap()
                .get(&origin_name)
            else {
                continue;
            };
            by_module
                .entry(owner)
                .or_default()
                .push(Hir::Enum(self.lowerer_bump.alloc_value_immutable(new_enum)));
        }

        for (module_id, extra_items) in by_module {
            let Some(existing) = self.post_mono_hir_modules.get(&module_id) else {
                continue;
            };
            let mut merged: Vec<Hir<'a, 'bump>> = existing.items.to_vec();
            merged.extend(extra_items);

            let new_module = HirModule {
                name: existing.name,
                imports: existing.imports,
                items: self.lowerer_bump.alloc_slice(&merged),
            };

            self.post_mono_hir_modules.insert(module_id, new_module);
        }
    }

    fn monomorphize_module(
        &mut self,
        module_id: ModuleId,
        checked_hir: HirModule<'a, 'bump>,
        lowerer: &mut HirLowerer<'a, 'bump>,
    ) {
        let hoister = LambdaHoister::new(
            lowerer.ctx.bump,
            self.pool.clone(),
            checked_hir.name,
            self.type_checker.borrow().closure_table().clone(),
            module_id,
        );
        let (hoisted_module, env_to_fn) = hoister.run(checked_hir);

        self.env_structs
            .extend(env_to_fn.iter().map(|(&k, &v)| (k, v)));

        let mut monomorphizer = Monomorphizer::new(
            self.pool.clone(),
            lowerer.ctx.bump,
            self.registry.functions.clone(),
            &mut lowerer.ctx,
            self.registry.instantiated_functions.clone(),
            self.registry.instantiated_structs.clone(),
            self.registry.instantiated_struct_origins.clone(),
            self.registry.instantiated_enums.clone(),
            self.registry.instantiated_enum_origins.clone(),
            env_to_fn,
        );
        let monomorphized_module = monomorphizer.run(hoisted_module);

        self.post_mono_hir_modules
            .insert(module_id, monomorphized_module);
    }

    fn compile_pending_grouped(
        &mut self,
        order: &[ModuleId],
        pending: &mut FxHashMap<ModuleId, &'bump [Stmt<'a, 'bump>]>,
        reporter: &mut ErrorReporter<'a>,
        analysis_failed: bool,
    ) {
        if pending.is_empty() {
            return;
        }

        let groups: Vec<Vec<ModuleId>> = {
            let db = self.dep_graph.borrow();
            let graph = db.get_graph();
            let mut seen: HashSet<ModuleId> = HashSet::default();
            let mut groups: Vec<Vec<ModuleId>> = Vec::new();
            for &module_id in order {
                if !seen.insert(module_id) {
                    continue;
                }
                let scc = graph.get_modules_in_same_scc(module_id).to_vec();
                for &m in &scc {
                    seen.insert(m);
                }
                groups.push(scc);
            }
            groups
        };

        let frontend_start = Instant::now();

        let bump = self.scratch_bump_ref();
        let mut lowerer = HirLowerer::new(
            self.pool.clone(),
            bump,
            self.dep_graph,
            self.registry.clone(),
            self.auto_imports.clone(),
        );
        self.install_inference(&mut lowerer);

        let lowerer_slot = self.deferred_lowerers.len();
        let mut queued_any = false;

        let module_stmts: FxHashMap<ModuleId, Vec<Stmt<'a, 'bump>>> = pending
            .iter()
            .map(|(&id, &stmts)| (id, stmts.to_vec()))
            .collect();

        let batch: HashSet<ModuleId> = module_stmts.keys().copied().collect();
        let mut plan = self.plan_functions(&batch);

        if let Some(plan) = &plan {
            let graph = self.dep_graph.borrow().get_snapshot();
            let view = GraphView::new(&graph, MapAst(&self.module_stmts), &self.pool);
            let wanted: FxHashSet<usize> = plan
                .scope
                .needed
                .iter()
                .filter_map(|k| match view.find_declaration(*k) {
                    Some(DeclAst::Func(f)) => Some(f as *const _ as usize),
                    _ => None,
                })
                .collect();
            lowerer.set_body_filter(Some(wanted));
        }

        let mut lowered = lowerer.lower_all_modules(&module_stmts, order);

        let calls = lowerer.take_reported_calls();
        if !calls.is_empty() {
            self.dep_graph.borrow_mut().report_calls(calls);
        }

        self.timings.frontend += frontend_start.elapsed();

        let checking_start = Instant::now();

        self.type_checker
            .borrow_mut()
            .check_attributes(&lowerer.ctx.attrs.borrow());

        self.timings.typecheck_borrowck += checking_start.elapsed();

        for err in lowerer.lowering_errors().iter() {
            reporter.add_type_error(TypeError {
                kind: TypeErrorKind::Generic(err.0.clone()),
                span: err.1,
            });
        }

        for (module_id, _) in pending.drain() {
            if let Some(hir) = lowered.remove(&module_id) {
                self.pre_mono_hir_modules.insert(module_id, hir);
            }
        }

        let checking_start = Instant::now();
        for group in &groups {
            let ready: Vec<ModuleId> = group
                .iter()
                .copied()
                .filter(|m| self.pre_mono_hir_modules.contains_key(m))
                .collect();
            if ready.is_empty() {
                continue;
            }

            {
                let mut checker = self.type_checker.borrow_mut();
                for &module_id in &ready {
                    if let Some(hir) = self.pre_mono_hir_modules.get(&module_id) {
                        checker.register_module(hir, module_id);
                    }
                }
            }

            let updated: Vec<(ModuleId, &HirModule<'a, 'bump>)> = ready
                .iter()
                .filter_map(|&m| self.pre_mono_hir_modules.get(&m).map(|h| (m, h)))
                .collect();
            self.cpy_ctx.borrow_mut().recompute(&updated);

            if analysis_failed {
                continue;
            }

            {
                let mut checker = self.type_checker.borrow_mut();
                for &module_id in &ready {
                    let Some(hir) = self.pre_mono_hir_modules.get(&module_id) else {
                        continue;
                    };
                    let Some(plan) = &mut plan else {
                        if batch.contains(&module_id) {
                            checker.check_module_body(hir, module_id);
                        }
                        continue;
                    };
                    for checked in checker.check_module_functions(hir, module_id, Some(&plan.scope))
                    {
                        for err in &checked.errors {
                            reporter.add_type_error(err.clone());
                        }
                        if let Some(&i) = checked.key.and_then(|k| plan.by_key.get(&k)) {
                            plan.found[i]
                                .get_or_insert_with(Vec::new)
                                .extend(checked.errors);
                        }
                    }
                    plan.replay(module_id, reporter);
                }
                for err in checker.take_errors() {
                    reporter.add_type_error(err);
                }
            }

            if reporter.has_errors() {
                continue;
            }

            for &module_id in &ready {
                self.pending_mono.push(module_id);
                self.deferred_lowerer_slot.insert(module_id, lowerer_slot);
                queued_any = true;
            }
        }
        self.timings.typecheck_borrowck += checking_start.elapsed();

        if let Some(plan) = plan {
            self.record_functions(plan);
        }

        if queued_any {
            self.deferred_lowerers.push(lowerer);
        }
    }

    fn plan_functions(&self, batch: &HashSet<ModuleId>) -> Option<FunctionPlan<'a>> {
        let cache = self.function_cache.as_ref().filter(|_| self.reuse_checks)?;
        let db = self.dep_graph.borrow();
        let graph = db.get_snapshot();
        let stamps = graph.function_stamps(batch);

        let mut report = db.functions_in(batch.iter().copied());
        let mut by_key = HashMap::default();
        let mut files = Vec::with_capacity(stamps.len());
        let mut reused = Vec::with_capacity(stamps.len());
        let mut hashes: FxHashMap<ModuleId, u64> = FxHashMap::default();
        for (i, s) in stamps.iter().enumerate() {
            let file = *hashes.entry(s.module).or_insert_with(|| {
                let mut h = DefaultHasher::new();
                self.source_text(s.module).hash(&mut h);
                h.finish()
            });
            let old = cache
                .get_earlier_checked(&s.id, s.hash, file)
                .filter(|_| !s.always)
                .filter(|_| {
                    !cache.is_callee_stale(&s.id, s.hash, &|c| self.stamp_hashes.get(c).copied())
                })
                .cloned();
            for &k in &s.keys {
                by_key.insert(k, i);
                if old.is_some() {
                    report.remove(&k);
                }
            }
            files.push(file);
            reused.push(old);
        }

        Some(FunctionPlan {
            found: stamps.iter().map(|_| None).collect(),
            scope: db.compute_scope_of(report),
            stamps,
            files,
            reused,
            by_key,
        })
    }

    fn record_functions(&mut self, plan: FunctionPlan<'a>) {
        let Some(cache) = &mut self.function_cache else {
            return;
        };
        let FunctionPlan {
            stamps,
            files,
            reused,
            found,
            ..
        } = plan;
        for (((stamp, file), old), found) in stamps.into_iter().zip(files).zip(reused).zip(found) {
            let (graph_hash, graph_clean) = self
                .graph_results
                .get(&stamp.id)
                .copied()
                .unwrap_or_default();
            self.reused_functions += old.is_some() as usize;
            let errors = match old {
                Some(old) => Some(old.errors),
                None => found.and_then(|errs| {
                    errs.iter()
                        .map(|e| save_error(e, stamp.span.file_name))
                        .collect::<Option<Vec<_>>>()
                }),
            };
            cache.record(
                stamp.id,
                Record {
                    hash: stamp.hash,
                    graph_hash,
                    file,
                    graph_clean,
                    checked: errors.is_some(),
                    errors: errors.unwrap_or_default(),
                    calls: None,
                },
            );
        }
    }

    fn lower_and_check_module(
        &mut self,
        module_id: ModuleId,
        stmts: &[Stmt<'a, 'bump>],
    ) -> ErrorReporter<'a> {
        let mut reporter = self.make_reporter();
        let frontend_start = Instant::now();

        let mut lowerer = self.make_lowerer();
        lowerer.lower_module_prototypes(stmts, module_id);

        let lowered = self.lower_module_bodies_phase(module_id, lowerer, stmts, &mut reporter);

        self.timings.frontend += frontend_start.elapsed();

        let Some(lowerer) = lowered else {
            return reporter;
        };

        let checking_start = Instant::now();
        let invalidation_set = self
            .dep_graph
            .borrow()
            .get_graph()
            .find_deps_transitive_modules_in_reverse(module_id);

        {
            let mut checker = self.type_checker.borrow_mut();
            for &m in &invalidation_set {
                checker.forget_module(m);
            }

            for &m in &invalidation_set {
                if let Some(hir) = self.pre_mono_hir_modules.get(&m) {
                    checker.register_module(hir, m);
                }
            }
        }

        let updated: Vec<(ModuleId, &HirModule<'a, 'bump>)> = invalidation_set
            .iter()
            .filter_map(|&m| self.pre_mono_hir_modules.get(&m).map(|h| (m, h)))
            .collect();
        self.cpy_ctx.borrow_mut().recompute(&updated);

        {
            let mut checker = self.type_checker.borrow_mut();
            for &m in &invalidation_set {
                if let Some(hir) = self.pre_mono_hir_modules.get(&m) {
                    checker.check_module_body(hir, m);
                }
            }
            for err in checker.take_errors() {
                reporter.add_type_error(err);
            }
        }

        self.timings.typecheck_borrowck += checking_start.elapsed();

        if reporter.has_errors() {
            return reporter;
        }

        let slot = self.deferred_lowerers.len();
        self.deferred_lowerers.push(lowerer);
        self.deferred_lowerer_slot.insert(module_id, slot);
        self.pending_mono.push(module_id);
        reporter
    }

    fn run_deferred_monomorphization(&mut self) {
        let mut queued: HashSet<ModuleId> = HashSet::default();
        let order: Vec<ModuleId> = std::mem::take(&mut self.pending_mono)
            .into_iter()
            .filter(|&id| self.pre_mono_hir_modules.contains_key(&id) && queued.insert(id))
            .collect();
        if order.is_empty() {
            return;
        }
        let mut lowerers = std::mem::take(&mut self.deferred_lowerers);
        let slots = std::mem::take(&mut self.deferred_lowerer_slot);

        let checked: Vec<HirModule<'a, 'bump>> = order
            .iter()
            .map(|id| self.pre_mono_hir_modules[id])
            .collect();
        let pruned = self.eliminate_dead_code(checked);

        for (module_id, hir) in order.into_iter().zip(pruned) {
            let slot = slots[&module_id];
            self.monomorphize_module(module_id, hir, &mut lowerers[slot]);
        }
    }

    fn eliminate_dead_code(&self, modules: Vec<HirModule<'a, 'bump>>) -> Vec<HirModule<'a, 'bump>> {
        if !self.dce_enabled {
            return modules;
        }
        let cfg = DceConfig::new(&self.pool);

        let has_entry = modules.iter().any(|m| {
            m.items.iter().any(|it| {
                matches!(it, Hir::Func(f)
                    if cfg.entry_points.iter().any(|e| *e == f.name || *e == f.unmangled_name))
            })
        });
        if !has_entry {
            return modules;
        }

        let mut dce = DeadCodeEliminator::new(&cfg, self.scratch_bump_ref());
        let out = dce.run(&modules);
        #[cfg(debug_assertions)]
        if std::env::var_os("ZETA_DCE_LIST").is_some() {
            eprintln!("[zeta-debug] dce: {:?}", dce.stats);
        }
        out
    }

    pub fn emit(
        &mut self,
        out_dir: &Path,
        optimize: bool,
        verbose: bool,
        emit_obj: bool,
        target: &Target,
        link_libc: bool,
        total_general: Instant,
    ) -> Result<PathBuf, BuildError<'a>> {
        let monomorphization_start = Instant::now();

        self.run_deferred_monomorphization();
        self.finalize_monomorphization();

        self.timings.monomorphization += monomorphization_start.elapsed();
        let missing: Vec<PathBuf> = self
            .pre_mono_hir_modules
            .keys()
            .filter(|id| !self.post_mono_hir_modules.contains_key(id))
            .filter_map(|id| self.path_for_module(*id).map(|p| p.to_path_buf()))
            .collect();
        if !missing.is_empty() {
            return Err(BuildError::CompilationAborted {
                reason: format!(
                    "{} module(s) failed type checking and were not compiled:\n  {}",
                    missing.len(),
                    missing
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join("\n  "),
                ),
            });
        }

        let compilation_order: Vec<ModuleId> = self
            .dep_graph
            .borrow()
            .get_graph()
            .find_module_compilation_order()
            .into_iter()
            .filter(|id| self.post_mono_hir_modules.contains_key(id))
            .collect();

        let ordered_hir: Vec<HirModule<'a, 'bump>> = compilation_order
            .iter()
            .filter_map(|id| self.post_mono_hir_modules.get(id).copied())
            .collect();

        let codegen_start = Instant::now();
        let mir = crate::file_handling::lower_mir(
            &self.post_mono_hir_modules,
            &compilation_order,
            self.pool.clone(),
            Rc::new(crate::file_handling::collect_extern_c_names(&ordered_hir)),
            self.dep_graph,
            self.registry.clone(),
            self.scratch_bump_ref(),
        );

        // `--emit-obj` promises one object holding the whole program.
        if emit_obj {
            let mut backend =
                CraneliftBackend::new(self.pool.clone(), optimize, verbose, target).unwrap();

            backend.emit_module(&mir);
            let out_obj = backend.finish(out_dir);

            self.timings.codegen += codegen_start.elapsed();
            self.timings.total_general += total_general.elapsed();
            self.timings.report();

            return out_obj.map_err(|e| BuildError::FinishError(Box::new(e)));
        }

        let obj_dir = out_dir.join("obj");
        let owners = self.compute_object_owners(&compilation_order);
        let mut seed = DefaultHasher::new();
        crate::build_cache::tool_id().hash(&mut seed);
        optimize.hash(&mut seed);
        let objects = std::fs::create_dir_all(&obj_dir)
            .and_then(|()| {
                crate::codegen_units::emit_objects(
                    &mir,
                    &owners,
                    &obj_dir,
                    seed.finish(),
                    &self.pool,
                    optimize,
                    verbose,
                    target,
                )
            })
            .map_err(|e| BuildError::CompilationAborted {
                reason: format!("could not write object files: {e}"),
            })?;
        self.timings.codegen += codegen_start.elapsed();
        if verbose {
            eprintln!(
                "Objects: {} reused, {} rebuilt",
                objects.reused, objects.built
            );
        }

        let linking_start = Instant::now();
        let program_path = out_dir.join("program");
        let paths: Vec<String> = objects
            .paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
        let link_result =
            crate::link::link(target, &paths, &program_path.to_string_lossy(), link_libc);

        self.timings.linking += linking_start.elapsed();
        self.timings.total_general += total_general.elapsed();
        self.timings.report_with_linking();

        link_result.map(|_| program_path)
    }

    fn compute_object_owners(&self, order: &[ModuleId]) -> HashMap<StrId, String> {
        let instances: HashSet<StrId> = {
            let functions = self.registry.instantiated_functions.read().unwrap();
            let structs = self.registry.instantiated_structs.read().unwrap();
            functions
                .values()
                .chain(structs.values())
                .copied()
                .collect()
        };

        let mut owners = HashMap::default();
        for &id in order {
            let Some(hir) = self.post_mono_hir_modules.get(&id) else {
                continue;
            };
            let stem = self.create_object_stem(id);
            let mut claim = |function: StrId, instance: bool| {
                let unit = if instance {
                    format!("{stem}.inst")
                } else {
                    stem.clone()
                };
                owners.entry(function).or_insert(unit);
            };
            for item in hir.items {
                match item {
                    Hir::Func(f) => claim(f.name, instances.contains(&f.name)),
                    Hir::Impl(block) => {
                        for m in block.methods.into_iter().flatten() {
                            claim(m.name, instances.contains(&m.name));
                        }
                    }
                    Hir::Struct(s) => {
                        let glue = self.pool.intern(&format!("{}_drop_glue", s.name));
                        claim(StrId(glue), instances.contains(&s.name));
                    }
                    _ => {}
                }
            }
        }
        owners
    }

    fn create_object_stem(&self, id: ModuleId) -> String {
        let project = if self.stdlib_module_ids.contains(&id) {
            "std"
        } else {
            "main"
        };
        let path = self.path_for_module(id).unwrap_or(Path::new("unknown"));
        let relative = self
            .source_roots
            .iter()
            .find_map(|root| path.strip_prefix(root).ok())
            .unwrap_or(path);
        let name: String = relative
            .with_extension("")
            .to_string_lossy()
            .chars()
            .map(|c| if c.is_alphanumeric() { c } else { '_' })
            .collect();
        let mut h = DefaultHasher::new();
        path.hash(&mut h);
        format!("{project}/{name}-{:08x}", h.finish() as u32)
    }

    pub fn open_module<L: FileLoader + ?Sized>(
        &mut self,
        path: &Path,
        source: String,
        loader: &L,
    ) -> ErrorReporter<'a> {
        self.update_module(loader, path, source)
    }

    fn infer_and_report(&mut self, report: &CommitReport) {
        let graph = self.dep_graph.borrow().get_snapshot();
        let view = GraphView::new(&graph, MapAst(&self.module_stmts), &self.pool);
        let interner = GraphTypeInterner::new(self.lowerer_bump, self.pool.clone());
        let (lang, _) = self.collect_lang_items(&view);
        let sess = Session::new(
            &view,
            &interner,
            Names::new(&self.pool),
            lang,
            StrId(self.pool.intern("This")),
        );
        let sigs: Vec<ItemKey> = self
            .dep_graph
            .borrow()
            .functions_in(report.changed_modules.iter().copied())
            .into_iter()
            .filter(|k| k.role == ItemRole::FuncSig)
            .collect();
        let bodies: Vec<_> = sigs
            .iter()
            .filter_map(|&s| sess.infer_body(s).map(|b| (s, b)))
            .collect();
        for (sig, body) in &bodies {
            if let Some(DeclAst::Func(f)) = view.find_declaration(*sig) {
                self.inferred_by_decl
                    .insert(f as *const _ as usize, body.clone());
            }
        }
        report_inferred_calls(&mut self.dep_graph.borrow_mut(), &bodies);
    }

    pub fn update_module<L: FileLoader + ?Sized>(
        &mut self,
        loader: &L,
        path: &Path,
        source: String,
    ) -> ErrorReporter<'a> {
        let canon_path = self.canonical_path(path);
        let key = canon_path.as_path().to_string_lossy().into_owned();

        if let Some(existing_id) = self
            .dep_graph
            .borrow()
            .get_graph()
            .get_module_by_path(&canon_path)
            && self.loaded_sources.get(&key).map(String::as_str) == Some(source.as_str())
            && self.pre_mono_hir_modules.contains_key(&existing_id)
        {
            return self.make_reporter();
        }

        let units: Vec<UnitDecl> = self
            .dep_graph
            .borrow()
            .get_graph()
            .units
            .iter()
            .map(|u| u.decl.clone())
            .collect();

        let overlay = OverlayLoader {
            target: canon_path.as_path().to_path_buf(),
            source: source.clone(),
            fallback: loader,
        };

        // The prescan's copy would win over the editor overlay
        self.lexed.remove(&canon_path);

        let walked = match walk_imports(
            vec![canon_path.as_path().to_path_buf()],
            &units,
            overlay,
            &self.sources,
            &self.pool,
            self.lowerer_bump,
            &mut self.lexed,
            &self.config,
        ) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("error: {}", e);
                return self.make_reporter();
            }
        };

        let Some(parsed) = walked.into_iter().find(|m| m.path == canon_path) else {
            return self.make_reporter();
        };

        self.loaded_sources.insert(key, source);
        let mut reporter = self.make_reporter();

        if let Some(errors) = parsed.loaded.parse_errors() {
            for perr in &errors.errors {
                reporter.add_parser_error(perr.clone());
            }
            if errors.has_errors() {
                return reporter;
            }
        }

        let stmts = self.lowerer_bump.alloc_slice(&parsed.stmts);
        let facts = parsed.loaded.into_facts();

        let resolver = ImportResolver::new(self.source_roots.clone());
        let report = match self.dep_graph.borrow_mut().commit(
            &resolver,
            ChangeSet {
                upserts: vec![facts],
                removed: Vec::new(),
            },
        ) {
            Ok(report) => report,
            Err(e) => {
                eprintln!("error: {}", e);
                return reporter;
            }
        };

        let module_id = self
            .dep_graph
            .borrow()
            .get_graph()
            .get_module_by_path(&canon_path)
            .expect("committed module must exist in graph");

        self.module_paths
            .insert(module_id, canon_path.as_path().to_path_buf());

        self.module_stmts.insert(module_id, stmts);
        self.infer_and_report(&report);

        let was_checked = self.checked.remove(&module_id);

        let mut lowerer = self.make_lowerer();
        self.install_inference(&mut lowerer);
        lowerer.lower_module_prototypes(stmts, module_id);

        let lowered = lowerer.lower_module_bodies(stmts, module_id);
        let calls = lowerer.take_reported_calls();
        if !calls.is_empty() {
            self.dep_graph.borrow_mut().report_calls(calls);
        }

        for err in lowerer.lowering_errors().iter() {
            reporter.add_type_error(TypeError {
                kind: TypeErrorKind::Generic(err.0.clone()),
                span: err.1,
            });
        }

        self.pre_mono_hir_modules.insert(module_id, lowered);

        if reporter.has_errors() {
            return reporter;
        }

        self.type_checker
            .borrow_mut()
            .check_attributes(&lowerer.ctx.attrs.borrow());

        let (order, mut invalidation_set) = {
            let db = self.dep_graph.borrow();
            let graph = db.get_graph();
            (
                graph.find_module_compilation_order(),
                graph.find_deps_transitive_modules_in_reverse(module_id),
            )
        };
        let rank: FxHashMap<ModuleId, usize> =
            order.iter().enumerate().map(|(i, &m)| (m, i)).collect();
        if !invalidation_set.contains(&module_id) {
            invalidation_set.push(module_id);
        }
        invalidation_set.sort_by_key(|m| rank.get(m).copied().unwrap_or(usize::MAX));

        let filter: HashSet<ModuleId> = invalidation_set.iter().copied().collect();
        let complete = was_checked
            && invalidation_set
                .iter()
                .all(|m| *m == module_id || self.checked.contains(m));
        self.function_scope = complete
            .then(|| self.dep_graph.borrow().compute_function_scope(&report))
            .flatten();
        self.run_graph_analysis(&mut reporter, Some(&filter), false);
        let scope = self.function_scope.take();

        {
            let mut checker = self.type_checker.borrow_mut();
            for &m in &invalidation_set {
                checker.forget_module(m);
            }
            for &m in &invalidation_set {
                if let Some(hir) = self.pre_mono_hir_modules.get(&m) {
                    checker.register_module(hir, m);
                }
            }
        }

        let updated: Vec<(ModuleId, &HirModule<'a, 'bump>)> = invalidation_set
            .iter()
            .filter_map(|&m| self.pre_mono_hir_modules.get(&m).map(|h| (m, h)))
            .collect();
        self.cpy_ctx.borrow_mut().recompute(&updated);

        self.check_functions(&invalidation_set, scope.as_ref(), &mut reporter);
        if scope.is_none() {
            self.checked.extend(invalidation_set);
        } else {
            self.checked.insert(module_id);
        }
        reporter
    }

    fn check_functions(
        &mut self,
        modules: &[ModuleId],
        scope: Option<&FunctionScope>,
        reporter: &mut ErrorReporter<'a>,
    ) {
        let mut checker = self.type_checker.borrow_mut();
        for &m in modules {
            let Some(hir) = self.pre_mono_hir_modules.get(&m) else {
                continue;
            };
            if scope.is_none() {
                self.check_diags.remove_module(m);
            }
            for checked in checker.check_module_functions(hir, m, scope) {
                match checked.key {
                    Some(key) => {
                        self.check_diags.set(m, key, checked.span, checked.errors);
                    }
                    None => {
                        for err in checked.errors {
                            reporter.add_type_error(err);
                        }
                    }
                }
            }

            let functions = hir.items.iter().flat_map(|item| match item {
                Hir::Func(f) => std::slice::from_ref(*f),
                Hir::Impl(i) => i.methods.unwrap_or_default(),
                _ => &[],
            });
            let mut live = std::collections::BTreeSet::new();
            for f in functions {
                let Some(key) = checker.function_key(f) else {
                    continue;
                };
                live.insert(key);
                let Some(stored) = self.check_diags.get(m, key) else {
                    continue;
                };
                for err in &stored.diags {
                    let mut err = err.clone();
                    err.span.line = err.span.line.saturating_sub(stored.anchor.line) + f.span.line;
                    reporter.add_type_error(err);
                }
            }
            self.check_diags.retain(m, &live);
        }
        for err in checker.take_errors() {
            reporter.add_type_error(err);
        }
    }

    fn make_reporter(&self) -> ErrorReporter<'a> {
        let mut reporter = ErrorReporter::new();

        for (path, source) in &self.loaded_sources {
            reporter.add_source_file(path.clone(), source.clone());
        }

        reporter
    }

    fn canonical_path(&self, path: &Path) -> CanonicalPath {
        let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        CanonicalPath::new(p)
    }

    fn canonical_key(&self, path: &Path) -> StrId {
        let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        StrId(self.pool.intern(&p.to_string_lossy()))
    }

    pub fn is_in_source_roots(&self, path: &Path) -> bool {
        let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.source_roots.iter().any(|r| {
            let r = std::fs::canonicalize(r).unwrap_or_else(|_| r.clone());
            p.starts_with(r)
        })
    }

    pub fn remove_module(&mut self, path: &Path) -> ErrorReporter<'a> {
        let name = self.canonical_key(path);
        let canon_path = self.canonical_path(path);

        let Some(idx) = self
            .dep_graph
            .borrow()
            .get_graph()
            .get_module_by_path(&canon_path)
        else {
            return self.make_reporter();
        };

        let (order, mut dependents) = {
            let db = self.dep_graph.borrow();
            let graph = db.get_graph();
            let order = graph.find_module_compilation_order();
            let deps: Vec<ModuleId> = graph
                .find_deps_transitive_modules_in_reverse(idx)
                .into_iter()
                .filter(|&m| m != idx)
                .collect();
            (order, deps)
        };
        let rank: FxHashMap<ModuleId, usize> =
            order.iter().enumerate().map(|(i, &m)| (m, i)).collect();
        dependents.sort_by_key(|m| rank.get(m).copied().unwrap_or(usize::MAX));

        let resolver = ImportResolver::new(self.source_roots.clone());
        let _ = self.dep_graph.borrow_mut().commit(
            &resolver,
            ChangeSet {
                upserts: Vec::new(),
                removed: vec![canon_path],
            },
        );

        self.registry.unregister_module(idx);
        self.type_checker.borrow_mut().forget_module(idx);
        self.cpy_ctx.borrow_mut().remove_module(idx);
        self.stdlib_module_ids.remove(&idx);
        self.loaded_sources.remove(name.as_str());
        self.checked.remove(&idx);
        self.graph_diags.remove_module(idx);
        self.check_diags.remove_module(idx);
        self.pending_mono.retain(|&m| m != idx);
        self.pre_mono_hir_modules.remove(&idx);
        self.post_mono_hir_modules.remove(&idx);
        self.module_stmts.remove(&idx);
        self.module_paths.remove(&idx);
        let mut reporter = self.make_reporter();
        let filter: HashSet<ModuleId> = dependents.iter().copied().collect();
        self.run_graph_analysis(&mut reporter, Some(&filter), false);

        {
            let mut checker = self.type_checker.borrow_mut();
            for &m in &dependents {
                checker.forget_module(m);
            }
            for &m in &dependents {
                if let Some(h) = self.pre_mono_hir_modules.get(&m) {
                    checker.register_module(h, m);
                }
            }
        }
        let updated: Vec<(ModuleId, &HirModule<'a, 'bump>)> = dependents
            .iter()
            .filter_map(|&m| self.pre_mono_hir_modules.get(&m).map(|h| (m, h)))
            .collect();
        self.cpy_ctx.borrow_mut().recompute(&updated);
        {
            let mut checker = self.type_checker.borrow_mut();
            for &m in &dependents {
                if let Some(h) = self.pre_mono_hir_modules.get(&m) {
                    checker.check_module_body(h, m);
                }
            }
            for err in checker.take_errors() {
                reporter.add_type_error(err);
            }
        }
        reporter
    }

    fn first_ctx_structs_lookup(&self, name: &StrId) -> Option<HirStruct<'a, 'bump>> {
        self.registry.structs.read().unwrap().get(name).copied()
    }

    fn first_ctx_enums_lookup(&self, name: &StrId) -> Option<HirEnum<'a, 'bump>> {
        self.registry.enums.read().unwrap().get(name).copied()
    }

    fn force_instantiate_allocator_frees(&self) {
        let scratch_bump = self.scratch_bump_ref();

        let mut scratch_lowerer = HirLowerer::new(
            self.pool.clone(),
            scratch_bump,
            self.dep_graph,
            self.registry.clone(),
            self.auto_imports.clone(),
        );

        let mut monomorphizer = Monomorphizer::new(
            self.pool.clone(),
            scratch_bump,
            self.registry.functions.clone(),
            &mut scratch_lowerer.ctx,
            self.registry.instantiated_functions.clone(),
            self.registry.instantiated_structs.clone(),
            self.registry.instantiated_struct_origins.clone(),
            self.registry.instantiated_enums.clone(),
            self.registry.instantiated_enum_origins.clone(),
            self.env_structs.clone(),
        );

        monomorphizer.force_instantiate_allocator_frees();
    }

    fn force_instantiate_drops(&self) {
        let scratch_bump = self.scratch_bump_ref();

        let mut scratch_lowerer = HirLowerer::new(
            self.pool.clone(),
            scratch_bump,
            self.dep_graph,
            self.registry.clone(),
            self.auto_imports.clone(),
        );

        let mut monomorphizer = Monomorphizer::new(
            self.pool.clone(),
            scratch_lowerer.ctx.bump,
            self.registry.functions.clone(),
            &mut scratch_lowerer.ctx,
            self.registry.instantiated_functions.clone(),
            self.registry.instantiated_structs.clone(),
            self.registry.instantiated_struct_origins.clone(),
            self.registry.instantiated_enums.clone(),
            self.registry.instantiated_enum_origins.clone(),
            self.env_structs.clone(),
        );

        monomorphizer.force_instantiate_drops();
    }

    fn scratch_bump_ref(&self) -> &'bump GrowableAtomicBump<'bump> {
        self.lowerer_bump
    }
}
