use crate::main_structs::CompilerError;

use codex_dependency_graph::incremental::GraphDb;
use emberforge_compiler::midend::copy_analysis::drop_glue::DropGlueRegistry;
use emberforge_compiler::midend::ir::module_lowerer::MirModuleLowerer;
use ir::graph_ids::ModuleId;
use ir::hir::{HirModule, StrId};
use ir::ir_hasher::{HashMap, HashSet};
use ir::registry::global_registry::GlobalRegistry;
use ir::ssa_ir::Module;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use walkdir::WalkDir;
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::string_pool::StringPool;

pub fn compiler_lib_path<'a>() -> Result<PathBuf, CompilerError<'a>> {
    let exe = std::env::current_exe()
        .map_err(|_| CompilerError::SourceNotFound(PathBuf::from("current_exe()")))?;

    let root = exe
        .parent()
        .ok_or_else(|| CompilerError::SourceNotFound(PathBuf::from("compiler root")))?
        .to_path_buf();

    Ok(root.join("lib"))
}

pub(crate) fn collect_zeta_files<'a>(dir: &Path) -> Result<Vec<PathBuf>, CompilerError<'a>> {
    if !dir.exists() {
        return Err(CompilerError::SourceNotFound(dir.to_path_buf()));
    }

    let files = WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|e| e.to_str()) == Some("zeta"))
        .map(|e| e.into_path())
        .collect::<Vec<_>>();

    if files.is_empty() {
        eprintln!(
            "hit `files.is_empty()`, iter: {:?}",
            WalkDir::new(dir).into_iter().collect::<Vec<_>>()
        );
        return Err(CompilerError::NoSourceFiles);
    }

    Ok(files)
}

pub fn collect_extern_c_names<'a, 'bump>(
    hir_modules: &[ir::hir::HirModule<'a, 'bump>],
) -> HashSet<StrId> {
    let mut externs = HashSet::default();
    for module in hir_modules {
        for item in module.items {
            if let ir::hir::Hir::Func(f) = item
                && matches!(
                    f.function_metadata.extern_modifier,
                    ir::ast::ExternModifier::Abi(_)
                )
                && f.body.is_none()
            {
                externs.insert(f.name);
            }
        }
    }
    externs
}

pub(crate) fn lower_mir<'a, 'bump>(
    hir_modules: &HashMap<ModuleId, HirModule<'a, 'bump>>,
    compilation_order: &[ModuleId],
    pool: Arc<StringPool>,
    extern_c_names: Rc<HashSet<StrId>>,
    dep_graph: &'a RefCell<GraphDb<'a, 'bump>>,
    registry: GlobalRegistry<'a, 'bump>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> Module<'a, 'bump>
where
    'bump: 'a,
{
    let glue_registry = DropGlueRegistry::new(registry.clone(), pool.clone());

    MirModuleLowerer::new(
        pool,
        extern_c_names,
        dep_graph,
        glue_registry,
        registry.instantiated_functions.clone(),
        registry.struct_methods.clone(),
        registry.clone(),
        bump,
    )
    .lower_all_modules(hir_modules, compilation_order)
}
