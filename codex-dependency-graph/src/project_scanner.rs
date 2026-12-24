use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use ir::{
    ast::Stmt,
    hir::StrId,
    ir_hasher::{FpHasher, HashMap, HashSet},
    tokens::Tokens,
};
use rayon::prelude::*;
use scribe_parser::{
    parser::{ParserDiagnostics, descent_parser::DescentParser},
    tokenizer::lexer::Lexer,
    when_eval::{CompileConfig, ConfigDecl, ConfigError, prescan::prescan_config},
};
use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool};

use crate::{
    file_loader::FileLoader,
    incremental::{resolve_import, unit_for_path_in},
    load_support::{Cache, ImportResolver, LoadError, SourceArena, TOOL_VERSION, path_to_name},
    module_snapshot::ModuleSnapshot,
    nodes::{
        CanonicalPath, EdgeKind, GraphRefKind, IdentityError, ItemKey, ItemRole, Loaded,
        LocalScopes, ModuleFacts, ModuleIdentityMap, ModuleSymbols, SymbolKind, SymbolName,
        UnitDecl, UnitEntry, UnitId,
    },
};

pub struct CompilationInfo<'a, 'bump> {
    pub modules: Vec<Loaded<'a, 'bump>>,
    pub resolver: ImportResolver,
    pub cache: Cache,
    sources: Arc<SourceArena<'a>>,
}

impl<'a, 'bump> CompilationInfo<'a, 'bump> {
    pub fn sources(&self) -> &SourceArena<'a> {
        &self.sources
    }

    pub fn store_fresh(&mut self) {
        store_fresh(&mut self.cache, &self.modules);
    }
}

#[derive(Debug)]
pub enum GraphBuildError {
    Load(LoadError),
    Identity {
        path: PathBuf,
        source: IdentityError,
    },
}

impl fmt::Display for GraphBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load(e) => write!(f, "{e}"),
            Self::Identity { path, source } => write!(f, "{}: {source}", path.display()),
        }
    }
}

impl std::error::Error for GraphBuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Load(e) => Some(e),
            Self::Identity { source, .. } => Some(source),
        }
    }
}

impl From<LoadError> for GraphBuildError {
    fn from(load_error: LoadError) -> Self {
        Self::Load(load_error)
    }
}

pub struct ParsedModule<'a, 'bump> {
    pub path: CanonicalPath,
    pub source: &'a str,
    pub stmts: Vec<Stmt<'a, 'bump>>,
    pub loaded: Loaded<'a, 'bump>,
}

pub fn walk_imports<'a, 'bump, F: FileLoader>(
    starts: Vec<PathBuf>,
    units: &[UnitDecl],
    file_loader: F,
    sources: &SourceArena<'a>,
    pool: &Arc<StringPool>,
    bump: &'bump GrowableAtomicBump<'bump>,
    lexed: &mut HashMap<CanonicalPath, LexedFile<'a, 'bump>>,
    config: &Arc<CompileConfig>,
) -> Result<Vec<ParsedModule<'a, 'bump>>, LoadError>
where
    'bump: 'a,
{
    let entries: Vec<UnitEntry> = units
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, decl)| UnitEntry {
            id: UnitId(i as _),
            decl,
        })
        .collect();

    let cache = Cache::default();

    let mut seen: HashSet<CanonicalPath> = HashSet::default();
    let mut frontier = Vec::with_capacity(starts.len());
    for start in starts {
        let start = std::fs::canonicalize(&start).unwrap_or(start);
        let start = CanonicalPath::new(start);
        if seen.insert(start.clone()) {
            frontier.push(start.into_path_buf());
        }
    }

    let mut out = Vec::new();
    while !frontier.is_empty() {
        let batch: Vec<_> = std::mem::take(&mut frontier)
            .into_iter()
            .map(|path| {
                let file = lexed.remove(&CanonicalPath::new(path.clone()));
                (path, file)
            })
            .collect();

        let wave = batch
            .into_par_iter()
            .map(|(path, file)| {
                let file = match file {
                    Some(f) => f,
                    None => lex_file(&path, &file_loader, sources, pool, bump)?,
                };
                if let Some(d) = file.decls.iter().find(|d| !config.declares(d.key)) {
                    let e = ConfigError::Undeclared {
                        key: d.key,
                        span: d.span,
                    };
                    return Err(LoadError::config(&path, e));
                }
                let source = file.source;
                let (loaded, stmts) = load_module(&path, file, &cache, pool, bump, config);

                let unit = unit_for_path_in(&entries, &path);
                let mut resolved = Vec::new();
                for imp in &loaded.facts().imports {
                    resolved.extend(resolve_import(&entries, unit, &path, imp.path.path)?);
                }

                let module = ParsedModule {
                    path: CanonicalPath::new(path.clone()),
                    source,
                    stmts: stmts.expect("an empty cache never hits"),
                    loaded,
                };
                Ok((module, resolved))
            })
            .collect::<Result<Vec<_>, LoadError>>()?;

        for (module, resolved) in wave {
            for p in resolved {
                if seen.insert(p.clone()) {
                    frontier.push(p.into_path_buf());
                }
            }
            out.push(module);
        }
    }
    Ok(out)
}

/// The paths a scanned module imports, for [`walk_imports`].
pub fn import_paths(facts: &ModuleFacts<'_, '_>) -> Vec<Vec<StrId>> {
    facts.imports.iter().map(|i| i.path.path.to_vec()).collect()
}

pub fn store_fresh(cache: &mut Cache, modules: &[Loaded<'_, '_>]) {
    let snapshots: Vec<_> = modules
        .par_iter()
        .filter_map(|module| {
            let (hash, facts, tokens) = module.cacheable()?;
            let snapshot = ModuleSnapshot::freeze(facts, tokens).ok()?;
            Some((facts.path.clone(), hash, snapshot))
        })
        .collect();
    for (path, hash, snapshot) in snapshots {
        cache.insert(path, hash, snapshot);
    }
}

pub fn token_fingerprint(src: &str, pool: &Arc<StringPool>) -> u64 {
    let tokens = Lexer::new(pool.clone()).tokenize(src, "");
    let mut hasher = FpHasher::new();
    tokens.stable_hash(&mut hasher);
    hasher.finish_u64()
}

pub struct LexedFile<'a, 'bump> {
    pub source: &'a str,
    pub file_name: &'bump str,
    pub tokens: Tokens<'a>,
    pub hash: u128,
    pub decls: Vec<ConfigDecl<'a>>,
}

pub fn lex_file<'a, 'bump, F: FileLoader>(
    path: &Path,
    loader: &F,
    sources: &SourceArena<'a>,
    pool: &Arc<StringPool>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> Result<LexedFile<'a, 'bump>, LoadError>
where
    'bump: 'a,
{
    let text = loader.load_file(path).map_err(|e| LoadError::io(path, e))?;
    let source: &'a str = sources.add(text);

    let name = path_to_name(path);
    // SAFETY: `name` comes from `to_string_lossy`, so it is valid UTF-8.
    let file_name: &'bump str = unsafe { bump.alloc_bytes_to_str_copy_unchecked(name.as_bytes()) };

    let tokens = Lexer::new(pool.clone()).tokenize(source, file_name);
    let mut hasher = FpHasher::new();
    tokens.stable_hash(&mut hasher);
    let hash = hasher.finish();

    let decls = prescan_config(&tokens).map_err(|e| LoadError::config(path, e))?;

    Ok(LexedFile {
        source,
        file_name,
        tokens,
        hash,
        decls,
    })
}

pub fn lex_all<'a, 'bump, F: FileLoader>(
    paths: &[PathBuf],
    loader: &F,
    sources: &SourceArena<'a>,
    pool: &Arc<StringPool>,
    bump: &'bump GrowableAtomicBump<'bump>,
) -> Result<HashMap<CanonicalPath, LexedFile<'a, 'bump>>, LoadError>
where
    'bump: 'a,
{
    let files = paths
        .par_iter()
        .map(|path| {
            let file = lex_file(path, loader, sources, pool, bump)?;
            Ok((CanonicalPath::new(path.clone()), file))
        })
        .collect::<Result<Vec<_>, LoadError>>()?;
    Ok(files.into_iter().collect())
}

pub(crate) fn load_module<'a, 'bump>(
    path: &Path,
    file: LexedFile<'a, 'bump>,
    cache: &Cache,
    pool: &Arc<StringPool>,
    bump: &'bump GrowableAtomicBump<'bump>,
    config: &Arc<CompileConfig>,
) -> (Loaded<'a, 'bump>, Option<Vec<Stmt<'a, 'bump>>>)
where
    'bump: 'a,
{
    let LexedFile {
        file_name,
        tokens,
        hash,
        ..
    } = file;

    let mut hasher = FpHasher::new();
    hasher.u128(hash);
    hasher.u128(config.fingerprint());
    let hash = hasher.finish();

    if let Some(entry) = cache.get(path)
        && entry.tool_version == TOOL_VERSION
        && entry.content_hash == hash
    {
        if let Ok(facts) = entry
            .snapshot
            .try_thaw(pool, bump, file_name, path, &tokens.tokens)
        {
            return (Loaded::Cached(facts), None);
        }
    }

    let token_slice = bump.alloc_slice_copy(&tokens.tokens);
    let (stmts, errors, warnings) =
        DescentParser::parse(pool.clone(), bump, tokens, config.clone());
    let (stmts, facts) = ModuleFacts::scan(stmts, path.to_path_buf(), pool.clone());

    (
        Loaded::Fresh {
            facts,
            errors: ParserDiagnostics { warnings, errors },
            hash,
            tokens: token_slice,
        },
        Some(stmts),
    )
}

fn symbol_kind(role: ItemRole) -> Option<SymbolKind> {
    match role {
        ItemRole::Module => Some(SymbolKind::Module),
        ItemRole::Static => Some(SymbolKind::Static),
        ItemRole::Const => Some(SymbolKind::Const),
        ItemRole::Type => Some(SymbolKind::Type),
        ItemRole::Interface => Some(SymbolKind::Interface),
        ItemRole::FuncSig | ItemRole::FuncBody => Some(SymbolKind::Function),
        ItemRole::Impl => None,
    }
}

pub(crate) fn build_module_symbols(
    facts: &ModuleFacts<'_, '_>,
    identities: &ModuleIdentityMap,
) -> Result<(ModuleSymbols, LocalScopes), IdentityError> {
    let mut items: HashMap<SymbolName, Vec<ItemKey>> = HashMap::default();
    let mut scopes = LocalScopes::default();
    let mut nested: HashMap<(ItemKey, SymbolName), Vec<ItemKey>> = HashMap::default();
    let mut known: HashMap<SymbolName, Vec<ItemKey>> = HashMap::default();

    for item in &facts.items {
        let local = item.key.item_key;
        let Some(kind) = symbol_kind(local.role) else {
            if let Some(parent) = item.parent {
                scopes.parents.insert(local, parent);
            }
            continue;
        };
        let key = identities.declaration_key(item.key)?;
        let sym = SymbolName {
            name: item.key.name,
            kind,
        };

        match item.parent {
            None => {
                items.entry(sym).or_default().push(key);
                if item.known && matches!(local.role, ItemRole::Type | ItemRole::Interface) {
                    known.entry(sym).or_default().push(key);
                }
            }
            Some(parent) => {
                scopes.parents.insert(local, parent);
                if matches!(parent.role, ItemRole::FuncBody | ItemRole::Module) {
                    scopes.symbols.entry((parent, sym)).or_default().push(key);
                }
                if parent.role == ItemRole::Module {
                    let module_key = identities.item_key(parent)?;
                    nested.entry((module_key, sym)).or_default().push(key);
                }
            }
        }
    }

    Ok((
        ModuleSymbols {
            items,
            nested,
            methods: HashMap::default(),
            known,
        },
        scopes,
    ))
}

pub(crate) fn graph_ref_kind(kind: EdgeKind, owner: ItemRole) -> GraphRefKind {
    match (kind, owner) {
        (EdgeKind::TypeByValue | EdgeKind::Alias, ItemRole::Type) => GraphRefKind::ByValue,
        _ => GraphRefKind::ByPointer,
    }
}
