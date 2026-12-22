use std::{
    fmt,
    ops::{Index, IndexMut},
    path::PathBuf,
    sync::Arc,
};

use ir::{ast::Stmt, hir::Visibility, ir_hasher::HashMap, tokens::Token};

pub use crate::sccs::{Adjacency, Component, Delta, DynScc, SccId};
use crate::{
    cow_map::CowMap,
    graph_resolver::ItemDeclKind,
    impl_head::{ImplHead, ImplSlot},
    report::RenderedDiag,
};
pub use ir::graph_ids::{ItemId, ItemKey, ItemRole, ModuleId};
use rkyv::Archive;
use scribe_parser::parser::ParserDiagnostics;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use ir::{hir::StrId, span::SourceSpan};

macro_rules! define_idx {
    ($($name:ident),+ $(,)?) => {
        $(
            #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord, Default, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
            pub struct $name(pub usize);

            impl<T> Index<$name> for [T] {
                type Output = T;
                #[inline]
                fn index(&self, idx: $name) -> &T { &self[idx.0] }
            }

            impl<T> IndexMut<$name> for [T] {
                #[inline]
                fn index_mut(&mut self, idx: $name) -> &mut T { &mut self[idx.0] }
            }

            impl fmt::Display for $name {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(f, "{}", self.0)
                }
            }
        )+
    };
}

define_idx!(ModuleIdx, ItemIdx, MethodIdx, NodeIdx);

#[derive(Clone, Debug)]
pub enum NodeKind {
    Module {
        module_idx: ModuleIdx,
    },
    TypeDecl {
        module_idx: ModuleIdx,
        item_idx: ItemIdx,
    },
    FuncSig {
        module_idx: ModuleIdx,
        item_idx: ItemIdx,
    },
    FuncBody {
        module_idx: ModuleIdx,
        item_idx: ItemIdx,
    },
    ConstDecl {
        module_idx: ModuleIdx,
        item_idx: ItemIdx,
    },
    InterfaceDecl {
        module_idx: ModuleIdx,
        item_idx: ItemIdx,
    },
    InterfaceImpl {
        module_idx: ModuleIdx,
        item_idx: ItemIdx,
    },
    Method {
        module_idx: ModuleIdx,
        item_idx: ItemIdx,
        method_idx: MethodIdx,
    },
}

impl NodeKind {
    pub fn is_func_body(&self) -> bool {
        matches!(self, NodeKind::FuncBody { .. })
    }
    pub fn is_method(&self) -> bool {
        matches!(self, NodeKind::Method { .. })
    }
    pub fn is_type_decl(&self) -> bool {
        matches!(self, NodeKind::TypeDecl { .. })
    }
    pub fn module_idx(&self) -> ModuleIdx {
        match self {
            NodeKind::Module { module_idx }
            | NodeKind::TypeDecl { module_idx, .. }
            | NodeKind::FuncSig { module_idx, .. }
            | NodeKind::FuncBody { module_idx, .. }
            | NodeKind::ConstDecl { module_idx, .. }
            | NodeKind::InterfaceDecl { module_idx, .. }
            | NodeKind::InterfaceImpl { module_idx, .. }
            | NodeKind::Method { module_idx, .. } => *module_idx,
        }
    }
}

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    Archive,
    Hash,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum EdgeKind {
    Import,
    TypeByValue,
    TypeIndirect,
    Use,
    Call,
    MethodCall,
    Signature,
    Structural,
    ConstEval,
    StaticInit,
    /// The user embeds the target's *definition* by naming a type alias.
    Alias,
}

impl EdgeKind {
    /// A cycle made only of these edges is a compile error (infinite size,
    /// unbounded const evaluation, alias loop).
    pub const fn is_strict(self) -> bool {
        matches!(
            self,
            Self::TypeByValue | Self::ConstEval | Self::StaticInit | Self::Alias
        )
    }

    /// The dependent embeds the target's definition, so whenever the target is
    /// rebuilt (interface *or* body) the dependent must be rebuilt too, and so
    /// must everything that is transparent over the dependent.
    pub const fn is_transparent(self) -> bool {
        matches!(self, Self::ConstEval | Self::StaticInit | Self::Alias)
    }

    /// Edges that make up the call graph (used for recursion groups).
    pub const fn is_call(self) -> bool {
        matches!(self, Self::Call | Self::MethodCall)
    }
}

#[derive(Debug)]
pub struct DepNode<'a> {
    pub idx: NodeIdx,
    pub kind: NodeKind,
    pub hint: Option<StrId>,
    /// Outgoing edges: this node depends on these.
    pub deps: Vec<Edge<'a>>,
    /// Reverse edges: these nodes depend on this one.
    pub rev_deps: Vec<NodeIdx>,
}

impl<'a> DepNode<'a> {
    pub fn new(idx: NodeIdx, kind: NodeKind, hint: Option<StrId>) -> Self {
        DepNode {
            idx,
            kind,
            hint,
            deps: Vec::new(),
            rev_deps: Vec::new(),
        }
    }
}

/// An item identity local to one scanned module revision.
///
/// This is positional and must never be used as persistent graph identity.
#[derive(
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    Debug,
    PartialOrd,
    Ord,
    Default,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub struct ScanItemKey {
    pub item: ItemIdx,
    pub role: ItemRole,
}

#[derive(Clone, Copy)]
pub struct Ctx {
    pub from: NodeIdx,
    pub module: ModuleIdx,
}

#[derive(
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    Debug,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[repr(u8)]
pub enum TypeDeclKind {
    Struct = 1,
    Enum = 2,
    Alias = 3,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MethodKey {
    pub module: ModuleIdx,
    pub item: ItemIdx,
    pub method: MethodIdx,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SymbolKey {
    pub module: ModuleIdx,
    pub name: StrId,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MethodLookupKey {
    pub owner: ItemKey,
    pub name: StrId,
}

#[derive(Default, Clone)]
pub struct ModuleRegistry {
    by_path: CowMap<CanonicalPath, ModuleId>,
    next_id: u32,
}

impl ModuleRegistry {
    pub fn new() -> Self {
        Self {
            by_path: CowMap::default(),
            next_id: 0,
        }
    }

    pub fn get(&self, path: &CanonicalPath) -> Option<ModuleId> {
        self.by_path.get(path).copied()
    }

    pub fn get_or_insert(&mut self, path: CanonicalPath) -> ModuleId {
        if let Some(&id) = self.by_path.get(&path) {
            return id;
        }

        let id = ModuleId(self.next_id);
        self.next_id += 1;

        self.by_path.insert(path, id);
        id
    }

    pub fn iter(&self) -> impl Iterator<Item = (&CanonicalPath, &ModuleId)> {
        self.by_path.iter()
    }

    pub fn len(&self) -> usize {
        self.next_id as usize
    }
}

/// Every piece of shared state a lookup can read.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProbeKey {
    Symbol {
        module: ModuleId,
        sym: SymbolName,
    },
    Package {
        unit: UnitId,
        path: Vec<StrId>,
    },
    Method {
        unit: UnitId,
        owner: TypeIdentity,
        name: StrId,
        interface: bool,
    },
    Reexport {
        module: ModuleId,
        name: StrId,
    },
    /// Which package a module declares (read when comparing packages of two modules,
    /// e.g. for auto-import eligibility).
    ModulePackage(ModuleId),
    /// The set of impls filed under one slot.
    Impls(ImplSlot),
    /// The set of blanket impls, such as `impl<T> Show for T`
    BlanketImpls,
    Known(SymbolName),
}

/// What one resolution pass read and produced besides edges.
#[derive(Clone, Debug, Default)]
pub struct Record {
    pub probes: Vec<ProbeKey>,
    pub missing: Vec<MissingKey>,
    pub diags: Vec<GraphDiagnosticKind>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ContributedMethodInfo {
    pub owner_type: TypeIdentity,
    pub method_name: StrId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MethodContribution {
    pub is_interface: bool,
    pub contributed_method: ContributedMethodInfo,
    pub method_item: ItemKey,
}

/// Everything one owner contributed to shared state, so it can be withdrawn.
#[derive(Clone, Debug, Default)]
pub struct Footprint {
    /// Written when the owner's references (or a module's imports) are resolved.
    pub edges: Record,
    /// Written when an impl owner is indexed into the method index.
    pub index: Record,
    /// What inference read, such as name lookups and impl sets.
    pub analysis: Record,
    pub method_contributions: Vec<MethodContribution>,
    /// This impl owner makes its module auto-imported.
    pub auto_import: bool,
}

/// One illegal cycle, e.g. `A -> B -> C -> A`, with the source location of every
/// edge so it can be reported as "A embeds B here".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleKind {
    TypeLayout,
    ConstEval,
    StaticInit,
    Alias,
    Mixed,
}

#[derive(Clone, Debug)]
pub struct CycleLink<'a> {
    pub from: ItemKey,
    pub to: ItemKey,
    pub edge_kind: EdgeKind,
    pub span: SourceSpan<'a>,
}

#[derive(Clone, Debug)]
pub struct CycleChain<'a> {
    pub kind: CycleKind,
    /// `links[i].to == links[i + 1].from`, and the last `to` is the first `from`.
    pub links: Vec<CycleLink<'a>>,
}

/// An identity for a build/versioning unit. A unit refers to, the application being compiled, the standard library, or one external library dependency.
///
/// A unit may contain one or more source roots and declares which other units it depends on.
#[derive(Eq, Copy, Hash, Clone, PartialEq, Debug, PartialOrd, Ord, Default)]
pub struct UnitId(pub u32);

/// A version counter of how many times the graph itself (not an individual file, item, ...) has been updated.
///
/// Comments and whitespaces will not increment this.
#[derive(Eq, Copy, Hash, Clone, PartialEq, PartialOrd, Ord, Debug, Default)]
pub struct Revision(pub u64);

/// A stable hash of the contents of a file which is based on a normalized representation (not the hash of direct raw source bytes).
///
/// This will exclude whitespace and comments.
#[derive(Eq, Copy, Hash, Clone, PartialEq, Debug, Default)]
pub struct Fingerprint(pub u128);

#[derive(Eq, Copy, Hash, Clone, PartialEq, Debug, Default)]
pub enum ModuleImportMode {
    #[default]
    Local,
    ReExport,
}

#[derive(
    Eq,
    Copy,
    Hash,
    Clone,
    PartialEq,
    Serialize,
    Deserialize,
    Default,
    Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum ExecutionMode {
    /// the item is evaluated/executed in ordinary program execution.
    #[default]
    Runtime,
    /// the item participates in compile-time evaluation/metaprogramming.
    Comptime,
}

#[derive(Eq, Copy, Hash, Clone, PartialEq, Debug)]
pub enum GraphRefKind {
    ByValue,
    ByPointer,
}

/// Facts extracted from one source module which is the graph's input representation for that file.
#[derive(Default)]
pub struct ModuleFacts<'a, 'bump> {
    pub path: PathBuf,
    pub package_facts: Option<PackageFacts<'a, 'bump>>,
    pub item_refs: Vec<ItemRefFacts<'a>>,
    pub imports: Vec<ImportFacts<'a, 'bump>>,
    pub items: Vec<ItemFacts<'a>>,
    pub impls: Vec<ImplFacts<'a>>,
    pub diags: Vec<ScanDiag<'a>>,
    /// Package declarations, item keys, visibilities, signatures, fields, variant types, generic parameters, imports and re-exports of a module.
    pub iface_fp: Fingerprint,
    pub body_fp: Fingerprint,
}

#[derive(Default)]
pub struct ItemFacts<'a> {
    pub key: ScanKey,
    pub parent: Option<ScanItemKey>,
    pub visibility: Visibility,
    pub execution_mode: ExecutionMode,
    pub decl_kind: ItemDeclKind,
    pub span: SourceSpan<'a>,
    pub iface_fp: Fingerprint,
    pub body_fp: Fingerprint,
    pub param_uses: Vec<ScanParamUse>,
    pub lang: Option<StrId>,
    pub known: bool,
}

pub struct ItemRefFacts<'a> {
    /// The declaration that contains the reference.
    pub from: ScanKey,
    /// The reference target, whether it points to a symbol, local, method, etc.
    pub target: ScanRefTarget,
    pub via: Vec<ScanViaArg>,
    /// The kind of edge
    pub edge_kind: EdgeKind,
    pub span: SourceSpan<'a>,
}

/// Facts extracted from a package declaration.
///
/// For example, `package chess.engine` is represented as:
/// `[chess, engine]`.
#[derive(Clone)]
pub struct PackageFacts<'a, 'bump> {
    pub path: &'bump ir::hir::Path<'a, 'bump>,

    /// Location of the package declaration.
    pub span: SourceSpan<'a>,
}

/// Facts extracted from an import declaration.
///
/// For example:
/// `import chess.engine as engine`
pub struct ImportFacts<'a, 'bump> {
    /// The imported module or package path.
    pub path: &'bump ir::hir::Path<'a, 'bump>,

    /// Optional local name introduced by the import.
    ///
    /// For `import chess.engine as engine`, this is `engine`.
    pub alias: Option<StrId>,

    /// Location of the import declaration.
    pub span: SourceSpan<'a>,

    pub scope: Option<ScanItemKey>,
}

#[derive(Clone, Default)]
pub struct ResolvedModule {
    pub symbols: ModuleSymbols,
    pub imports: Vec<ModuleId>,
    /// For a `package.zeta` facade: exported name -> modules it is imported from.
    pub reexports: HashMap<StrId, Vec<ModuleId>>,
    /// Function signature -> its body (same declaration).
    pub sig_to_body: HashMap<ItemKey, ItemKey>,
    /// Imports declared inside a function body, keyed by that body.
    pub local_imports: HashMap<ScanItemKey, Vec<ModuleId>>,
    pub scopes: LocalScopes,
}

#[derive(Default, Clone)]
pub struct LocalScopes {
    pub parents: HashMap<ScanItemKey, ScanItemKey>,
    pub symbols: HashMap<(ScanItemKey, SymbolName), Vec<ItemKey>>,
}

impl LocalScopes {
    pub fn new() -> Self {
        Self {
            parents: HashMap::default(),
            symbols: HashMap::default(),
        }
    }

    /// The function bodies and nested modules enclosing `from` including `from` itself if it is one, innermost first.
    pub fn chain_iter(&self, from: ScanItemKey) -> impl Iterator<Item = ScanItemKey> + '_ {
        std::iter::successors(Some(from), |cur| self.parents.get(cur).copied())
            .filter(|k| matches!(k.role, ItemRole::FuncBody | ItemRole::Module))
    }

    /// The function bodies and nested modules enclosing `from` including `from` itself if it is one, innermost first.
    pub fn chain(&self, from: ScanItemKey) -> Vec<ScanItemKey> {
        self.chain_iter(from).collect()
    }

    pub fn lookup(&self, body: ScanItemKey, sym: SymbolName) -> &[ItemKey] {
        self.symbols
            .get(&(body, sym))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Facts extracted from an implementation declaration.
///
/// Supports both inherent implementations and interface implementations.
///
/// Inherent:
/// `impl ChessBoard { ... }`
///
/// Interface implementation:
/// `impl ChessBoard by Display { ... }`
pub struct ImplFacts<'a> {
    /// Positional identity of the implementation declaration itself.
    pub item: ScanItemKey,

    /// The type being implemented for.
    pub head: ImplHead<ScanRefTarget>,

    /// The implemented interface, if this is a interface implementation.
    pub interface_type: Option<ScanRefTarget>,

    /// Methods declared inside this implementation.
    pub methods: Vec<ScanItemKey>,
    pub span: SourceSpan<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ItemPosition {
    /// Index of the containing top-level item in the module.
    pub item_index: ItemKey,

    /// Index of the method within the implementation, if this is a method.
    pub method_index: Option<usize>,
}

impl ItemPosition {
    pub const fn of_module_item(item_index: ItemKey) -> Self {
        Self {
            item_index,
            method_index: None,
        }
    }

    pub const fn of_impl_method(item_index: ItemKey, method_index: usize) -> Self {
        Self {
            item_index,
            method_index: Some(method_index),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportedCall<'a> {
    pub target: ItemKey,
    pub kind: EdgeKind,
    pub span: SourceSpan<'a>,
}

/// A unit is a set of modules that are versioned and depended upon together, which can be an application, a library or an external dependency.
#[derive(Clone)]
pub struct UnitDecl {
    /// The unit's unique name within this graph, such as the application name like `my_chess_engine` or `std`.
    pub name: StrId,
    /// Canonical directory roots owned by this unit.
    pub roots: Vec<CanonicalPath>,
    /// The units this unit is allowed to depend on.
    pub deps: Vec<UnitDep>,
    /// Readable unit provenance such as `path:./app` or `dependency:llvm_bindings@1.2.3`
    pub origin: UnitOrigin,
    /// Optional prefix for symbols emitted from this unit.
    pub mangle_prefix: Option<StrId>,
}

/// An opaque origin that could be `path:./app` or `dependency:llvm_bindings@1.2.3`
pub type UnitOrigin = Arc<str>;

/// A normalized filesystem path used to identify a module in the dependency graph.
///
/// Different path representations that refer to the same lexical location should
/// produce equal `CanonicalPath` values for reliable keying in hash maps and prevents the same module from being registered more
/// than once under different path representations.
///
/// Normalization defines how relative paths, absolute paths, `.` and `..`
/// components, path separators, and platform-specific case sensitivity are handled and represents it into the "common" path without requiring the path to *actually* exist.
///
/// This means that `./src/..` is the same as `.` or `src/./main.zeta` is the same as `src/main.zeta`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalPath(pub PathBuf);

impl CanonicalPath {
    /// Creates a normalized path.
    ///
    /// Examples:
    /// - `src/./main.zeta` -> `src/main.zeta`
    /// - `src/lib/../main.zeta` -> `src/main.zeta`
    /// - `./` -> `.`
    pub fn new(path: impl AsRef<std::path::Path>) -> Self {
        Self(normalize_lexically(path.as_ref()))
    }

    /// Wraps a path without normalizing it.
    ///
    /// The caller must guarantee that the path already follows
    /// the normalization policy used by this type.
    ///
    /// Violating the invariant cannot cause memory unsafety and therefore this unchecked API is not `unsafe`, but it can cause duplicate graph entries if you're not careful.
    pub fn new_unchecked(path: impl Into<PathBuf>) -> Self {
        Self(path.into())
    }

    /// Returns the underlying path.
    pub fn as_path(&self) -> &std::path::Path {
        &self.0
    }

    /// Consumes this value and returns its underlying PathBuf.
    pub fn into_path_buf(self) -> PathBuf {
        self.0
    }
}

impl AsRef<std::path::Path> for CanonicalPath {
    fn as_ref(&self) -> &std::path::Path {
        self.as_path()
    }
}

impl fmt::Display for CanonicalPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.display())
    }
}

/// Normalizes `.` and `..` components without touching the filesystem.
fn normalize_lexically(path: &std::path::Path) -> PathBuf {
    let mut normalized = PathBuf::new();

    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}

            std::path::Component::ParentDir => {
                if normalized.file_name().is_some() {
                    // Remove the preceding normal component.
                    normalized.pop();
                } else if !normalized.has_root() {
                    // Preserve leading `..` in relative paths.
                    normalized.push("..");
                }
                // For absolute paths, `..` cannot go above the root.
            }

            component => {
                normalized.push(component.as_os_str());
            }
        }
    }

    if normalized.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        normalized
    }
}

/// A dependency between units
#[derive(Clone)]
pub struct UnitDep {
    /// The name of the unit that is depended on.
    pub unit: StrId,
    pub scope: DepScope,
}

#[derive(Clone)]
pub enum DepScope {
    /// Modules must `import` the dependency's packages to use them.
    Explicit,
    /// Something that can be implicitly imported (using the #[known] attribute) --- e.g. `zeta::result.Result`.
    Implicit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Owner {
    Module(ModuleId),
    Item(ItemKey),
    Instance { item: ItemKey, args: Fingerprint },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Edge<'a> {
    pub from: Owner,
    pub to: Target,
    pub edge_kind: EdgeKind,
    pub graph_ref_kind: GraphRefKind,
    pub span: SourceSpan<'a>,
    pub provenance: Provenance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Provenance {
    Syntactic,
    Resolved,
}

#[derive(Clone, Debug)]
pub struct ReverseEdge {
    pub owner: Owner,
    pub kind: EdgeKind,
}

#[derive(Clone, Debug)]
pub struct ModuleDep {
    pub dependent: ModuleId,
    pub kind: EdgeKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    Item(ItemKey),
    Module(ModuleId),
    Missing { scope: ModuleId, what: RefTarget },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MissingKey {
    pub scope: ModuleId,
    pub target: RefTarget,
}

#[derive(Clone, Default)]
pub struct DepGraphCompilation<'a, 'bump> {
    pub revision: Revision,

    pub module_registry: ModuleRegistry,
    pub module_identities: ModuleIdentityState,

    pub modules: Vec<Option<Arc<ModuleEntry<'a, 'bump>>>>,
    pub units: Vec<UnitEntry>,

    pub indices: Indices,
    pub dependencies: DependencyGraph<'a>,

    /// Import-level components (modules).
    pub module_sccs: DynScc<ModuleId>,
    /// Item-level components (every resolved edge kind).
    pub item_sccs: DynScc<ItemKey>,
    /// Illegal cycles, keyed by the item component that contains them.
    pub cycles: CowMap<SccId, Arc<Vec<CycleChain<'a>>>>,

    pub diagnostics: CowMap<ModuleId, Vec<GraphDiagnostic>>,
}

#[derive(Default)]
pub struct ModuleEntry<'a, 'bump> {
    pub id: ModuleId,
    pub unit: UnitId,
    pub import_mode: ModuleImportMode,
    pub decl: Arc<ModuleFacts<'a, 'bump>>,
    pub resolved: ResolvedModule,

    pub source_changed_at: Revision,
    pub iface_changed_at: Revision,
    pub body_changed_at: Revision,
    pub identities: ModuleIdentityMap,
}

#[derive(Clone, Default)]
pub struct DependencyGraph<'a> {
    pub owners: CowMap<Owner, OwnerEdges<'a>>,
    pub reverse: CowMap<Target, SmallVec<ReverseEdge, 2>>,
    pub module_reverse: CowMap<ModuleId, SmallVec<ModuleDep, 4>>,
    pub missing: CowMap<MissingKey, SmallVec<Owner, 2>>,
    pub probes: CowMap<ProbeKey, SmallVec<Owner, 2>>,
    pub footprints: CowMap<Owner, Footprint>,
    pub call_layer: CowMap<ItemKey, Vec<ReportedCall<'a>>>,
    pub call_reverse: CowMap<ItemKey, SmallVec<ItemKey, 2>>,
}

#[derive(Clone)]
pub struct OwnerEdges<'a> {
    pub resolved: Option<Vec<Edge<'a>>>,
    pub syntactic: Vec<Edge<'a>>,
}

#[derive(Clone, Default)]
pub struct ModuleSymbols {
    pub items: HashMap<SymbolName, Vec<ItemKey>>,
    /// Items declared inside a nested `module { }`, keyed by that module's item.
    pub nested: HashMap<(ItemKey, SymbolName), Vec<ItemKey>>,
    pub methods: HashMap<MethodName, Vec<ItemKey>>,
    pub known: HashMap<SymbolName, Vec<ItemKey>>,
}

#[derive(Clone, Default)]
pub struct Indices {
    pub paths: CowMap<CanonicalPath, ModuleId>,
    pub units: UnitIndices,
    pub import_watch: CowMap<CanonicalPath, SmallVec<ModuleId, 2>>,
    pub auto_import: CowMap<ModuleId, u32>,
}

pub enum Loaded<'a, 'bump> {
    Cached(ModuleFacts<'a, 'bump>),
    Fresh {
        facts: ModuleFacts<'a, 'bump>,
        errors: ParserDiagnostics<'a>,
        hash: u128,
        tokens: &'bump [Token<'a>],
    },
}

impl<'a, 'bump> Loaded<'a, 'bump> {
    pub fn facts(&self) -> &ModuleFacts<'a, 'bump> {
        match self {
            Loaded::Cached(facts) => facts,
            Loaded::Fresh { facts, .. } => facts,
        }
    }

    pub fn facts_mut(&mut self) -> &mut ModuleFacts<'a, 'bump> {
        match self {
            Loaded::Cached(facts) => facts,
            Loaded::Fresh { facts, .. } => facts,
        }
    }

    pub fn into_facts(self) -> ModuleFacts<'a, 'bump> {
        match self {
            Loaded::Cached(facts) => facts,
            Loaded::Fresh { facts, .. } => facts,
        }
    }

    pub fn parse_errors(&self) -> Option<&ParserDiagnostics<'a>> {
        match self {
            Loaded::Cached(_) => None,
            Loaded::Fresh { errors, .. } => Some(errors),
        }
    }

    pub fn cacheable(&self) -> Option<(u128, &ModuleFacts<'a, 'bump>, &[Token<'a>])> {
        match self {
            Loaded::Fresh {
                facts,
                hash,
                errors,
                tokens,
            } if !errors.has_errors() => Some((*hash, facts, *tokens)),
            _ => None,
        }
    }
}

#[derive(Clone, Default)]
pub struct UnitIndices {
    pub packages: HashMap<UnitId, PackageIndex>,
    pub methods: HashMap<UnitId, MethodIndex>,
    pub interface_methods: HashMap<UnitId, MethodIndex>,
}

pub type PackageIndex = CowMap<Vec<StrId>, Vec<ModuleId>>;

pub type MethodIndex = CowMap<ContributedMethodInfo, Vec<ItemKey>>;

/// Source-level namespace/category used during name lookup.
///
/// This is deliberately separate from internal compiler roles such as
/// FuncSig and FuncBody.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    Serialize,
    Deserialize,
    Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum SymbolKind {
    Module,
    Static,
    Const,
    Type,
    Interface,
    Function,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SymbolName {
    pub name: StrId,
    pub kind: SymbolKind,
}

/// Identity of a nominal type that can own methods.
///
/// This can be expanded later if methods on other kinds of types
/// need to participate in lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TypeIdentity(pub ItemKey);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MethodName {
    pub owner: TypeIdentity,
    pub name: StrId,
}

/// A syntactic name/path being resolved (graph-facing, stable identities).
///
/// This is also used to track failed lookups so that introducing
/// a previously missing declaration can invalidate its dependents.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RefTarget {
    Name { name: StrId, kind: SymbolKind },
    ValueName(StrId),
    Path(Vec<StrId>),
    Method { owner: TypeIdentity, name: StrId },
    TypeMethod { owner: Vec<StrId>, name: StrId },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ResolvedItem {
    Item(ItemKey),
    Ambiguous(Vec<ItemKey>),
    Missing(RefTarget),
}

#[derive(Clone)]
pub struct UnitEntry {
    pub id: UnitId,
    pub decl: UnitDecl,
}

#[derive(Clone, Debug)]
pub struct GraphDiagnostic {
    pub module: ModuleId,
    pub kind: GraphDiagnosticKind,
}

#[derive(Clone, Debug)]
pub enum GraphDiagnosticKind {
    DuplicateModule,
    DuplicatePackage,
    DuplicateUnit,
    MissingDependency,
    UnitCycle,
    ImportCycle,
    MissingReference,
    AmbiguousReference,
    AmbiguousReexport,
    Analysis(Arc<RenderedDiag>),
}

/// A problem found while scanning one file that doesn't need any other file to detect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanDiag<'a> {
    StrayTopLevel {
        span: SourceSpan<'a>,
    },

    ByValueDyn {
        span: SourceSpan<'a>,
    },

    StructFieldsContainsThis {
        span: SourceSpan<'a>,
    },

    MultiplePackages {
        first: SourceSpan<'a>,
        extra: SourceSpan<'a>,
    },

    MissingFunctionBody {
        span: SourceSpan<'a>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct ScanKey {
    pub name: StrId,
    pub item_key: ScanItemKey,
    pub ordinal: u64,
}

/// One step of a "this edge only exists if..." chain.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ViaArg {
    /// The generic type the argument was passed to.
    pub generic: RefTarget,
    /// Which parameter of that generic the argument fills.
    pub index: u32,
}

/// How a generic item uses one of its own type parameters in its layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamUse {
    /// Index of the parameter in the item's own generic parameter list.
    pub param: u32,
    pub how: ParamHow,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamHow {
    /// The parameter is embedded directly such as `struct Box2<T> { v: T }`.
    Direct,
    /// The parameter is embedded only if every step in the chain embeds its
    /// argument such as `struct W<T> { v: Vec<Option<T>> }`
    Through(Vec<ViaArg>),
}

#[derive(Clone, Debug, PartialEq, Eq, Copy)]
pub enum BodyRule {
    Optional,
    Required,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct ScanTypeIdentity(pub ScanItemKey);

/// Scan-time counterpart of `RefTarget` where methods are owned by positional identities.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum ScanRefTarget {
    Name {
        name: StrId,
        kind: SymbolKind,
    },
    ValueName(StrId),
    Path(Vec<StrId>),
    Method {
        owner: ScanTypeIdentity,
        name: StrId,
    },
    TypeMethod {
        owner: Vec<StrId>,
        name: StrId,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScanViaArg {
    pub generic: ScanRefTarget,
    pub index: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanParamHow {
    Direct,
    Through(Vec<ScanViaArg>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanParamUse {
    pub param: u32,
    pub how: ScanParamHow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DeclarationKey {
    name: StrId,
    role: ItemRole,
    ordinal: u64,
}

#[derive(Default, Clone)]
struct ModuleItemIdentityState {
    /// Declarations present in the previous revision.
    active: HashMap<DeclarationKey, ItemId>,

    next_item_id: u64,
}

/// Owns persistent item identity across revisions of every module.
///
/// This must outlive individual `ModuleEntry` replacements, and per-module state
/// should not be dropped when a module's graph data is retracted.
#[derive(Default, Clone)]
pub struct ModuleIdentityState {
    modules: CowMap<ModuleId, ModuleItemIdentityState>,
}

impl ModuleIdentityState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Matches declarations against the previous revision and assigns persistent IDs to declarations that are new.
    pub fn reconcile(
        &mut self,
        module: ModuleId,
        facts: &ModuleFacts<'_, '_>,
    ) -> Result<ModuleIdentityMap, IdentityError> {
        let state = self.modules.get_or_default(module);

        let mut next_active: HashMap<DeclarationKey, ItemId> = HashMap::default();
        let mut local_items: HashMap<ScanItemKey, ItemId> = HashMap::default();
        let mut decls: HashMap<ItemId, (StrId, u64, ItemRole)> = HashMap::default();

        for item in &facts.items {
            let scan_key = item.key;
            let local_key = scan_key.item_key;

            let declaration = DeclarationKey {
                name: scan_key.name,
                role: local_key.role,
                ordinal: scan_key.ordinal,
            };

            if next_active.contains_key(&declaration) {
                return Err(IdentityError::DuplicateDeclaration {
                    name: declaration.name,
                    role: declaration.role,
                    ordinal: declaration.ordinal,
                });
            }

            if local_items.contains_key(&local_key) {
                return Err(IdentityError::DuplicateLocalItem(local_key));
            }

            let id = match state.active.get(&declaration).copied() {
                Some(existing) => existing,
                None => state.allocate(module)?,
            };

            next_active.insert(declaration, id);
            local_items.insert(local_key, id);
            decls.insert(
                id,
                (declaration.name, declaration.ordinal, declaration.role),
            );
        }

        let identities = ModuleIdentityMap {
            module,
            items: local_items,
            decls,
        };

        // Every positional reference must resolve before we commit anything.
        identities.validate_facts(facts)?;

        // Removed declarations disappear from the matching table, but their
        // IDs are not returned to the allocator.
        state.active = next_active;

        Ok(identities)
    }
}

impl ModuleItemIdentityState {
    fn allocate(&mut self, module: ModuleId) -> Result<ItemId, IdentityError> {
        let id =
            u32::try_from(self.next_item_id).map_err(|_| IdentityError::ItemIdExhausted(module))?;

        self.next_item_id += 1;

        Ok(ItemId(id))
    }
}

/// Maps positional scan identities to persistent graph identities.
#[derive(Default, Clone)]
pub struct ModuleIdentityMap {
    pub(crate) module: ModuleId,
    pub(crate) items: HashMap<ScanItemKey, ItemId>,
    pub(crate) decls: HashMap<ItemId, (StrId, u64, ItemRole)>,
}

impl ModuleIdentityMap {
    pub fn module(&self) -> ModuleId {
        self.module
    }

    /// Every item this module owns (persistent identities).
    pub fn owned_keys(&self) -> impl Iterator<Item = ItemKey> + '_ {
        self.items.iter().map(|(scan, id)| ItemKey {
            module: self.module,
            item: *id,
            role: scan.role,
        })
    }

    /// The `(name, ordinal, role)` an item was declared with.
    pub fn describe(&self, key: ItemKey) -> Option<(StrId, u64, ItemRole)> {
        if key.module != self.module {
            return None;
        }
        self.decls.get(&key.item).copied()
    }

    pub fn item_key(&self, scan_key: ScanItemKey) -> Result<ItemKey, IdentityError> {
        let item = self
            .items
            .get(&scan_key)
            .copied()
            .ok_or(IdentityError::UnknownLocalItem(scan_key))?;

        Ok(ItemKey {
            module: self.module,
            item,
            role: scan_key.role,
        })
    }

    pub fn declaration_key(&self, scan_key: ScanKey) -> Result<ItemKey, IdentityError> {
        self.item_key(scan_key.item_key)
    }

    pub fn target(&self, target: &ScanRefTarget) -> Result<RefTarget, IdentityError> {
        Ok(match target {
            ScanRefTarget::Name { name, kind } => RefTarget::Name {
                name: *name,
                kind: *kind,
            },

            ScanRefTarget::ValueName(name) => RefTarget::ValueName(*name),

            ScanRefTarget::Path(path) => RefTarget::Path(path.clone()),

            ScanRefTarget::Method { owner, name } => RefTarget::Method {
                owner: TypeIdentity(self.item_key(owner.0)?),
                name: *name,
            },

            ScanRefTarget::TypeMethod { owner, name } => RefTarget::TypeMethod {
                owner: owner.clone(),
                name: *name,
            },
        })
    }

    pub fn via(&self, via: &[ScanViaArg]) -> Result<Vec<ViaArg>, IdentityError> {
        via.iter()
            .map(|argument| {
                Ok(ViaArg {
                    generic: self.target(&argument.generic)?,
                    index: argument.index,
                })
            })
            .collect()
    }

    pub fn param_uses(&self, usages: &[ScanParamUse]) -> Result<Vec<ParamUse>, IdentityError> {
        usages
            .iter()
            .map(|usage| {
                Ok(ParamUse {
                    param: usage.param,
                    how: match &usage.how {
                        ScanParamHow::Direct => ParamHow::Direct,
                        ScanParamHow::Through(via) => ParamHow::Through(self.via(via)?),
                    },
                })
            })
            .collect()
    }

    fn validate_target(&self, target: &ScanRefTarget) -> Result<(), IdentityError> {
        if let ScanRefTarget::Method { owner, .. } = target {
            self.item_key(owner.0)?;
        }

        Ok(())
    }

    fn validate_via(&self, via: &[ScanViaArg]) -> Result<(), IdentityError> {
        for argument in via {
            self.validate_target(&argument.generic)?;
        }

        Ok(())
    }

    /// Checks that every positional item reference in `facts` has a stable identity.
    fn validate_facts(&self, facts: &ModuleFacts<'_, '_>) -> Result<(), IdentityError> {
        for reference in &facts.item_refs {
            self.item_key(reference.from.item_key)?;
            self.validate_target(&reference.target)?;
            self.validate_via(&reference.via)?;
        }

        for item in &facts.items {
            for usage in &item.param_uses {
                if let ScanParamHow::Through(via) = &usage.how {
                    self.validate_via(via)?;
                }
            }
        }

        for implementation in &facts.impls {
            self.item_key(implementation.item)?;
            if let ImplHead::Nominal(target) = &implementation.head {
                self.validate_target(target)?;
            }

            if let Some(interface_type) = &implementation.interface_type {
                self.validate_target(interface_type)?;
            }

            for method in &implementation.methods {
                self.item_key(*method)?;
            }
        }

        Ok(())
    }
}

#[derive(Debug)]
pub enum IdentityError {
    DuplicateDeclaration {
        name: StrId,
        role: ItemRole,
        ordinal: u64,
    },
    DuplicateLocalItem(ScanItemKey),
    UnknownLocalItem(ScanItemKey),
    ItemIdExhausted(ModuleId),
}

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateDeclaration { role, ordinal, .. } => write!(
                f,
                "duplicate declaration of role `{role}` with ordinal {ordinal}"
            ),
            Self::DuplicateLocalItem(key) => {
                write!(f, "duplicate local item {} ({})", key.item, key.role)
            }
            Self::UnknownLocalItem(key) => write!(
                f,
                "reference to unregistered local item {} ({})",
                key.item, key.role
            ),
            Self::ItemIdExhausted(module) => {
                write!(f, "item id space exhausted for module {module}")
            }
        }
    }
}

impl std::error::Error for IdentityError {}

pub struct AstModule<'a, 'bump> {
    pub name: StrId,
    pub path: PathBuf,
    pub stmts: &'bump [Stmt<'a, 'bump>],
}
