use std::{collections::HashMap, path::Path};

use ir::{
    hir::{StrId, Visibility},
    span::SourceSpan,
    tokens::Token,
};
use rkyv::{Archive, Deserialize, Serialize};
use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool};

use crate::{
    graph_resolver::ItemDeclKind,
    impl_head::{HeadKey, ImplHead},
    nodes::{
        EdgeKind, ExecutionMode, Fingerprint, ImplFacts, ImportFacts, ItemFacts, ItemIdx,
        ItemRefFacts, ItemRole, ModuleFacts, PackageFacts, ScanDiag, ScanItemKey, ScanKey,
        ScanParamHow, ScanParamUse, ScanRefTarget, ScanTypeIdentity, ScanViaArg, SymbolKind,
    },
};

type ModSnapStringIdx = u32;
type ModSnapTokenIdx = u32;

#[derive(Archive, Serialize, Deserialize)]
pub struct ModuleSnapshot {
    strings: Vec<String>,
    package: Option<PackageSnap>,
    refs: Vec<RefSnap>,
    imports: Vec<ImportSnap>,
    items: Vec<ItemSnap>,
    impls: Vec<ImplSnap>,
    diags: Vec<DiagSnap>,
    iface_fp: u128,
    body_fp: u128,
    token_count: ModSnapTokenIdx,
}

#[derive(Archive, Serialize, Deserialize, Clone, Copy)]
enum SpanPointSnap {
    TokenStart(ModSnapTokenIdx),
    TokenEnd(ModSnapTokenIdx),
    Missing,
}

#[derive(Archive, Serialize, Deserialize, Clone, Copy)]
pub struct SpanSnap {
    start: SpanPointSnap,
    end: SpanPointSnap,
}

#[derive(Archive, Serialize, Deserialize)]
struct PathSnap {
    segments: Vec<ModSnapStringIdx>,
    member: Option<ModSnapStringIdx>,
    span: SpanSnap,
}

#[derive(Archive, Serialize, Deserialize)]
struct ScanKeySnap {
    name: ModSnapStringIdx,
    item: u32,
    role: ItemRole,
    ordinal: u64,
}

#[derive(Archive, Serialize, Deserialize)]
pub struct ScanItemKeySnap {
    item: u32,
    role: ItemRole,
}

#[derive(Archive, Serialize, Deserialize)]
pub enum RefTargetSnap {
    Name {
        name: ModSnapStringIdx,
        kind: SymbolKind,
    },
    ValueName(ModSnapStringIdx),
    Path(Vec<ModSnapStringIdx>),
    Method {
        owner: ScanItemKeySnap,
        name: ModSnapStringIdx,
    },
    TypeMethod {
        owner: Vec<ModSnapStringIdx>,
        name: ModSnapStringIdx,
    },
}

#[derive(Archive, Serialize, Deserialize)]
struct ViaSnap {
    generic: RefTargetSnap,
    index: u32,
}

#[derive(Archive, Serialize, Deserialize)]
struct RefSnap {
    from: ScanKeySnap,
    target: RefTargetSnap,
    via: Vec<ViaSnap>,
    edge_kind: EdgeKind,
    span: SpanSnap,
}

#[derive(Archive, Serialize, Deserialize)]
enum ParamHowSnap {
    Direct,
    Through(Vec<ViaSnap>),
}

#[derive(Archive, Serialize, Deserialize)]
struct ParamUseSnap {
    param: u32,
    how: ParamHowSnap,
}

#[derive(Archive, Serialize, Deserialize)]
struct ItemSnap {
    key: ScanKeySnap,
    parent: Option<ScanItemKeySnap>,
    visibility: Visibility,
    execution_mode: ExecutionMode,
    span: SpanSnap,
    iface_fp: u128,
    body_fp: u128,
    param_uses: Vec<ParamUseSnap>,
    decl_kind: ItemDeclKind,
    lang: Option<ModSnapStringIdx>,
    known: bool,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ImplSnap {
    item: ScanItemKeySnap,
    head: ImplHeadSnap,
    interface_type: Option<RefTargetSnap>,
    methods: Vec<ScanItemKeySnap>,
    span: SpanSnap,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum ImplHeadSnap {
    Nominal(RefTargetSnap),
    Builtin(u16),
    Blanket,
}

#[derive(Archive, Serialize, Deserialize)]
struct ImportSnap {
    path: PathSnap,
    alias: Option<ModSnapStringIdx>,
    span: SpanSnap,
    scope: Option<ScanItemKeySnap>,
}

#[derive(Archive, Serialize, Deserialize)]
struct PackageSnap {
    path: PathSnap,
    span: SpanSnap,
}

#[derive(Archive, Serialize, Deserialize)]
enum DiagSnap {
    StrayTopLevel { span: SpanSnap },
    ByValueDyn { span: SpanSnap },
    StructFieldsContainsThis { span: SpanSnap },
    MultiplePackages { first: SpanSnap, extra: SpanSnap },
    MissingFunctionBody { span: SpanSnap },
}

fn snapshot_item_index(index: ItemIdx) -> u32 {
    u32::try_from(index.0).expect("module snapshot item index exceeds u32::MAX")
}

/// An invalid snapshot or a source span that cannot be represented by token anchors.
#[derive(Debug)]
pub enum SnapshotError {
    InvalidStringIndex {
        index: u32,
        strings_len: usize,
    },
    InvalidTokenIndex {
        index: u32,
        tokens_len: usize,
    },
    UnmappedSpanPoint {
        line: usize,
        column: usize,
    },
    TokenIndexOverflow {
        index: usize,
    },
    TokenCountMismatch {
        snapshot_count: u32,
        current_count: usize,
    },
    InconsistentDeclKind {
        item: u32,
        role: ItemRole,
    },
    BadHeadCode(u16),
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidStringIndex { index, strings_len } => write!(
                f,
                "module snapshot string index {index} is out of bounds (string table has {strings_len} entries)"
            ),
            Self::InvalidTokenIndex { index, tokens_len } => write!(
                f,
                "module snapshot token index {index} is out of bounds (token stream has {tokens_len} entries)"
            ),
            Self::UnmappedSpanPoint { line, column } => write!(
                f,
                "cannot map source span point at {line}:{column} to a token boundary"
            ),
            Self::TokenIndexOverflow { index } => write!(
                f,
                "token index {index} exceeds the module snapshot index limit"
            ),
            Self::TokenCountMismatch {
                snapshot_count,
                current_count,
            } => write!(
                f,
                "module snapshot expects {snapshot_count} tokens, but current token stream has {current_count}"
            ),
            Self::InconsistentDeclKind { item, role } => write!(
                f,
                "module snapshot item {item} has role `{role}` but an inconsistent declaration kind"
            ),
            Self::BadHeadCode(code) => {
                write!(f, "module snapshot has an unknown impl head code {code}")
            }
        }
    }
}

impl std::error::Error for SnapshotError {}

#[derive(Clone, Copy)]
enum SpanEnd {
    Start,
    End,
}

struct Freezer {
    strings: Vec<String>,
    index: HashMap<String, ModSnapStringIdx>,
    token_starts: HashMap<(usize, usize), ModSnapTokenIdx>,
    token_ends: HashMap<(usize, usize), ModSnapTokenIdx>,
}

impl Freezer {
    fn new(tokens: &[Token<'_>]) -> Result<Self, SnapshotError> {
        let mut token_starts = HashMap::with_capacity(tokens.len());
        let mut token_ends = HashMap::with_capacity(tokens.len());

        for (index, token) in tokens.iter().enumerate() {
            let index_u32 = ModSnapTokenIdx::try_from(index)
                .map_err(|_| SnapshotError::TokenIndexOverflow { index })?;
            let span = token.span;

            token_starts
                .entry((span.line, span.column))
                .or_insert(index_u32);
            token_ends
                .entry((span.end_line, span.end_column))
                .or_insert(index_u32);
        }

        Ok(Self {
            strings: Vec::new(),
            index: HashMap::new(),
            token_starts,
            token_ends,
        })
    }

    fn insert_string(&mut self, id: StrId) -> ModSnapStringIdx {
        let text = id.as_str();
        if let Some(&index) = self.index.get(text) {
            return index;
        }

        let index = ModSnapStringIdx::try_from(self.strings.len())
            .expect("module snapshot contains more than u32::MAX distinct strings");
        self.strings.push(text.to_owned());
        self.index.insert(text.to_owned(), index);
        index
    }

    fn point(
        &self,
        line: usize,
        column: usize,
        which: SpanEnd,
    ) -> Result<SpanPointSnap, SnapshotError> {
        if line == 0 && column == 0 {
            return Ok(SpanPointSnap::Missing);
        }

        let position = (line, column);
        let start = self
            .token_starts
            .get(&position)
            .copied()
            .map(SpanPointSnap::TokenStart);
        let end = self
            .token_ends
            .get(&position)
            .copied()
            .map(SpanPointSnap::TokenEnd);

        let anchor = match which {
            SpanEnd::Start => start.or(end),
            SpanEnd::End => end.or(start),
        };

        anchor.ok_or(SnapshotError::UnmappedSpanPoint { line, column })
    }

    fn span(&self, span: &SourceSpan<'_>) -> Result<SpanSnap, SnapshotError> {
        let start = self.point(span.line, span.column, SpanEnd::Start)?;
        let end = if (span.line, span.column) == (span.end_line, span.end_column) {
            start
        } else {
            self.point(span.end_line, span.end_column, SpanEnd::End)?
        };

        Ok(SpanSnap { start, end })
    }

    fn scan_key(&mut self, key: ScanKey) -> ScanKeySnap {
        ScanKeySnap {
            name: self.insert_string(key.name),
            item: snapshot_item_index(key.item_key.item),
            role: key.item_key.role,
            ordinal: key.ordinal,
        }
    }

    fn path(&mut self, path: &ir::hir::Path<'_, '_>) -> Result<PathSnap, SnapshotError> {
        Ok(PathSnap {
            segments: path
                .path
                .iter()
                .map(|segment| self.insert_string(*segment))
                .collect(),
            member: path.member.map(|member| self.insert_string(member)),
            span: self.span(&path.span)?,
        })
    }

    fn item_key(&self, key: ScanItemKey) -> ScanItemKeySnap {
        ScanItemKeySnap {
            item: snapshot_item_index(key.item),
            role: key.role,
        }
    }

    fn target(&mut self, target: &ScanRefTarget) -> RefTargetSnap {
        match target {
            ScanRefTarget::Name { name, kind } => RefTargetSnap::Name {
                name: self.insert_string(*name),
                kind: *kind,
            },
            ScanRefTarget::ValueName(name) => RefTargetSnap::ValueName(self.insert_string(*name)),
            ScanRefTarget::Path(path) => RefTargetSnap::Path(
                path.iter()
                    .map(|segment| self.insert_string(*segment))
                    .collect(),
            ),
            ScanRefTarget::Method { owner, name } => RefTargetSnap::Method {
                owner: self.item_key(owner.0),
                name: self.insert_string(*name),
            },
            ScanRefTarget::TypeMethod { owner, name } => RefTargetSnap::TypeMethod {
                owner: owner.iter().map(|s| self.insert_string(*s)).collect(),
                name: self.insert_string(*name),
            },
        }
    }

    fn impl_head(&mut self, head: &ImplHead<ScanRefTarget>) -> ImplHeadSnap {
        match head {
            ImplHead::Nominal(target) => ImplHeadSnap::Nominal(self.target(target)),
            ImplHead::Builtin(key) => ImplHeadSnap::Builtin(key.to_code()),
            ImplHead::Blanket => ImplHeadSnap::Blanket,
        }
    }

    fn via(&mut self, via: &[ScanViaArg]) -> Vec<ViaSnap> {
        via.iter()
            .map(|argument| ViaSnap {
                generic: self.target(&argument.generic),
                index: argument.index,
            })
            .collect()
    }
}

impl ModuleSnapshot {
    pub fn freeze(
        facts: &ModuleFacts<'_, '_>,
        tokens: &[Token<'_>],
    ) -> Result<Self, SnapshotError> {
        let mut freezer = Freezer::new(tokens)?;

        let package = facts
            .package_facts
            .as_ref()
            .map(|package| {
                Ok(PackageSnap {
                    path: freezer.path(package.path)?,
                    span: freezer.span(&package.span)?,
                })
            })
            .transpose()?;

        let refs = facts
            .item_refs
            .iter()
            .map(|reference| {
                Ok(RefSnap {
                    from: freezer.scan_key(reference.from),
                    target: freezer.target(&reference.target),
                    via: freezer.via(&reference.via),
                    edge_kind: reference.edge_kind,
                    span: freezer.span(&reference.span)?,
                })
            })
            .collect::<Result<Vec<_>, SnapshotError>>()?;

        let imports = facts
            .imports
            .iter()
            .map(|import| {
                Ok(ImportSnap {
                    path: freezer.path(import.path)?,
                    alias: import.alias.map(|alias| freezer.insert_string(alias)),
                    scope: import.scope.map(|s| freezer.item_key(s)),
                    span: freezer.span(&import.span)?,
                })
            })
            .collect::<Result<Vec<_>, SnapshotError>>()?;

        let items = facts
            .items
            .iter()
            .map(|item| {
                let param_uses = item
                    .param_uses
                    .iter()
                    .map(|usage| ParamUseSnap {
                        param: usage.param,
                        how: match &usage.how {
                            ScanParamHow::Direct => ParamHowSnap::Direct,
                            ScanParamHow::Through(via) => ParamHowSnap::Through(freezer.via(via)),
                        },
                    })
                    .collect();

                Ok(ItemSnap {
                    key: freezer.scan_key(item.key),
                    parent: item.parent.map(|p| freezer.item_key(p)),
                    visibility: item.visibility,
                    execution_mode: item.execution_mode,
                    span: freezer.span(&item.span)?,
                    iface_fp: item.iface_fp.0,
                    body_fp: item.body_fp.0,
                    param_uses,
                    decl_kind: item.decl_kind,
                    lang: item.lang.map(|lang| freezer.insert_string(lang)),
                    known: item.known,
                })
            })
            .collect::<Result<Vec<_>, SnapshotError>>()?;

        let impls = facts
            .impls
            .iter()
            .map(|implementation| {
                Ok(ImplSnap {
                    item: freezer.item_key(implementation.item),
                    head: freezer.impl_head(&implementation.head),
                    interface_type: implementation
                        .interface_type
                        .as_ref()
                        .map(|target| freezer.target(target)),
                    methods: implementation
                        .methods
                        .iter()
                        .map(|method| freezer.item_key(*method))
                        .collect(),
                    span: freezer.span(&implementation.span)?,
                })
            })
            .collect::<Result<Vec<_>, SnapshotError>>()?;

        let diags = facts
            .diags
            .iter()
            .map(|diagnostic| {
                Ok(match diagnostic {
                    ScanDiag::StrayTopLevel { span } => DiagSnap::StrayTopLevel {
                        span: freezer.span(span)?,
                    },
                    ScanDiag::ByValueDyn { span } => DiagSnap::ByValueDyn {
                        span: freezer.span(span)?,
                    },
                    ScanDiag::StructFieldsContainsThis { span } => {
                        DiagSnap::StructFieldsContainsThis {
                            span: freezer.span(span)?,
                        }
                    }
                    ScanDiag::MultiplePackages { first, extra } => DiagSnap::MultiplePackages {
                        first: freezer.span(first)?,
                        extra: freezer.span(extra)?,
                    },
                    ScanDiag::MissingFunctionBody { span } => DiagSnap::MissingFunctionBody {
                        span: freezer.span(span)?,
                    },
                })
            })
            .collect::<Result<Vec<_>, SnapshotError>>()?;

        Ok(Self {
            strings: freezer.strings,
            package,
            refs,
            imports,
            items,
            impls,
            diags,
            iface_fp: facts.iface_fp.0,
            body_fp: facts.body_fp.0,
            token_count: ModSnapTokenIdx::try_from(tokens.len()).map_err(|_| {
                SnapshotError::TokenIndexOverflow {
                    index: tokens.len(),
                }
            })?,
        })
    }

    pub fn try_thaw<'a, 'bump>(
        &self,
        pool: &StringPool,
        bump: &'bump GrowableAtomicBump<'bump>,
        file_name: &'a str,
        path: &Path,
        tokens: &[Token<'_>],
    ) -> Result<ModuleFacts<'a, 'bump>, SnapshotError> {
        if self.token_count as usize != tokens.len() {
            return Err(SnapshotError::TokenCountMismatch {
                snapshot_count: self.token_count,
                current_count: tokens.len(),
            });
        }

        let thawer = Thawer {
            ids: self
                .strings
                .iter()
                .map(|text| StrId(pool.intern(text)))
                .collect(),
            bump,
            file_name,
            tokens,
        };

        Ok(ModuleFacts {
            path: path.to_path_buf(),
            package_facts: self
                .package
                .as_ref()
                .map(|package| {
                    Ok(PackageFacts {
                        path: thawer.path(&package.path)?,
                        span: thawer.span(package.span)?,
                    })
                })
                .transpose()?,
            item_refs: self
                .refs
                .iter()
                .map(|reference| {
                    Ok(ItemRefFacts {
                        from: thawer.scan_key(&reference.from)?,
                        target: thawer.target(&reference.target)?,
                        via: thawer.via(&reference.via)?,
                        edge_kind: reference.edge_kind,
                        span: thawer.span(reference.span)?,
                    })
                })
                .collect::<Result<Vec<_>, SnapshotError>>()?,
            imports: self
                .imports
                .iter()
                .map(|import| {
                    Ok(ImportFacts {
                        path: thawer.path(&import.path)?,
                        alias: import.alias.map(|alias| thawer.id(alias)).transpose()?,
                        scope: import.scope.as_ref().map(|s| thawer.item_key(s)),
                        span: thawer.span(import.span)?,
                    })
                })
                .collect::<Result<Vec<_>, SnapshotError>>()?,
            items: self
                .items
                .iter()
                .map(|item| {
                    if let ItemDeclKind::TypeAlias(_) = item.decl_kind
                        && (item.key.role == ItemRole::Type)
                    {
                        return Err(SnapshotError::InconsistentDeclKind {
                            item: item.key.item,
                            role: item.key.role,
                        });
                    }

                    let param_uses = item
                        .param_uses
                        .iter()
                        .map(|usage| {
                            Ok(ScanParamUse {
                                param: usage.param,
                                how: match &usage.how {
                                    ParamHowSnap::Direct => ScanParamHow::Direct,
                                    ParamHowSnap::Through(via) => {
                                        ScanParamHow::Through(thawer.via(via)?)
                                    }
                                },
                            })
                        })
                        .collect::<Result<Vec<_>, SnapshotError>>()?;

                    Ok(ItemFacts {
                        key: thawer.scan_key(&item.key)?,
                        parent: item.parent.as_ref().map(|p| thawer.item_key(p)),
                        visibility: item.visibility,
                        execution_mode: item.execution_mode,
                        span: thawer.span(item.span)?,
                        iface_fp: Fingerprint(item.iface_fp),
                        body_fp: Fingerprint(item.body_fp),
                        param_uses,
                        decl_kind: item.decl_kind,
                        lang: item.lang.map(|lang| thawer.id(lang).ok()).flatten(),
                        known: item.known,
                    })
                })
                .collect::<Result<Vec<_>, SnapshotError>>()?,
            impls: self
                .impls
                .iter()
                .map(|implementation| {
                    Ok(ImplFacts {
                        item: thawer.item_key(&implementation.item),
                        head: thawer.impl_head(&implementation.head)?,
                        interface_type: implementation
                            .interface_type
                            .as_ref()
                            .map(|target| thawer.target(target))
                            .transpose()?,
                        methods: implementation
                            .methods
                            .iter()
                            .map(|method| thawer.item_key(method))
                            .collect(),
                        span: thawer.span(implementation.span)?,
                    })
                })
                .collect::<Result<Vec<_>, SnapshotError>>()?,
            diags: self
                .diags
                .iter()
                .map(|diagnostic| thawer.diag(diagnostic))
                .collect::<Result<Vec<_>, SnapshotError>>()?,
            iface_fp: Fingerprint(self.iface_fp),
            body_fp: Fingerprint(self.body_fp),
        })
    }

    pub fn thaw<'a, 'bump>(
        &self,
        pool: &StringPool,
        bump: &'bump GrowableAtomicBump<'bump>,
        file_name: &'a str,
        path: &Path,
        tokens: &[Token<'_>],
    ) -> ModuleFacts<'a, 'bump> {
        self.try_thaw(pool, bump, file_name, path, tokens)
            .expect("failed to thaw module snapshot")
    }
}

struct Thawer<'a, 'bump, 'tokens, 'token_source> {
    ids: Vec<StrId>,
    bump: &'bump GrowableAtomicBump<'bump>,
    file_name: &'a str,
    tokens: &'tokens [Token<'token_source>],
}

impl<'a, 'bump, 'tokens, 'token_source> Thawer<'a, 'bump, 'tokens, 'token_source> {
    fn id(&self, index: ModSnapStringIdx) -> Result<StrId, SnapshotError> {
        self.ids
            .get(index as usize)
            .copied()
            .ok_or(SnapshotError::InvalidStringIndex {
                index,
                strings_len: self.ids.len(),
            })
    }

    fn point(&self, point: SpanPointSnap) -> Result<(usize, usize), SnapshotError> {
        match point {
            SpanPointSnap::Missing => Ok((0, 0)),
            SpanPointSnap::TokenStart(index) => {
                let token =
                    self.tokens
                        .get(index as usize)
                        .ok_or(SnapshotError::InvalidTokenIndex {
                            index,
                            tokens_len: self.tokens.len(),
                        })?;
                Ok((token.span.line, token.span.column))
            }
            SpanPointSnap::TokenEnd(index) => {
                let token =
                    self.tokens
                        .get(index as usize)
                        .ok_or(SnapshotError::InvalidTokenIndex {
                            index,
                            tokens_len: self.tokens.len(),
                        })?;
                Ok((token.span.end_line, token.span.end_column))
            }
        }
    }

    fn span(&self, span: SpanSnap) -> Result<SourceSpan<'a>, SnapshotError> {
        let (line, column) = self.point(span.start)?;
        let (end_line, end_column) = self.point(span.end)?;

        Ok(SourceSpan {
            file_name: self.file_name,
            line,
            column,
            end_line,
            end_column,
        })
    }

    fn item_key(&self, key: &ScanItemKeySnap) -> ScanItemKey {
        ScanItemKey {
            item: ItemIdx(key.item as usize),
            role: key.role,
        }
    }

    fn scan_key(&self, k: &ScanKeySnap) -> Result<ScanKey, SnapshotError> {
        Ok(ScanKey {
            name: self.id(k.name)?,
            item_key: ScanItemKey {
                item: ItemIdx(k.item as usize),
                role: k.role,
            },
            ordinal: k.ordinal,
        })
    }

    fn target(&self, t: &RefTargetSnap) -> Result<ScanRefTarget, SnapshotError> {
        Ok(match t {
            RefTargetSnap::Name { name, kind } => ScanRefTarget::Name {
                name: self.id(*name)?,
                kind: *kind,
            },
            RefTargetSnap::ValueName(name) => ScanRefTarget::ValueName(self.id(*name)?),
            RefTargetSnap::Path(path) => ScanRefTarget::Path(
                path.iter()
                    .map(|index| self.id(*index))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            RefTargetSnap::Method { owner, name } => ScanRefTarget::Method {
                owner: ScanTypeIdentity(self.item_key(owner)),
                name: self.id(*name)?,
            },
            RefTargetSnap::TypeMethod { owner, name } => ScanRefTarget::TypeMethod {
                owner: owner
                    .iter()
                    .map(|i| self.id(*i))
                    .collect::<Result<Vec<_>, _>>()?,
                name: self.id(*name)?,
            },
        })
    }

    fn via(&self, v: &[ViaSnap]) -> Result<Vec<ScanViaArg>, SnapshotError> {
        v.iter()
            .map(|argument| {
                Ok(ScanViaArg {
                    generic: self.target(&argument.generic)?,
                    index: argument.index,
                })
            })
            .collect()
    }

    fn path(&self, p: &PathSnap) -> Result<&'bump ir::hir::Path<'a, 'bump>, SnapshotError> {
        let segments: Vec<StrId> = p
            .segments
            .iter()
            .map(|index| self.id(*index))
            .collect::<Result<Vec<_>, _>>()?;
        let segs: &'bump [StrId] = self.bump.alloc_slice(&segments);

        Ok(self.bump.alloc_value(ir::hir::Path {
            path: segs,
            member: p.member.map(|member| self.id(member)).transpose()?,
            span: self.span(p.span)?,
        }))
    }

    fn diag(&self, diagnostic: &DiagSnap) -> Result<ScanDiag<'a>, SnapshotError> {
        Ok(match diagnostic {
            DiagSnap::StrayTopLevel { span } => ScanDiag::StrayTopLevel {
                span: self.span(*span)?,
            },
            DiagSnap::ByValueDyn { span } => ScanDiag::ByValueDyn {
                span: self.span(*span)?,
            },
            DiagSnap::StructFieldsContainsThis { span } => ScanDiag::StructFieldsContainsThis {
                span: self.span(*span)?,
            },
            DiagSnap::MultiplePackages { first, extra } => ScanDiag::MultiplePackages {
                first: self.span(*first)?,
                extra: self.span(*extra)?,
            },
            DiagSnap::MissingFunctionBody { span } => ScanDiag::MissingFunctionBody {
                span: self.span(*span)?,
            },
        })
    }

    fn impl_head(&self, head: &ImplHeadSnap) -> Result<ImplHead<ScanRefTarget>, SnapshotError> {
        Ok(match head {
            ImplHeadSnap::Nominal(target) => ImplHead::Nominal(self.target(target)?),
            ImplHeadSnap::Builtin(code) => ImplHead::Builtin(
                HeadKey::from_code(*code).ok_or(SnapshotError::BadHeadCode(*code))?,
            ),
            ImplHeadSnap::Blanket => ImplHead::Blanket,
        })
    }
}
