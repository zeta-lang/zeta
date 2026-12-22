use std::path::PathBuf;

use ir::hir::{JoinStr, StrId};
use ir::span::SourceSpan;
use zetaruntime::string_pool::StringPool;

use crate::{lookup::resolve_in_module, nodes::*};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionRef {
    pub sig: ItemKey,
    pub body: Option<ItemKey>,
}

#[derive(Debug)]
pub struct PackageMismatch {
    pub module: ModuleId,
    pub file_path: PathBuf,
    pub declared_package: String,
    pub expected_package: String,
}

impl std::fmt::Display for PackageMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: package mismatch: declared as `package {};`, but its location under \
             the source root implies `package {};`",
            self.file_path.display(),
            self.declared_package,
            self.expected_package,
        )
    }
}

fn single(v: Vec<ItemKey>) -> Option<ItemKey> {
    (v.len() == 1).then(|| v[0])
}

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    pub fn find_module_symbols(
        &self,
        m: ModuleId,
    ) -> impl Iterator<Item = (SymbolName, &[ItemKey])> + '_ {
        self.get_entry(m).into_iter().flat_map(|e| {
            e.resolved
                .symbols
                .items
                .iter()
                .map(|(sym, keys)| (*sym, keys.as_slice()))
        })
    }

    pub fn resolve_item_in_module(
        &self,
        m: ModuleId,
        name: StrId,
        kind: SymbolKind,
    ) -> Vec<ItemKey> {
        resolve_in_module(self, m, SymbolName { name, kind })
    }

    pub fn resolve_global_const(&self, m: ModuleId, name: StrId) -> Option<ItemKey> {
        single(self.resolve_item_in_module(m, name, SymbolKind::Const))
    }

    pub fn resolve_global_static(&self, m: ModuleId, name: StrId) -> Option<ItemKey> {
        single(self.resolve_item_in_module(m, name, SymbolKind::Static))
    }

    pub fn resolve_type_in_module(&self, m: ModuleId, name: StrId) -> Option<ItemKey> {
        single(self.resolve_item_in_module(m, name, SymbolKind::Type))
    }

    pub fn resolve_function_in_module(&self, m: ModuleId, name: StrId) -> Option<FunctionRef> {
        let sig = single(self.resolve_item_in_module(m, name, SymbolKind::Function))?;
        Some(self.get_function_ref(sig))
    }

    fn get_function_ref(&self, sig: ItemKey) -> FunctionRef {
        let body = self
            .get_entry(sig.module)
            .and_then(|e| e.resolved.sig_to_body.get(&sig))
            .copied();
        FunctionRef { sig, body }
    }

    pub fn find_function_by_name_anywhere(&self, name: StrId) -> Vec<FunctionRef> {
        let sym = SymbolName {
            name,
            kind: SymbolKind::Function,
        };
        let mut out: Vec<FunctionRef> = self
            .modules
            .iter()
            .flatten()
            .flat_map(|e| e.resolved.symbols.items.get(&sym).into_iter().flatten())
            .filter(|k| k.role == ItemRole::FuncSig)
            .map(|k| self.get_function_ref(*k))
            .collect();
        out.sort_by_key(|f| f.sig);
        out
    }

    pub fn get_package_segments(&self, m: ModuleId) -> Option<&[StrId]> {
        self.get_entry(m)?
            .decl
            .package_facts
            .as_ref()
            .map(|p| p.path.path)
    }

    pub fn get_module_package(&self, m: ModuleId, pool: &StringPool) -> Option<StrId> {
        let segs = self.get_package_segments(m)?;
        let joined = segs.join("::");
        Some(StrId(pool.intern(&joined)))
    }

    pub fn resolve_package_modules(&self, segments: &[StrId]) -> Vec<ModuleId> {
        if segments.is_empty() {
            return Vec::new();
        }
        let key = segments.to_vec();
        let mut out = Vec::new();

        // Check explicit unit prefix first.
        if let Some((&first, rest)) = segments.split_first() {
            let rest_key = rest.to_vec();
            for u in &self.units {
                if u.decl.name == first
                    && let Some(mods) = self
                        .indices
                        .units
                        .packages
                        .get(&u.id)
                        .and_then(|idx| idx.get(&rest_key))
                {
                    for &m in mods {
                        if !out.contains(&m) {
                            out.push(m);
                        }
                    }
                }
            }
            if !out.is_empty() {
                return out;
            }
        }

        // Search all units for the package path.
        for u in &self.units {
            if let Some(mods) = self
                .indices
                .units
                .packages
                .get(&u.id)
                .and_then(|idx| idx.get(&key))
            {
                for &m in mods {
                    if !out.contains(&m) {
                        out.push(m);
                    }
                }
            }
        }
        if !out.is_empty() {
            return out;
        }

        // packageless file whose stem matches single-segment path.
        if segments.len() == 1 {
            let target = segments[0].as_str();
            for entry in self.modules.iter().flatten() {
                if entry.decl.path.file_stem().and_then(|s| s.to_str()) == Some(target) {
                    out.push(entry.id);
                }
            }
        }
        out
    }

    pub fn resolve_module_path(&self, segments: &[StrId]) -> Option<ModuleId> {
        let mods = self.resolve_package_modules(segments);
        if mods.is_empty() {
            return None;
        }
        for &m in &mods {
            if let Some(e) = self.get_entry(m)
                && e.decl.path.file_name().and_then(|n| n.to_str()) == Some("package.zeta")
            {
                return Some(m);
            }
        }
        mods.into_iter().next()
    }

    pub fn resolve_any_item_in_module(&self, m: ModuleId, name: StrId) -> Option<ItemKey> {
        for kind in [
            SymbolKind::Type,
            SymbolKind::Interface,
            SymbolKind::Function,
            SymbolKind::Const,
            SymbolKind::Static,
            SymbolKind::Module,
        ] {
            let hits = self.resolve_item_in_module(m, name, kind);
            if let Some(sig) = hits.iter().copied().find(|k| k.role == ItemRole::FuncSig) {
                return Some(sig);
            }
            if let Some(first) = hits.into_iter().next() {
                return Some(first);
            }
        }
        None
    }

    pub fn get_all_module_ids(&self) -> Vec<ModuleId> {
        self.modules.iter().flatten().map(|e| e.id).collect()
    }

    pub fn get_item_facts(&self, item: ItemKey) -> Option<&ItemFacts<'a>> {
        let e = self.get_entry(item.module)?;
        let (name, ordinal, role) = e.identities.describe(item)?;
        e.decl
            .items
            .iter()
            .find(|i| i.key.name == name && i.key.ordinal == ordinal && i.key.item_key.role == role)
    }

    pub fn get_item_key_for_span(
        &self,
        module: ModuleId,
        span: SourceSpan<'a>,
        role: Option<ItemRole>,
    ) -> Option<ItemKey> {
        let e = self.get_entry(module)?;
        let facts = e
            .decl
            .items
            .iter()
            .find(|i| i.span == span && role.is_none_or(|r| i.key.item_key.role == r))?;
        e.identities.declaration_key(facts.key).ok()
    }

    pub fn get_item_parent(&self, item: ItemKey) -> Option<ItemKey> {
        let e = self.get_entry(item.module)?;
        let facts = self.get_item_facts(item)?;
        let parent = facts.parent?;
        e.identities.item_key(parent).ok()
    }

    pub fn resolve_method(&self, owner: ItemKey, name: StrId) -> Option<ItemKey> {
        let entry = self.get_entry(owner.module)?;
        let key = ContributedMethodInfo {
            owner_type: TypeIdentity(owner),
            method_name: name,
        };
        self.indices
            .units
            .methods
            .get(&entry.unit)
            .and_then(|idx| idx.get(&key))
            .and_then(|hits| hits.first().copied())
            .or_else(|| {
                self.indices
                    .units
                    .interface_methods
                    .get(&entry.unit)
                    .and_then(|idx| idx.get(&key))
                    .and_then(|hits| hits.first().copied())
            })
    }

    pub fn get_unresolved_import_messages(&self) -> Vec<String> {
        let mut msgs = Vec::new();
        for entry in self.modules.iter().flatten() {
            let Some(diags) = self.diagnostics.get(&entry.id) else {
                continue;
            };
            for d in diags {
                let text = match &d.kind {
                    GraphDiagnosticKind::MissingDependency => {
                        let missing: Vec<String> = self
                            .dependencies
                            .owners
                            .get(&Owner::Module(entry.id))
                            .and_then(|_| {
                                self.dependencies.footprints.get(&Owner::Module(entry.id))
                            })
                            .map(|fp| {
                                fp.edges
                                    .missing
                                    .iter()
                                    .map(|m| format!("{:?}", m.target))
                                    .collect()
                            })
                            .unwrap_or_default();
                        if missing.is_empty() {
                            format!("{}: missing import dependency", entry.decl.path.display())
                        } else {
                            format!(
                                "{}: unresolved import(s): {}",
                                entry.decl.path.display(),
                                missing.join(", ")
                            )
                        }
                    }
                    GraphDiagnosticKind::ImportCycle => {
                        format!("{}: import cycle detected", entry.decl.path.display())
                    }
                    GraphDiagnosticKind::AmbiguousReexport => {
                        format!("{}: ambiguous re-export", entry.decl.path.display())
                    }
                    GraphDiagnosticKind::DuplicateModule => {
                        format!("{}: duplicate module", entry.decl.path.display())
                    }
                    GraphDiagnosticKind::DuplicatePackage => {
                        format!("{}: duplicate package", entry.decl.path.display())
                    }
                    _ => continue,
                };
                if !msgs.contains(&text) {
                    msgs.push(text);
                }
            }
        }
        msgs
    }

    fn package_of(&self, m: ModuleId) -> Option<Vec<StrId>> {
        self.get_package_segments(m).map(|s| s.to_vec())
    }

    pub fn get_auto_import_modules(&self) -> Vec<ModuleId> {
        let mut out: Vec<ModuleId> = self.indices.auto_import.keys().copied().collect();
        out.sort();
        out
    }

    pub fn get_auto_import_packages(&self) -> Vec<Vec<StrId>> {
        let mut v: Vec<Vec<StrId>> = self
            .get_auto_import_modules()
            .into_iter()
            .filter_map(|m| self.package_of(m))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    pub fn check_package_paths(&self) -> Vec<PackageMismatch> {
        let mut out = Vec::new();
        for entry in self.modules.iter().flatten() {
            let Some(pkg) = &entry.decl.package_facts else {
                continue;
            };
            let Some(unit) = self.units.iter().find(|u| u.id == entry.unit) else {
                continue;
            };
            let file = &entry.decl.path;
            let canonical_file = file.canonicalize().unwrap_or_else(|_| file.clone());

            let Some(rel) = unit.decl.roots.iter().find_map(|root| {
                let root = root.as_path();
                let canonical_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
                canonical_file
                    .strip_prefix(&canonical_root)
                    .ok()
                    .map(|p| p.to_path_buf())
            }) else {
                continue;
            };

            let mut expected: Vec<String> = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().to_string())
                .collect();
            if let Some(last) = expected.last_mut() {
                if let Some(stem) = std::path::Path::new(last.as_str()).file_stem() {
                    *last = stem.to_string_lossy().to_string();
                }
            }
            if expected.last().map(String::as_str) == Some("package") {
                expected.pop();
                if expected.is_empty() {
                    continue;
                }
            }

            let declared = pkg.path.path;
            let equal = declared.len() == expected.len()
                && declared.iter().zip(&expected).all(|(d, e)| d.as_str() == e);
            if !equal {
                out.push(PackageMismatch {
                    module: entry.id,
                    file_path: file.clone(),
                    declared_package: declared
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join("::"),
                    expected_package: expected.join("::"),
                });
            }
        }
        out.sort_by_key(|m| m.module);
        out
    }

    pub fn package_mangle_segments(&self, m: ModuleId) -> Vec<StrId> {
        let Some(e) = self.get_entry(m) else {
            return Vec::new();
        };
        let mut v = Vec::new();
        if let Some(prefix) = self
            .units
            .iter()
            .find(|u| u.id == e.unit)
            .and_then(|u| u.decl.mangle_prefix)
        {
            v.push(prefix);
        }
        if let Some(p) = &e.decl.package_facts {
            v.extend(p.path.path.iter().copied());
        }
        v
    }
}
