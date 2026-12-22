use std::{fmt, path::Path, sync::Arc};

use ir::hir::StrId;
use zetaruntime::string_pool::StringPool;

use crate::nodes::{CanonicalPath, DepScope, UnitDecl, UnitDep};

#[derive(Debug, PartialEq, Eq)]
pub struct ManifestError {
    /// 1-based.
    pub line: usize,
    pub kind: ManifestErrorKind,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ManifestErrorKind {
    KeyOutsideUnit,
    BadHeader(String),
    BadName(String),
    DuplicateUnit(String),
    UnknownKey(String),
    BadLine(String),
    EmptyValue(String),
    BadDepScope(String),
    DuplicateDep(String),
    DuplicatePrefix,
    NoRoot(String),
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ManifestErrorKind::*;
        write!(f, "manifest line {}: ", self.line)?;
        match &self.kind {
            KeyOutsideUnit => write!(f, "this must be inside a `[unit name]` section"),
            BadHeader(h) => write!(f, "`{h}` is not a section header (expected `[unit name]`)"),
            BadName(n) => write!(f, "`{n}` is not a valid unit name"),
            DuplicateUnit(n) => write!(f, "unit `{n}` is declared twice"),
            UnknownKey(k) => write!(f, "unknown key `{k}`"),
            BadLine(l) => write!(f, "expected `key = value`, found `{l}`"),
            EmptyValue(k) => write!(f, "`{k}` needs a value"),
            BadDepScope(s) => write!(
                f,
                "`{s}` is not a dependency scope (`implicit` or `explicit`)"
            ),
            DuplicateDep(d) => write!(f, "dependency `{d}` is listed twice"),
            DuplicatePrefix => write!(f, "`prefix` is set twice"),
            NoRoot(n) => write!(f, "unit `{n}` has no `root`"),
        }
    }
}

impl std::error::Error for ManifestError {}

fn valid_name(n: &str) -> bool {
    let mut cs = n.chars();
    matches!(cs.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

struct Draft {
    line: usize,
    name: String,
    roots: Vec<String>,
    deps: Vec<(String, DepScope)>,
    prefix: Option<String>,
}

pub fn parse_manifest(
    text: &str,
    base: &Path,
    pool: &StringPool,
) -> Result<Vec<UnitDecl>, ManifestError> {
    use ManifestErrorKind::*;
    let mut drafts: Vec<Draft> = Vec::new();

    for (i, raw) in text.lines().enumerate() {
        let line = i + 1;
        let err = |kind| ManifestError { line, kind };
        let l = raw.split('#').next().unwrap_or("").trim();
        if l.is_empty() {
            continue;
        }

        if let Some(inner) = l.strip_prefix('[') {
            let Some(inner) = inner.strip_suffix(']') else {
                return Err(err(BadHeader(l.to_string())));
            };
            let mut words = inner.split_whitespace();
            let (Some("unit"), Some(name), None) = (words.next(), words.next(), words.next())
            else {
                return Err(err(BadHeader(l.to_string())));
            };
            if !valid_name(name) {
                return Err(err(BadName(name.to_string())));
            }
            if drafts.iter().any(|d| d.name == name) {
                return Err(err(DuplicateUnit(name.to_string())));
            }
            drafts.push(Draft {
                line,
                name: name.to_string(),
                roots: Vec::new(),
                deps: Vec::new(),
                prefix: None,
            });
            continue;
        }

        let Some((key, value)) = l.split_once('=') else {
            return Err(err(BadLine(l.to_string())));
        };
        let (key, value) = (key.trim(), value.trim());
        let Some(d) = drafts.last_mut() else {
            return Err(err(KeyOutsideUnit));
        };
        if value.is_empty() {
            return Err(err(EmptyValue(key.to_string())));
        }
        match key {
            "root" => d.roots.push(value.to_string()),
            "dep" => {
                let mut words = value.split_whitespace();
                let name = words.next().unwrap_or_default();
                if !valid_name(name) {
                    return Err(err(BadName(name.to_string())));
                }
                let scope = match (words.next(), words.next()) {
                    (None, _) | (Some("explicit"), None) => DepScope::Explicit,
                    (Some("implicit"), None) => DepScope::Implicit,
                    (Some(other), _) => return Err(err(BadDepScope(other.to_string()))),
                };
                if d.deps.iter().any(|(n, _)| n == name) {
                    return Err(err(DuplicateDep(name.to_string())));
                }
                d.deps.push((name.to_string(), scope));
            }
            "prefix" => {
                if !valid_name(value) {
                    return Err(err(BadName(value.to_string())));
                }
                if d.prefix.replace(value.to_string()).is_some() {
                    return Err(err(DuplicatePrefix));
                }
            }
            other => return Err(err(UnknownKey(other.to_string()))),
        }
    }

    let mut units = Vec::with_capacity(drafts.len());
    for d in drafts {
        if d.roots.is_empty() {
            return Err(ManifestError {
                line: d.line,
                kind: NoRoot(d.name),
            });
        }
        let roots: Vec<CanonicalPath> = d
            .roots
            .iter()
            .map(|r| CanonicalPath::new(base.join(r)))
            .collect();
        units.push(UnitDecl {
            name: StrId(pool.intern(&d.name)),
            origin: Arc::from(format!("path:{}", roots[0])),
            roots,
            deps: d
                .deps
                .iter()
                .map(|(n, scope)| UnitDep {
                    unit: StrId(pool.intern(n)),
                    scope: scope.clone(),
                })
                .collect(),
            mangle_prefix: d.prefix.as_deref().map(|p| StrId(pool.intern(p))),
        });
    }
    Ok(units)
}
