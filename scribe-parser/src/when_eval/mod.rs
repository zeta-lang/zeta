mod eval;
pub mod prescan;

pub use eval::select_when;

use std::collections::HashMap;

use ir::{
    hir::StrId,
    ir_hasher::{FpHasher, HashCtx, StableHash},
    span::SourceSpan,
};
use zetaruntime::{string_pool::StringPool, target::spec::Target};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigValue {
    Bool(bool),
    Int(i64),
    Str(StrId),
    Enum { ty: StrId, variant: StrId },
}

#[derive(Debug)]
pub struct ConfigDecl<'a> {
    pub key: StrId,
    pub default: Option<ConfigValue>,
    pub variants: Vec<StrId>,
    pub span: SourceSpan<'a>,
}

#[derive(Debug)]
pub enum ConfigError<'a> {
    Malformed(SourceSpan<'a>),
    Duplicate {
        key: StrId,
        first: SourceSpan<'a>,
        second: SourceSpan<'a>,
    },
    MissingDefault {
        key: StrId,
        span: SourceSpan<'a>,
    },
    BuiltinHasDefault {
        key: StrId,
        span: SourceSpan<'a>,
    },
    ReservedName {
        key: StrId,
        span: SourceSpan<'a>,
    },
    Undeclared {
        key: StrId,
        span: SourceSpan<'a>,
    },
    UnknownOverride {
        key: StrId,
    },
    OverrideTypeMismatch {
        key: StrId,
    },
    UnsupportedTarget(String),
    MissingPreludeVariant {
        ty: StrId,
        variant: StrId,
    },
}

#[derive(Debug, Default)]
pub struct CompileConfig {
    values: HashMap<StrId, ConfigValue>,
    enums: HashMap<StrId, Vec<StrId>>,
    fingerprint: u128,
}

impl CompileConfig {
    pub fn build<'d, 'a: 'd>(
        target: &Target,
        pool: &StringPool,
        decls: impl Iterator<Item = &'d ConfigDecl<'a>>,
        defines: &[String],
    ) -> Result<Self, ConfigError<'a>> {
        let id = |s: &str| StrId(pool.intern(s));
        let mut values = builtins(target, pool)?;
        let builtin_keys: Vec<StrId> = values.keys().copied().collect();
        let mut seen: HashMap<StrId, SourceSpan<'a>> = HashMap::new();

        let mut enums = HashMap::new();

        for d in decls {
            let (key, span) = (d.key, d.span);
            if let Some(&first) = seen.get(&key) {
                return Err(ConfigError::Duplicate {
                    key,
                    first,
                    second: span,
                });
            }
            seen.insert(key, span);

            if !d.variants.is_empty() {
                enums.insert(key, d.variants.clone());
                continue;
            }

            match (builtin_keys.contains(&key), d.default) {
                (true, None) => {}
                (true, Some(_)) => return Err(ConfigError::BuiltinHasDefault { key, span }),
                (false, _) if key.as_str().starts_with("ZETA_") => {
                    return Err(ConfigError::ReservedName { key, span });
                }
                (false, None) => return Err(ConfigError::MissingDefault { key, span }),
                (false, Some(value)) => {
                    values.insert(key, value);
                }
            }
        }

        for value in values.values() {
            if let ConfigValue::Enum { ty, variant } = *value
                && !enums.get(&ty).is_some_and(|v| v.contains(&variant))
            {
                return Err(ConfigError::MissingPreludeVariant { ty, variant });
            }
        }

        for define in defines {
            let (name, text) = define.split_once('=').unwrap_or((define.as_str(), "true"));
            let key = id(name);
            if builtin_keys.contains(&key) {
                return Err(ConfigError::UnknownOverride { key });
            }
            let Some(slot) = values.get_mut(&key) else {
                return Err(ConfigError::UnknownOverride { key });
            };
            let parsed = match *slot {
                ConfigValue::Bool(_) => text.parse().ok().map(ConfigValue::Bool),
                ConfigValue::Int(_) => text.parse().ok().map(ConfigValue::Int),
                ConfigValue::Str(_) => Some(ConfigValue::Str(id(text))),
                ConfigValue::Enum { .. } => None,
            };
            *slot = parsed.ok_or(ConfigError::OverrideTypeMismatch { key })?;
        }

        let fingerprint = fingerprint(&values, &enums, pool);
        Ok(Self {
            values,
            enums,
            fingerprint,
        })
    }

    pub fn get(&self, key: StrId) -> Option<ConfigValue> {
        self.values.get(&key).copied()
    }

    pub fn declares(&self, key: StrId) -> bool {
        self.values.contains_key(&key) || self.enums.contains_key(&key)
    }

    pub fn variants(&self, ty: StrId) -> Option<&[StrId]> {
        self.enums.get(&ty).map(Vec::as_slice)
    }

    pub fn fingerprint(&self) -> u128 {
        self.fingerprint
    }
}

fn builtins<'a>(
    target: &Target,
    pool: &StringPool,
) -> Result<HashMap<StrId, ConfigValue>, ConfigError<'a>> {
    let triple = target.triple.to_string();
    let unsupported = || ConfigError::UnsupportedTarget(triple.clone());

    let os = if triple.contains("linux") {
        "Linux"
    } else if triple.contains("windows") {
        "Windows"
    } else if triple.contains("darwin") || triple.contains("macos") {
        "MacOs"
    } else {
        return Err(unsupported());
    };
    let (arch, simd) = match triple.split('-').next() {
        Some("x86_64") => ("X86_64", "Sse2"),
        Some("aarch64") => ("Aarch64", "Neon"),
        _ => return Err(unsupported()),
    };
    let os_arch = format!("{os}{arch}");

    let id = |s: &str| StrId(pool.intern(s));
    Ok([
        ("ZETA_OS", "Os", os),
        ("ZETA_OS_ARCH", "OsArch", os_arch.as_str()),
        ("ZETA_MAX_SIMD", "SimdFeatures", simd),
    ]
    .into_iter()
    .map(|(key, ty, variant)| {
        let value = ConfigValue::Enum {
            ty: id(ty),
            variant: id(variant),
        };
        (id(key), value)
    })
    .collect())
}

fn fingerprint(
    values: &HashMap<StrId, ConfigValue>,
    enums: &HashMap<StrId, Vec<StrId>>,
    pool: &StringPool,
) -> u128 {
    let cx = HashCtx { pool };
    let mut entries: Vec<_> = values.iter().collect();
    entries.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()));

    let mut h = FpHasher::new();
    for (key, value) in entries {
        key.stable_hash(&cx, &mut h);
        match *value {
            ConfigValue::Bool(b) => {
                h.u8(0);
                h.u8(b as u8);
            }
            ConfigValue::Int(n) => {
                h.u8(1);
                h.u64(n as u64);
            }
            ConfigValue::Str(s) => {
                h.u8(2);
                s.stable_hash(&cx, &mut h);
            }
            ConfigValue::Enum { ty, variant } => {
                h.u8(3);
                ty.stable_hash(&cx, &mut h);
                variant.stable_hash(&cx, &mut h);
            }
        }
    }

    let mut enums: Vec<_> = enums.iter().collect();
    enums.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
    for (name, variants) in enums {
        name.stable_hash(&cx, &mut h);
        h.u64(variants.len() as u64);
        for v in variants {
            v.stable_hash(&cx, &mut h);
        }
    }
    h.finish()
}
