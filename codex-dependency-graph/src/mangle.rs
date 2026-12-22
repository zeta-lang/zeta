//! Symbol mangling
//!
//! ```text
//! symbol  := "_Z_zeta" [ "U" segment ] kind segment+
//! kind    := "F" (free function)  | "T" (type)  | "M" (method)
//! segment := <decimal byte length> <identifier>
//! ```
//!
//! * `_Z_` marks a Zeta symbol (Itanium C++ uses `_Z`) and `_Z_zeta` says which language.
//! * The optional `U` segment is the unit's `mangle_prefix`
//! * The kind letter fixes how the trailing segments are read, `F` and `T` are `package.. name` while `M` is `package.. Type method`.
//! * Identifier bytes outside `[A-Za-z0-9_]` are written `$XX` (uppercase hex) and the length counts the encoded form, so every symbol is plain ASCII.
//!
//! `_Z_zetaU3appF4lang3net4dial` = unit prefix `app`, free function `lang.net.dial`.

use std::fmt::Write;

use ir::hir::StrId;
use zetaruntime::string_pool::StringPool;

use crate::nodes::{DepGraphCompilation, ModuleId};

pub const SYMBOL_PREFIX: &str = "_Z_zeta";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MangleKind {
    Function,
    Type,
    Method,
}

impl MangleKind {
    const fn letter(self) -> char {
        match self {
            Self::Function => 'F',
            Self::Type => 'T',
            Self::Method => 'M',
        }
    }

    fn from_letter(c: char) -> Option<Self> {
        match c {
            'F' => Some(Self::Function),
            'T' => Some(Self::Type),
            'M' => Some(Self::Method),
            _ => None,
        }
    }

    /// Fewest trailing segments a symbol of this kind has.
    const fn get_mininum_segments(self) -> usize {
        match self {
            Self::Method => 2,
            _ => 1,
        }
    }
}

fn push_segment(out: &mut String, ident: &str) {
    let mut enc = String::with_capacity(ident.len());
    if ident.is_empty() {
        enc.push_str("$$");
    }
    for (i, b) in ident.bytes().enumerate() {
        if (b.is_ascii_alphanumeric() || b == b'_') && !(i == 0 && b.is_ascii_digit()) {
            enc.push(b as char);
        } else {
            let _ = write!(enc, "${b:02X}");
        }
    }
    let _ = write!(out, "{}{}", enc.len(), enc);
}

pub fn mangle(unit_prefix: Option<&str>, kind: MangleKind, segments: &[&str]) -> String {
    debug_assert!(segments.len() >= kind.get_mininum_segments());
    let mut out = String::from(SYMBOL_PREFIX);
    if let Some(p) = unit_prefix {
        out.push('U');
        push_segment(&mut out, p);
    }
    out.push(kind.letter());
    for s in segments {
        push_segment(&mut out, s);
    }
    out
}

pub fn free_function(
    unit_prefix: Option<&str>,
    package: &[&str],
    name: &str,
    is_extern_c: bool,
) -> String {
    if is_extern_c {
        return name.to_string();
    }
    let mut segs = package.to_vec();
    segs.push(name);
    mangle(unit_prefix, MangleKind::Function, &segs)
}

pub fn type_name(unit_prefix: Option<&str>, package: &[&str], name: &str) -> String {
    let mut segs = package.to_vec();
    segs.push(name);
    mangle(unit_prefix, MangleKind::Type, &segs)
}

pub fn struct_method(
    unit_prefix: Option<&str>,
    package: &[&str],
    type_name: &str,
    method: &str,
) -> String {
    let mut segs = package.to_vec();
    segs.push(type_name);
    segs.push(method);
    mangle(unit_prefix, MangleKind::Method, &segs)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Demangled {
    pub unit_prefix: Option<String>,
    pub kind: MangleKind,
    pub segments: Vec<String>,
}

fn take_segment(s: &str) -> Option<(String, &str)> {
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    let (num, rest) = s.split_at(digits);
    if num.len() > 1 && num.starts_with('0') {
        return None;
    }
    let len: usize = num.parse().ok()?;
    let enc = rest.get(..len)?;
    let rest = &rest[len..];

    if enc == "$$" {
        return Some((String::new(), rest));
    }
    let bytes = enc.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(len);
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'$' => {
                let hex = enc.get(i + 1..i + 3)?;
                if !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'A'..=b'F')) {
                    return None;
                }
                let v = u8::from_str_radix(hex, 16).ok()?;
                if (v.is_ascii_alphanumeric() || v == b'_') && !(i == 0 && v.is_ascii_digit()) {
                    return None;
                }
                out.push(v);
                i += 3;
            }
            b if (b.is_ascii_alphanumeric() || b == b'_') && !(i == 0 && b.is_ascii_digit()) => {
                out.push(b);
                i += 1;
            }
            _ => return None,
        }
    }
    Some((String::from_utf8(out).ok()?, rest))
}

pub fn demangle(symbol: &str) -> Option<Demangled> {
    let mut rest = symbol.strip_prefix(SYMBOL_PREFIX)?;
    let mut unit_prefix = None;
    if let Some(r) = rest.strip_prefix('U') {
        let (p, r) = take_segment(r)?;
        unit_prefix = Some(p);
        rest = r;
    }
    let mut chars = rest.chars();
    let kind = MangleKind::from_letter(chars.next()?)?;
    rest = chars.as_str();
    let mut segments = Vec::new();
    while !rest.is_empty() {
        let (seg, r) = take_segment(rest)?;
        segments.push(seg);
        rest = r;
    }
    if segments.len() < kind.get_mininum_segments() {
        return None;
    }
    Some(Demangled {
        unit_prefix,
        kind,
        segments,
    })
}

impl<'a, 'bump> DepGraphCompilation<'a, 'bump> {
    fn mangle_scope(&self, module: ModuleId) -> Option<(Option<String>, Vec<String>)> {
        let e = self.get_entry(module)?;
        let unit = self.find_unit_decl(e.unit)?;
        let prefix = unit.mangle_prefix.map(|p| p.as_str().to_string());
        let package = e
            .decl
            .package_facts
            .as_ref()
            .map(|p| p.path.path.iter().map(|s| s.as_str().to_string()).collect())
            .unwrap_or_default();
        Some((prefix, package))
    }

    pub fn mangle_free_function(
        &self,
        module: ModuleId,
        name: &str,
        is_extern_c: bool,
    ) -> Option<String> {
        let (prefix, package) = self.mangle_scope(module)?;
        let package: Vec<&str> = package.iter().map(String::as_str).collect();
        Some(free_function(
            prefix.as_deref(),
            &package,
            name,
            is_extern_c,
        ))
    }

    pub fn mangle_type_name(&self, module: ModuleId, name: &str) -> Option<String> {
        let (prefix, package) = self.mangle_scope(module)?;
        let package: Vec<&str> = package.iter().map(String::as_str).collect();
        Some(type_name(prefix.as_deref(), &package, name))
    }

    pub fn mangle_struct_method(
        &self,
        module: ModuleId,
        struct_name: StrId,
        method_name: StrId,
        pool: &StringPool,
    ) -> Option<StrId> {
        let (prefix, package) = self.mangle_scope(module)?;
        let package: Vec<&str> = package.iter().map(String::as_str).collect();
        let sym = struct_method(
            prefix.as_deref(),
            &package,
            struct_name.as_str(),
            method_name.as_str(),
        );
        Some(StrId(pool.intern(&sym)))
    }

    pub fn mangle_free_function_id(
        &self,
        module: ModuleId,
        name: StrId,
        is_extern_c: bool,
        pool: &StringPool,
    ) -> StrId {
        if is_extern_c {
            return name;
        }
        let sym = self
            .mangle_free_function(module, name.as_str(), is_extern_c)
            .unwrap_or_else(|| free_function(None, &[], name.as_str(), is_extern_c));
        StrId(pool.intern(&sym))
    }

    pub fn mangle_type_name_id(&self, module: ModuleId, name: StrId, pool: &StringPool) -> StrId {
        let sym = self
            .mangle_type_name(module, name.as_str())
            .unwrap_or_else(|| type_name(None, &[], name.as_str()));
        StrId(pool.intern(&sym))
    }

    pub fn mangle_struct_method_id(
        &self,
        module: ModuleId,
        struct_name: StrId,
        method_name: StrId,
        pool: &StringPool,
    ) -> StrId {
        self.mangle_struct_method(module, struct_name, method_name, pool)
            .unwrap_or_else(|| {
                let sym = struct_method(None, &[], struct_name.as_str(), method_name.as_str());
                StrId(pool.intern(&sym))
            })
    }
}
