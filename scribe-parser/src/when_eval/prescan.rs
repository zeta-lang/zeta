use ir::{
    hir::StrId,
    tokens::{Token, TokenKind, Tokens},
};

use super::{ConfigDecl, ConfigError, ConfigValue};

use TokenKind::*;

pub fn prescan_config<'a>(tokens: &Tokens<'a>) -> Result<Vec<ConfigDecl<'a>>, ConfigError<'a>> {
    let mut out = Vec::new();
    for &i in &tokens.top_hashes {
        out.extend(read_decl(&tokens.tokens[i as usize..])?);
    }
    Ok(out)
}

fn read_decl<'a>(toks: &[Token<'a>]) -> Result<Option<ConfigDecl<'a>>, ConfigError<'a>> {
    let mut rest = toks[1..]
        .iter()
        .filter(|t| !matches!(t.kind, LineComment | DocComment));

    if !rest.next().is_some_and(|t| t.kind == LBracket) {
        return Ok(None);
    }
    let attr = rest.next().and_then(|t| t.text);
    match attr.as_ref().map(|s| s.as_str()) {
        Some("config") => read_flag(toks[0].span, rest).map(Some),
        Some("known") => Ok(read_enum(toks[0].span, rest)),
        _ => Ok(None),
    }
}

fn read_flag<'t, 'a: 't>(
    span: ir::span::SourceSpan<'a>,
    mut rest: impl Iterator<Item = &'t Token<'a>>,
) -> Result<ConfigDecl<'a>, ConfigError<'a>> {
    let bad = || ConfigError::Malformed(span);
    let mut next = || rest.next().ok_or_else(bad);

    let mut key = None;
    let mut t = next()?;
    if t.kind == LParen {
        let arg = next()?;
        if arg.kind != Ident || next()?.kind != RParen {
            return Err(bad());
        }
        key = arg.text;
        t = next()?;
    }
    if t.kind != RBracket {
        return Err(bad());
    }

    let mut t = next()?;
    while matches!(t.kind, Public | Private | Module | Internal) {
        t = next()?;
    }
    if t.kind != Ident {
        return Err(bad());
    }
    let key = key.or(t.text).ok_or_else(bad)?;

    let default = loop {
        match next()?.kind {
            ColonColon => break Some(literal(next()?).ok_or_else(bad)?),
            Semicolon => break None,
            EOF | LBrace | Hashtag => return Err(bad()),
            _ => {}
        }
    };

    Ok(ConfigDecl {
        key,
        default,
        variants: Vec::new(),
        span,
    })
}

fn read_enum<'t, 'a: 't>(
    span: ir::span::SourceSpan<'a>,
    mut rest: impl Iterator<Item = &'t Token<'a>>,
) -> Option<ConfigDecl<'a>> {
    rest.find(|t| t.kind == RBracket)?;

    let mut t = rest.next()?;
    while matches!(t.kind, Public | Private | Module | Internal) {
        t = rest.next()?;
    }
    if t.kind != Ident {
        return None;
    }
    let key = t.text?;

    if rest.next()?.kind != ColonColon || rest.next()?.kind != Enum || rest.next()?.kind != LBrace {
        return None;
    }

    let mut variants: Vec<StrId> = Vec::new();
    loop {
        let t = rest.next()?;
        match t.kind {
            RBrace => break,
            Ident => variants.push(t.text?),
            _ => return None,
        }
        match rest.next()?.kind {
            Comma => {}
            RBrace => break,
            _ => return None,
        }
    }
    if variants.is_empty() {
        return None;
    }

    Some(ConfigDecl {
        key,
        default: None,
        variants,
        span,
    })
}

fn literal(tok: &Token<'_>) -> Option<ConfigValue> {
    match tok.kind {
        BooleanTrue => Some(ConfigValue::Bool(true)),
        BooleanFalse => Some(ConfigValue::Bool(false)),
        Number => tok.text?.as_str().parse().ok().map(ConfigValue::Int),
        String => tok.text.map(ConfigValue::Str),
        _ => None,
    }
}
