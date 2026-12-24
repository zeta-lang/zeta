use ir::{
    ast::{Block, ElseWhenBranch, Expr, Op, WhenStmt},
    errors::error::{DiagnosticError, ParseErrorKind},
    hir::StrId,
    span::SourceSpan,
    tokens::TokenKind,
};

use super::{CompileConfig, ConfigValue};

pub fn select_when<'a, 'bump>(
    config: &CompileConfig,
    when: &WhenStmt<'a, 'bump>,
) -> Result<Option<&'bump Block<'a, 'bump>>, DiagnosticError<'a>>
where
    'bump: 'a,
{
    let mut current = *when;
    loop {
        if eval_bool(config, current.condition).map_err(|msg| error(current.span, msg))? {
            return Ok(Some(current.then_branch));
        }
        match current.else_branch {
            Some(&ElseWhenBranch::Else(block)) => return Ok(Some(block)),
            Some(&ElseWhenBranch::When(next)) => current = *next,
            None => return Ok(None),
        }
    }
}

fn error<'a>(span: SourceSpan<'a>, note: String) -> DiagnosticError<'a> {
    DiagnosticError::new(
        ParseErrorKind::InvalidExpression {
            found: TokenKind::When,
        },
        span,
    )
    .with_note(note)
}

fn eval_bool(config: &CompileConfig, expr: &Expr<'_, '_>) -> Result<bool, String> {
    match *expr {
        Expr::Unary {
            op: Op::LogicalNot,
            operand,
            ..
        } => Ok(!eval_bool(config, operand)?),

        Expr::Binary {
            left,
            op: op @ (Op::LogicalAnd | Op::LogicalOr),
            right,
            ..
        } => {
            let l = eval_bool(config, left)?;
            let r = eval_bool(config, right)?;
            Ok(if op == Op::LogicalAnd { l && r } else { l || r })
        }

        Expr::Comparison {
            lhs,
            op: op @ (Op::Eq | Op::Neq),
            rhs,
            ..
        } => {
            let l = eval_value(config, lhs)?;
            let r = eval_value(config, rhs)?;
            if !same_type(l, r) {
                return Err(format!("`{lhs}` and `{rhs}` have different types"));
            }
            Ok((l == r) == (op == Op::Eq))
        }

        _ => match eval_value(config, expr)? {
            ConfigValue::Bool(b) => Ok(b),
            _ => Err(format!("`{expr}` is not a bool")),
        },
    }
}

fn eval_value(config: &CompileConfig, expr: &Expr<'_, '_>) -> Result<ConfigValue, String> {
    match *expr {
        Expr::Boolean { value, .. } => Ok(ConfigValue::Bool(value)),
        Expr::Number { value, .. } => Ok(ConfigValue::Int(value)),
        Expr::String { value, .. } => Ok(ConfigValue::Str(value)),
        Expr::Ident { name, .. } => config
            .get(name)
            .ok_or_else(|| format!("`{name}` is not a `#[config]` constant")),
        Expr::FieldAccess { object, field, .. } | Expr::Get { object, field, .. } => {
            match *object {
                Expr::Ident { name, .. } => variant(config, name, field),
                _ => Err(format!("`{expr}` is not an `Enum.Variant`")),
            }
        }
        Expr::Call { .. } => Err(format!(
            "`{expr}`: calls aren't allowed in `when`, use `comptime if`"
        )),
        Expr::Unary { .. } | Expr::Binary { .. } | Expr::Comparison { .. } => {
            eval_bool_operator(config, expr).map(ConfigValue::Bool)
        }
        _ => Err(format!("`{expr}` is not allowed in a `when` condition")),
    }
}

fn eval_bool_operator(config: &CompileConfig, expr: &Expr<'_, '_>) -> Result<bool, String> {
    match *expr {
        Expr::Unary {
            op: Op::LogicalNot, ..
        }
        | Expr::Binary {
            op: Op::LogicalAnd | Op::LogicalOr,
            ..
        }
        | Expr::Comparison {
            op: Op::Eq | Op::Neq,
            ..
        } => eval_bool(config, expr),
        _ => Err(format!(
            "`{expr}`: only `==`, `!=`, `&&`, `||` and `!` are allowed"
        )),
    }
}

fn variant(config: &CompileConfig, ty: StrId, variant: StrId) -> Result<ConfigValue, String> {
    let Some(variants) = config.variants(ty) else {
        return Err(format!("`{ty}` is not a `#[known]` enum"));
    };
    if !variants.contains(&variant) {
        return Err(format!("`{ty}` has no variant `{variant}`"));
    }
    Ok(ConfigValue::Enum { ty, variant })
}

fn same_type(a: ConfigValue, b: ConfigValue) -> bool {
    match (a, b) {
        (ConfigValue::Enum { ty: x, .. }, ConfigValue::Enum { ty: y, .. }) => x == y,
        _ => std::mem::discriminant(&a) == std::mem::discriminant(&b),
    }
}
