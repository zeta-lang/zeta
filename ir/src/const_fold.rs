use crate::ast::Expr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Shl,
    Shr,
    BitAnd,
    BitOr,
    BitXor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FoldError {
    /// The result does not fit in `i64` (or a shift loses bits or is out of range).
    Overflow,
    DivisionByZero,
    /// Not a constant: a runtime value, an unsupported operator, a non-integer.
    NotConstant,
    /// A leaf failed and has already been reported; say nothing more about it.
    Reported,
}

/// `l op r`, checked. `None` of the old `Option` API is `Err` here, with the reason.
pub fn fold_binary(op: ConstOp, l: i64, r: i64) -> Result<i64, FoldError> {
    let checked = |v: Option<i64>| v.ok_or(FoldError::Overflow);
    match op {
        ConstOp::Add => checked(l.checked_add(r)),
        ConstOp::Sub => checked(l.checked_sub(r)),
        ConstOp::Mul => checked(l.checked_mul(r)),
        ConstOp::Div if r == 0 => Err(FoldError::DivisionByZero),
        ConstOp::Div => checked(l.checked_div(r)),
        ConstOp::Mod if r == 0 => Err(FoldError::DivisionByZero),
        ConstOp::Mod => checked(l.checked_rem(r)),
        ConstOp::Shl => {
            if !(0..64).contains(&r) {
                return Err(FoldError::Overflow);
            }
            let v = l.wrapping_shl(r as u32);
            // Bits shifted out (or into the sign) are an overflow, not a silent wrap.
            if v >> r != l {
                return Err(FoldError::Overflow);
            }
            Ok(v)
        }
        ConstOp::Shr => {
            if !(0..64).contains(&r) {
                return Err(FoldError::Overflow);
            }
            Ok(l >> r)
        }
        ConstOp::BitAnd => Ok(l & r),
        ConstOp::BitOr => Ok(l | r),
        ConstOp::BitXor => Ok(l ^ r),
    }
}

/// What one node of a tree is, as far as folding goes.
pub enum View<'e, E> {
    Number(i64),
    /// A name or local whose value the caller supplies.
    Leaf,
    Binary(ConstOp, &'e E, &'e E),
    Other,
}

pub trait ConstTree: Sized {
    fn view(&self) -> View<'_, Self>;
}

pub struct Failed<'e, E> {
    pub error: FoldError,
    pub at: &'e E,
}

impl<E> std::fmt::Debug for Failed<'_, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Failed({:?})", self.error)
    }
}

pub fn eval<'e, E: ConstTree>(
    e: &'e E,
    leaf: &mut dyn FnMut(&'e E) -> Result<i64, FoldError>,
) -> Result<i64, Failed<'e, E>> {
    match e.view() {
        View::Number(n) => Ok(n),
        View::Leaf => leaf(e).map_err(|error| Failed { error, at: e }),
        View::Binary(op, l, r) => {
            let l = eval(l, leaf)?;
            let r = eval(r, leaf)?;
            fold_binary(op, l, r).map_err(|error| Failed { error, at: e })
        }
        View::Other => Err(Failed {
            error: FoldError::NotConstant,
            at: e,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    enum T {
        N(i64),
        Name(&'static str),
        Bin(ConstOp, Box<T>, Box<T>),
        Call,
    }

    impl ConstTree for T {
        fn view(&self) -> View<'_, Self> {
            match self {
                T::N(n) => View::Number(*n),
                T::Name(_) => View::Leaf,
                T::Bin(op, l, r) => View::Binary(*op, l, r),
                T::Call => View::Other,
            }
        }
    }

    fn bin(op: ConstOp, l: T, r: T) -> T {
        T::Bin(op, Box::new(l), Box::new(r))
    }

    fn no_names(_: &T) -> Result<i64, FoldError> {
        Err(FoldError::NotConstant)
    }

    #[test]
    fn arithmetic() {
        use ConstOp::*;
        let e = bin(Add, T::N(1), bin(Mul, T::N(2), bin(Sub, T::N(10), T::N(4))));
        assert_eq!(eval(&e, &mut no_names).unwrap(), 13);
        let e = bin(Mod, bin(Div, T::N(17), T::N(5)), T::N(2));
        assert_eq!(eval(&e, &mut no_names).unwrap(), 1);
        let e = bin(
            BitOr,
            bin(Shl, T::N(1), T::N(4)),
            bin(BitAnd, T::N(7), T::N(3)),
        );
        assert_eq!(eval(&e, &mut no_names).unwrap(), 19);
        assert_eq!(fold_binary(BitXor, 6, 3), Ok(5));
    }

    #[test]
    fn leaves_get_their_values() {
        let e = bin(ConstOp::Mul, T::Name("N"), T::N(2));
        let mut ask = |t: &T| match t {
            T::Name("N") => Ok(21),
            _ => Err(FoldError::NotConstant),
        };
        assert_eq!(eval(&e, &mut ask).unwrap(), 42);
    }

    #[test]
    fn failures_name_the_node() {
        use ConstOp::*;
        // The division is the failing node, not the whole sum.
        let div = bin(Div, T::N(1), bin(Sub, T::N(2), T::N(2)));
        let e = bin(Add, T::N(5), div);
        let f = eval(&e, &mut no_names).unwrap_err();
        assert_eq!(f.error, FoldError::DivisionByZero);
        assert!(matches!(f.at, T::Bin(Div, ..)));

        let e = bin(Add, T::N(1), T::Call);
        let f = eval(&e, &mut no_names).unwrap_err();
        assert_eq!(f.error, FoldError::NotConstant);
        assert!(matches!(f.at, T::Call));

        let e = bin(Add, T::Name("x"), T::N(1));
        let f = eval(&e, &mut no_names).unwrap_err();
        assert!(matches!(f.at, T::Name("x")));
    }

    #[test]
    fn a_reported_leaf_stays_reported() {
        let e = bin(ConstOp::Add, T::Name("A"), T::N(1));
        let f = eval(&e, &mut |_| Err(FoldError::Reported)).unwrap_err();
        assert_eq!(f.error, FoldError::Reported);
    }

    #[test]
    fn overflow_is_an_error_not_a_wrap() {
        use ConstOp::*;
        assert_eq!(fold_binary(Add, i64::MAX, 1), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Sub, i64::MIN, 1), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Mul, i64::MAX, 2), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Div, i64::MIN, -1), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Mod, i64::MIN, -1), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Div, 1, 0), Err(FoldError::DivisionByZero));
        assert_eq!(fold_binary(Mod, 1, 0), Err(FoldError::DivisionByZero));
    }

    #[test]
    fn shifts() {
        use ConstOp::*;
        assert_eq!(fold_binary(Shl, 1, 62), Ok(1 << 62));
        assert_eq!(fold_binary(Shl, 1, 63), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Shl, 3, 62), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Shl, -1, 63), Ok(i64::MIN));
        assert_eq!(fold_binary(Shl, 1, 64), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Shl, 1, -1), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Shr, -8, 1), Ok(-4));
        assert_eq!(fold_binary(Shr, 8, 64), Err(FoldError::Overflow));
        assert_eq!(fold_binary(Shr, 8, 0), Ok(8));
    }
}

impl<'a, 'b> ConstTree for Expr<'a, 'b> {
    fn view(&self) -> View<'_, Self> {
        match self {
            Expr::Number { value, .. } => View::Number(*value),
            Expr::Ident { .. } | Expr::ModulePath { .. } | Expr::ModuleAccess { .. } => View::Leaf,
            Expr::Boolean { .. } => View::Other,
            _ => todo!(),
        }
    }
}
