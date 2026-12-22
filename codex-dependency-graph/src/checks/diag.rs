use std::cmp::Ordering;

use ir::{ast::Op, hir::StrId, span::SourceSpan};

use crate::{infer::MismatchReason, nodes::ItemKey};

use super::intrinsics::IntrinsicKind;

#[derive(Clone, Debug, PartialEq)]
pub struct InferDiag<'a, T> {
    pub span: SourceSpan<'a>,
    pub kind: DiagKind<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DiagKind<T> {
    TypeMismatch {
        expected: T,
        found: T,
        reason: MismatchReason,
    },
    CannotInfer,
    TypeMustBeKnown,
    UnresolvedName {
        name: StrId,
    },
    AmbiguousName {
        name: StrId,
    },
    NotCallable {
        ty: T,
    },
    NoMethod {
        receiver: T,
        name: StrId,
    },
    NotAMethod {
        name: StrId,
    },
    NoField {
        ty: T,
        field: StrId,
    },
    NotAStruct {
        ty: T,
    },
    UnknownStructField {
        adt: ItemKey,
        field: StrId,
    },
    DuplicateStructField {
        field: StrId,
    },
    WrongArgCount {
        expected: usize,
        found: usize,
    },
    WrongGenericCount {
        expected: usize,
        found: usize,
    },
    InvalidBinaryOp {
        op: Op,
        left: T,
        right: T,
    },
    InvalidUnaryOp {
        op: Op,
        operand: T,
    },
    InvalidCast {
        from: T,
        to: T,
    },
    CannotDeref {
        ty: T,
    },
    CannotIndex {
        ty: T,
    },
    OrElseOnNonNullable {
        ty: T,
    },
    PatternMismatch {
        scrutinee: T,
    },
    UnknownVariant {
        adt: ItemKey,
        name: StrId,
    },
    WrongVariantArity {
        expected: usize,
        found: usize,
    },
    /// An or-pattern whose alternatives bind different names.
    OrPatternBindings {
        name: StrId,
    },
    UnsatisfiedBound {
        ty: T,
        interface: ItemKey,
    },
    AmbiguousImpl {
        ty: T,
        interface: ItemKey,
    },
    ThisOutsideImpl,
    UnknownIntrinsic {
        name: StrId,
    },
    /// Something the language needs from the standard library (`Range`) isn't there.
    MissingLangItem {
        what: &'static str,
    },
    /// A construct body inference doesn't model yet.
    Unsupported {
        what: &'static str,
    },
    IntrinsicArity {
        intrinsic: IntrinsicKind,
        expected: usize,
        found: usize,
    },
}

impl<T: Copy> DiagKind<T> {
    pub fn types(&self) -> Vec<T> {
        use DiagKind::*;
        match self {
            TypeMismatch {
                expected, found, ..
            } => vec![*expected, *found],
            NotCallable { ty }
            | NoField { ty, .. }
            | NotAStruct { ty }
            | CannotDeref { ty }
            | CannotIndex { ty }
            | OrElseOnNonNullable { ty }
            | UnsatisfiedBound { ty, .. }
            | AmbiguousImpl { ty, .. } => vec![*ty],
            NoMethod { receiver, .. } => vec![*receiver],
            InvalidBinaryOp { left, right, .. } => vec![*left, *right],
            InvalidUnaryOp { operand, .. } => vec![*operand],
            InvalidCast { from, to } => vec![*from, *to],
            PatternMismatch { scrutinee } => vec![*scrutinee],
            _ => Vec::new(),
        }
    }

    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> DiagKind<U> {
        use DiagKind::*;
        match self {
            TypeMismatch {
                expected,
                found,
                reason,
            } => TypeMismatch {
                expected: f(expected),
                found: f(found),
                reason,
            },
            CannotInfer => CannotInfer,
            TypeMustBeKnown => TypeMustBeKnown,
            UnresolvedName { name } => UnresolvedName { name },
            AmbiguousName { name } => AmbiguousName { name },
            NotCallable { ty } => NotCallable { ty: f(ty) },
            NoMethod { receiver, name } => NoMethod {
                receiver: f(receiver),
                name,
            },
            NotAMethod { name } => NotAMethod { name },
            NoField { ty, field } => NoField { ty: f(ty), field },
            NotAStruct { ty } => NotAStruct { ty: f(ty) },
            UnknownStructField { adt, field } => UnknownStructField { adt, field },
            DuplicateStructField { field } => DuplicateStructField { field },
            WrongArgCount { expected, found } => WrongArgCount { expected, found },
            WrongGenericCount { expected, found } => WrongGenericCount { expected, found },
            InvalidBinaryOp { op, left, right } => InvalidBinaryOp {
                op,
                left: f(left),
                right: f(right),
            },
            InvalidUnaryOp { op, operand } => InvalidUnaryOp {
                op,
                operand: f(operand),
            },
            InvalidCast { from, to } => InvalidCast {
                from: f(from),
                to: f(to),
            },
            CannotDeref { ty } => CannotDeref { ty: f(ty) },
            CannotIndex { ty } => CannotIndex { ty: f(ty) },
            OrElseOnNonNullable { ty } => OrElseOnNonNullable { ty: f(ty) },
            PatternMismatch { scrutinee } => PatternMismatch {
                scrutinee: f(scrutinee),
            },
            UnknownVariant { adt, name } => UnknownVariant { adt, name },
            WrongVariantArity { expected, found } => WrongVariantArity { expected, found },
            OrPatternBindings { name } => OrPatternBindings { name },
            UnsatisfiedBound { ty, interface } => UnsatisfiedBound {
                ty: f(ty),
                interface,
            },
            AmbiguousImpl { ty, interface } => AmbiguousImpl {
                ty: f(ty),
                interface,
            },
            ThisOutsideImpl => ThisOutsideImpl,
            UnknownIntrinsic { name } => UnknownIntrinsic { name },
            MissingLangItem { what } => MissingLangItem { what },
            Unsupported { what } => Unsupported { what },
            IntrinsicArity {
                intrinsic,
                expected,
                found,
            } => IntrinsicArity {
                intrinsic,
                expected,
                found,
            },
        }
    }
}

impl<T> DiagKind<T> {
    fn rank(&self) -> u8 {
        match self {
            Self::UnresolvedName { .. } => 0,
            Self::AmbiguousName { .. } => 1,
            Self::TypeMismatch { .. } => 2,
            Self::AmbiguousImpl { .. } => 80,
            Self::CannotInfer => 90,
            Self::TypeMustBeKnown => 91,
            _ => 50,
        }
    }
}

impl<'a, T> InferDiag<'a, T> {
    fn position(&self) -> (&'a str, usize, usize, usize, usize) {
        let s = self.span;
        (s.file_name, s.line, s.column, s.end_line, s.end_column)
    }
}

pub fn sort_diags<T>(diags: &mut [InferDiag<'_, T>]) {
    diags.sort_by(|a, b| {
        a.position()
            .cmp(&b.position())
            .then(a.kind.rank().cmp(&b.kind.rank()))
            .then(Ordering::Equal)
    });
}
