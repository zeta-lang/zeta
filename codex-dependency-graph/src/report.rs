use std::fmt::Write;

use ir::{ast::RefKind, hir::StrId, span::SourceSpan};

use crate::{
    checks::{DiagKind, InferDiag, collect::InstanceDiagKind},
    graph_resolver::{GraphAccess, OwnedDiag},
    graph_type::{ArrayLength, GraphPrimitive, GraphType, GraphTypeKind},
    infer::MismatchReason,
    nodes::{CycleChain, CycleKind, ItemKey, ModuleId},
    program::{LangDiag, LangItems, LangProblem},
    type_convert::{ConstEvalError, TypeDiag},
};

/// One finding, tied to the function (or declaration) that owns it.
#[derive(Clone, Debug)]
pub struct ProgramDiag<'a, 'ty> {
    pub owner: ItemKey,
    pub span: SourceSpan<'a>,
    pub kind: ProgramDiagKind<'a, 'ty>,
}

#[derive(Clone, Debug)]
pub enum ProgramDiagKind<'a, 'ty> {
    /// Found while inferring a body.
    Infer(DiagKind<GraphType<'ty>>),
    /// A name or constant in a declaration or a written type.
    Type(TypeDiag<'a>),
    /// A cycle between declarations.
    Cycle(CycleChain<'a>),
    /// Found while making generic code concrete.
    Instance(InstanceDiagKind<'ty>),
    /// A `#[lang(..)]` attribute that was not honoured.
    Lang { name: StrId, problem: LangProblem },
}

impl<'a, 'ty> ProgramDiag<'a, 'ty> {
    pub fn module(&self) -> ModuleId {
        self.owner.module
    }

    pub fn from_infer(owner: ItemKey, d: &InferDiag<'a, GraphType<'ty>>) -> Self {
        Self {
            owner,
            span: d.span,
            kind: ProgramDiagKind::Infer(d.kind.clone()),
        }
    }

    pub fn from_type(d: &OwnedDiag<'a>) -> Self {
        Self {
            owner: d.owner,
            span: type_diag_span(&d.diag),
            kind: ProgramDiagKind::Type(d.diag.clone()),
        }
    }

    pub fn from_lang(d: &LangDiag<'a>) -> Self {
        Self {
            owner: d.item,
            span: d.span,
            kind: ProgramDiagKind::Lang {
                name: d.name,
                problem: d.problem,
            },
        }
    }

    /// Owned by the item the cycle starts at, reported at that link's use.
    pub fn from_cycle(c: &CycleChain<'a>) -> Option<Self> {
        let first = c.links.first()?;
        Some(Self {
            owner: first.from,
            span: first.span,
            kind: ProgramDiagKind::Cycle(c.clone()),
        })
    }
}

fn type_diag_span<'a>(d: &TypeDiag<'a>) -> SourceSpan<'a> {
    use TypeDiag::*;
    match d {
        UnresolvedType { span, .. }
        | UnresolvedValue { span, .. }
        | Ambiguous { span, .. }
        | NotAnInterface { span }
        | TooManyGenericArgs { span, .. }
        | MissingGenericArgs { span, .. }
        | GenericArgsOnParam { span }
        | ConstInTypePosition { span }
        | ExpectedConstArg { span }
        | ThisOutsideImpl { span }
        | PlaceholderNotAllowed { span }
        | Unsupported { span, .. }
        | NegativeConst { span, .. }
        | UnsupportedConstExpr { span }
        | ConstEval { span, .. } => *span,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedDiag {
    pub owner: ItemKey,
    pub line: usize,
    pub column: usize,
    pub end_line: usize,
    pub end_column: usize,
    pub message: String,
}

impl RenderedDiag {
    pub fn module(&self) -> ModuleId {
        self.owner.module
    }
}

pub struct Printer<'g, G> {
    g: &'g G,
}

impl<'g, 'a, G: GraphAccess<'a>> Printer<'g, G> {
    pub fn new(g: &'g G) -> Self {
        Self { g }
    }

    pub fn render(&self, d: &ProgramDiag<'_, '_>) -> RenderedDiag {
        RenderedDiag {
            owner: d.owner,
            line: d.span.line,
            column: d.span.column,
            end_line: d.span.end_line,
            end_column: d.span.end_column,
            message: self.message(&d.kind),
        }
    }

    pub fn message(&self, kind: &ProgramDiagKind<'_, '_>) -> String {
        match kind {
            ProgramDiagKind::Infer(k) => self.infer(k),
            ProgramDiagKind::Type(k) => self.type_diag(k),
            ProgramDiagKind::Cycle(c) => self.cycle(c),
            ProgramDiagKind::Instance(k) => self.instance(k),
            ProgramDiagKind::Lang { name, problem } => self.lang(name.as_str(), *problem),
        }
    }

    fn lang(&self, name: &str, problem: LangProblem) -> String {
        match problem {
            LangProblem::Unknown => format!(
                "unknown lang item `{name}` (the compiler knows: {})",
                LangItems::KNOWN.join(", ")
            ),
            LangProblem::Duplicate { first } => format!(
                "lang item `{name}` is already declared by `{}`; the first declaration is used",
                self.item(first)
            ),
        }
    }

    pub fn item(&self, key: ItemKey) -> String {
        match self.g.find_item(key) {
            Some(info) => info.name.to_string(),
            None => format!("<item {}>", key.item.0),
        }
    }

    pub fn ty(&self, ty: GraphType<'_>) -> String {
        let mut out = String::new();
        self.write_ty(&mut out, ty);
        out
    }

    fn list(&self, out: &mut String, tys: &[GraphType<'_>]) {
        for (i, t) in tys.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            self.write_ty(out, *t);
        }
    }

    fn generic_name(&self, owner: ItemKey, index: u32) -> String {
        self.g
            .find_declaration(owner)
            .and_then(|d| {
                d.generics()
                    .get(index as usize)
                    .map(|g| g.type_name.to_string())
            })
            .unwrap_or_else(|| format!("T{index}"))
    }

    fn len(&self, len: ArrayLength) -> String {
        match len {
            ArrayLength::Known(n) => n.to_string(),
            ArrayLength::Param { owner, index } => self.generic_name(owner, index),
            ArrayLength::Const(item) => self.item(item),
        }
    }

    fn write_ty(&self, out: &mut String, ty: GraphType<'_>) {
        match ty.get_kind() {
            GraphTypeKind::Prim(p) => out.push_str(prim_name(*p)),
            GraphTypeKind::Adt { def, args } => {
                out.push_str(&self.item(*def));
                if !args.is_empty() {
                    out.push('<');
                    self.list(out, args);
                    out.push('>');
                }
            }
            GraphTypeKind::Dyn(bounds) => {
                out.push_str("dyn ");
                for (i, b) in bounds.iter().enumerate() {
                    if i > 0 {
                        out.push_str(" + ");
                    }
                    out.push_str(&self.item(b.interface));
                    if !b.args.is_empty() {
                        out.push('<');
                        self.list(out, b.args);
                        out.push('>');
                    }
                }
            }
            GraphTypeKind::GenericParam { owner, index } => {
                out.push_str(&self.generic_name(*owner, *index))
            }
            GraphTypeKind::ReceiverTy { .. } => out.push_str("This"),
            GraphTypeKind::Ref { inner, kind } => {
                out.push_str(match kind {
                    RefKind::Shared => "&",
                    RefKind::Alias => "&alias ",
                    RefKind::Unique => "&mut ",
                });
                self.write_ty(out, *inner);
            }
            GraphTypeKind::Ptr {
                inner,
                safety,
                mutability,
            } => {
                match safety {
                    crate::graph_type::PtrKind::Safe => {
                        let _ = write!(out, "*{mutability} ");
                        self.write_ty(out, *inner);
                    }
                    crate::graph_type::PtrKind::Unsafe => {
                        let _ = write!(out, "[*]{mutability} ");
                        self.write_ty(out, *inner);
                    }
                };
            }
            GraphTypeKind::Owned(inner) => {
                out.push_str("^");
                self.write_ty(out, *inner);
            }
            GraphTypeKind::Slice(inner) => {
                out.push_str("[]");
                self.write_ty(out, *inner);
            }
            GraphTypeKind::Array { inner, len } => {
                let _ = write!(out, "[{}]", self.len(*len));
                self.write_ty(out, *inner);
            }
            GraphTypeKind::Tuple(items) => {
                out.push('(');
                self.list(out, items);
                out.push(')');
            }
            GraphTypeKind::Nullable(inner) => {
                self.write_ty(out, *inner);
                out.push('?');
            }
            GraphTypeKind::FuncPtr { params, ret } => {
                out.push_str("fn(");
                self.list(out, params);
                out.push_str("): ");
                self.write_ty(out, *ret);
            }
            GraphTypeKind::AnonStruct(fields) => {
                out.push_str("struct { ");
                for (i, f) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "{}: ", f.name);
                    self.write_ty(out, f.ty);
                }
                out.push_str(" }");
            }
            GraphTypeKind::AnonEnum(_) => out.push_str("enum { .. }"),
            GraphTypeKind::Error => out.push_str("<error>"),
        }
    }

    fn infer(&self, kind: &DiagKind<GraphType<'_>>) -> String {
        use DiagKind::*;
        let t = |ty: &GraphType<'_>| self.ty(*ty);
        match kind {
            TypeMismatch {
                expected,
                found,
                reason,
            } => {
                let why = match reason {
                    MismatchReason::Shape => "",
                    MismatchReason::Qualifier => " (different reference or pointer kind)",
                    MismatchReason::Literal => " (a literal of the wrong kind)",
                    MismatchReason::Length => " (different array lengths)",
                    MismatchReason::Arity => " (different number of elements)",
                    MismatchReason::InfiniteOccurs => " (would make an infinitely large type)",
                };
                format!("expected `{}`, found `{}`{why}", t(expected), t(found))
            }
            CannotInfer => "cannot infer a type here; add an annotation".into(),
            TypeMustBeKnown => "the type must be known at this point".into(),
            UnresolvedName { name } => format!("cannot find `{name}` in this scope"),
            AmbiguousName { name } => format!("`{name}` is ambiguous here"),
            NotCallable { ty } => format!("`{}` is not callable", t(ty)),
            NoMethod { receiver, name } => format!("no method `{name}` on `{}`", t(receiver)),
            NotAMethod { name } => format!("`{name}` cannot be called with method syntax"),
            NoField { ty, field } => format!("`{}` has no field `{field}`", t(ty)),
            NotAStruct { ty } => format!("`{}` is not a struct", t(ty)),
            UnknownStructField { adt, field } => {
                format!("`{}` has no field `{field}`", self.item(*adt))
            }
            DuplicateStructField { field } => format!("field `{field}` is set twice"),
            WrongArgCount { expected, found } => {
                format!("expected {expected} argument(s), found {found}")
            }
            WrongGenericCount { expected, found } => {
                format!("expected {expected} generic argument(s), found {found}")
            }
            InvalidBinaryOp { op, left, right } => {
                format!("cannot apply `{op}` to `{}` and `{}`", t(left), t(right))
            }
            InvalidUnaryOp { op, operand } => format!("cannot apply `{op}` to `{}`", t(operand)),
            InvalidCast { from, to } => format!("cannot cast `{}` to `{}`", t(from), t(to)),
            CannotDeref { ty } => format!("`{}` cannot be dereferenced", t(ty)),
            CannotIndex { ty } => format!("`{}` cannot be indexed", t(ty)),
            OrElseOnNonNullable { ty } => format!("`{}` is not nullable", t(ty)),
            PatternMismatch { scrutinee } => {
                format!("this pattern cannot match `{}`", t(scrutinee))
            }
            UnknownVariant { adt, name } => {
                format!("`{}` has no variant `{name}`", self.item(*adt))
            }
            WrongVariantArity { expected, found } => {
                format!("this variant has {expected} field(s), the pattern has {found}")
            }
            OrPatternBindings { name } => {
                format!("`{name}` is not bound in every alternative of this pattern")
            }
            UnsatisfiedBound { ty, interface } => {
                format!("`{}` does not implement `{}`", t(ty), self.item(*interface))
            }
            AmbiguousImpl { ty, interface } => format!(
                "more than one impl of `{}` could apply to `{}`",
                self.item(*interface),
                t(ty)
            ),
            ThisOutsideImpl => "`this` is only available inside an impl or interface".into(),
            UnknownIntrinsic { name } => format!("unknown intrinsic `${name}`"),
            MissingLangItem { what } => format!("the standard library does not define `{what}`"),
            Unsupported { what } => format!("{what} is not supported yet"),
            IntrinsicArity {
                intrinsic,
                expected,
                found,
            } => format!(
                "`${}` takes {expected} argument(s), found {found}",
                intrinsic.name()
            ),
        }
    }

    fn type_diag(&self, kind: &TypeDiag<'_>) -> String {
        use TypeDiag::*;
        let path = |p: &[StrId], name: &StrId| {
            let mut s = String::new();
            for seg in p {
                let _ = write!(s, "{seg}::");
            }
            let _ = write!(s, "{name}");
            s
        };
        match kind {
            UnresolvedType { path: p, name, .. } => format!("cannot find type `{}`", path(p, name)),
            UnresolvedValue { path: p, name, .. } => {
                format!("cannot find value `{}`", path(p, name))
            }
            Ambiguous {
                path: p,
                name,
                candidates,
                ..
            } => {
                format!(
                    "`{}` is ambiguous ({} candidates)",
                    path(p, name),
                    candidates.len()
                )
            }
            NotAnInterface { .. } => "only an interface can be used after `dyn`".into(),
            TooManyGenericArgs {
                expected, found, ..
            } => {
                format!("expected at most {expected} generic argument(s), found {found}")
            }
            MissingGenericArgs {
                required, found, ..
            } => {
                format!("expected at least {required} generic argument(s), found {found}")
            }
            GenericArgsOnParam { .. } => "a generic parameter takes no arguments".into(),
            ConstInTypePosition { .. } => "a const parameter cannot be used as a type".into(),
            ExpectedConstArg { .. } => "expected the name of a constant".into(),
            ThisOutsideImpl { .. } => "`This` is only available inside an impl or interface".into(),
            PlaceholderNotAllowed { .. } => "`_` is not allowed in a declaration".into(),
            Unsupported { what, .. } => format!("{what} is not supported yet"),
            NegativeConst { value, .. } => format!("a length cannot be negative (found {value})"),
            UnsupportedConstExpr { .. } => {
                "only literals and constant names are allowed here".into()
            }
            ConstEval { error, .. } => match error {
                ConstEvalError::Overflow => "constant evaluation overflowed".into(),
                ConstEvalError::DivisionByZero => "division by zero in a constant".into(),
                ConstEvalError::NotConstant => "this is not a compile-time integer".into(),
            },
        }
    }

    fn cycle(&self, c: &CycleChain<'_>) -> String {
        let what = match c.kind {
            CycleKind::Alias => "type alias cycle",
            CycleKind::ConstEval => "constants depend on each other",
            CycleKind::TypeLayout => "a type contains itself by value",
            CycleKind::Mixed => "declarations depend on each other in a cycle",
            CycleKind::StaticInit => "static initializations depend on each other",
        };
        let mut s = format!("{what}: ");
        for (i, link) in c.links.iter().enumerate() {
            if i == 0 {
                s.push_str(&self.item(link.from));
            }
            let _ = write!(s, " -> {}", self.item(link.to));
        }
        s
    }

    fn instance(&self, kind: &InstanceDiagKind<'_>) -> String {
        match kind {
            InstanceDiagKind::NotConcrete { callee } => {
                format!(
                    "cannot call `{}`: its type arguments are not known",
                    self.item(*callee)
                )
            }
            InstanceDiagKind::TooDeep { item } => format!(
                "`{}` is instantiated with ever deeper types (polymorphic recursion)",
                self.item(*item)
            ),
            InstanceDiagKind::NoImpl {
                interface,
                method,
                receiver_ty: self_ty,
            } => format!(
                "`{}` does not implement `{}`, which `{}` needs",
                self.ty(*self_ty),
                self.item(*interface),
                self.item(*method)
            ),
            InstanceDiagKind::ArgCount {
                item,
                expected,
                found,
            } => format!(
                "`{}` takes {expected} generic argument(s), found {found}",
                self.item(*item)
            ),
        }
    }
}

fn prim_name(p: GraphPrimitive) -> &'static str {
    match p {
        GraphPrimitive::I8 => "i8",
        GraphPrimitive::I16 => "i16",
        GraphPrimitive::I32 => "i32",
        GraphPrimitive::I64 => "i64",
        GraphPrimitive::I128 => "i128",
        GraphPrimitive::U8 => "u8",
        GraphPrimitive::U16 => "u16",
        GraphPrimitive::U32 => "u32",
        GraphPrimitive::U64 => "u64",
        GraphPrimitive::U128 => "u128",
        GraphPrimitive::Isize => "isize",
        GraphPrimitive::Usize => "usize",
        GraphPrimitive::F32 => "f32",
        GraphPrimitive::F64 => "f64",
        GraphPrimitive::Bool => "bool",
        GraphPrimitive::Char => "char",
        GraphPrimitive::Str => "str",
        GraphPrimitive::Void => "void",
        GraphPrimitive::Never => "!",
        GraphPrimitive::Type => "type",
    }
}
