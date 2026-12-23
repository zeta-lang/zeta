use std::{cell::Cell, sync::Arc};

use ir::{
    ast::{Block, Expr, LambdaParam, LetStmt, Op, Stmt, Type, TypeKind, Visibility},
    hir::StrId,
    span::SourceSpan,
};
use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool};

use crate::{
    graph_type::{GraphPrimitive, GraphType, GraphTypeInterner, StableIds},
    infer::Head,
    nodes::{ItemId, ItemKey, ItemRole, ModuleId},
};

use super::{
    ExprIndex, InferredBodyResult,
    diag::DiagKind,
    env::{
        AdtInfo, BoundSatisfactionCandidate, BuiltinField, FunctionSignature, GenericInfo,
        ImplInfo, InterfaceImpl, LangItem, LoweredType, MethodCandidate, ParamInfo,
        ProgramBodyQueries, ThisMode, ValueRes,
    },
    infer_initializer,
    intrinsics::IntrinsicKind,
    result::Adjustment,
};

fn key(n: u32) -> ItemKey {
    ItemKey {
        module: ModuleId(0),
        item: ItemId(n),
        role: ItemRole::Type,
    }
}

const OWNER: u32 = 0;
const ID_FN: u32 = 1; // id<T>(x: T): T
const NOT_FN: u32 = 2; // not(x: bool): bool
const APPLY_FN: u32 = 3; // apply(f: func(i32): i32): i32
const DEFAULTED_FN: u32 = 4; // pad(x: i32, y: i32 = _): i32
const SHOW_FN: u32 = 6; // show<T: Show>(x: T): T
const SHOW: u32 = 10; // interface Show, implemented by i32, bool and (twice) i64

struct Mock<'b> {
    interner: &'b GraphTypeInterner<'b>,
}

impl StableIds for Mock<'_> {
    fn stable_id(&self, key: ItemKey) -> u128 {
        u128::from(key.item.0) + 1000
    }
}

impl<'b> Mock<'b> {
    fn prim(&self, p: GraphPrimitive) -> GraphType<'b> {
        self.interner.alloc_graph_primitive(p)
    }

    fn sig(&self, func: u32) -> Option<FunctionSignature<'b>> {
        let (i32_, bool_) = (
            self.prim(GraphPrimitive::I32),
            self.prim(GraphPrimitive::Bool),
        );
        let param = |name: &'static str, ty, has_default| ParamInfo {
            name: StrId::from_static(name),
            ty,
            has_default,
        };
        Some(match func {
            ID_FN => {
                let t = self.interner.alloc_param(self, key(ID_FN), 0);
                FunctionSignature {
                    owner: key(ID_FN),
                    generics: vec![GenericInfo {
                        name: StrId::from_static("T"),
                        is_const: false,
                        bounds: vec![],
                        owner: ItemKey {
                            module: ModuleId(0),
                            item: ItemId(0),
                            role: ItemRole::Type,
                        },
                        default: None,
                    }],
                    this: None,
                    params: vec![param("x", t, false)],
                    ret: t,
                }
            }
            NOT_FN => FunctionSignature {
                owner: key(NOT_FN),
                generics: vec![],
                this: None,
                params: vec![param("x", bool_, false)],
                ret: bool_,
            },
            APPLY_FN => FunctionSignature {
                owner: key(APPLY_FN),
                generics: vec![],
                this: None::<ThisMode>,
                params: vec![param("f", self.interner.func(&[i32_], i32_), false)],
                ret: i32_,
            },
            DEFAULTED_FN => FunctionSignature {
                owner: key(DEFAULTED_FN),
                generics: vec![],
                this: None,
                params: vec![param("x", i32_, false), param("y", i32_, true)],
                ret: i32_,
            },
            SHOW_FN => {
                let t = self.interner.alloc_param(self, key(SHOW_FN), 0);
                let bound = self.interner.alloc_dyn_bounds(self, &[(key(SHOW), &[])]);
                FunctionSignature {
                    owner: key(SHOW_FN),
                    generics: vec![GenericInfo {
                        name: StrId::from_static("T"),
                        is_const: false,
                        bounds: vec![bound],
                        owner: ItemKey {
                            module: ModuleId(0),
                            item: ItemId(func),
                            role: ItemRole::FuncSig,
                        },
                        default: None,
                    }],
                    this: None,
                    params: vec![param("x", t, false)],
                    ret: t,
                }
            }
            _ => return None,
        })
    }

    fn show_impl(&self, item: u32, target: GraphPrimitive) -> BoundSatisfactionCandidate<'b> {
        BoundSatisfactionCandidate::Impl(InterfaceImpl {
            impl_info: ImplInfo {
                item: key(item),
                generics: vec![],
                target: self.prim(target),
            },
            interface_args: vec![],
        })
    }
}

impl<'b> ProgramBodyQueries<'static, 'b> for Mock<'b> {
    fn get_interner(&self) -> &GraphTypeInterner<'b> {
        self.interner
    }
    fn get_owner(&self) -> ItemKey {
        key(OWNER)
    }
    fn get_receiver_type(&self) -> Option<GraphType<'b>> {
        None
    }
    fn lower_type(&self, ty: &Type<'static, 'static>) -> LoweredType<'b> {
        let base = match ty.kind {
            TypeKind::I32 => self.prim(GraphPrimitive::I32),
            TypeKind::I64 => self.prim(GraphPrimitive::I64),
            TypeKind::U8 => self.prim(GraphPrimitive::U8),
            TypeKind::F64 => self.prim(GraphPrimitive::F64),
            TypeKind::Boolean => self.prim(GraphPrimitive::Bool),
            TypeKind::Void => self.prim(GraphPrimitive::Void),
            _ => self.interner.error(),
        };
        let ty = if ty.nullable {
            self.interner.nullable(base)
        } else {
            base
        };
        LoweredType {
            ty,
            placeholders: 0,
        }
    }
    fn resolve_value(&self, path: &[StrId], name: StrId, _at: SourceSpan<'static>) -> ValueRes {
        if !path.is_empty() {
            return ValueRes::Missing;
        }
        match name.as_str() {
            "id" => ValueRes::Func(key(ID_FN)),
            "not" => ValueRes::Func(key(NOT_FN)),
            "apply" => ValueRes::Func(key(APPLY_FN)),
            "pad" => ValueRes::Func(key(DEFAULTED_FN)),
            "show" => ValueRes::Func(key(SHOW_FN)),
            _ => ValueRes::Missing,
        }
    }
    fn value_type(&self, _item: ItemKey) -> GraphType<'b> {
        self.interner.error()
    }
    fn find_adt(&self, _def: ItemKey) -> Option<Arc<AdtInfo<'b>>> {
        None
    }
    fn get_func_signature(&self, func: ItemKey) -> Option<Arc<FunctionSignature<'b>>> {
        self.sig(func.item.0).map(Arc::new)
    }
    fn find_methods_named(&self, _head: &Head, _name: StrId) -> Vec<MethodCandidate<'b>> {
        Vec::new()
    }
    fn find_implementations(
        &self,
        interface: ItemKey,
        head: &Head,
    ) -> Vec<BoundSatisfactionCandidate<'b>> {
        match (interface.item.0, head) {
            (SHOW, Head::Prim(GraphPrimitive::I32)) => {
                vec![self.show_impl(20, GraphPrimitive::I32)]
            }
            (SHOW, Head::Prim(GraphPrimitive::Bool)) => {
                vec![self.show_impl(21, GraphPrimitive::Bool)]
            }
            (SHOW, Head::Prim(GraphPrimitive::I64)) => {
                vec![
                    self.show_impl(22, GraphPrimitive::I64),
                    self.show_impl(23, GraphPrimitive::I64),
                ]
            }
            _ => Vec::new(),
        }
    }
    fn find_builtin_field(&self, _name: StrId) -> BuiltinField {
        BuiltinField::Other
    }
    fn get_lang_item(&self, _item: LangItem) -> Option<ItemKey> {
        None
    }
    fn get_intrinsic(&self, _name: StrId) -> Option<IntrinsicKind> {
        None
    }

    fn get_auto_interface_kind(&self, _interface: ItemKey) -> Option<super::env::AutoInterface> {
        None
    }
}

type E = Expr<'static, 'static>;
type S = Stmt<'static, 'static>;

fn leak<T>(t: T) -> &'static T {
    Box::leak(Box::new(t))
}

struct Ast {
    next: Cell<usize>,
}

impl Ast {
    fn new() -> Self {
        Self { next: Cell::new(1) }
    }

    fn span(&self) -> SourceSpan<'static> {
        let line = self.next.get();
        self.next.set(line + 1);
        SourceSpan {
            file_name: "test",
            line,
            column: 1,
            end_line: line,
            end_column: 2,
        }
    }

    fn num(&self, value: i64) -> E {
        Expr::Number {
            value,
            span: self.span(),
        }
    }
    fn decimal(&self, value: f64) -> E {
        Expr::Decimal {
            value: value.into(),
            span: self.span(),
        }
    }
    fn boolean(&self, value: bool) -> E {
        Expr::Boolean {
            value,
            span: self.span(),
        }
    }
    fn null(&self) -> E {
        Expr::Null { span: self.span() }
    }
    fn ident(&self, name: &'static str) -> E {
        Expr::Ident {
            name: StrId::from_static(name),
            span: self.span(),
        }
    }
    fn call(&self, name: &'static str, args: Vec<E>) -> E {
        let callee = leak(self.ident(name));
        Expr::Call {
            callee,
            generic_args: &[],
            arguments: Vec::leak(args),
            span: self.span(),
        }
    }
    fn binary(&self, left: E, op: Op, right: E) -> E {
        Expr::Binary {
            left: leak(left),
            op,
            right: leak(right),
            span: self.span(),
        }
    }
    fn lambda(&self, param: &'static str, body: E) -> E {
        let stmt = Stmt::ExprStmt(leak(ir::ast::InternalExprStmt {
            expr: leak(body),
            span: self.span(),
        }));
        let block = leak(Block {
            block: Vec::leak(vec![stmt]),
            span: self.span(),
        });
        let params = vec![LambdaParam {
            name: StrId::from_static(param),
            type_annotation: None,
            multi_place: None,
            span: self.span(),
        }];
        Expr::Lambda {
            is_move: false,
            modifiers: None,
            params: Vec::leak(params),
            return_type: None,
            ensures: &[],
            body: block,
            span: self.span(),
        }
    }
    fn if_else(&self, cond: E, then: E, otherwise: E) -> E {
        let then_branch = leak(self.block_of(vec![self.expr_stmt(then)]));
        let else_block = leak(self.block_of(vec![self.expr_stmt(otherwise)]));
        let if_stmt = leak(ir::ast::IfStmt {
            condition: leak(cond),
            then_branch,
            else_branch: Some(leak(ir::ast::ElseIfBranch::Else(else_block))),
            span: self.span(),
        });
        Expr::If {
            if_stmt,
            span: self.span(),
        }
    }
    fn expr_stmt(&self, e: E) -> S {
        Stmt::ExprStmt(leak(ir::ast::InternalExprStmt {
            expr: leak(e),
            span: self.span(),
        }))
    }
    fn ty(&self, kind: TypeKind<'static, 'static>, nullable: bool) -> Type<'static, 'static> {
        Type {
            kind,
            nullable,
            span: self.span(),
        }
    }
    fn let_(&self, name: &'static str, annotation: Option<Type<'static, 'static>>, value: E) -> S {
        Stmt::Let(leak(LetStmt {
            ident: StrId::from_static(name),
            type_annotation: annotation.unwrap_or_else(|| self.ty(TypeKind::Infer, false)),
            value: leak(value),
            mutable: false,
            is_static: false,
            catch_pattern: None,
            span: self.span(),
            manual: false,
            visibility: Visibility::Private,
        }))
    }
    fn block_of(&self, stmts: Vec<S>) -> Block<'static, 'static> {
        Block {
            block: Vec::leak(stmts),
            span: self.span(),
        }
    }

    fn body(&self, mut stmts: Vec<S>, last: E) -> E {
        stmts.push(self.expr_stmt(last));
        Expr::Block(leak(self.block_of(stmts)))
    }
}

fn infer(
    value: E,
    annotation: Option<Type<'static, 'static>>,
    check: impl FnOnce(&InferredBodyResult<'static, '_>),
) {
    let bump = GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap();
    let interner = GraphTypeInterner::new(&bump, Arc::new(StringPool::new().unwrap()));
    let env = Mock {
        interner: &interner,
    };
    let value = leak(value);
    let index = ExprIndex::of_expr(value);
    let inferred = infer_initializer(&env, value, annotation.as_ref(), &index);
    check(&inferred);
}

fn is_prim(t: GraphType<'_>, p: GraphPrimitive) -> bool {
    matches!(t.get_kind(), crate::graph_type::GraphTypeKind::Prim(q) if *q == p)
}

fn kinds<'a, 'b>(i: &'a InferredBodyResult<'static, 'b>) -> Vec<&'a DiagKind<GraphType<'b>>> {
    i.diags.iter().map(|d| &d.kind).collect()
}

#[test]
fn unconstrained_integer_literal_defaults_to_i32() {
    let a = Ast::new();
    infer(
        a.body(vec![a.let_("x", None, a.num(1))], a.ident("x")),
        None,
        |r| {
            assert!(r.diags.is_empty(), "{:?}", r.diags);
            assert!(is_prim(r.types.ret, GraphPrimitive::I32));
        },
    );
}

#[test]
fn annotation_decides_the_literal() {
    let a = Ast::new();
    let ann = a.ty(TypeKind::I64, false);
    infer(
        a.body(vec![a.let_("x", Some(ann), a.num(1))], a.ident("x")),
        None,
        |r| {
            assert!(r.diags.is_empty(), "{:?}", r.diags);
            assert!(is_prim(r.types.ret, GraphPrimitive::I64));
        },
    );
}

#[test]
fn later_use_decides_the_literal() {
    let a = Ast::new();
    let ann = a.ty(TypeKind::U8, false);
    let body = a.body(
        vec![
            a.let_("x", None, a.num(1)),
            a.let_("y", Some(ann), a.ident("x")),
        ],
        a.ident("x"),
    );
    infer(body, None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
        assert!(is_prim(r.types.ret, GraphPrimitive::U8));
    });
}

#[test]
fn integer_literal_next_to_float_is_a_float() {
    let a = Ast::new();
    infer(a.binary(a.num(2), Op::Mul, a.decimal(1.5)), None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
        assert!(is_prim(r.types.ret, GraphPrimitive::F64));
    });
}

#[test]
fn generic_call_instantiates_per_call() {
    let a = Ast::new();
    let body = a.body(
        vec![a.let_("b", None, a.call("id", vec![a.boolean(true)]))],
        a.call("id", vec![a.num(7)]),
    );
    infer(body, None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
        assert!(is_prim(r.types.ret, GraphPrimitive::I32));
        assert!(
            r.types
                .locals
                .iter()
                .any(|l| is_prim(l.ty, GraphPrimitive::Bool))
        );
    });
}

#[test]
fn mismatch_is_reported_once_at_the_value() {
    let a = Ast::new();
    let ann = a.ty(TypeKind::Boolean, false);
    infer(
        a.body(vec![a.let_("x", Some(ann), a.num(1))], a.ident("x")),
        None,
        |r| {
            assert!(
                matches!(kinds(r)[..], [DiagKind::TypeMismatch { .. }]),
                "{:?}",
                r.diags
            );
        },
    );
}

#[test]
fn unknown_name_is_reported_and_does_not_cascade() {
    let a = Ast::new();
    let body = a.body(
        vec![a.let_("x", None, a.ident("nope"))],
        a.binary(a.ident("x"), Op::Add, a.num(1)),
    );
    infer(body, None, |r| {
        assert!(
            matches!(kinds(r)[..], [DiagKind::UnresolvedName { .. }]),
            "{:?}",
            r.diags
        );
    });
}

#[test]
fn wrong_argument_count() {
    let a = Ast::new();
    infer(
        a.call("not", vec![a.boolean(true), a.boolean(false)]),
        None,
        |r| {
            assert!(
                kinds(r).iter().any(|k| matches!(
                    k,
                    DiagKind::WrongArgCount {
                        expected: 1,
                        found: 2
                    }
                )),
                "{:?}",
                r.diags
            );
        },
    );
}

#[test]
fn defaulted_parameter_may_be_omitted() {
    let a = Ast::new();
    infer(a.call("pad", vec![a.num(1)]), None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
    });
}

#[test]
fn branches_must_agree_when_used_as_a_value() {
    let a = Ast::new();
    let agree = a.if_else(a.boolean(true), a.num(1), a.num(2));
    infer(agree, None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
        assert!(is_prim(r.types.ret, GraphPrimitive::I32));
    });
    let a = Ast::new();
    let differ = a.if_else(a.boolean(true), a.num(1), a.boolean(false));
    infer(differ, None, |r| {
        assert!(
            matches!(kinds(r)[..], [DiagKind::TypeMismatch { .. }]),
            "{:?}",
            r.diags
        );
    });
}

#[test]
fn null_alone_cannot_be_inferred() {
    let a = Ast::new();
    infer(
        a.body(vec![a.let_("x", None, a.null())], a.num(0)),
        None,
        |r| {
            assert!(
                matches!(kinds(r)[..], [DiagKind::CannotInfer]),
                "{:?}",
                r.diags
            );
        },
    );
}

#[test]
fn value_becomes_nullable_with_an_adjustment() {
    let a = Ast::new();
    let ann = a.ty(TypeKind::I32, true);
    infer(a.num(5), Some(ann), |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
        assert!(
            r.types
                .adjustments
                .values()
                .any(|v| v.contains(&Adjustment::ToNullable))
        );
    });
}

#[test]
fn closure_learns_its_parameter_from_the_expected_function_type() {
    let a = Ast::new();
    let lambda = a.lambda("x", a.binary(a.ident("x"), Op::Add, a.num(1)));
    infer(a.call("apply", vec![lambda]), None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
        assert!(
            r.types
                .locals
                .iter()
                .all(|l| is_prim(l.ty, GraphPrimitive::I32))
        );
    });
}

#[test]
fn operators_on_the_wrong_types_are_rejected_after_resolution() {
    let a = Ast::new();
    infer(
        a.binary(a.boolean(true), Op::Add, a.boolean(false)),
        None,
        |r| {
            assert!(
                matches!(kinds(r)[..], [DiagKind::InvalidBinaryOp { .. }]),
                "{:?}",
                r.diags
            );
        },
    );
}

#[test]
fn every_expression_has_a_type_even_after_errors() {
    let a = Ast::new();
    infer(a.call("missing", vec![a.num(1)]), None, |r| {
        assert!(!r.diags.is_empty());
        assert!(r.types.exprs.iter().any(|t| t.has_error()));
        assert!(
            r.types
                .exprs
                .iter()
                .any(|t| is_prim(*t, GraphPrimitive::I32))
        );
    });
}

#[test]
fn inference_is_deterministic() {
    fn run() -> String {
        let a = Ast::new();
        let body = a.body(
            vec![a.let_("x", None, a.num(1))],
            a.binary(a.ident("x"), Op::Add, a.decimal(0.5)),
        );
        let mut out = String::new();
        infer(body, None, |r| {
            out = format!(
                "{:?}|{:?}",
                r.types
                    .exprs
                    .iter()
                    .map(|t| format!("{:?}", t.get_kind()))
                    .collect::<Vec<_>>(),
                r.diags
            );
        });
        out
    }
    assert_eq!(run(), run());
}

#[test]
fn branches_of_a_statement_need_not_agree() {
    let a = Ast::new();
    let stmt = a.expr_stmt(a.if_else(a.boolean(true), a.num(1), a.boolean(false)));
    infer(a.body(vec![stmt], a.num(0)), None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
    });
}

#[test]
fn bound_is_satisfied_once_the_literal_defaults() {
    // show(1): `?int: Show` waits for the default (i32), then finds the impl.
    let a = Ast::new();
    infer(a.call("show", vec![a.num(1)]), None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
        assert!(is_prim(r.types.ret, GraphPrimitive::I32));
    });
}

#[test]
fn bound_without_an_impl_is_reported() {
    let a = Ast::new();
    infer(a.call("show", vec![a.decimal(1.5)]), None, |r| {
        assert!(
            matches!(kinds(r)[..], [DiagKind::UnsatisfiedBound { .. }]),
            "{:?}",
            r.diags
        );
    });
}

#[test]
fn two_applicable_impls_are_ambiguous() {
    let a = Ast::new();
    let ann = a.ty(TypeKind::I64, false);
    infer(
        a.body(
            vec![a.let_("x", Some(ann), a.num(1))],
            a.call("show", vec![a.ident("x")]),
        ),
        None,
        |r| {
            assert!(
                matches!(kinds(r)[..], [DiagKind::AmbiguousImpl { .. }]),
                "{:?}",
                r.diags
            );
        },
    );
}

#[test]
fn bound_on_a_known_type_is_checked_immediately() {
    let a = Ast::new();
    infer(a.call("show", vec![a.boolean(true)]), None, |r| {
        assert!(r.diags.is_empty(), "{:?}", r.diags);
    });
}
