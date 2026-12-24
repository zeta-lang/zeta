use ir::{ast::*, ir_hasher::FxHashMap, span::SourceSpan};

use super::{GraphBlock, GraphExpr, GraphFuncDecl, GraphPattern, GraphStmt};

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ExprId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct PatternId(pub u32);

impl ExprId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl PatternId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

pub struct ExprIndex<'a> {
    exprs: FxHashMap<usize, ExprId>,
    patterns: FxHashMap<usize, PatternId>,
    expr_spans: Vec<SourceSpan<'a>>,
    pattern_spans: Vec<SourceSpan<'a>>,
}

impl<'a> ExprIndex<'a> {
    pub fn try_expr_addr(&self, addr: usize) -> Option<ExprId> {
        self.exprs.get(&addr).copied()
    }

    pub fn of_func(decl: &'a GraphFuncDecl<'a>) -> Self {
        let mut n = Numberer::new();
        for param in decl.params.unwrap_or(&[]) {
            if let Param::Normal(p) = param
                && let Some(default) = &p.default_value
            {
                n.expr(default);
            }
        }
        if let Some(body) = decl.body {
            n.block(body);
        }
        for clause in decl.ensures {
            n.ensures(clause);
        }
        n.finish()
    }

    pub fn of_expr(expr: &'a GraphExpr<'a>) -> Self {
        let mut n = Numberer::new();
        n.expr(expr);
        n.finish()
    }

    pub fn get_expr_count(&self) -> usize {
        self.expr_spans.len()
    }

    pub fn get_pattern_count(&self) -> usize {
        self.pattern_spans.len()
    }

    pub fn try_get_expr(&self, e: &GraphExpr<'a>) -> Option<ExprId> {
        self.exprs.get(&(e as *const _ as usize)).copied()
    }

    /// # Panics
    /// If `e` is not an expression of the numbered body (or is a copy of one).
    pub fn get_expr(&self, e: &GraphExpr<'a>) -> ExprId {
        self.try_get_expr(e)
            .expect("expression is not part of the numbered body (is it a copy?)")
    }

    pub fn try_get_pattern(&self, p: &GraphPattern<'a>) -> Option<PatternId> {
        self.patterns.get(&(p as *const _ as usize)).copied()
    }

    /// # Panics
    /// If `p` is not a pattern of the numbered body.
    pub fn get_pattern(&self, p: &GraphPattern<'a>) -> PatternId {
        self.try_get_pattern(p)
            .expect("pattern is not part of the numbered body (is it a copy?)")
    }

    pub fn get_expr_span(&self, id: ExprId) -> SourceSpan<'a> {
        self.expr_spans[id.index()]
    }

    pub fn get_pattern_span(&self, id: PatternId) -> SourceSpan<'a> {
        self.pattern_spans[id.index()]
    }
}

struct Numberer<'a> {
    index: ExprIndex<'a>,
}

impl<'a> Numberer<'a> {
    fn new() -> Self {
        Self {
            index: ExprIndex {
                exprs: FxHashMap::default(),
                patterns: FxHashMap::default(),
                expr_spans: Vec::new(),
                pattern_spans: Vec::new(),
            },
        }
    }

    fn finish(self) -> ExprIndex<'a> {
        self.index
    }

    fn ensures(&mut self, clause: &'a EnsuresClause<'a, 'a>) {
        if let Some(p) = clause.pattern {
            self.pattern(p);
        }
        self.expr(clause.condition);
    }

    fn block(&mut self, block: &'a GraphBlock<'a>) {
        for stmt in block.block {
            self.stmt(stmt);
        }
    }

    fn stmt(&mut self, stmt: &'a GraphStmt<'a>) {
        match stmt {
            Stmt::Let(s) => self.let_stmt(s),
            Stmt::Const(s) => self.expr(s.value),
            Stmt::Return(s) => {
                if let Some(v) = s.value {
                    self.expr(v);
                }
            }
            Stmt::If(s) => self.if_stmt(s),
            Stmt::When(s) => self.when_stmt(s),
            Stmt::While(s) => {
                self.expr(s.condition);
                self.block(s.block);
            }
            Stmt::For(s) => {
                match &s.kind {
                    ForKind::CStyle {
                        let_stmt,
                        condition,
                        increment,
                    } => {
                        if let Some(l) = let_stmt {
                            self.let_stmt(l);
                        }
                        if let Some(c) = condition {
                            self.expr(c);
                        }
                        if let Some(i) = increment {
                            self.expr(i);
                        }
                    }
                    ForKind::RangeBased { iterable, .. } => self.expr(iterable),
                }
                self.block(s.block);
            }
            Stmt::Match(s) => self.match_stmt(s),
            Stmt::UnsafeBlock(b) => self.block(b.block),
            Stmt::Block(b) => self.block(b),
            Stmt::Defer(d) => match &d.action {
                DeferAction::Block(b) => self.block(b),
                DeferAction::Stmt(s) => self.stmt(s),
            },
            Stmt::ExprStmt(s) => self.expr(s.expr),
            Stmt::Break(value, _) => {
                if let Some(v) = value {
                    self.expr(v);
                }
            }
            Stmt::Attributed(a) => self.stmt(&a.inner),
            // Declarations nested in a body are items of their own.
            Stmt::Import(_)
            | Stmt::Package(_)
            | Stmt::FuncDecl(_)
            | Stmt::StructDecl(_)
            | Stmt::InterfaceDecl(_)
            | Stmt::ImplDecl(_)
            | Stmt::EnumDecl(_)
            | Stmt::Module(_)
            | Stmt::TypeAliasDecl(_)
            | Stmt::Continue(_) => {}
        }
    }

    fn let_stmt(&mut self, s: &'a LetStmt<'a, 'a>) {
        self.expr(s.value);
        match &s.catch_pattern {
            Some(ErrorHandlerPattern::Single { body, .. }) => self.block(body),
            Some(ErrorHandlerPattern::Multiple { branches }) => {
                for b in *branches {
                    self.block(b.body);
                }
            }
            None => {}
        }
    }

    fn if_stmt(&mut self, s: &'a IfStmt<'a, 'a>) {
        self.expr(s.condition);
        self.block(s.then_branch);
        match s.else_branch {
            Some(ElseIfBranch::If(i)) => self.if_stmt(i),
            Some(ElseIfBranch::Else(b)) => self.block(b),
            None => {}
        }
    }

    fn when_stmt(&mut self, s: &'a WhenStmt<'a, 'a>) {
        self.expr(s.condition);
        self.block(s.then_branch);
        match s.else_branch {
            Some(ElseWhenBranch::When(i)) => self.when_stmt(i),
            Some(ElseWhenBranch::Else(b)) => self.block(b),
            None => {}
        }
    }

    fn match_stmt(&mut self, s: &'a MatchStmt<'a, 'a>) {
        self.expr(s.expr);
        for arm in s.arms {
            self.pattern(&arm.pattern);
            if let Some(g) = arm.guard {
                self.expr(g);
            }
            self.block(arm.block);
        }
    }

    fn pattern(&mut self, p: &'a GraphPattern<'a>) {
        let id = PatternId(self.index.pattern_spans.len() as u32);
        self.index.patterns.insert(p as *const _ as usize, id);
        self.index.pattern_spans.push(p.span);
        match &p.kind {
            PatternKind::Tuple(ps) | PatternKind::Array(ps) | PatternKind::Or(ps) => {
                for q in *ps {
                    self.pattern(q);
                }
            }
            PatternKind::Struct { fields, .. } => {
                for (_, q) in *fields {
                    self.pattern(q);
                }
            }
            PatternKind::EnumVariant { bindings, .. } => {
                for q in *bindings {
                    self.pattern(q);
                }
            }
            PatternKind::Ident(..)
            | PatternKind::Number(_)
            | PatternKind::String(_)
            | PatternKind::Boolean(_)
            | PatternKind::Wildcard
            | PatternKind::Null => {}
        }
    }

    fn expr(&mut self, e: &'a GraphExpr<'a>) {
        let id = ExprId(self.index.expr_spans.len() as u32);
        self.index.exprs.insert(e as *const _ as usize, id);
        self.index.expr_spans.push(e.get_span());

        match e {
            Expr::OrElse {
                value, else_block, ..
            } => {
                self.expr(value);
                self.block(else_block);
            }
            Expr::Attributed { expr, .. } => self.expr(expr),
            Expr::Intrinsic { arguments, .. } => self.exprs(arguments),
            Expr::Cast { expr, .. } => self.expr(expr),
            Expr::Comparison { lhs, rhs, .. } | Expr::Assignment { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            Expr::Binary { left, right, .. } => {
                self.expr(left);
                self.expr(right);
            }
            Expr::StructInit {
                callee, arguments, ..
            } => {
                self.expr(callee);
                for init in *arguments {
                    self.expr(&init.value);
                }
            }
            Expr::FieldAccess { object, .. } | Expr::Get { object, .. } => self.expr(object),
            Expr::Call {
                callee, arguments, ..
            } => {
                self.expr(callee);
                self.exprs(arguments);
            }
            Expr::If { if_stmt, .. } => self.if_stmt(if_stmt),
            Expr::When { when_stmt, .. } => self.when_stmt(when_stmt),
            Expr::Match { match_stmt, .. } => self.match_stmt(match_stmt),
            Expr::ExprList { expressions, .. } => self.exprs(expressions),
            Expr::Unary { operand, .. } => self.expr(operand),
            Expr::ArrayIndex { expr, index, .. } => {
                self.expr(expr);
                self.expr(index);
            }
            Expr::Deref { expr, .. } | Expr::Ref { expr, .. } => self.expr(expr),
            Expr::Lambda { ensures, body, .. } => {
                self.block(body);
                for clause in *ensures {
                    self.ensures(clause);
                }
            }
            Expr::Tuple { values, .. } => self.exprs(values),
            Expr::ArrayLiteral { elements, .. } => self.exprs(elements),
            Expr::Block(b) | Expr::ComptimeBlock(b) => self.block(b),
            Expr::UnsafeBlock(b) => self.block(b.block),
            Expr::Null { .. }
            | Expr::Number { .. }
            | Expr::Decimal { .. }
            | Expr::String { .. }
            | Expr::Ident { .. }
            | Expr::GenericIdent { .. }
            | Expr::Boolean { .. }
            | Expr::Char { .. }
            | Expr::This { .. }
            | Expr::ModulePath { .. }
            | Expr::ModuleAccess { .. }
            | Expr::Undefined { .. }
            | Expr::Uninit { .. } => {}
        }
    }

    fn exprs(&mut self, es: &'a [GraphExpr<'a>]) {
        for e in es {
            self.expr(e);
        }
    }
}
