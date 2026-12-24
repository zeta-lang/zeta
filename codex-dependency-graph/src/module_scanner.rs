use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::PathBuf,
    sync::Arc,
};

use ir::{
    ast::{
        self, AstExecutionMode, Block, ConstStmt, DeferAction, ElseIfBranch, EnumDecl,
        ErrorHandlerPattern, Expr, ExternModifier, ForKind, FuncDecl, IfStmt, ImplDecl,
        InterfaceDecl, LetStmt, MatchStmt, Pattern, PatternKind, Stmt, StructDecl, Type,
        TypeAliasDecl, TypeKind,
    },
    hir::{StrId, Visibility},
    ir_hasher::{FpHasher, HashCtx, StableHash},
    span::SourceSpan,
};
use zetaruntime::string_pool::StringPool;

use crate::{
    graph_resolver::ItemDeclKind,
    impl_head::{ImplHead, classify_target},
    nodes::{
        BodyRule, EdgeKind, ExecutionMode, Fingerprint, ImplFacts, ImportFacts, ItemFacts, ItemIdx,
        ItemRefFacts, ItemRole, ModuleFacts, PackageFacts, ScanDiag, ScanItemKey, ScanKey,
        ScanParamHow, ScanParamUse, ScanRefTarget, ScanViaArg, SymbolKind, TypeDeclKind,
    },
    program::{is_known, lang_name},
};

const TAG_PACKAGE: u8 = 1;
const TAG_IMPORTS: u8 = 2;
const TAG_ITEMS: u8 = 3;
const TAG_COMPTIME_BODY: u8 = 4;
const TAG_KNOWN: u8 = 5;

pub struct ScannerFrame {
    current_key: Option<ScanKey>,
    param_uses: Vec<ScanParamUse>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub struct ScannerOrdinal {
    name: StrId,
    role: ItemRole,
}

pub struct Scanner<'p, 'a, 'bump> {
    pool: &'p StringPool,
    cx: HashCtx<'p>,
    items: Vec<ItemFacts<'a>>,
    refs: Vec<ItemRefFacts<'a>>,
    impls: Vec<ImplFacts<'a>>,
    imports: Vec<ImportFacts<'a, 'bump>>,
    package: Option<PackageFacts<'a, 'bump>>,
    diags: Vec<ScanDiag<'a>>,
    iface_digests: Vec<u128>,
    body_digests: Vec<u128>,
    cur: Option<ScanKey>,
    frames: Vec<ScannerFrame>,
    scopes: Vec<BTreeSet<StrId>>,
    self_type: Option<StrId>,
    next_item: usize,
    import_digests: Vec<u128>,
    package_digest: Option<u128>,
    ordinals: BTreeMap<ScannerOrdinal, u64>,
    type_params: Vec<StrId>,
    via_stack: Vec<ScanViaArg>,
    param_uses: Vec<ScanParamUse>,
    self_path: Option<Vec<StrId>>,
    body_depth: usize,
    decl_kinds: BTreeMap<ItemIdx, TypeDeclKind>,
    lang_items: HashMap<ItemIdx, StrId>,
    known_items: BTreeSet<ItemIdx>,
}

impl<'p, 'a, 'bump> Scanner<'p, 'a, 'bump> {
    pub fn new(pool: &'p StringPool) -> Self {
        Self {
            pool,
            cx: HashCtx { pool },
            next_item: 0,
            items: Vec::new(),
            refs: Vec::new(),
            impls: Vec::new(),
            imports: Vec::new(),
            package: None,
            diags: Vec::new(),
            import_digests: Vec::new(),
            package_digest: None,
            iface_digests: Vec::new(),
            body_digests: Vec::new(),
            ordinals: BTreeMap::new(),
            cur: None,
            frames: Vec::new(),
            scopes: Vec::new(),
            self_type: None,
            via_stack: Vec::new(),
            param_uses: Vec::new(),
            type_params: Vec::new(),
            self_path: None,
            body_depth: 0,
            decl_kinds: BTreeMap::default(),
            lang_items: HashMap::default(),
            known_items: BTreeSet::new(),
        }
    }

    fn begin_item(&mut self, name: StrId, role: ItemRole) -> ScanKey {
        let ord = self
            .ordinals
            .entry(ScannerOrdinal { name, role })
            .or_insert(0);
        let ordinal = *ord;
        *ord += 1;
        self.begin_item_at(name, role, ordinal)
    }

    fn mark_type_decl(&mut self, key: ScanKey, kind: TypeDeclKind, ih: &mut FpHasher) {
        debug_assert_eq!(key.item_key.role, ItemRole::Type);
        self.decl_kinds.insert(key.item_key.item, kind);
        ih.u8(kind as u8);
    }

    fn begin_item_at(&mut self, name: StrId, role: ItemRole, ordinal: u64) -> ScanKey {
        let item = ItemIdx(self.next_item);
        self.next_item += 1;

        let key = ScanKey {
            name,
            item_key: ScanItemKey { item, role },
            ordinal,
        };
        self.frames.push(ScannerFrame {
            current_key: self.cur,
            param_uses: std::mem::take(&mut self.param_uses),
        });
        self.cur = Some(key);
        key
    }

    fn emit(&mut self, target: ScanRefTarget, kind: EdgeKind, span: SourceSpan<'a>) {
        self.emit_via(target, kind, Vec::new(), span);
    }

    fn emit_via(
        &mut self,
        target: ScanRefTarget,
        kind: EdgeKind,
        via: Vec<ScanViaArg>,
        span: SourceSpan<'a>,
    ) {
        let from = self.cur.expect("emit outside an item");
        self.refs.push(ItemRefFacts {
            from,
            target,
            edge_kind: kind,
            via,
            span,
        });
    }

    fn enter_generics(&mut self, names: impl Iterator<Item = StrId>) -> usize {
        let depth = self.type_params.len();
        self.type_params.extend(names);
        depth
    }

    fn exit_generics(&mut self, depth: usize) {
        self.type_params.truncate(depth);
    }

    fn param_index(&self, name: StrId, path: &[StrId], generics_len: usize) -> Option<u32> {
        if !path.is_empty() || generics_len != 0 {
            return None;
        }
        self.type_params
            .iter()
            .rposition(|p| *p == name)
            .map(|i| i as u32)
    }

    fn record_param_use(&mut self, param: u32) {
        let how = if self.via_stack.is_empty() {
            ScanParamHow::Direct
        } else {
            ScanParamHow::Through(self.via_stack.clone())
        };
        let u = ScanParamUse { param, how };
        if !self.param_uses.contains(&u) {
            self.param_uses.push(u);
        }
    }

    fn finish_item(
        &mut self,
        key: ScanKey,
        vis: Visibility,
        mode: ExecutionMode,
        span: SourceSpan<'a>,
        mut iface: FpHasher,
        body: FpHasher,
    ) {
        let lang = self.lang_items.remove(&key.item_key.item);
        if let Some(name) = lang {
            name.stable_hash(&self.cx, &mut iface);
        }

        let known = self.known_items.remove(&key.item_key.item);
        if known {
            iface.u8(TAG_KNOWN);
        }

        let (i, b) = (Fingerprint(iface.finish()), Fingerprint(body.finish()));
        let (di, db) = (self.digest(key, i), self.digest(key, b));
        if self.body_depth > 0 {
            self.body_digests.push(di);
            self.body_digests.push(db);
        } else {
            self.iface_digests.push(di);
            self.body_digests.push(db);
        }

        debug_assert!(
            self.via_stack.is_empty(),
            "unbalanced generic-argument stack"
        );
        let ScannerFrame {
            current_key: prev_cur,
            param_uses: prev_uses,
        } = self.frames.pop().expect("finish_item without begin_item");
        let param_uses = std::mem::replace(&mut self.param_uses, prev_uses);

        let parent = prev_cur.map(|k| k.item_key);

        let decl_kind: Option<TypeDeclKind> = self.decl_kinds.remove(&key.item_key.item);

        debug_assert_eq!(
            decl_kind.is_some(),
            key.item_key.role == ItemRole::Type,
            "every `Type` item must declare its kind (and no other role may)"
        );

        self.items.push(ItemFacts {
            key,
            parent,
            visibility: vis,
            execution_mode: mode,
            span,
            iface_fp: i,
            body_fp: b,
            param_uses,
            decl_kind: match decl_kind {
                Some(kind) => ItemDeclKind::TypeAlias(kind),
                None => ItemDeclKind::Direct,
            },
            lang,
            known,
        });

        debug_assert_eq!(self.cur, Some(key), "finish_item out of order");
        self.cur = prev_cur;
    }

    fn digest(&self, key: ScanKey, fp: Fingerprint) -> u128 {
        let mut h = FpHasher::new();
        key.name.stable_hash(&self.cx, &mut h);
        h.u8(key.item_key.role as u8);
        h.u64(key.ordinal);
        h.u128(fp.0);
        h.finish()
    }

    pub fn scan_top(&mut self, stmts: &[Stmt<'a, 'bump>]) {
        for stmt in stmts {
            self.scan_top_stmt(stmt);
        }
    }

    fn scan_top_stmt(&mut self, stmt: &Stmt<'a, 'bump>) {
        self.scan_stmt(stmt, BodyRule::Required);
    }

    fn scan_stmt(&mut self, stmt: &Stmt<'a, 'bump>, body_rule: BodyRule) {
        match stmt {
            Stmt::Return(_)
            | Stmt::If(_)
            | Stmt::While(_)
            | Stmt::For(_)
            | Stmt::Match(_)
            | Stmt::UnsafeBlock(_)
            | Stmt::Block(_)
            | Stmt::Defer(_)
            | Stmt::ExprStmt(_)
            | Stmt::Break(..)
            | Stmt::Continue(_) => {
                self.diags.push(ScanDiag::StrayTopLevel {
                    span: stmt.get_span(),
                });
            }

            Stmt::Let(l) if !l.is_static => {
                self.diags.push(ScanDiag::StrayTopLevel {
                    span: stmt.get_span(),
                });
            }

            Stmt::Const(c) => self.scan_const_decl(c),
            Stmt::FuncDecl(f) => {
                let _ = self.scan_func_decl(f, body_rule);
            }
            Stmt::StructDecl(s) => self.scan_struct_decl(s),
            Stmt::InterfaceDecl(i) => self.scan_interface_decl(i),
            Stmt::ImplDecl(i) => self.scan_impl_decl(i),
            Stmt::EnumDecl(e) => self.scan_enum_decl(e),
            Stmt::Module(m) => self.scan_module_decl(m.name, m.visibility, m.span, m.body),
            Stmt::TypeAliasDecl(a) => self.scan_type_alias_decl(a),
            Stmt::Attributed(stmt) => {
                let first = self.next_item;
                let lang = lang_name(stmt.attrs);
                let known = is_known(stmt.attrs);
                if let Some(name) = lang {
                    self.lang_items.insert(ItemIdx(first), name);
                }
                if known {
                    self.known_items.insert(ItemIdx(first));
                }
                self.scan_stmt(&stmt.inner, body_rule);
                if self.next_item == first {
                    self.lang_items.remove(&ItemIdx(first));
                    self.known_items.remove(&ItemIdx(first));
                }
            }
            Stmt::Let(l) => self.scan_static_decl(l),
            Stmt::Import(s) => self.scan_import_stmt(s),
            Stmt::Package(s) => self.scan_package_stmt(s),
            Stmt::When(..) => unreachable!(),
        }
    }

    fn scan_const_decl(&mut self, c: &ConstStmt<'a, 'bump>) {
        let key = self.begin_item(c.ident, ItemRole::Const);
        let depth = if let Some(generics) = c.generics {
            self.enter_generics(generics.iter().map(|g| g.type_name))
        } else {
            0
        };
        self.walk_generics(c.generics);

        let mut ih = FpHasher::new();
        c.stable_hash(&self.cx, &mut ih);

        self.walk_type(&c.type_annotation);

        // `A :: B * 2` gives A -> B
        self.walk_expr(c.value, EdgeKind::ConstEval);

        self.exit_generics(depth);
        self.finish_item(
            key,
            c.visibility,
            ExecutionMode::Comptime,
            c.span,
            ih,
            FpHasher::new(),
        );
    }

    fn scan_module_decl(
        &mut self,
        name: StrId,
        vis: Visibility,
        span: SourceSpan<'a>,
        body: &[Stmt<'a, 'bump>],
    ) {
        let key = self.begin_item(name, ItemRole::Module);
        self.scan_top(body);
        self.finish_item(
            key,
            vis,
            ExecutionMode::Runtime,
            span,
            FpHasher::new(),
            FpHasher::new(),
        );
    }

    fn scan_type_alias_decl(&mut self, a: &TypeAliasDecl<'a, 'bump>) {
        let key = self.begin_item(a.name, ItemRole::Type);
        let depth = if let Some(generics) = a.generics {
            self.enter_generics(generics.iter().map(|g| g.type_name))
        } else {
            0
        };
        self.walk_generics(a.generics);

        let mut ih = FpHasher::new();
        self.mark_type_decl(key, TypeDeclKind::Alias, &mut ih);
        a.stable_hash(&self.cx, &mut ih);

        let first_ref = self.refs.len();
        self.walk_type(&a.ty);
        for r in &mut self.refs[first_ref..] {
            if r.from == key && r.edge_kind == EdgeKind::TypeByValue {
                r.edge_kind = EdgeKind::Alias;
            }
        }

        self.exit_generics(depth);
        self.finish_item(
            key,
            a.visibility,
            ExecutionMode::Runtime,
            a.span,
            ih,
            FpHasher::new(),
        );
    }

    fn scan_static_decl(&mut self, l: &LetStmt<'a, 'bump>) {
        let key = self.begin_item(l.ident, ItemRole::Static);

        let mut ih = FpHasher::new();
        let mut bh = FpHasher::new();
        l.stable_hash_signature(&self.cx, &mut ih);
        l.stable_hash_body(&self.cx, &mut bh);

        self.walk_type(&l.type_annotation);
        self.walk_expr(&l.value, EdgeKind::StaticInit);

        self.finish_item(key, l.visibility, ExecutionMode::Runtime, l.span, ih, bh);
    }

    fn impl_item_name(&self, target: &Type<'a, 'bump>) -> StrId {
        match target.kind {
            TypeKind::Struct { name, .. } => name,
            _ => StrId(self.pool.intern("<impl>")),
        }
    }

    fn nominal_target(&self, ty: &Type<'a, 'bump>, kind: SymbolKind) -> Option<ScanRefTarget> {
        let TypeKind::Struct {
            name,
            path,
            generics,
        } = &ty.kind
        else {
            return None;
        };
        if self.param_index(*name, path, generics.len()).is_some() {
            return None;
        }
        Some(if path.is_empty() {
            ScanRefTarget::Name { name: *name, kind }
        } else {
            let mut p = path.to_vec();
            p.push(*name);
            ScanRefTarget::Path(p)
        })
    }

    fn walk_interface_ref(&mut self, ty: &Type<'a, 'bump>) {
        match self.nominal_target(ty, SymbolKind::Interface) {
            Some(target) => {
                self.emit(target, EdgeKind::TypeIndirect, ty.span);
                if let TypeKind::Struct { generics, .. } = &ty.kind {
                    for g in generics.iter() {
                        self.walk_indirectly_referenced_type(g);
                    }
                }
            }
            None => self.walk_indirectly_referenced_type(ty),
        }
    }

    fn scan_impl_decl(&mut self, i: &ImplDecl<'a, 'bump>) {
        let name = self.impl_item_name(&i.target);
        let key = self.begin_item(name, ItemRole::Impl);
        let depth = if let Some(generics) = i.generics {
            self.enter_generics(generics.iter().map(|g| g.type_name))
        } else {
            0
        };
        self.walk_generics(i.generics);

        let mut ih = FpHasher::new();
        i.stable_hash(&self.cx, &mut ih);

        let head = classify_target(
            &i.target,
            |t| self.nominal_target(t, SymbolKind::Type),
            |t| self.is_type_param(t),
        );
        let interface_type = match &i.interface {
            Some(t) => self.nominal_target(t, SymbolKind::Interface).map(Some),
            None => Some(None),
        };

        let nominal = head.as_ref().and_then(ImplHead::nominal).cloned();
        let prev_this = std::mem::replace(
            &mut self.self_type,
            match (&nominal, &i.target.kind) {
                (Some(_), TypeKind::Struct { name, .. }) => Some(*name),
                _ => None,
            },
        );
        let this_path = match nominal {
            Some(ScanRefTarget::Name { name, .. }) => Some(vec![name]),
            Some(ScanRefTarget::Path(p)) => Some(p),
            _ => None,
        };
        let prev_this_path = std::mem::replace(&mut self.self_path, this_path);

        self.walk_indirectly_referenced_type(&i.target);
        if let Some(interface) = &i.interface {
            self.walk_interface_ref(interface);
        }

        let mut methods = Vec::new();
        if let Some(ms) = i.methods {
            for method in ms {
                if let Some(k) = self.scan_func_decl(method, BodyRule::Required) {
                    methods.push(k.item_key);
                }
            }
        }

        if let Some(constants) = i.constants {
            for constant in constants {
                self.scan_const_decl(constant);
            }
        }

        self.self_type = prev_this;
        self.self_path = prev_this_path;
        self.exit_generics(depth);

        if let (Some(head), Some(interface_type)) = (head, interface_type) {
            self.impls.push(ImplFacts {
                item: key.item_key,
                head,
                interface_type,
                methods,
                span: i.span,
            });
        }

        self.finish_item(
            key,
            Visibility::Public,
            ExecutionMode::Runtime,
            i.span,
            ih,
            FpHasher::new(),
        );
    }

    fn is_type_param(&self, ty: &Type<'a, 'bump>) -> bool {
        matches!(
            &ty.kind,
            TypeKind::Struct { name, path, generics }
                if self.param_index(*name, path, generics.len()).is_some()
        )
    }

    fn scan_interface_decl(&mut self, i: &InterfaceDecl<'a, 'bump>) {
        let key = self.begin_item(i.name, ItemRole::Interface);
        let depth = if let Some(generics) = i.generics {
            self.enter_generics(generics.iter().map(|g| g.type_name))
        } else {
            0
        };
        self.walk_generics(i.generics);

        let mut ih = FpHasher::new();
        i.stable_hash(&self.cx, &mut ih);

        if let Some(permits) = i.permits {
            for permitted in permits.types.iter() {
                self.walk_type(permitted);
            }
        }

        if let Some(methods) = i.methods {
            for method in methods {
                self.scan_func_decl(method, BodyRule::Optional);
            }
        }

        self.exit_generics(depth);

        let bh = FpHasher::new();
        self.finish_item(key, i.visibility, ExecutionMode::Runtime, i.span, ih, bh);
    }

    fn scan_enum_decl(&mut self, e: &EnumDecl<'a, 'bump>) {
        let key = self.begin_item(e.name, ItemRole::Type);
        let depth = if let Some(generics) = e.generics {
            self.enter_generics(generics.iter().map(|g| g.type_name))
        } else {
            0
        };
        self.walk_generics(e.generics);

        let mut ih = FpHasher::new();
        self.mark_type_decl(key, TypeDeclKind::Enum, &mut ih);
        e.stable_hash(&self.cx, &mut ih);

        for variant in e.variants.iter() {
            for field in variant.fields.iter() {
                self.walk_type(&field.field_type);
            }
        }

        self.exit_generics(depth);

        let bh = FpHasher::new();
        self.finish_item(key, e.visibility, ExecutionMode::Runtime, e.span, ih, bh);
    }

    fn scan_import_stmt(&mut self, s: &ast::ImportStmt<'a, 'bump>) {
        self.imports.push(ImportFacts {
            path: s.path,
            alias: None,
            span: s.span,
            scope: None,
        });
        let mut eh = FpHasher::new();
        s.stable_hash(&self.cx, &mut eh);
        self.import_digests.push(eh.finish());
    }

    fn scan_package_stmt(&mut self, s: &ast::PackageStmt<'a, 'bump>) {
        if let Some(first) = &self.package {
            self.diags.push(ScanDiag::MultiplePackages {
                first: first.span,
                extra: s.span,
            });
            return;
        }
        self.package = Some(PackageFacts {
            path: s.path,
            span: s.span,
        });
        let mut eh = FpHasher::new();
        s.stable_hash(&self.cx, &mut eh);
        self.package_digest = Some(eh.finish());
    }

    fn scan_struct_decl(&mut self, s: &StructDecl<'a, 'bump>) {
        let key = self.begin_item(s.name, ItemRole::Type);
        let depth = if let Some(generics) = s.generics {
            self.enter_generics(generics.iter().map(|g| g.type_name))
        } else {
            0
        };
        self.walk_generics(s.generics);

        let mut ih = FpHasher::new();
        self.mark_type_decl(key, TypeDeclKind::Struct, &mut ih);
        s.stable_hash(&self.cx, &mut ih);

        if let Some(fields) = s.params {
            for field in fields.iter() {
                match *field {
                    ast::Param::Normal(field) => {
                        self.walk_type(&field.type_annotation);
                    }
                    ast::Param::This(this_param) => {
                        self.diags.push(ScanDiag::StructFieldsContainsThis {
                            span: this_param.span,
                        })
                    }
                }
            }
        }

        self.exit_generics(depth);

        let bh = FpHasher::new();

        self.finish_item(key, s.visibility, ExecutionMode::Runtime, s.span, ih, bh);
    }

    fn scan_func_decl(&mut self, f: &FuncDecl<'a, 'bump>, body_rule: BodyRule) -> Option<ScanKey> {
        let meta = f.function_metadata;
        let exec_mode = lower_execution_mode(meta.execution_mode);

        let key = self.begin_item(f.name, ItemRole::FuncSig);
        let depth = if let Some(generics) = f.generics {
            self.enter_generics(generics.iter().map(|g| g.type_name))
        } else {
            0
        };
        self.walk_generics(f.generics);

        let mut ih = FpHasher::new();
        f.stable_hash_signature(&self.cx, &mut ih);

        let is_extern = !matches!(meta.extern_modifier, ExternModifier::None);

        if exec_mode == ExecutionMode::Comptime {
            ih.u8(TAG_COMPTIME_BODY);
            f.stable_hash_body(&self.cx, &mut ih);
        }
        let mut body_hash = FpHasher::new();
        f.stable_hash_body(&self.cx, &mut body_hash);

        if let Some(params) = f.params {
            for param in params.iter() {
                if let ast::Param::Normal(param) = *param {
                    self.walk_type(&param.type_annotation);
                }
            }
        }
        if let Some(ret) = &f.return_type {
            self.walk_type(ret);
        }

        self.exit_generics(depth);
        self.finish_item(key, meta.visibility, exec_mode, f.span, ih, FpHasher::new());

        match f.body {
            Some(body) => self.scan_func_body(f, body, key, exec_mode, body_hash),
            None if body_rule == BodyRule::Required && !is_extern => {
                self.diags
                    .push(ScanDiag::MissingFunctionBody { span: f.span });
            }
            None => {}
        }
        Some(key)
    }

    fn scan_nested(&mut self, f: impl FnOnce(&mut Self)) {
        let scopes = std::mem::take(&mut self.scopes);
        let type_params = std::mem::take(&mut self.type_params);
        let self_type = self.self_type.take();
        let self_path = self.self_path.take();
        f(self);
        self.scopes = scopes;
        self.type_params = type_params;
        self.self_type = self_type;
        self.self_path = self_path;
    }

    fn scan_local_import(&mut self, s: &ast::ImportStmt<'a, 'bump>) {
        self.imports.push(ImportFacts {
            path: s.path,
            alias: None,
            span: s.span,
            scope: self.cur.map(|k| k.item_key),
        });
    }

    fn scan_func_body(
        &mut self,
        f: &FuncDecl<'a, 'bump>,
        body: &Block<'a, 'bump>,
        sig: ScanKey,
        mode: ExecutionMode,
        body_hash: FpHasher,
    ) {
        let key = self.begin_item_at(f.name, ItemRole::FuncBody, sig.ordinal);
        let depth = if let Some(generics) = f.generics {
            self.enter_generics(generics.iter().map(|g| g.type_name))
        } else {
            0
        };
        self.walk_generics(f.generics);

        self.body_depth += 1;
        self.push_scope();
        if let Some(params) = f.params {
            for param in params.iter() {
                if let ast::Param::Normal(param) = *param {
                    self.declare_local(param.name);
                }
            }
        }
        self.walk_block(body, EdgeKind::Use);
        self.pop_scope();
        self.body_depth -= 1;

        self.exit_generics(depth);
        self.finish_item(
            key,
            f.function_metadata.visibility,
            mode,
            f.span,
            FpHasher::new(),
            body_hash,
        );
    }

    fn walk_type(&mut self, ty: &Type<'a, 'bump>) {
        match &ty.kind {
            TypeKind::U8
            | TypeKind::I8
            | TypeKind::U16
            | TypeKind::I16
            | TypeKind::U32
            | TypeKind::I32
            | TypeKind::U64
            | TypeKind::I64
            | TypeKind::U128
            | TypeKind::I128
            | TypeKind::F32
            | TypeKind::F64
            | TypeKind::UF32
            | TypeKind::UF64
            | TypeKind::Usize
            | TypeKind::Isize
            | TypeKind::Boolean
            | TypeKind::Char
            | TypeKind::String
            | TypeKind::Void
            | TypeKind::Never
            | TypeKind::Infer
            | TypeKind::AnySlice => {}

            TypeKind::SafePointer { inner, .. }
            | TypeKind::UnsafePointer { inner, .. }
            | TypeKind::Ref { inner, .. }
            | TypeKind::OwnedPointer { inner, .. } => self.walk_indirectly_referenced_type(inner),

            TypeKind::Array { inner, length } => {
                self.walk_type(inner);
                self.walk_expr(length, EdgeKind::ConstEval); // `f :: func(): [N]u8` gives f -> N
            }

            TypeKind::Tuple { values } => {
                for v in values.iter() {
                    self.walk_type(v);
                }
            }

            TypeKind::Slice { inner } => self.walk_indirectly_referenced_type(inner),

            TypeKind::Lambda {
                params,
                return_type,
            } => {
                for p in params.iter() {
                    self.walk_indirectly_referenced_type(p);
                }
                self.walk_indirectly_referenced_type(return_type);
            }

            TypeKind::Struct {
                name,
                path,
                generics,
            } => {
                if let Some(p) = self.param_index(*name, path, generics.len()) {
                    self.record_param_use(p);
                    return;
                }

                let span = ty.span;
                let target = self.check_type_target(*name, path);

                let via = self.via_stack.clone();
                self.emit_via(target.clone(), EdgeKind::TypeByValue, via, span);

                for (i, g) in generics.iter().enumerate() {
                    self.via_stack.push(ScanViaArg {
                        generic: target.clone(),
                        index: i as u32,
                    });
                    self.walk_type(g);
                    self.via_stack.pop();
                }
            }

            TypeKind::This => {
                if let Some(name) = self.this_name() {
                    let span = ty.span;
                    self.emit(
                        ScanRefTarget::Name {
                            name,
                            kind: SymbolKind::Type,
                        },
                        EdgeKind::TypeByValue,
                        span,
                    );
                }
            }

            TypeKind::Dyn { .. } => {
                let span = ty.span;
                self.diags.push(ScanDiag::ByValueDyn { span });
            }

            TypeKind::AnonStruct { fields } => {
                for field in fields.iter() {
                    self.walk_type(&field.field_type);
                }
            }

            TypeKind::AnonEnum { variants } => {
                for variant in variants.iter() {
                    for field in variant.fields.iter() {
                        self.walk_type(&field.field_type);
                    }
                }
            }

            TypeKind::Type => {}
        }
    }

    fn walk_indirectly_referenced_type(&mut self, ty: &Type<'a, 'bump>) {
        match &ty.kind {
            TypeKind::U8
            | TypeKind::I8
            | TypeKind::U16
            | TypeKind::I16
            | TypeKind::U32
            | TypeKind::I32
            | TypeKind::U64
            | TypeKind::I64
            | TypeKind::U128
            | TypeKind::I128
            | TypeKind::F32
            | TypeKind::F64
            | TypeKind::UF32
            | TypeKind::UF64
            | TypeKind::Usize
            | TypeKind::Isize
            | TypeKind::Boolean
            | TypeKind::Char
            | TypeKind::String
            | TypeKind::Void
            | TypeKind::Never
            | TypeKind::Infer
            | TypeKind::AnySlice => {}

            TypeKind::SafePointer { inner, .. }
            | TypeKind::UnsafePointer { inner, .. }
            | TypeKind::Ref { inner, .. }
            | TypeKind::Slice { inner }
            | TypeKind::OwnedPointer { inner, .. } => self.walk_indirectly_referenced_type(inner),

            TypeKind::Array { inner, .. } => self.walk_indirectly_referenced_type(inner),
            TypeKind::Tuple { values } => {
                for v in values.iter() {
                    self.walk_indirectly_referenced_type(v);
                }
            }
            TypeKind::Lambda {
                params,
                return_type,
            } => {
                for p in params.iter() {
                    self.walk_indirectly_referenced_type(p);
                }
                self.walk_indirectly_referenced_type(return_type);
            }

            TypeKind::Struct {
                name,
                path,
                generics,
            } => {
                if self.param_index(*name, path, generics.len()).is_some() {
                    return;
                }

                let span = ty.span;
                let target = self.check_type_target(*name, path);

                self.emit(target, EdgeKind::TypeIndirect, span);
                for g in generics.iter() {
                    self.walk_indirectly_referenced_type(g);
                }
            }

            TypeKind::This => {
                if let Some(name) = self.this_name() {
                    let span = ty.span;
                    self.emit(
                        ScanRefTarget::Name {
                            name,
                            kind: SymbolKind::Type,
                        },
                        EdgeKind::TypeIndirect,
                        span,
                    );
                }
            }

            TypeKind::Dyn { bounds } => {
                for b in bounds.iter() {
                    self.walk_indirectly_referenced_type(b);
                }
            }
            TypeKind::AnonStruct { fields } => {
                for field in fields.iter() {
                    self.walk_indirectly_referenced_type(&field.field_type);
                }
            }
            TypeKind::AnonEnum { variants } => {
                for variant in variants.iter() {
                    for field in variant.fields.iter() {
                        self.walk_indirectly_referenced_type(&field.field_type);
                    }
                }
            }
            TypeKind::Type => {}
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(BTreeSet::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn declare_local(&mut self, name: StrId) {
        if self.scopes.is_empty() {
            self.push_scope();
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name);
        }
    }

    fn is_local(&self, name: StrId) -> bool {
        self.scopes.iter().any(|s| s.contains(&name))
    }

    /// The target of an unqualified value name `B` in `A :: B * 2`.
    fn value_target(&self, name: StrId) -> ScanRefTarget {
        ScanRefTarget::ValueName(name)
    }

    fn walk_name(&mut self, name: StrId, span: SourceSpan<'a>, edge_kind: EdgeKind) {
        if self.is_local(name) {
            return;
        }
        // a const generic parameter, `N` in `Buf<N> :: [N]u8`
        if let Some(p) = self.param_index(name, &[], 0) {
            self.record_param_use(p);
            return;
        }
        let target = self.value_target(name);
        self.emit(target, edge_kind, span);
    }

    fn this_method_target(
        &self,
        callee: &Expr<'a, 'bump>,
    ) -> Option<(ScanRefTarget, SourceSpan<'a>)> {
        let (Expr::FieldAccess {
            object,
            field,
            span,
        }
        | Expr::Get {
            object,
            field,
            span,
        }) = callee
        else {
            return None;
        };
        if !matches!(**object, Expr::This { .. }) {
            return None;
        }
        let owner = self.self_path.clone()?;
        Some((
            ScanRefTarget::TypeMethod {
                owner,
                name: *field,
            },
            *span,
        ))
    }

    fn dotted_callee_path(&self, callee: &Expr<'a, 'bump>) -> Option<(Vec<StrId>, SourceSpan<'a>)> {
        let mut fields: Vec<StrId> = Vec::new();
        let mut outer_span = None;
        let mut cur = callee;
        let root = loop {
            match cur {
                Expr::FieldAccess {
                    object,
                    field,
                    span,
                }
                | Expr::Get {
                    object,
                    field,
                    span,
                } => {
                    outer_span.get_or_insert(*span);
                    fields.push(*field);
                    cur = &**object;
                }
                Expr::Ident { name, .. } => break *name,
                _ => return None,
            }
        };
        if fields.is_empty() || self.is_local(root) || self.param_index(root, &[], 0).is_some() {
            return None;
        }
        let mut path = vec![root];
        path.extend(fields.into_iter().rev());
        Some((path, outer_span?))
    }

    fn walk_expr(&mut self, expr: &Expr<'a, 'bump>, edge_kind: EdgeKind) {
        match expr {
            Expr::Null { .. }
            | Expr::Number { .. }
            | Expr::Decimal { .. }
            | Expr::String { .. }
            | Expr::Char { .. }
            | Expr::Boolean { .. }
            | Expr::This { .. }
            | Expr::Undefined { .. }
            | Expr::Uninit { .. } => {}

            Expr::Ident { name, span } => self.walk_name(*name, *span, edge_kind),

            Expr::GenericIdent {
                name,
                generic_args,
                span,
            } => {
                self.walk_name(*name, *span, edge_kind);
                for g in generic_args.iter() {
                    self.walk_type(g);
                }
            }

            Expr::ModulePath { segments, span } => {
                self.emit(ScanRefTarget::Path(segments.to_vec()), edge_kind, *span);
            }

            Expr::ModuleAccess {
                segments,
                member,
                span,
            } => {
                let mut path = segments.to_vec();
                path.push(*member);
                self.emit(ScanRefTarget::Path(path), edge_kind, *span);
            }

            Expr::Intrinsic {
                generic_args,
                arguments,
                ..
            } => {
                for g in generic_args.iter() {
                    self.walk_type(g);
                }
                for a in arguments.iter() {
                    self.walk_expr(a, edge_kind);
                }
            }

            Expr::Cast {
                expr: inner,
                target_type,
                ..
            } => {
                self.walk_expr(inner, edge_kind);
                self.walk_type(target_type);
            }

            Expr::Comparison { lhs, rhs, .. } | Expr::Assignment { lhs, rhs, .. } => {
                self.walk_expr(lhs, edge_kind);
                self.walk_expr(rhs, edge_kind);
            }
            Expr::Binary { left, right, .. } => {
                self.walk_expr(left, edge_kind);
                self.walk_expr(right, edge_kind);
            }
            Expr::Unary { operand, .. } => self.walk_expr(operand, edge_kind),
            Expr::Deref { expr: inner, .. }
            | Expr::Ref { expr: inner, .. }
            | Expr::Attributed { expr: inner, .. } => self.walk_expr(inner, edge_kind),
            Expr::FieldAccess { object, .. } | Expr::Get { object, .. } => {
                self.walk_expr(object, edge_kind)
            }
            Expr::ArrayIndex {
                expr: inner, index, ..
            } => {
                self.walk_expr(inner, edge_kind);
                self.walk_expr(index, edge_kind);
            }
            Expr::Tuple { values, .. } => {
                for v in values.iter() {
                    self.walk_expr(v, edge_kind);
                }
            }
            Expr::ArrayLiteral { elements, .. } => {
                for e in elements.iter() {
                    self.walk_expr(e, edge_kind);
                }
            }
            Expr::ExprList { expressions, .. } => {
                for e in expressions.iter() {
                    self.walk_expr(e, edge_kind);
                }
            }

            Expr::Call {
                callee,
                generic_args,
                arguments,
                ..
            } => {
                if let Some((target, span)) = self.this_method_target(callee) {
                    self.emit(target, EdgeKind::MethodCall, span);
                } else if let Some((path, span)) = self.dotted_callee_path(callee) {
                    let callee_kind = if edge_kind == EdgeKind::Use {
                        EdgeKind::Call
                    } else {
                        edge_kind
                    };
                    self.emit(ScanRefTarget::Path(path), callee_kind, span);
                } else {
                    let callee_kind = if edge_kind == EdgeKind::Use {
                        EdgeKind::Call
                    } else {
                        edge_kind
                    };
                    self.walk_expr(callee, callee_kind);
                }
                for g in generic_args.iter() {
                    self.walk_type(g);
                }
                for a in arguments.iter() {
                    self.walk_expr(a, edge_kind);
                }
            }

            Expr::StructInit {
                callee,
                arguments,
                type_args,
                ..
            } => {
                self.walk_init_target(callee, edge_kind);
                for t in type_args.iter() {
                    self.walk_type(t);
                }
                for field in arguments.iter() {
                    self.walk_expr(&field.value, edge_kind);
                }
            }

            Expr::OrElse {
                value, else_block, ..
            } => {
                self.walk_expr(value, edge_kind);
                self.walk_block(else_block, edge_kind);
            }

            Expr::If { if_stmt, .. } => self.walk_if(if_stmt, edge_kind),
            Expr::Match { match_stmt, .. } => self.walk_match(match_stmt, edge_kind),

            Expr::Lambda {
                params,
                return_type,
                ensures,
                body,
                ..
            } => {
                for p in params.iter() {
                    if let Some(t) = &p.type_annotation {
                        self.walk_indirectly_referenced_type(t);
                    }
                }
                if let Some(t) = return_type {
                    self.walk_indirectly_referenced_type(t);
                }
                self.push_scope();
                for p in params.iter() {
                    self.declare_local(p.name);
                }
                for e in ensures.iter() {
                    self.walk_expr(e.condition, edge_kind);
                }
                self.walk_block(body, edge_kind);
                self.pop_scope();
            }

            Expr::Block(block) | Expr::ComptimeBlock(block) => self.walk_block(block, edge_kind),
            Expr::UnsafeBlock(block) => self.walk_block(block.block, edge_kind),
            Expr::When { .. } => unreachable!(),
        }
    }

    fn walk_init_target(&mut self, callee: &Expr<'a, 'bump>, edge_kind: EdgeKind) {
        match callee {
            Expr::Ident { name, span } => {
                if self.param_index(*name, &[], 0).is_none() {
                    let target = self.check_type_target(*name, &[]);
                    self.emit(target, EdgeKind::TypeByValue, *span);
                }
            }
            Expr::GenericIdent {
                name,
                generic_args,
                span,
            } => {
                let target = self.check_type_target(*name, &[]);
                self.emit(target, EdgeKind::TypeByValue, *span);
                for g in generic_args.iter() {
                    self.walk_type(g);
                }
            }
            Expr::ModulePath { segments, span } => {
                self.emit(
                    ScanRefTarget::Path(segments.to_vec()),
                    EdgeKind::TypeByValue,
                    *span,
                );
            }
            Expr::ModuleAccess {
                segments,
                member,
                span,
            } => {
                let target = self.check_type_target(*member, segments);
                self.emit(target, EdgeKind::TypeByValue, *span);
            }
            other => self.walk_expr(other, edge_kind),
        }
    }

    fn walk_block(&mut self, block: &Block<'a, 'bump>, edge_kind: EdgeKind) {
        self.push_scope();
        for stmt in block.block.iter() {
            self.walk_body_stmt(stmt, edge_kind);
        }
        self.pop_scope();
    }

    fn walk_if(&mut self, stmt: &IfStmt<'a, 'bump>, edge_kind: EdgeKind) {
        self.walk_expr(stmt.condition, edge_kind);
        self.walk_block(stmt.then_branch, edge_kind);
        match stmt.else_branch {
            Some(ElseIfBranch::If(nested)) => self.walk_if(nested, edge_kind),
            Some(ElseIfBranch::Else(block)) => self.walk_block(block, edge_kind),
            None => {}
        }
    }

    fn walk_match(&mut self, stmt: &MatchStmt<'a, 'bump>, edge_kind: EdgeKind) {
        self.walk_expr(stmt.expr, edge_kind);
        for arm in stmt.arms.iter() {
            self.push_scope();
            let mut bound = Vec::new();
            Self::pattern_bindings(&arm.pattern, &mut bound);
            for name in bound {
                self.declare_local(name);
            }
            if let Some(guard) = arm.guard {
                self.walk_expr(guard, edge_kind);
            }
            self.walk_block(arm.block, edge_kind);
            self.pop_scope();
        }
    }

    fn pattern_bindings(pattern: &Pattern<'a, 'bump>, out: &mut Vec<StrId>) {
        match &pattern.kind {
            PatternKind::Ident(name, _) => out.push(*name),
            PatternKind::Tuple(ps) | PatternKind::Array(ps) | PatternKind::Or(ps) => {
                for p in ps.iter() {
                    Self::pattern_bindings(p, out);
                }
            }
            PatternKind::Struct { fields, .. } => {
                for (_, p) in fields.iter() {
                    Self::pattern_bindings(p, out);
                }
            }
            PatternKind::EnumVariant { bindings, .. } => {
                for p in bindings.iter() {
                    Self::pattern_bindings(p, out);
                }
            }
            PatternKind::Number(_)
            | PatternKind::String(_)
            | PatternKind::Boolean(_)
            | PatternKind::Wildcard
            | PatternKind::Null => {}
        }
    }

    fn walk_let(&mut self, l: &LetStmt<'a, 'bump>, edge_kind: EdgeKind) {
        self.walk_type(&l.type_annotation);
        self.walk_expr(l.value, edge_kind);
        match &l.catch_pattern {
            Some(ErrorHandlerPattern::Single {
                error_type,
                binding,
                body,
            }) => {
                self.walk_type(error_type);
                self.push_scope();
                if let Some(b) = binding {
                    self.declare_local(*b);
                }
                self.walk_block(body, edge_kind);
                self.pop_scope();
            }
            Some(ErrorHandlerPattern::Multiple { branches }) => {
                for branch in branches.iter() {
                    self.walk_type(&branch.error_type);
                    self.push_scope();
                    if let Some(b) = branch.binding {
                        self.declare_local(b);
                    }
                    self.walk_block(branch.body, edge_kind);
                    self.pop_scope();
                }
            }
            None => {}
        }
        self.declare_local(l.ident);
    }

    fn walk_body_stmt(&mut self, stmt: &Stmt<'a, 'bump>, edge_kind: EdgeKind) {
        match stmt {
            Stmt::Let(l) => self.walk_let(l, edge_kind),
            Stmt::Const(c) => {
                self.walk_type(&c.type_annotation);

                self.walk_expr(c.value, edge_kind);
                self.declare_local(c.ident);
            }
            Stmt::Return(r) => {
                if let Some(value) = r.value {
                    self.walk_expr(value, edge_kind);
                }
            }
            Stmt::If(i) => self.walk_if(i, edge_kind),
            Stmt::While(w) => {
                self.walk_expr(w.condition, edge_kind);
                self.walk_block(w.block, edge_kind);
            }
            Stmt::For(f) => {
                self.push_scope();
                match &f.kind {
                    ForKind::CStyle {
                        let_stmt,
                        condition,
                        increment,
                    } => {
                        if let Some(l) = let_stmt {
                            self.walk_let(l, edge_kind);
                        }
                        if let Some(c) = condition {
                            self.walk_expr(c, edge_kind);
                        }
                        if let Some(i) = increment {
                            self.walk_expr(i, edge_kind);
                        }
                    }
                    ForKind::RangeBased { variable, iterable } => {
                        self.walk_expr(iterable, edge_kind);
                        self.declare_local(*variable);
                    }
                }
                self.walk_block(f.block, edge_kind);
                self.pop_scope();
            }
            Stmt::Match(m) => self.walk_match(m, edge_kind),
            Stmt::UnsafeBlock(u) => self.walk_block(u.block, edge_kind),
            Stmt::Block(b) => self.walk_block(b, edge_kind),
            Stmt::Defer(d) => match d.action {
                DeferAction::Block(b) => self.walk_block(b, edge_kind),
                DeferAction::Stmt(s) => self.walk_body_stmt(s, edge_kind),
            },
            Stmt::ExprStmt(e) => self.walk_expr(e.expr, edge_kind),
            Stmt::Break(value, _) => {
                if let Some(value) = value {
                    self.walk_expr(value, edge_kind);
                }
            }
            Stmt::Continue(_) => {}
            Stmt::Attributed(a) => self.walk_body_stmt(&a.inner, edge_kind),

            Stmt::FuncDecl(f) => self.scan_nested(|sc| {
                sc.scan_func_decl(f, BodyRule::Required);
            }),
            Stmt::StructDecl(s) => self.scan_nested(|sc| sc.scan_struct_decl(s)),
            Stmt::EnumDecl(e) => self.scan_nested(|sc| sc.scan_enum_decl(e)),
            Stmt::InterfaceDecl(i) => self.scan_nested(|sc| sc.scan_interface_decl(i)),
            Stmt::TypeAliasDecl(a) => self.scan_nested(|sc| sc.scan_type_alias_decl(a)),
            Stmt::ImplDecl(i) => self.scan_nested(|sc| sc.scan_impl_decl(i)),
            Stmt::Import(s) => self.scan_local_import(s),
            Stmt::Package(_) | Stmt::Module(_) => {}
            Stmt::When(..) => unreachable!(),
        }
    }

    fn check_type_target(&self, name: StrId, path: &[StrId]) -> ScanRefTarget {
        if path.is_empty() {
            ScanRefTarget::Name {
                name,
                kind: SymbolKind::Type,
            }
        } else {
            let mut p = path.to_vec();
            p.push(name);
            ScanRefTarget::Path(p)
        }
    }

    fn this_name(&self) -> Option<StrId> {
        self.self_type.or_else(|| self.cur.map(|k| k.name))
    }

    pub fn finish(mut self, path: PathBuf) -> ModuleFacts<'a, 'bump> {
        debug_assert!(self.cur.is_none(), "item left open at end of scan");

        self.items.sort_by_key(|i| i.key.item_key.item);
        debug_assert!(
            self.items
                .iter()
                .enumerate()
                .all(|(n, i)| i.key.item_key.item.0 == n),
            "ItemIdx values are not dense"
        );

        let mut ih = FpHasher::new();
        ih.u8(TAG_PACKAGE);
        match self.package_digest {
            Some(d) => {
                ih.u8(1);
                ih.u128(d);
            }
            None => ih.u8(0),
        }
        ih.u8(TAG_IMPORTS);
        fold_unordered(self.import_digests, &mut ih);
        ih.u8(TAG_ITEMS);
        fold_unordered(self.iface_digests, &mut ih);

        let mut bh = FpHasher::new();
        fold_unordered(self.body_digests, &mut bh);

        ModuleFacts {
            path,
            package_facts: self.package,
            item_refs: self.refs,
            imports: self.imports,
            items: self.items,
            impls: self.impls,
            diags: self.diags,
            iface_fp: Fingerprint(ih.finish()),
            body_fp: Fingerprint(bh.finish()),
        }
    }

    fn walk_generics(&mut self, generics: Option<&[ast::Generic<'a, 'bump>]>) {
        let Some(generics) = generics else { return };
        for g in generics.iter() {
            for c in g.constraints.iter() {
                self.walk_interface_ref(c);
            }
            if let Some(d) = &g.default_type {
                self.walk_indirectly_referenced_type(d);
            }
        }
    }
}

impl<'a, 'bump> ModuleFacts<'a, 'bump> {
    pub fn scan(
        stmts: Vec<Stmt<'a, 'bump>>,
        path: PathBuf,
        pool: Arc<StringPool>,
    ) -> (Vec<Stmt<'a, 'bump>>, ModuleFacts<'a, 'bump>) {
        let mut scanner = Scanner::new(&pool);
        scanner.scan_top(&stmts);
        (stmts, scanner.finish(path))
    }
}

fn fold_unordered(mut digests: Vec<u128>, h: &mut FpHasher) {
    digests.sort_unstable();
    h.u64(digests.len() as u64);
    for d in digests {
        h.u128(d);
    }
}

pub fn stable_hash_unordered<'i, T, I>(items: I, cx: &HashCtx<'_>, h: &mut FpHasher)
where
    T: StableHash + 'i,
    I: IntoIterator<Item = &'i T>,
{
    let digests: Vec<u128> = items
        .into_iter()
        .map(|it| {
            let mut eh = FpHasher::new();
            it.stable_hash(cx, &mut eh);
            eh.finish()
        })
        .collect();
    fold_unordered(digests, h);
}

const fn lower_execution_mode(execution_mode: AstExecutionMode) -> ExecutionMode {
    match execution_mode {
        AstExecutionMode::Runtime => ExecutionMode::Runtime,
        AstExecutionMode::Comptime => ExecutionMode::Comptime,
    }
}
