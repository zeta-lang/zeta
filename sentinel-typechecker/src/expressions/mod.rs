pub mod calls;
pub mod intrinsics;

use ir::{
    ast::MutabilityState,
    borrow_checker::{BorrowKind, LoanId},
    errors::type_error::{TypeCheckResult, TypeErrorKind},
    hir::{
        AssignmentOperator, HirCoercionKind, HirExpr, HirMatchArm, HirStmt, HirType, HirTypeKind,
        Operator, StrId, Visibility,
    },
    ir_hasher::{FxHashMap, HashSet},
    span::SourceSpan,
};

use crate::{
    TypeChecker,
    initialization::{BareImportKind, InitNode, InitStatus},
    naming::type_to_string,
    statics::{self, StaticDecl},
    type_checker::{ConstDecl, Occurrence, SymbolId},
};

impl<'a, 'bump> TypeChecker<'a, 'bump> {
    fn loan_on(&mut self, e: &HirExpr<'a, 'bump>) -> Option<LoanId> {
        if self.is_static_place(e) {
            return None;
        }

        let p = self.resolve_place(e)?;
        self.borrow_checker.loan_for_place(p).copied()
    }

    pub fn check_cast_expr(
        &mut self,
        expr: &HirExpr<'a, 'bump>,
        target_type: &HirType<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        self.record_type_occurrences(target_type);
        let to_raw = matches!(
            target_type.kind,
            HirTypeKind::SafePointer { .. } | HirTypeKind::UnsafePointer { .. }
        );
        let ref_operand = match expr {
            HirExpr::Ref { expr: inner, .. } if to_raw => Some(*inner),
            _ => None,
        };
        let before = ref_operand.and_then(|i| self.loan_on(i));

        let source_type = self.check_expr(expr);

        if let Some(inner) = ref_operand {
            if let Some(loan) = self.loan_on(inner) {
                if Some(loan) != before {
                    self.borrow_checker.end_loan_now(loan);
                }
            }
        }

        let is_borrowing_ptr_cast = matches!(
            (&source_type.kind, &target_type.kind),
            (
                HirTypeKind::OwnedPointer { .. },
                HirTypeKind::SafePointer { .. } | HirTypeKind::UnsafePointer { .. }
            )
        );
        if !is_borrowing_ptr_cast {
            self.check_and_record_value_use(expr, &source_type);
        }

        *target_type
    }

    pub fn check_coerce_expr(
        &mut self,
        expr: &HirExpr<'a, 'bump>,
        kind: HirCoercionKind,
        target_type: &HirType<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        match kind {
            HirCoercionKind::AutoPtr => {
                let is_mut = matches!(
                    target_type.kind,
                    HirTypeKind::SafePointer {
                        mutability_state: MutabilityState::Mut,
                        ..
                    } | HirTypeKind::UnsafePointer {
                        mutability_state: MutabilityState::Mut,
                        ..
                    }
                );
                if is_mut {
                    self.check_expr_as_place(expr);
                } else {
                    self.check_expr(expr);
                }
            }
            HirCoercionKind::NullableOwnedToRef => {
                self.check_expr_as_place(expr);
            }
            HirCoercionKind::ToNullable => {
                let src_ty = self.check_expr(expr);
                self.check_and_record_value_use(expr, &src_ty);
            }
            HirCoercionKind::Unsize => {
                let src_ty = self.check_expr(expr);
                if matches!(src_ty.kind, HirTypeKind::Array(..)) {
                    self.check_and_record_value_use(expr, &src_ty);
                }
            }
            HirCoercionKind::Downgrade => {
                let src_ty = self.check_expr(expr);
                self.check_and_record_value_use(expr, &src_ty);
            }
            HirCoercionKind::UnsizeDyn | HirCoercionKind::NeverToAny => {
                self.check_expr(expr);
            }
        }
        *target_type
    }

    pub fn check_array_literal_expr(
        &mut self,
        elements: &&[HirExpr<'a, 'bump>],
    ) -> HirType<'a, 'bump> {
        let Some(first) = elements.first() else {
            return HirType::synthetic(HirTypeKind::Unknown);
        };
        let first_ty = self.check_expr(first);
        self.check_and_record_value_use(first, &first_ty);
        for elem in &elements[1..] {
            let elem_ty = self.check_expr(elem);
            self.check_and_record_value_use(elem, &elem_ty);
        }

        HirType::synthetic(HirTypeKind::Array(
            self.context.bump.alloc_value(first_ty),
            self.context
                .bump
                .alloc_value(HirExpr::Number(elements.len() as i64, self.current_span)),
        ))
    }

    pub fn check_index_expr(
        &mut self,
        object: &&HirExpr<'a, 'bump>,
        index: &&HirExpr<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        let usize_ty = HirType::synthetic(HirTypeKind::Usize);
        let object_ty = self.check_expr_suppressed(object);
        let _ = self.check_expr_expected(index, &usize_ty);

        if let Some((root, path)) = self.static_field_path(object) {
            if let Some(node) = self.init_node(root) {
                let target = Self::node_at_path_ref(&node, &path);
                match self.const_int_value(index, 0) {
                    Some(i) => {
                        let covered = match target {
                            InitNode::Array { ranges, .. } => ranges.contains_range(i, i + 1),
                            InitNode::Whole(InitStatus::Initialized) => true,
                            _ => false,
                        };
                        if !covered {
                            self.record(TypeErrorKind::Generic(format!(
                                "use of uninitialized value `{}[{}]`",
                                root, i
                            )));
                        }
                    }
                    _ => {
                        let whole_ok = match target {
                            InitNode::Whole(InitStatus::Initialized) => true,
                            InitNode::Array {
                                ranges,
                                len: Some(l),
                            } => ranges.covers_full((*l) as i64),
                            _ => false,
                        };
                        if !whole_ok {
                            self.record(TypeErrorKind::Generic(format!(
                            "indexing `{}` with a non-constant index requires the whole array to be initialized \
                                     (the compiler can't prove which element you're reading)",
                            root
                        )));
                        }
                    }
                }
            }
        }

        match object_ty.kind {
            HirTypeKind::SafePointer { inner, .. } => {
                if !self.in_unsafe() {
                    self.record(TypeErrorKind::Generic(
                        "indexing a raw pointer requires an unsafe block".to_string(),
                    ));
                }
                *inner
            }

            HirTypeKind::UnsafePointer { inner, .. } => {
                if !self.in_unsafe() {
                    self.record(TypeErrorKind::Generic(
                        "indexing an unsafe pointer requires an unsafe block".to_string(),
                    ));
                }
                *inner
            }

            HirTypeKind::OwnedPointer { inner, .. }
                if matches!(inner.kind, HirTypeKind::Slice(_)) =>
            {
                if !self.in_unsafe() {
                    self.record(TypeErrorKind::Generic(
                        "indexing an owned slice requires an unsafe block".to_string(),
                    ));
                }

                match inner.kind {
                    HirTypeKind::Slice(element) => *element,
                    _ => unreachable!(),
                }
            }

            _ => match Self::strip_ref(&object_ty).kind {
                HirTypeKind::Array(inner, _) => *inner,
                HirTypeKind::Slice(inner) => *inner,

                _ => {
                    self.record(TypeErrorKind::Generic(format!(
                        "cannot index type `{}`",
                        type_to_string(&object_ty, &self.context.string_pool)
                    )));
                    HirType::synthetic(HirTypeKind::Unknown)
                }
            },
        }
    }

    pub fn check_lambda_expr(
        &mut self,
        params: &&[ir::hir::HirLambdaParam<'a, 'bump>],
        return_type: &'a HirType<'a, 'bump>,
        body: &&HirStmt<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        let mut lambda_context = self.context.create_child_scope();
        for p in *params {
            let param_ty = p
                .param_type
                .unwrap_or(HirType::synthetic(HirTypeKind::Unknown));
            let symbol_id = self.mint_symbol_id();
            lambda_context.add_variable(p.name, param_ty, symbol_id);
            if let Some(p_ty) = &p.param_type {
                self.record_type_occurrences(p_ty);
            }
        }

        let saved_func = self.current_func.take();
        let saved_ret = self.context.current_return_type;
        for p in *params {
            self.kill_facts_about(p.name);
        }
        self.lambda_depth += 1;
        let old_context = std::mem::replace(&mut self.context, lambda_context);
        self.context.current_return_type = match return_type.kind {
            HirTypeKind::Unknown => None,
            _ => Some(*return_type),
        };
        self.borrow_checker.begin_scope();
        self.check_stmt(body);
        self.borrow_checker.end_scope();
        self.lambda_depth -= 1;
        self.context = old_context;
        self.context.current_return_type = saved_ret;
        self.current_func = saved_func;

        let param_types: Vec<HirType<'a, 'bump>> = params
            .iter()
            .map(|p| {
                p.param_type
                    .unwrap_or(HirType::synthetic(HirTypeKind::Unknown))
            })
            .collect();

        HirType::synthetic(HirTypeKind::Lambda {
            params: self.context.bump.alloc_slice(&param_types),
            return_type: self.context.bump.alloc_value(*return_type),
        })
    }

    pub fn check_deref_expr(&mut self, expr: &&HirExpr<'a, 'bump>) -> HirType<'a, 'bump> {
        let mut inner_ty = self.check_expr(expr);
        inner_ty = self.refine_non_null_expr_type(expr, inner_ty);

        if let Some(base) = self.resolve_place(expr) {
            let place = self.borrow_checker.project_deref(base);
            self.check_borrow_use(expr, place, BorrowKind::Shared);
        }

        match inner_ty.kind {
            HirTypeKind::Ref { inner, .. } => *inner,

            HirTypeKind::SafePointer { inner, .. } => {
                if !self.in_unsafe() {
                    self.record(TypeErrorKind::Generic(
                        "dereferencing a raw pointer requires an unsafe block".into(),
                    ));
                }
                *inner
            }

            HirTypeKind::UnsafePointer { inner, .. } => {
                if !self.in_unsafe() {
                    self.record(TypeErrorKind::Generic(
                        "dereferencing an unsafe pointer requires an unsafe block".into(),
                    ));
                }
                *inner
            }

            HirTypeKind::OwnedPointer { inner, .. } => *inner,

            _ => {
                self.record(TypeErrorKind::Generic(format!(
                    "cannot dereference non-pointer type `{}`",
                    type_to_string(&inner_ty, &self.context.string_pool)
                )));
                HirType::synthetic(HirTypeKind::Unknown)
            }
        }
    }

    pub fn check_binary_expr(
        &mut self,
        left: &&HirExpr<'a, 'bump>,
        op: &Operator,
        right: &&HirExpr<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        let (l, r) = self.check_operands(left, right);
        self.binary_op_result_type(&l, op, &r)
    }

    pub fn check_comparison_expr(
        &mut self,
        left: &&HirExpr<'a, 'bump>,
        op: &Operator,
        right: &&HirExpr<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        let (l, r) = self.check_operands(left, right);
        self.binary_op_result_type(&l, op, &r)
    }

    fn is_definitely_initialized(&self, root: StrId, path: &[StrId]) -> bool {
        let Some(node) = self.init_node(root) else {
            return true;
        };
        match Self::node_at_path_ref(&node, path) {
            InitNode::Whole(InitStatus::Initialized) => true,
            InitNode::Array {
                ranges,
                len: Some(l),
            } => ranges.covers_full(*l as i64),
            _ => false,
        }
    }

    fn format_field_path(root: StrId, path: &[StrId]) -> String {
        let mut s = root.to_string();
        for seg in path {
            s.push('.');
            s.push_str(seg.as_str());
        }
        s
    }

    pub fn check_assignment_expr(
        &mut self,
        target: &&HirExpr<'a, 'bump>,
        op: &AssignmentOperator,
        value: &&HirExpr<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        if let HirExpr::FieldAccess { object, field, .. } | HirExpr::Get { object, field, .. } =
            target
        {
            if field == "len" || field == "cap" {
                let obj_type = self.check_expr_suppressed(object);
                if let Some(is_owned) = Self::slice_field_owned(&obj_type) {
                    let value_type = self.check_expr(value);

                    if field == "cap" {
                        if !is_owned {
                            self.record(TypeErrorKind::Generic(
                                "`.cap` only exists on an owned slice".to_string(),
                            ));
                        } else {
                            self.record(TypeErrorKind::Generic(
                                "cannot assign to `.cap`: it is allocator-managed bookkeeping tied \
                                         to the slice's actual allocation size, and there is no way to write \
                                         it that keeps it in sync with the real allocation."
                                    .to_string(),
                            ));
                        }
                        return HirType::synthetic(HirTypeKind::Unknown);
                    }

                    if !self.in_unsafe() {
                        self.record(TypeErrorKind::Generic(
                            "writing to `.len` requires an unsafe block: it directly edits a \
                                     slice's length bookkeeping and can expose uninitialized memory or \
                                     break drop tracking"
                                .to_string(),
                        ));
                    }
                    if !self.is_integer(&value_type) {
                        self.record(TypeErrorKind::Generic(format!(
                            "`.len` must be assigned an integer, found `{}`",
                            type_to_string(&value_type, &self.context.string_pool)
                        )));
                    }
                    return HirType::synthetic(HirTypeKind::Usize);
                }
            }
        }

        let static_target = match target {
            HirExpr::Ident(n, _) if self.is_static_ident(*n) => Some(*n),
            _ => None,
        };
        if let (Some(n), AssignmentOperator::Assign) = (static_target, op) {
            self.static_assign_backfill.insert(
                Self::expr_key(target),
                statics::StaticAssignInfo {
                    drop_old: self.is_whole_init(n),
                },
            );
        }
        let target_type = self.check_expr_as_place(target);

        let killed = match target {
            HirExpr::Ident(n, _) => Some(*n),
            HirExpr::FieldAccess { object, .. } | HirExpr::Get { object, .. } => {
                self.static_field_path(object).map(|(r, _)| r)
            }
            _ => None,
        };
        if let Some(r) = killed {
            self.kill_sym_init(r);
        }

        if let HirExpr::Ident(n, _) = target {
            if self.lambda_depth > 0 {
                // The closure may run any number of times, later.
                self.note_written_behind_back(*n);
            } else {
                self.kill_facts_about(*n);
            }
        }

        if !self.is_static_place(target) {
            if let Some(place) = self.resolve_place(target) {
                self.check_borrow_use(target, place, BorrowKind::Mutable);
            }
        }

        if let HirExpr::Ident(name, ..) = target {
            self.clear_move(*name);
            self.const_locals.remove(name);
        }

        let is_uninit_value = matches!(value, HirExpr::Uninit { .. });
        let value_type = self.check_expr_expected(value, &target_type);

        // DISCLAIMER: This code may disallow an initialized variable to be `uninit`, should this be reverted? or not reverted, but prove when its safe?
        if matches!(op, AssignmentOperator::Assign)
            && matches!(target_type.kind, HirTypeKind::OwnedPointer { .. })
        {
            if let HirExpr::FieldAccess { object, field, .. } | HirExpr::Get { object, field, .. } =
                target
            {
                // kill refs into the old allocation within this function
                if let Some(place) = self.resolve_place(target) {
                    self.borrow_checker.reallocate_place(place);
                }
                // record for callers
                if let (Some(cur), Some((root, mut path))) =
                    (self.current_fn, self.static_field_path(object))
                {
                    if root == self.this_id {
                        path.push(*field);
                        let paths = self.fn_invalidates.entry(cur).or_default();
                        if !paths.contains(&path) {
                            paths.push(path);
                        }
                    }
                }
            }
        }

        if let HirExpr::Ident(name, _) = target {
            if self.context.is_local_binding(name)
                && !self.context.is_mutable(name)
                && static_target.is_none()
            {
                self.record(TypeErrorKind::Generic(format!(
                    "cannot assign to `{}`: it is not declared `mut`",
                    name
                )));
            }
        }

        if !matches!(op, AssignmentOperator::Assign) {
            self.check_read_for_compound_target(target, &target_type);
        }

        match target {
            HirExpr::Ident(name, _) => {
                if is_uninit_value
                    && static_target.is_none()
                    && self.is_definitely_initialized(*name, &[])
                {
                    self.record(TypeErrorKind::Generic(format!(
                        "cannot assign `uninit` to `{}`: it is already initialized; \
                         `uninit` may only be assigned to a variable that isn't initialized yet",
                        name
                    )));
                }
                if !matches!(value_type.kind, HirTypeKind::Nullable(_)) {
                    self.mark_non_null(*name, &[]);
                } else {
                    self.clear_non_null(*name, &[]);
                }
                if is_uninit_value {
                    self.mark_whole_uninit(*name);
                } else {
                    self.mark_field_init(*name, &[]);
                }
                if static_target.is_some()
                    && !is_uninit_value
                    && matches!(op, AssignmentOperator::Assign)
                {
                    self.fn_static_assigned.insert(*name);
                }
            }
            HirExpr::FieldAccess { object, field, .. } | HirExpr::Get { object, field, .. } => {
                if let Some((root, mut path)) = self.static_field_path(object) {
                    path.push(*field);
                    if is_uninit_value && self.is_definitely_initialized(root, &path) {
                        self.record(TypeErrorKind::Generic(format!(
                            "cannot assign `uninit` to `{}`: it is already initialized; \
                             `uninit` may only be assigned to a field that isn't initialized yet",
                            Self::format_field_path(root, &path)
                        )));
                    }
                    if !matches!(value_type.kind, HirTypeKind::Nullable(_)) {
                        self.mark_non_null(root, &path);
                    } else {
                        self.clear_non_null(root, &path);
                    }
                    if is_uninit_value {
                        self.mark_field_uninit(root, &path);
                    } else {
                        self.mark_field_init(root, &path);
                    }
                }
            }
            HirExpr::Index { object, index, .. } => {
                if let Some((root, path)) = self.static_field_path(object) {
                    let len = match self.peek_type(object).kind {
                        HirTypeKind::Array(_, l) => Some(l),
                        _ => None,
                    };
                    match self.const_int_value(index, 0) {
                        Some(i) if !is_uninit_value => self.mark_array_range(
                            root,
                            &path,
                            i,
                            i + 1,
                            len.map(|l| self.array_len_value(l)).flatten(),
                        ),
                        Some(i) => {
                            let root_node = self
                                .init_node(root)
                                .unwrap_or(InitNode::Whole(InitStatus::Uninitialized));
                            let already_init = match Self::node_at_path_ref(&root_node, &path) {
                                InitNode::Array { ranges, .. } => ranges.contains_range(i, i + 1),
                                InitNode::Whole(InitStatus::Initialized) => true,
                                _ => false,
                            };
                            if already_init {
                                self.record(TypeErrorKind::Generic(format!(
                                    "cannot assign `uninit` to `{}[{}]`: it is already initialized; \
                                     `uninit` may only be assigned to an element that isn't initialized yet",
                                    root, i
                                )));
                            } else {
                                self.punch_array_hole(root, &path, i);
                            }
                        }
                        _ => {
                            let fully_init = self.is_definitely_initialized(root, &path);
                            if is_uninit_value {
                                if fully_init {
                                    self.record(TypeErrorKind::Generic(format!(
                                        "cannot assign `uninit` into `{}` at a non-constant index: \
                                         it is already fully initialized",
                                        root
                                    )));
                                }
                            } else if !fully_init {
                                self.set_init_path(root, &path, InitNode::Whole(InitStatus::Maybe));
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        target_type
    }

    pub fn check_struct_init_expr(
        &mut self,
        name: &HirExpr<'a, 'bump>,
        args: &[ir::hir::HirFieldInit<'a, 'bump>],
        type_args: &Option<&'a [HirType<'a, 'bump>]>,
        expected: Option<&HirType<'a, 'bump>>,
    ) -> HirType<'a, 'bump> {
        let HirExpr::Ident(struct_name_id, name_span) = name else {
            return HirType::synthetic(HirTypeKind::Void);
        };
        let Some(ty_struct) = self.context.get_struct(struct_name_id) else {
            return HirType::synthetic(HirTypeKind::Struct {
                name: *struct_name_id,
                unmangled_name: *struct_name_id,
                field_types: &[],
                type_args: type_args.unwrap_or(&[]),
            });
        };
        if let Some(targs) = type_args {
            for a in *targs {
                self.record_type_occurrences(a);
            }
        }
        self.check_bare_name_import(
            self.context.struct_owner(struct_name_id),
            *struct_name_id,
            struct_name_id.as_str(),
            BareImportKind::Struct,
        );

        let is_generic_decl = ty_struct.generics.is_some_and(|g| !g.is_empty());

        let inferred_type_args: Option<&'a [HirType<'a, 'bump>]> =
            type_args.filter(|ta| !ta.is_empty()).or_else(|| {
                if let Some(HirTypeKind::Struct {
                    name: exp_name,
                    type_args: exp_targs,
                    ..
                }) = expected.map(|e| &e.kind)
                {
                    if *exp_name == *struct_name_id && !exp_targs.is_empty() {
                        return Some(*exp_targs);
                    }
                }
                None
            });

        let resolved_field_types: Vec<HirType<'a, 'bump>> =
            match (is_generic_decl, inferred_type_args) {
                (true, Some(ta)) => match self.instantiate_struct(*struct_name_id, ta) {
                    Some(fields) => fields.to_vec(),
                    None => ty_struct.fields.iter().map(|f| f.field_type).collect(),
                },
                (true, None) => match self.instantiate_struct(*struct_name_id, &[]) {
                    Some(fields) => fields.to_vec(),
                    None => ty_struct.fields.iter().map(|f| f.field_type).collect(),
                },
                (false, Some(_)) => {
                    self.record(TypeErrorKind::Generic(format!(
                        "struct `{}` is not generic; no type arguments expected",
                        struct_name_id,
                    )));
                    ty_struct.fields.iter().map(|f| f.field_type).collect()
                }
                (false, None) => ty_struct.fields.iter().map(|f| f.field_type).collect(),
            };

        for field_init in args {
            let field_idx = ty_struct
                .fields
                .iter()
                .position(|f| f.name == field_init.name);

            let Some(field_idx) = field_idx else {
                self.check_expr(&field_init.value);
                continue;
            };

            self.check_field_visibility(
                *struct_name_id,
                ty_struct.unmangled_name,
                field_init.name,
                ty_struct.fields[field_idx].visibility,
                ty_struct.fields[field_idx].span,
                field_init.name_span,
            );

            let field_type = resolved_field_types[field_idx];

            let arg_type = self.check_expr_expected(&field_init.value, &field_type);
            self.check_and_record_value_use(&field_init.value, &arg_type);

            self.occurrences.push(Occurrence {
                span: field_init.name_span,
                name: field_init.name,
                mangled_name: field_init.name,
                ty: field_type,
                module_idx: self.context.current_module_idx,
                symbol: SymbolId::Field {
                    struct_name: *struct_name_id,
                    field_name: field_init.name,
                },
                is_decl: false,
            });
        }

        let missing: Vec<&str> = ty_struct
            .fields
            .iter()
            .filter(|f| !args.iter().any(|a| a.name == f.name))
            .map(|f| f.name.as_str())
            .collect();
        if !missing.is_empty() {
            self.record(TypeErrorKind::Generic(format!(
                "missing field(s) in struct init: {}",
                missing.join(", ")
            )));
        }

        let result_ty = HirType::new(
            HirTypeKind::Struct {
                name: *struct_name_id,
                unmangled_name: ty_struct.unmangled_name,
                field_types: self.context.bump.alloc_slice(&resolved_field_types),
                type_args: inferred_type_args.unwrap_or(&[]),
            },
            self.current_span,
        );
        if let Some(owner) = self.context.struct_owner(struct_name_id) {
            self.record_item_occurrence_named(
                *name_span,
                ty_struct.unmangled_name,
                ty_struct.name,
                result_ty,
                owner,
            );
        }
        result_ty
    }

    pub fn check_generic_ident_expr(
        &mut self,
        expr: &HirExpr<'a, 'bump>,
        name: &StrId,
        type_args: &'bump [HirType<'a, 'bump>],
    ) -> HirType<'a, 'bump> {
        for a in type_args {
            self.record_type_occurrences(a);
        }

        let Some(func) = self.context.get_function(name) else {
            return HirType::new(HirTypeKind::Unknown, self.current_span);
        };

        let declared_generics = func.generics.unwrap_or(&[]);

        // Explicit args first, then fill remaining generics from their defaults
        // (same pattern check_call_expr uses for the `type_args: None` case).
        let mut subs: FxHashMap<StrId, HirType<'a, 'bump>> = FxHashMap::default();
        for (g, a) in declared_generics.iter().zip(type_args.iter()) {
            subs.insert(g.name, *a);
        }
        for g in declared_generics.iter().skip(type_args.len()) {
            match g.default_type {
                Some(def) => {
                    let resolved = self.substitute_type_local(&def, &subs);
                    subs.insert(g.name, resolved);
                }
                None => {
                    break;
                }
            }
        }

        let param_types: Vec<HirType<'a, 'bump>> = func
            .params
            .unwrap_or(&[])
            .iter()
            .filter_map(|p| p.get_type())
            .map(|pt| {
                if subs.is_empty() {
                    pt
                } else {
                    self.substitute_type_local(&pt, &subs)
                }
            })
            .collect();

        let unsubstituted_ret = func
            .return_type
            .unwrap_or(HirType::new(HirTypeKind::Void, func.name_span));
        let return_type = if subs.is_empty() {
            unsubstituted_ret
        } else {
            self.substitute_type_local(&unsubstituted_ret, &subs)
        };

        // Record resolved instance args, same as the enum-init path does, so
        // downstream passes (monomorphization) know which F/R/A this call site
        // was instantiated with.
        let full_args: Vec<HirType<'a, 'bump>> = declared_generics
            .iter()
            .map(|g| {
                subs.get(&g.name)
                    .copied()
                    .unwrap_or(HirType::new(HirTypeKind::Unknown, g.span))
            })
            .collect();
        self.record_instance_args(expr, &full_args);

        HirType::new(
            HirTypeKind::Lambda {
                params: self.context.bump.alloc_slice(&param_types),
                return_type: self.context.bump.alloc_value(return_type),
            },
            self.current_span,
        )
    }

    pub fn check_slice_expr(
        &mut self,
        object: &&HirExpr<'a, 'bump>,
        start: &&HirExpr<'a, 'bump>,
        end: &&HirExpr<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        let object_ty = self.check_expr_suppressed(object);
        if matches!(Self::strip_ref(&object_ty).kind, HirTypeKind::Array(..)) {
            self.check_slice_range_init(object, start, end);
        }
        match object_ty.kind {
            HirTypeKind::OwnedPointer { inner, .. }
                if matches!(inner.kind, HirTypeKind::Slice(_)) =>
            {
                if !self.in_unsafe() {
                    self.record(TypeErrorKind::Generic(
                        "slicing an owned slice requires an unsafe block".into(),
                    ));
                }

                match inner.kind {
                    HirTypeKind::Slice(inner) => {
                        HirType::new(HirTypeKind::Slice(inner), self.current_span)
                    }
                    _ => unreachable!(),
                }
            }

            _ => match Self::strip_ref(&object_ty).kind {
                HirTypeKind::Array(inner, _) | HirTypeKind::Slice(inner) => {
                    HirType::synthetic(HirTypeKind::Slice(inner))
                }

                HirTypeKind::UnsafePointer { inner, .. } => {
                    if !self.in_unsafe() {
                        self.record(TypeErrorKind::Generic(
                            "slicing a `[*]T` requires an unsafe block".into(),
                        ));
                    }
                    HirType::synthetic(HirTypeKind::Slice(inner))
                }

                HirTypeKind::String => HirType::synthetic(HirTypeKind::String),
                _ => HirType::synthetic(HirTypeKind::Unknown),
            },
        }
    }

    pub fn check_range_expr(
        &mut self,
        start: &&HirExpr<'a, 'bump>,
        end: &&HirExpr<'a, 'bump>,
        inclusive: &bool,
    ) -> HirType<'a, 'bump> {
        let start_ty = self.check_expr(start);
        let end_ty = self.check_expr(end);
        self.check_and_record_value_use(start, &start_ty);
        self.check_and_record_value_use(end, &end_ty);
        HirType::new(
            HirTypeKind::Range {
                elem: self.context.bump.alloc_value(start_ty),
                inclusive: *inclusive,
            },
            self.current_span,
        )
    }

    pub fn check_block_expr(
        &mut self,
        body: &&[HirStmt<'a, 'bump>],
        is_unsafe: &bool,
    ) -> HirType<'a, 'bump> {
        if *is_unsafe {
            self.unsafe_depth += 1;
        }

        self.borrow_checker.begin_scope();
        let mut block_context = self.context.create_child_scope();
        let mut value = HirType::synthetic(HirTypeKind::Void);
        for stmt in *body {
            std::mem::swap(&mut self.context, &mut block_context);
            value = self
                .check_stmt(stmt)
                .unwrap_or(HirType::synthetic(HirTypeKind::Void));
            std::mem::swap(&mut self.context, &mut block_context);
        }
        self.borrow_checker.end_scope();

        if *is_unsafe {
            self.unsafe_depth -= 1;
        }
        value
    }

    pub fn check_match_expr(
        &mut self,
        expr: &&HirExpr<'a, 'bump>,
        arms: &&[HirMatchArm<'a, 'bump>],
    ) -> HirType<'a, 'bump> {
        let scrutinee_ty = self.check_expr(expr);
        let scrutinee_ty = match scrutinee_ty.kind {
            HirTypeKind::Ref { inner, .. } => *inner,
            _ => scrutinee_ty,
        };

        self.check_match_exhaustiveness(&scrutinee_ty, arms);

        let move_state_before = self.move_state.clone();
        let mut arm_types = Vec::with_capacity(arms.len());
        let mut arm_move_states = Vec::with_capacity(arms.len());

        for arm in *arms {
            let mode = self.scrutinee_binding_mode(expr);
            let scrutinee_place = self.resolve_place(expr);
            let scrutinee_provenance = self.infer_provenance(expr);
            self.binding_mode_backfill
                .insert(Self::expr_key(expr), mode);

            self.move_state.clone_from(&move_state_before);
            self.borrow_checker.begin_scope();
            let arm_context = self.context.create_child_scope();
            let old_context = std::mem::replace(&mut self.context, arm_context);

            let sym_mark = self.sym_init.len();
            self.check_pattern_against_type(&arm.pattern, &scrutinee_ty);
            self.register_pattern_bindings(
                &arm.pattern,
                &scrutinee_ty,
                mode,
                scrutinee_provenance,
                scrutinee_place,
            );

            match Self::scrutinee_call_expr(expr) {
                Some(call) => self.apply_arm_ensures(call, &arm.pattern),
                None => self.apply_nested_arm_ensures(expr, &arm.pattern),
            }

            if let Some(guard) = arm.guard {
                let _ = self.check_expr(guard);
            }

            let arm_ty = self
                .check_stmt(arm.body)
                .unwrap_or(HirType::synthetic(HirTypeKind::Void));
            self.sym_init.truncate(sym_mark);
            self.context = old_context;
            self.borrow_checker.end_scope();
            let mut bound = Vec::new();
            self.collect_pattern_bindings(&arm.pattern, &scrutinee_ty, &mut bound);
            for (name, _) in bound {
                self.local_provenance_place.remove(&name);
                self.local_ref_kind.remove(&name);
            }
            arm_move_states.push(std::mem::take(&mut self.move_state));
            arm_types.push(arm_ty);
        }

        let mut joined = move_state_before;
        for s in &arm_move_states {
            joined.join_assign(s);
        }
        self.move_state = joined;
        self.join_value_types(&arm_types)
    }

    fn is_lit(expr: &HirExpr<'a, 'bump>) -> bool {
        matches!(expr, HirExpr::Number(..) | HirExpr::Decimal(..))
    }

    fn check_operands(
        &mut self,
        l: &HirExpr<'a, 'bump>,
        r: &HirExpr<'a, 'bump>,
    ) -> (HirType<'a, 'bump>, HirType<'a, 'bump>) {
        match (Self::is_lit(l), Self::is_lit(r)) {
            (true, false) => {
                let rt = self.check_expr(r);
                (self.check_expr_expected(l, &rt), rt)
            }
            (false, true) => {
                let lt = self.check_expr(l);
                let rt = self.check_expr_expected(r, &lt);
                (lt, rt)
            }
            _ => (self.check_expr(l), self.check_expr(r)),
        }
    }

    fn lookup_module_const_with_owner(
        &self,
        name: StrId,
    ) -> Option<(ConstDecl<'a, 'bump>, ir::graph_ids::ModuleId)> {
        let cur = self.context.current_module_idx;
        if let Some(t) = self.module_consts.get(&cur).and_then(|m| m.get(&name)) {
            return Some((*t, cur));
        }

        let imp = self.imports_by_module.get(&cur)?;
        let mut mods: Vec<ir::graph_ids::ModuleId> =
            imp.named.get(&name).copied().into_iter().collect();
        mods.extend(imp.modules.iter().copied());
        mods.extend(imp.wildcard.iter().copied());
        mods.into_iter()
            .find_map(|m| Some((self.module_consts.get(&m)?.get(&name).copied()?, m)))
    }

    pub fn lookup_module_static_with_owner(
        &self,
        name: StrId,
    ) -> Option<(StaticDecl<'a, 'bump>, ir::graph_ids::ModuleId)> {
        let cur = self.context.current_module_idx;
        if let Some(t) = self.module_statics.get(&cur).and_then(|m| m.get(&name)) {
            return Some((*t, cur));
        }

        let imp = self.imports_by_module.get(&cur)?;
        let mut mods: Vec<ir::graph_ids::ModuleId> =
            imp.named.get(&name).copied().into_iter().collect();
        mods.extend(imp.modules.iter().copied());
        mods.extend(imp.wildcard.iter().copied());
        mods.into_iter()
            .find_map(|m| Some((self.module_statics.get(&m)?.get(&name).copied()?, m)))
    }

    pub fn check_ident_expr(&mut self, name: &StrId, span: &SourceSpan<'a>) -> HirType<'a, 'bump> {
        if !self.context.is_local_binding(name) {
            if let Some((const_decl, owner)) = self.lookup_module_const_with_owner(*name) {
                self.recover(
                    self.check_visibility(
                        const_decl.visibility,
                        const_decl.declaring_module_idx,
                        "const",
                        const_decl.name.as_str(),
                    ),
                    (),
                );
                self.record_item_occurrence(*span, *name, const_decl.ty, owner);
                return const_decl.ty;
            }
        }

        if let Some((static_decl, owner)) = self.lookup_module_static_with_owner(*name) {
            self.note_static_access(*name);
            self.check_ident_init_read(*name, name.as_str(), &static_decl.ty);
            self.recover(
                self.check_visibility(
                    static_decl.visibility,
                    static_decl.declaring_module_idx,
                    "static",
                    static_decl.name.as_str(),
                ),
                (),
            );
            self.record_item_occurrence(*span, *name, static_decl.ty, owner);
            return static_decl.ty;
        }

        if let Some((symbol_id, ty)) = self.context.get_variable(name) {
            self.check_ident_init_read(*name, name.as_str(), &ty);
            self.point_locals_used
                .entry(self.current_point)
                .or_default()
                .insert(*name);
            self.occurrences.push(Occurrence {
                span: *span,
                name: *name,
                mangled_name: *name,
                ty,
                module_idx: self.context.current_module_idx,
                symbol: symbol_id,
                is_decl: false,
            });
            return ty;
        }

        // Not a local: a bare identifier can also name a top-level function used
        // as a value (a function pointer) rather than called directly.
        if let Some(func) = self.context.get_function(name) {
            self.check_call_visibility(&func, "function", name.as_str());

            let param_types: Vec<HirType<'a, 'bump>> = func
                .params
                .unwrap_or(&[])
                .iter()
                .filter_map(|p| p.get_type())
                .collect();
            let ty = HirType::synthetic(HirTypeKind::Lambda {
                params: self.context.bump.alloc_slice(&param_types),
                return_type: self.context.bump.alloc_value(
                    func.return_type
                        .unwrap_or(HirType::synthetic(HirTypeKind::Void)),
                ),
            });
            self.record_item_occurrence_named(
                *span,
                func.unmangled_name,
                func.name,
                ty,
                func.declaring_module_idx,
            );
            return ty;
        }

        self.record(TypeErrorKind::UndefinedVariable(name.to_string()));
        HirType::synthetic(HirTypeKind::Unknown)
    }

    pub fn check_zeroed_value(&mut self, ty: &HirType<'a, 'bump>) -> HirType<'a, 'bump> {
        match ty.kind {
            HirTypeKind::Unknown => {
                self.record(TypeErrorKind::TypeCannotBeInferred);
                HirType::synthetic(HirTypeKind::Unknown)
            }
            _ => {
                if !self.is_zeroable(ty) {
                    self.record(TypeErrorKind::Generic(format!(
                    "`undefined` cannot be used for type `{}`: it cannot be safely zero-initialized",
                    type_to_string(ty, &self.context.string_pool)
                )));
                    return HirType::synthetic(HirTypeKind::Unknown);
                }
                *ty
            }
        }
    }

    pub fn check_uninit_value(&mut self, ty: &HirType<'a, 'bump>) -> HirType<'a, 'bump> {
        match ty.kind {
            HirTypeKind::Unknown => {
                self.record(TypeErrorKind::TypeCannotBeInferred);
                HirType::synthetic(HirTypeKind::Unknown)
            }
            _ => *ty,
        }
    }

    pub fn enum_name_span_before_variant(
        variant_span: SourceSpan<'a>,
        name: StrId,
    ) -> Option<SourceSpan<'a>> {
        let len = name.as_str().len();
        if variant_span.line == 0 || variant_span.column < len + 2 {
            return None;
        }
        Some(SourceSpan {
            column: variant_span.column - 1 - len, // `-1` skips the `.`
            end_line: variant_span.line,
            end_column: variant_span.column - 1,
            ..variant_span
        })
    }

    pub fn check_enum_init_expr(
        &mut self,
        expr: &HirExpr<'a, 'bump>,
        enum_name: &StrId,
        variant: &StrId,
        args: &[HirExpr<'a, 'bump>],
        type_args: &Option<&'bump [HirType<'a, 'bump>]>,
        span: SourceSpan<'a>,
        expected: Option<&HirType<'a, 'bump>>,
        variant_span: SourceSpan<'a>,
    ) -> HirType<'a, 'bump> {
        self.set_span(span);
        let Some(enum_def) = self.context.get_enum(enum_name) else {
            return HirType::new(HirTypeKind::Unknown, self.current_span);
        };
        self.check_bare_name_import(
            self.context.enum_owner(enum_name),
            *enum_name,
            enum_name.as_str(),
            BareImportKind::Enum,
        );

        if let Some(targs) = type_args {
            for a in *targs {
                self.record_type_occurrences(a);
            }
        }

        let variant_def = enum_def.variants.iter().find(|v| v.name == variant);
        let Some(variant_def) = variant_def else {
            return HirType::new(HirTypeKind::Unknown, self.current_span);
        };

        let is_generic_decl = enum_def.generics.is_some_and(|g| !g.is_empty());

        let mut infer_subs: FxHashMap<StrId, HirType<'a, 'bump>> = FxHashMap::default();
        if is_generic_decl && type_args.is_none() {
            let generics = enum_def.generics.unwrap_or(&[]);
            if let Some(HirTypeKind::Enum {
                name: exp_name,
                type_args: exp_targs,
                ..
            }) = expected.map(|e| &e.kind)
            {
                if exp_name == enum_name {
                    for (g, t) in generics.iter().zip(exp_targs.iter()) {
                        let rigid = matches!(t.kind, HirTypeKind::Generic(n) if self.generic_bounds.contains_key(&n));
                        if !matches!(t.kind, HirTypeKind::Unknown | HirTypeKind::Generic(_))
                            || rigid
                        {
                            infer_subs.insert(g.name, *t);
                        }
                    }
                }
            }
        }

        let resolved_field_types: Vec<HirType<'a, 'bump>> = match (is_generic_decl, type_args) {
            (true, Some(ta)) => match self.instantiate_enum(*enum_name, ta) {
                Some(variants) => variants
                    .iter()
                    .find(|(name, _)| *name == *variant)
                    .map(|(_, fields)| fields.to_vec())
                    .unwrap_or_else(|| variant_def.fields.iter().map(|f| f.field_type).collect()),
                None => variant_def.fields.iter().map(|f| f.field_type).collect(),
            },
            (true, None) => variant_def
                .fields
                .iter()
                .map(|f| self.substitute_type_local(&f.field_type, &infer_subs))
                .collect(),
            (false, Some(_)) => {
                self.record(TypeErrorKind::Generic(format!(
                    "enum `{}` is not generic; no type arguments expected",
                    enum_name,
                )));
                variant_def.fields.iter().map(|f| f.field_type).collect()
            }
            (false, None) => variant_def.fields.iter().map(|f| f.field_type).collect(),
        };

        if args.len() != resolved_field_types.len() {
            self.record(TypeErrorKind::InvalidFunctionCall {
                expected_args: resolved_field_types.len(),
                found_args: args.len(),
            });
        }

        let mut arg_types: Vec<HirType<'a, 'bump>> = Vec::with_capacity(args.len());
        for (arg, field_type) in args.iter().zip(resolved_field_types.iter()) {
            let still_generic = is_generic_decl
                && type_args.is_none()
                && matches!(field_type.kind, HirTypeKind::Generic(_));
            let arg_type = if still_generic {
                self.check_expr(arg)
            } else {
                self.check_expr_expected(arg, field_type)
            };
            self.check_and_record_value_use(arg, &arg_type);
            arg_types.push(arg_type);
        }

        if let Some(ta) = type_args {
            self.record_instance_args(expr, ta);
        }

        let final_type_args: &'bump [HirType<'a, 'bump>] = if let Some(ta) = type_args {
            ta
        } else if is_generic_decl {
            let generics = enum_def.generics.unwrap_or(&[]);
            let mut subs = infer_subs; // expected-derived entries take priority
            for (declared_field, actual_ty) in variant_def.fields.iter().zip(arg_types.iter()) {
                self.unify_generic(&declared_field.field_type, actual_ty, &mut subs);
            }
            let inferred: Vec<HirType<'a, 'bump>> = generics
                .iter()
                .map(|g| {
                    subs.get(&g.name)
                        .copied()
                        .unwrap_or(HirType::synthetic(HirTypeKind::Unknown))
                })
                .collect();
            self.context.bump.alloc_slice_copy(&inferred)
        } else {
            &[]
        };

        if type_args.is_none() && !final_type_args.is_empty() {
            self.record_instance_args(expr, final_type_args);
        }

        let result_ty = HirType::new(
            HirTypeKind::Enum {
                name: *enum_name,
                unmangled_name: enum_def.unmangled_name,
                type_args: final_type_args,
                variants: enum_def.variants,
            },
            enum_def.span,
        );

        if variant_span.line != 0 {
            self.occurrences.push(Occurrence {
                span: variant_span,
                name: *variant,
                mangled_name: *variant,
                ty: result_ty,
                module_idx: self.context.current_module_idx,
                symbol: SymbolId::Variant {
                    enum_name: *enum_name,
                    variant_name: *variant,
                },
                is_decl: false,
            });
        }

        if let (Some(owner), Some(name_span)) = (
            self.context.enum_owner(enum_name.as_str()),
            Self::enum_name_span_before_variant(variant_span, enum_def.unmangled_name),
        ) {
            self.record_item_occurrence_named(
                name_span,
                enum_def.unmangled_name,
                enum_def.name,
                result_ty,
                owner,
            );
        }

        result_ty
    }

    fn builtin_slice_field(
        &mut self,
        ty: &HirType<'a, 'bump>,
        field: StrId,
    ) -> Option<HirType<'a, 'bump>> {
        let (mut t, mut owned) = (*ty, false);

        loop {
            match t.kind {
                HirTypeKind::Ref { inner, .. } | HirTypeKind::SafePointer { inner, .. } => {
                    t = *inner
                }
                HirTypeKind::OwnedPointer { inner, .. } => {
                    owned = matches!(inner.kind, HirTypeKind::Slice(_));
                    t = *inner;
                }
                _ => break,
            }
        }

        match (t.kind, field.as_str()) {
            (HirTypeKind::Slice(_) | HirTypeKind::Array(..), "len") => {
                Some(HirType::synthetic(HirTypeKind::Usize))
            }

            (HirTypeKind::Slice(_), "cap") if owned => Some(HirType::synthetic(HirTypeKind::Usize)),

            (HirTypeKind::Slice(e), "ptr") => {
                if owned && !self.in_unsafe() {
                    self.record(TypeErrorKind::Generic(
                        "accessing `.ptr` of an owned slice requires an unsafe block".into(),
                    ));
                }

                Some(HirType::synthetic(HirTypeKind::UnsafePointer {
                    inner: e,
                    mutability_state: MutabilityState::Mut,
                }))
            }

            _ => None,
        }
    }

    pub fn check_field_access_expr(
        &mut self,
        object: &HirExpr<'a, 'bump>,
        field: StrId,
    ) -> HirType<'a, 'bump> {
        let expr_span = self.current_span;
        let obj_type = self.check_expr_suppressed(object);
        if let Some(t) = self.builtin_slice_field(&obj_type, field) {
            return t;
        }

        let mut stripped = *Self::strip_ref(&obj_type);
        if let HirTypeKind::Nullable(inner) = stripped.kind {
            match self.static_field_path(object) {
                Some((root, path)) if self.is_non_null(root, &path) => {
                    stripped = *Self::strip_ref(inner)
                }
                _ => {
                    self.record(TypeErrorKind::Generic(
                        "field access on a possibly-null value; check for null first".into(),
                    ));
                    return HirType::synthetic(HirTypeKind::Unknown);
                }
            }
        }
        let stripped = Self::peel_indirections(stripped);

        let HirTypeKind::Struct {
            name: struct_name,
            type_args,
            ..
        } = stripped.kind
        else {
            self.record(TypeErrorKind::Generic(format!(
                "Cannot access field on non-struct type: {}",
                type_to_string(&obj_type, &self.context.string_pool)
            )));
            return HirType::synthetic(HirTypeKind::Unknown);
        };

        let Some(struct_def) = self.context.get_struct(struct_name) else {
            self.record(TypeErrorKind::UndefinedType(struct_name.to_string()));
            return HirType::synthetic(HirTypeKind::Unknown);
        };

        let field_idx = struct_def.fields.iter().position(|f| f.name == field);

        let Some(field_idx) = field_idx else {
            self.record(TypeErrorKind::FieldNotFound {
                struct_name: struct_name.to_string(),
                field: field.to_string(),
            });
            return HirType::synthetic(HirTypeKind::Unknown);
        };

        self.check_field_visibility(
            struct_name,
            struct_def.unmangled_name,
            field,
            struct_def.fields[field_idx].visibility,
            struct_def.fields[field_idx].span,
            Self::field_ident_span(expr_span, field).unwrap_or(expr_span),
        );

        let ty = if type_args.is_empty() {
            struct_def.fields[field_idx].field_type
        } else {
            match self.instantiate_struct(struct_name, type_args) {
                Some(fields) => fields[field_idx],
                None => struct_def.fields[field_idx].field_type,
            }
        };

        self.record_field_occurrence(expr_span, struct_name, field, ty);

        if let Some((root, mut path)) = self.static_field_path(object) {
            path.push(field);
            self.check_init_read_path_typed(root, &path, root.as_str(), &ty);
        }

        ty
    }

    pub fn binary_op_result_type(
        &self,
        left: &HirType<'a, 'bump>,
        op: &Operator,
        right: &HirType<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        use Operator::*;

        match op {
            Add | Subtract | Multiply | Divide | Modulo => {
                let is_float =
                    |t: &HirType<'a, 'bump>| matches!(t.kind, HirTypeKind::F32 | HirTypeKind::F64);
                if is_float(right) && !is_float(left) {
                    *right
                } else {
                    *left
                }
            }
            Equals | NotEquals | LessThan | LessThanOrEqual | GreaterThan | GreaterThanOrEqual
            | LogicalAnd | LogicalOr => HirType::synthetic(HirTypeKind::Boolean),
            BitAnd | BitOr | BitXor | ShiftLeft | ShiftRight => *left,
            _ => HirType::synthetic(HirTypeKind::Unknown),
        }
    }

    pub fn check_bare_name_import(
        &mut self,
        _declaring_module: Option<ir::graph_ids::ModuleId>, // keep the signature, ignore it
        name: StrId,
        name_str: &str,
        kind: BareImportKind,
    ) {
        let current = self.context.current_module_idx;
        let by_module: &FxHashMap<ir::graph_ids::ModuleId, HashSet<StrId>> = match kind {
            BareImportKind::Struct => &self.structs_by_module,
            BareImportKind::Enum => &self.enums_by_module,
        };
        let declaring: Vec<ir::graph_ids::ModuleId> = by_module
            .iter()
            .filter(|(_, s)| s.contains(&name))
            .map(|(&m, _)| m)
            .collect();

        if declaring.is_empty() || declaring.contains(&current) {
            return; // declared right here
        }

        let imp = self.imports_by_module.get(&current);
        let explicit = imp.is_some_and(|i| {
            declaring.iter().any(|d| i.modules.contains(d))
                || i.named.values().any(|m| declaring.contains(m))
        });
        if explicit {
            return;
        }
        let wildcard: Vec<ir::graph_ids::ModuleId> =
            imp.map(|i| i.wildcard.clone()).unwrap_or_default();
        let visible: Vec<ir::graph_ids::ModuleId> = wildcard
            .iter()
            .copied()
            .filter(|m| declaring.contains(m))
            .collect();
        if visible.is_empty() {
            self.record(TypeErrorKind::Generic(format!(
                "{} `{}` is declared in another module and has not been imported",
                kind.as_str(),
                name_str
            )));
            return;
        }
    }

    fn check_field_visibility(
        &mut self,
        struct_name: StrId,
        unmangled_struct_name: StrId,
        field: StrId,
        visibility: Visibility,
        decl_span: SourceSpan<'a>,
        use_span: SourceSpan<'a>,
    ) {
        let Some(owner) = self.context.struct_owner(struct_name) else {
            return;
        };

        if owner == self.context.current_module_idx {
            return;
        }
        if visibility == Visibility::Private && decl_span.file_name == use_span.file_name {
            return;
        }

        let item = format!("{}.{}", unmangled_struct_name, field);
        let saved = self.current_span;
        self.current_span = use_span;
        let result = self.check_visibility(visibility, owner, "field", &item);
        self.current_span = saved;
        self.recover(result, ());
    }

    ///   Public:   visible everywhere.
    ///   Module:   visible only within the declaring module (DOESN'T WORK NOW)
    ///   Private:  visibile only within the same file
    ///   Internal: visible anywhere in the same package, not outside it.
    pub fn check_visibility(
        &self,
        visibility: Visibility,
        declaring_module_idx: ir::graph_ids::ModuleId,
        item_kind: &str,
        item_name: &str,
    ) -> TypeCheckResult<'a, ()> {
        let db = self.context.dep_graph.borrow();
        let dg = db.get_graph();
        let cur = self.context.current_module_idx;
        let visible = match visibility {
            Visibility::Public => true,
            Visibility::Private => cur == declaring_module_idx,
            Visibility::Module => {
                dg.get_unit_of(cur) == dg.get_unit_of(declaring_module_idx)
                    && dg.get_package_segments(cur) == dg.get_package_segments(declaring_module_idx)
            }
            Visibility::Internal => dg.get_unit_of(cur) == dg.get_unit_of(declaring_module_idx),
        };

        if visible {
            Ok(())
        } else {
            Err(TypeErrorKind::Generic(format!(
                "{} `{}` is not visible from this module",
                item_kind, item_name,
            ))
            .at(self.current_span))
        }
    }

    fn field_receiver_type(
        &mut self,
        object: &HirExpr<'a, 'bump>,
        obj_type: &HirType<'a, 'bump>,
    ) -> Option<HirType<'a, 'bump>> {
        let mut t = *Self::strip_ref(obj_type);
        if let HirTypeKind::Nullable(inner) = t.kind {
            match self.static_field_path(object) {
                Some((root, path)) if self.is_non_null(root, &path) => t = *Self::strip_ref(inner),
                _ => {
                    self.record(TypeErrorKind::Generic(
                        "field access on a possibly-null value; check for null first".into(),
                    ));
                    return None;
                }
            }
        }
        Some(Self::peel_indirections(t))
    }

    pub fn check_field_access_no_init_check(
        &mut self,
        object: &HirExpr<'a, 'bump>,
        field: StrId,
    ) -> HirType<'a, 'bump> {
        let expr_span = self.current_span;
        let obj_type = self.check_expr_suppressed(object);
        if let Some(t) = self.builtin_slice_field(&obj_type, field) {
            return t;
        }
        let Some(mut stripped) = self.field_receiver_type(object, &obj_type) else {
            return HirType::synthetic(HirTypeKind::Unknown);
        };

        if let HirTypeKind::Nullable(inner) = stripped.kind {
            if let Some((root, path)) = self.static_field_path(object) {
                if self.is_non_null(root, &path) {
                    stripped = *inner;
                }
            }
        }

        if let HirTypeKind::Slice(_) | HirTypeKind::Array(_, _) = stripped.kind {
            if field == "len" {
                return HirType::synthetic(HirTypeKind::Usize);
            }
        }

        let HirTypeKind::Struct {
            name: struct_name,
            type_args,
            ..
        } = stripped.kind
        else {
            self.record(TypeErrorKind::Generic(format!(
                "Cannot access field on non-struct type: {}",
                obj_type
            )));
            return HirType::synthetic(HirTypeKind::Unknown);
        };

        let Some(struct_def) = self.context.get_struct(struct_name) else {
            self.record(TypeErrorKind::UndefinedType(struct_name.to_string()));
            return HirType::synthetic(HirTypeKind::Unknown);
        };
        self.check_bare_name_import(
            self.context.struct_owner(struct_name),
            struct_name,
            struct_name.as_str(),
            BareImportKind::Struct,
        );

        let Some(field_idx) = struct_def.fields.iter().position(|f| f.name == field) else {
            self.record(TypeErrorKind::FieldNotFound {
                struct_name: struct_name.to_string(),
                field: field.to_string(),
            });
            return HirType::synthetic(HirTypeKind::Unknown);
        };

        let ty = if type_args.is_empty() {
            struct_def.fields[field_idx].field_type
        } else {
            self.instantiate_struct(struct_name, type_args)
                .map(|fields| fields[field_idx])
                .unwrap_or(struct_def.fields[field_idx].field_type)
        };

        self.record_field_occurrence(expr_span, struct_name, field, ty);
        ty
    }

    pub fn check_or_else_expr(
        &mut self,
        value: &HirExpr<'a, 'bump>,
        else_body: &[HirStmt<'a, 'bump>],
    ) -> HirType<'a, 'bump> {
        let value_ty = self.check_expr(value);
        self.check_and_record_value_use(value, &value_ty);

        let inner = match value_ty.kind {
            HirTypeKind::Nullable(inner) => *inner,
            HirTypeKind::Unknown => value_ty,
            _ => value_ty,
        };

        // The else body only runs when the value is null.
        let before = self.move_state.clone();
        let else_ty = self.check_block_expr(&else_body, &false);

        if else_ty.kind == HirTypeKind::Never {
            // Diverges (return/break/panic): that path never reaches the code after us.
            self.move_state = before;
        } else {
            let mut joined = before;
            joined.join_assign(&self.move_state);
            self.move_state = joined;
        }

        inner
    }

    pub fn refine_non_null_expr_type(
        &self,
        expr: &HirExpr<'a, 'bump>,
        ty: HirType<'a, 'bump>,
    ) -> HirType<'a, 'bump> {
        let HirTypeKind::Nullable(inner) = ty.kind else {
            return ty;
        };

        let Some((root, path)) = self.static_field_path(expr) else {
            return ty;
        };

        if self.is_non_null(root, &path) {
            *inner
        } else {
            ty
        }
    }

    fn field_ident_span(expr_span: SourceSpan<'a>, field: StrId) -> Option<SourceSpan<'a>> {
        let len = field.as_str().len();
        if expr_span.end_column <= len {
            return None;
        }
        Some(SourceSpan {
            line: expr_span.end_line,
            column: expr_span.end_column - len,
            ..expr_span
        })
    }

    fn record_field_occurrence(
        &mut self,
        expr_span: SourceSpan<'a>,
        struct_name: StrId,
        field: StrId,
        ty: HirType<'a, 'bump>,
    ) {
        let Some(span) = Self::field_ident_span(expr_span, field) else {
            return;
        };
        self.occurrences.push(Occurrence {
            span: span,
            name: field,
            mangled_name: field,
            ty,
            module_idx: self.context.current_module_idx,
            symbol: SymbolId::Field {
                struct_name,
                field_name: field,
            },
            is_decl: false,
        });
    }

    pub(crate) fn record_type_occurrences(&mut self, ty: &HirType<'a, 'bump>) {
        use HirTypeKind as K;
        match ty.kind {
            K::Struct {
                name, type_args, ..
            } => {
                if ty.has_span() {
                    if let (Some(def), Some(owner)) = (
                        self.context.get_struct(name.as_str()),
                        self.context.struct_owner(name.as_str()),
                    ) {
                        self.record_item_occurrence_named(
                            ty.span,
                            def.unmangled_name,
                            def.name,
                            *ty,
                            owner,
                        );
                    }
                }
                for a in type_args {
                    self.record_type_occurrences(a);
                }
            }
            K::DynInterface {
                name, type_args, ..
            } => {
                if ty.has_span() {
                    if let (Some(def), Some(owner)) = (
                        self.context.get_interface(name.as_str()),
                        self.context.interface_owner(name.as_str()),
                    ) {
                        self.record_item_occurrence_named(
                            ty.span,
                            def.unmangled_name,
                            def.name,
                            *ty,
                            owner,
                        );
                    }
                }
                for a in type_args {
                    self.record_type_occurrences(a);
                }
            }
            K::Enum {
                name, type_args, ..
            } => {
                if ty.has_span() {
                    if let (Some(def), Some(owner)) = (
                        self.context.get_enum(name.as_str()),
                        self.context.enum_owner(name.as_str()),
                    ) {
                        self.record_item_occurrence_named(
                            ty.span,
                            def.unmangled_name,
                            def.name,
                            *ty,
                            owner,
                        );
                    }
                }
                for a in type_args {
                    self.record_type_occurrences(a);
                }
            }
            K::SafePointer { inner, .. } => self.record_type_occurrences(inner),
            K::Ref { inner, .. } => self.record_type_occurrences(inner),
            K::UnsafePointer { inner, .. } => self.record_type_occurrences(inner),
            K::OwnedPointer { inner, allocator } => {
                self.record_alloc_provenance(ty, allocator);
                self.record_type_occurrences(inner)
            }
            K::Lambda {
                params,
                return_type,
            } => {
                for p in params {
                    self.record_type_occurrences(p);
                }
                self.record_type_occurrences(return_type);
            }
            K::Nullable(inner) => self.record_type_occurrences(inner),
            K::Dyn { bounds } => {
                for bound in bounds {
                    self.record_type_occurrences(bound);
                }
            }
            K::Tuple(elems) => {
                for elem in elems {
                    self.record_type_occurrences(elem);
                }
            }
            K::Array(inner, _) => self.record_type_occurrences(inner),
            K::Slice(inner) => self.record_type_occurrences(inner),
            K::Range { elem, .. } => self.record_type_occurrences(elem),
            _ => {}
        }
    }

    fn record_alloc_provenance(
        &mut self,
        ty: &HirType<'a, 'bump>,
        allocator: Option<ir::hir::ProvenanceAnnotation<'bump>>,
    ) {
        use ir::hir::{ProvenancePathSegment, ProvenanceRoot};
        let (Some(prov), Some(this_struct)) = (allocator, self.this_struct) else {
            return;
        };
        if !ty.has_span() || !matches!(prov.root, ProvenanceRoot::ThisRoot) {
            return;
        }
        let Some(ProvenancePathSegment::Field(field)) = prov.path.first().copied() else {
            return;
        };
        let Some(def) = self.context.get_struct(this_struct) else {
            return;
        };
        let Some(decl) = def.fields.iter().find(|f| f.name == field) else {
            return;
        };

        let start = ty.span.column + 1 + "this".len() + 1;
        self.occurrences.push(Occurrence {
            span: SourceSpan {
                line: ty.span.line,
                column: start,
                end_line: ty.span.line,
                end_column: start + field.as_str().len(),
                ..ty.span
            },
            name: field,
            mangled_name: field,
            ty: decl.field_type,
            module_idx: self.context.current_module_idx,
            symbol: SymbolId::Field {
                struct_name: this_struct,
                field_name: field,
            },
            is_decl: false,
        });
    }
}
