pub mod addr;
pub mod calls;
pub mod constants;
pub mod fields;
pub mod initialization;
pub mod names;

use ir::{
    hir::{AssignmentOperator, DropKind, HirExpr, HirType, StrId},
    ir_conversion::{assign_op_to_bin_op, lower_type_hir},
    layout::TargetInfo,
    span::SourceSpan,
    ssa_ir::{BinOp, CastKind, Instruction, Operand, SsaPointerKind, SsaType, Value, cast_kind},
};

use crate::midend::{
    copy_analysis::drop_tracking::Tri,
    ir::mir_lowering::{
        FunctionLowerer,
        lowerer::{CallOwn, FieldInitVal, IndexedContainer, TempPlace},
    },
};

impl<'f, 's, 'a, 'bump, 'r> FunctionLowerer<'f, 's, 'a, 'bump, 'r> {
    pub(crate) fn lower_range_expr(
        &mut self,
        start: &HirExpr<'a, 'bump>,
        end: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        let start_v = self.lower_expr(start, span);
        let end_v = self.lower_expr(end, span);

        let dest = self.current_block_data.fresh_value();
        let ty = SsaType::Tuple(vec![SsaType::Usize, SsaType::Usize]);
        self.emit(Instruction::StackAlloc {
            dest,
            ty: ty.clone(),
            count: 1,
        });
        self.current_block_data.value_types.insert(dest, ty);

        self.emit(Instruction::StoreField {
            base: Operand::Value(dest),
            offset: 0,
            value: Operand::Value(start_v),
        });
        self.emit(Instruction::StoreField {
            base: Operand::Value(dest),
            offset: 8,
            value: Operand::Value(end_v),
        });
        dest
    }

    pub(crate) fn lower_cast_expr(
        &mut self,
        expr: &&HirExpr<'a, 'bump>,
        target_type: &HirType<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        let mut src = self.lower_expr(expr, span);

        let mut src_ty = self.current_block_data.value_types[&src].clone();
        let dst_ty = lower_type_hir(target_type, self.enums, self.structs);

        // `x as *T` decays slices to their data pointer, but `&slot as *const ^[]T`
        // is a pointer *to* the fat pointer and must keep the slot's address.
        let dst_pointee_is_fat = matches!(
            &dst_ty,
            SsaType::Pointer(_, d)
                if matches!(d.as_ref(), SsaType::Slice(_) | SsaType::Owned(_) | SsaType::String)
        );

        if dst_ty.is_pointer() && !dst_pointee_is_fat {
            match &src_ty {
                SsaType::Slice(inner) => {
                    let ptr = self.current_block_data.fresh_value();
                    self.emit(Instruction::LoadField {
                        dest: ptr,
                        base: Operand::Value(src),
                        offset: 0,
                    });
                    let ptr_ty = SsaType::Pointer(
                        ir::ssa_ir::SsaPointerKind::UnsafeMut,
                        Box::new((**inner).clone()),
                    );
                    self.current_block_data
                        .value_types
                        .insert(ptr, ptr_ty.clone());
                    src = ptr;
                    src_ty = ptr_ty;
                }

                SsaType::Pointer(_, inner) if matches!(inner.as_ref(), SsaType::Slice(_)) => {
                    let SsaType::Slice(elem) = inner.as_ref() else {
                        unreachable!()
                    };
                    let ptr = self.current_block_data.fresh_value();
                    self.emit(Instruction::LoadField {
                        dest: ptr,
                        base: Operand::Value(src),
                        offset: 0,
                    });
                    let ptr_ty = SsaType::Pointer(
                        ir::ssa_ir::SsaPointerKind::UnsafeMut,
                        Box::new((**elem).clone()),
                    );
                    self.current_block_data
                        .value_types
                        .insert(ptr, ptr_ty.clone());
                    src = ptr;
                    src_ty = ptr_ty;
                }

                SsaType::Owned(inner) => {
                    if let SsaType::Slice(elem) = inner.as_ref() {
                        let ptr = self.current_block_data.fresh_value();
                        self.emit(Instruction::LoadField {
                            dest: ptr,
                            base: Operand::Value(src),
                            offset: 0,
                        });
                        let ptr_ty = SsaType::Pointer(
                            ir::ssa_ir::SsaPointerKind::UnsafeMut,
                            Box::new((**elem).clone()),
                        );
                        self.current_block_data
                            .value_types
                            .insert(ptr, ptr_ty.clone());
                        src = ptr;
                        src_ty = ptr_ty;
                    }
                }

                SsaType::Pointer(_, inner) if matches!(inner.as_ref(), SsaType::Owned(o) if matches!(o.as_ref(), SsaType::Slice(_))) =>
                {
                    let SsaType::Owned(owned_inner) = inner.as_ref() else {
                        unreachable!()
                    };
                    let SsaType::Slice(elem) = owned_inner.as_ref() else {
                        unreachable!()
                    };
                    let ptr = self.current_block_data.fresh_value();
                    self.emit(Instruction::LoadField {
                        dest: ptr,
                        base: Operand::Value(src),
                        offset: 0,
                    });
                    let ptr_ty = SsaType::Pointer(
                        ir::ssa_ir::SsaPointerKind::UnsafeMut,
                        Box::new((**elem).clone()),
                    );
                    self.current_block_data
                        .value_types
                        .insert(ptr, ptr_ty.clone());
                    src = ptr;
                    src_ty = ptr_ty;
                }

                SsaType::Array(inner, _) => {
                    src_ty = SsaType::Pointer(
                        ir::ssa_ir::SsaPointerKind::UnsafeMut,
                        Box::new((**inner).clone()),
                    );
                }

                _ => {}
            }
        }

        let kind = cast_kind(&src_ty, &dst_ty, span);

        let dest = self.current_block_data.fresh_value();

        self.emit(Instruction::Cast {
            dest,
            value: Operand::Value(src),
            kind,
        });

        self.current_block_data.value_types.insert(dest, dst_ty);

        dest
    }

    pub(crate) fn lower_coerce_expr(
        &mut self,
        expr: &HirExpr<'a, 'bump>,
        kind: ir::hir::HirCoercionKind,
        target_type: &HirType<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        let target_ssa = lower_type_hir(target_type, self.enums, self.structs);
        match kind {
            ir::hir::HirCoercionKind::ToNullable => {
                if let SsaType::Nullable(inner) = &target_ssa {
                    let v = self.lower_expr_expected(expr, inner, span);
                    match self.value_type(v) {
                        Some(SsaType::Null | SsaType::Nullable(_)) => v,
                        _ => {
                            let w = self.wrap_into_nullable(v, inner, span);
                            // pointer-repr nullables come back as the same Value, still typed `&T`
                            if self.value_type(w) == Some(&target_ssa) {
                                w
                            } else {
                                let dest = self.new_value();
                                self.emit(Instruction::Cast {
                                    dest,
                                    value: Operand::Value(w),
                                    kind: CastKind::Bitcast,
                                });
                                self.current_block_data
                                    .value_types
                                    .insert(dest, target_ssa.clone());
                                dest
                            }
                        }
                    }
                } else {
                    self.lower_expr(expr, span)
                }
            }
            ir::hir::HirCoercionKind::UnsizeDyn => {
                let v = self.lower_expr(expr, span);
                self.coerce_to_interface(v, &target_ssa, span)
            }
            ir::hir::HirCoercionKind::Unsize => {
                let slice_elem = match &target_ssa {
                    SsaType::Slice(elem) => Some((**elem).clone()),
                    SsaType::Pointer(_, inner) => match inner.as_ref() {
                        SsaType::Slice(elem) => Some((**elem).clone()),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(elem_ty) = slice_elem {
                    let arr_val = self.lower_expr(expr, span);
                    let len_opt = match self.value_type(arr_val) {
                        Some(SsaType::Array(_, n)) => Some(*n),
                        Some(SsaType::Pointer(_, inner)) => match inner.as_ref() {
                            SsaType::Array(_, n) => Some(*n),
                            _ => None,
                        },
                        _ => None,
                    };
                    let Some(len) = len_opt else {
                        return arr_val;
                    };
                    let data_ptr = self.as_address_word(arr_val, span);
                    let data_ptr_ty =
                        SsaType::Pointer(SsaPointerKind::UnsafeMut, Box::new(elem_ty.clone()));
                    let casted_ptr = if self.value_type(data_ptr) == Some(&data_ptr_ty) {
                        data_ptr
                    } else {
                        let d = self.new_value();
                        let from = self
                            .value_type(data_ptr)
                            .cloned()
                            .unwrap_or_else(|| data_ptr_ty.clone());
                        self.emit(Instruction::Cast {
                            dest: d,
                            value: Operand::Value(data_ptr),
                            kind: cast_kind(&from, &data_ptr_ty, span),
                        });
                        self.current_block_data
                            .value_types
                            .insert(d, data_ptr_ty.clone());
                        d
                    };
                    let len_v = self.new_value();
                    self.emit(Instruction::Const {
                        dest: len_v,
                        ty: SsaType::Usize,
                        value: Operand::ConstInt(len as i64),
                    });
                    self.current_block_data
                        .value_types
                        .insert(len_v, SsaType::Usize);

                    let fat_ty = SsaType::Tuple(vec![data_ptr_ty, SsaType::Usize]);
                    let fat_ptr = self.new_value();
                    self.emit(Instruction::StackAlloc {
                        dest: fat_ptr,
                        ty: fat_ty,
                        count: 1,
                    });
                    self.current_block_data
                        .value_types
                        .insert(fat_ptr, target_ssa);
                    self.emit(Instruction::StoreField {
                        base: Operand::Value(fat_ptr),
                        offset: 0,
                        value: Operand::Value(casted_ptr),
                    });
                    self.emit(Instruction::StoreField {
                        base: Operand::Value(fat_ptr),
                        offset: 8,
                        value: Operand::Value(len_v),
                    });
                    fat_ptr
                } else {
                    let arr_val = self.lower_expr(expr, span);
                    let src_ty = self
                        .value_type(arr_val)
                        .cloned()
                        .unwrap_or_else(|| target_ssa.clone());
                    if src_ty == target_ssa {
                        return arr_val;
                    }
                    let dest = self.new_value();
                    self.emit(Instruction::Cast {
                        dest,
                        value: Operand::Value(arr_val),
                        kind: cast_kind(&src_ty, &target_ssa, span),
                    });
                    self.current_block_data.value_types.insert(dest, target_ssa);
                    dest
                }
            }
            ir::hir::HirCoercionKind::Downgrade => {
                let v = self.lower_expr(expr, span);
                let src_ty = self
                    .value_type(v)
                    .cloned()
                    .unwrap_or_else(|| target_ssa.clone());
                if src_ty == target_ssa {
                    return v;
                }
                let dest = self.new_value();
                self.emit(Instruction::Cast {
                    dest,
                    value: Operand::Value(v),
                    kind: cast_kind(&src_ty, &target_ssa, span),
                });
                self.current_block_data.value_types.insert(dest, target_ssa);
                dest
            }
            ir::hir::HirCoercionKind::AutoPtr => {
                let (addr, _) = self.lower_place_addr(expr, &span);
                let addr = self.as_address_word(addr, span);
                let src_ty = self
                    .value_type(addr)
                    .cloned()
                    .unwrap_or_else(|| target_ssa.clone());
                if src_ty == target_ssa {
                    return addr;
                }
                let dest = self.new_value();
                self.emit(Instruction::Cast {
                    dest,
                    value: Operand::Value(addr),
                    kind: cast_kind(&src_ty, &target_ssa, span),
                });
                self.current_block_data.value_types.insert(dest, target_ssa);
                dest
            }
            ir::hir::HirCoercionKind::NullableOwnedToRef => {
                let v = self.lower_expr(expr, span);
                if self.value_type(v) == Some(&target_ssa) {
                    return v;
                }
                let dest = self.new_value();
                self.emit(Instruction::Cast {
                    dest,
                    value: Operand::Value(v),
                    kind: ir::ssa_ir::CastKind::Bitcast,
                });
                self.current_block_data.value_types.insert(dest, target_ssa);
                dest
            }
            ir::hir::HirCoercionKind::NeverToAny => self.lower_expr(expr, span),
        }
    }

    pub(crate) fn lower_deref_expr(
        &mut self,
        expr: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        let ptr = match self.narrowed_field_value(expr) {
            Some(v) => v,
            None => self.lower_expr(expr, span),
        };

        let dest = self.current_block_data.fresh_value();

        self.emit(Instruction::Load {
            dest,
            ptr: Operand::Value(ptr),
        });

        let pointee_ty = match self.current_block_data.value_types[&ptr].clone() {
            SsaType::Pointer(_, inner) | SsaType::Owned(inner) => *inner,
            other => panic!("cannot dereference {:?} at {span}", other),
        };

        self.current_block_data.value_types.insert(dest, pointee_ty);

        dest
    }

    pub(crate) fn lower_index_expr(
        &mut self,
        object: &HirExpr<'a, 'bump>,
        index: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        if let HirExpr::Range {
            start,
            end,
            inclusive,
            span,
        } = index
        {
            return self.lower_slice_expr(object, start, end, *inclusive, *span);
        }

        let (addr_v, elem_ty) = self.lower_index_addr(object, index, span);
        let dest = self.current_block_data.fresh_value();
        self.emit(Instruction::Load {
            dest,
            ptr: Operand::Value(addr_v),
        });
        self.current_block_data.value_types.insert(dest, elem_ty);
        dest
    }

    pub(crate) fn lower_expr_assignment(
        &mut self,
        target: &HirExpr<'a, 'bump>,
        op: AssignmentOperator,
        value: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        if let HirExpr::Ident(name, span) = target {
            if self.is_static_name(name) {
                return self.lower_static_assign(target, *name, op, value, *span);
            }
        }

        if matches!(op, AssignmentOperator::Assign) {
            self.record_move_if_any(value);
        }
        let rhs = self.lower_expr(value, span);

        match target {
            HirExpr::Ident(name, span) => self.handle_ident(op, rhs, *name, *span),

            HirExpr::FieldAccess {
                object,
                field,
                span,
            }
            | HirExpr::Get {
                object,
                field,
                span,
            } => self.handle_field_access(op, rhs, object, *field, *span),

            HirExpr::Deref { expr, span } => {
                let ptr = self.lower_expr(expr, *span);
                if matches!(op, AssignmentOperator::Assign) {
                    self.drop_old_through_reference(ptr, expr, *span);
                }
                self.handle_deref_assign(ptr, rhs, op)
            }

            HirExpr::Index {
                object,
                index,
                span,
            } => {
                if let HirExpr::Range { span, .. } = index {
                    panic!("Cannot assign a range of elements in a slice/array at {span}.")
                }

                let idx_v = self.lower_expr(index, *span);
                let (base_ptr, elem_ty, slice_len) = self.lower_index_base_len(object, *span);
                if let Some(len_operand) = slice_len {
                    self.emit_bounds_check(Operand::Value(idx_v), len_operand, false);
                }

                let elem_size = ir::layout::sizeof_ssa(&elem_ty, TargetInfo { ptr_bytes: 8 })
                    .expect("[lower_index_addr] element type has no known size")
                    as i64;

                let size_v = self.current_block_data.fresh_value();
                self.emit(Instruction::Const {
                    dest: size_v,
                    ty: SsaType::I64,
                    value: Operand::ConstInt(elem_size),
                });
                self.current_block_data
                    .value_types
                    .insert(size_v, SsaType::I64);

                let offset_v = self.current_block_data.fresh_value();
                self.emit(Instruction::Binary {
                    dest: offset_v,
                    op: BinOp::Mul,
                    left: Operand::Value(idx_v),
                    right: Operand::Value(size_v),
                });
                self.current_block_data
                    .value_types
                    .insert(offset_v, SsaType::I64);

                let addr_v = self.current_block_data.fresh_value();
                self.emit(Instruction::Binary {
                    dest: addr_v,
                    op: BinOp::Add,
                    left: Operand::Value(base_ptr),
                    right: Operand::Value(offset_v),
                });
                self.current_block_data.value_types.insert(
                    addr_v,
                    SsaType::Pointer(
                        ir::ssa_ir::SsaPointerKind::UnsafeMut,
                        Box::new(elem_ty.clone()),
                    ),
                );

                let rhs_v = match op {
                    AssignmentOperator::Assign => {
                        let val = rhs;
                        let elem_drop_kind = self.drop_kind_for_ssa_type(&elem_ty, object);
                        if elem_drop_kind.is_droppable() {
                            let base_val = self.lower_expr(object, *span);
                            let base_ty =
                                self.current_block_data.value_types.get(&base_val).cloned();
                            let container =
                                base_ty.as_ref().and_then(Self::classify_indexed_container);

                            if let Some(container) = container {
                                let safe_to_drop = match (&container, index) {
                                    (IndexedContainer::Array(len), HirExpr::Number(n, _)) => {
                                        *n >= 0 && (*n as usize) < *len
                                    }
                                    (IndexedContainer::BorrowedSlice, _)
                                    | (IndexedContainer::OwnedSlice, _) => true,
                                    (IndexedContainer::Array(_), _) => false,
                                };

                                if safe_to_drop {
                                    let const_idx = match (object, index) {
                                        (HirExpr::Ident(root, _), HirExpr::Number(n, _)) => {
                                            Some((*root, *n))
                                        }
                                        _ => None,
                                    };
                                    let status = const_idx.map_or(Tri::Yes, |(r, n)| {
                                        self.drop_state.index_status(r, n)
                                    });
                                    match status {
                                        Tri::No => {}
                                        Tri::Yes => self.emit_indexed_element_drop(
                                            &elem_drop_kind,
                                            addr_v,
                                            *span,
                                        ),
                                        Tri::Maybe => {
                                            let (r, n) = const_idx.unwrap();
                                            let (flags, _) = self.array_flags[&r];
                                            self.emit_if_flag(flags, n as usize, |s| {
                                                s.emit_indexed_element_drop(
                                                    &elem_drop_kind,
                                                    addr_v,
                                                    *span,
                                                )
                                            });
                                        }
                                    }
                                    if let Some((r, n)) = const_idx {
                                        self.drop_state.mark_index_initialized(r, n);
                                        if let Some(&(flags, _)) = self.array_flags.get(&r) {
                                            self.store_const_u8(flags, n as usize, 1);
                                        }
                                    }
                                }
                            }
                        }
                        val
                    }
                    _ => {
                        // compound assignment: arr[i] += x  =>  load, binop, store
                        let cur = self.current_block_data.fresh_value();
                        self.emit(Instruction::Load {
                            dest: cur,
                            ptr: Operand::Value(addr_v),
                        });
                        self.current_block_data
                            .value_types
                            .insert(cur, elem_ty.clone());

                        let result = self.current_block_data.fresh_value();
                        self.emit(Instruction::Binary {
                            dest: result,
                            op: assign_op_to_bin_op(op),
                            left: Operand::Value(cur),
                            right: Operand::Value(rhs),
                        });
                        self.current_block_data
                            .value_types
                            .insert(result, elem_ty.clone());
                        result
                    }
                };

                self.emit(Instruction::Store {
                    ptr: Operand::Value(addr_v),
                    value: Operand::Value(rhs_v),
                });

                rhs_v
            }

            _ => unimplemented!("Assignment target {:?} not yet supported", target),
        }
    }

    fn load_through_pointer_field(&mut self, addr: Value, field_ty: &SsaType) -> Value {
        let is_ptr_word = match field_ty {
            SsaType::Pointer(_, _) => true,
            // `^T` is a single pointer word; owned slices are 3-word aggregates.
            SsaType::Owned(inner) => !matches!(inner.as_ref(), SsaType::Slice(_)),
            _ => false,
        };
        if !is_ptr_word {
            return addr; // inline aggregate: the slot address is the receiver
        }
        let dest = self.new_value();
        self.emit(Instruction::Load {
            dest,
            ptr: Operand::Value(addr),
        });
        self.current_block_data
            .value_types
            .insert(dest, field_ty.clone());
        dest
    }

    pub(crate) fn lower_expr_as_receiver_raw(
        &mut self,
        object: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        if let HirExpr::Deref { expr, .. } = object {
            let p = self.lower_expr(expr, span);
            return self.auto_unwrap_receiver(p, span);
        }

        if let HirExpr::Ident(name, _) = object {
            if let Some(&v) = self.var_map.get(name) {
                if matches!(
                    self.current_block_data.value_types.get(&v),
                    Some(SsaType::Pointer(_, _))
                ) {
                    return v;
                }
            }
        }
        if let HirExpr::This { .. } = object {
            let this_name = StrId::from_static("this");
            if let Some(&v) = self.var_map.get(&this_name) {
                if matches!(
                    self.current_block_data.value_types.get(&v),
                    Some(SsaType::Pointer(_, _))
                ) {
                    return v;
                }
            }
        }
        if let HirExpr::FieldAccess {
            object: base_obj,
            field,
            span,
        }
        | HirExpr::Get {
            object: base_obj,
            field,
            span,
        } = object
        {
            let (addr, field_ty) = self.lower_field_addr(base_obj, *field, span);
            let recv = self.load_through_pointer_field(addr, &field_ty);
            return self.auto_unwrap_receiver(recv, *span);
        }
        let v = self.lower_expr(object, span);
        self.auto_unwrap_receiver(v, span)
    }

    pub(crate) fn lower_expr_as_receiver(
        &mut self,
        object: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        let v = self.lower_expr_as_receiver_raw(object, span);
        self.canonicalize_receiver(v, span)
    }

    fn drop_old_through_reference(
        &mut self,
        ptr: Value,
        ptr_expr: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) {
        let pointee = match self.value_type(ptr).cloned() {
            Some(SsaType::Pointer(kind, inner)) => {
                if matches!(kind, SsaPointerKind::RefAlias | SsaPointerKind::RefMut) {
                    *inner
                } else {
                    return;
                }
            }
            _ => return,
        };
        if !matches!(pointee, SsaType::User(..)) {
            return;
        }
        let kind = self.drop_kind_for_ssa_type(&pointee, ptr_expr);
        if kind.is_droppable() {
            self.emit_indexed_element_drop(&kind, ptr, span);
        }
    }

    pub(crate) fn canonicalize_receiver(&mut self, v: Value, span: SourceSpan<'a>) -> Value {
        match self.value_type(v).cloned() {
            Some(SsaType::Owned(inner)) if !matches!(*inner, SsaType::Slice(_)) => {
                let ptr_ty = SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, inner);
                let dest = self.new_value();
                self.emit(Instruction::Cast {
                    dest,
                    value: Operand::Value(v),
                    kind: cast_kind(&ptr_ty, &ptr_ty, span),
                });
                self.current_block_data.value_types.insert(dest, ptr_ty);
                dest
            }
            _ => v,
        }
    }

    pub(crate) fn handle_deref_assign(
        &mut self,
        ptr: Value,
        rhs: Value,
        op: AssignmentOperator,
    ) -> Value {
        let value_to_store = match op {
            AssignmentOperator::Assign => rhs,

            _ => {
                let current = self.new_value();

                self.emit(Instruction::Load {
                    dest: current,
                    ptr: Operand::Value(ptr),
                });

                if let Some(SsaType::Pointer(_, inner)) =
                    self.current_block_data.value_types.get(&ptr).cloned()
                {
                    self.current_block_data.value_types.insert(current, *inner);
                }

                let dest = self.new_value();
                let bin_op = assign_op_to_bin_op(op);

                self.emit(Instruction::Binary {
                    dest,
                    op: bin_op,
                    left: Operand::Value(current),
                    right: Operand::Value(rhs),
                });

                let result_ty = self
                    .current_block_data
                    .value_types
                    .get(&current)
                    .cloned()
                    .or_else(|| self.current_block_data.value_types.get(&rhs).cloned())
                    .unwrap_or(SsaType::I64);

                self.current_block_data.value_types.insert(dest, result_ty);

                dest
            }
        };

        self.emit(Instruction::Store {
            ptr: Operand::Value(ptr),
            value: Operand::Value(value_to_store),
        });

        value_to_store
    }

    pub(crate) fn struct_field_ssa_type(&self, obj: Value, field: StrId) -> Option<SsaType> {
        let mut ty = self.value_type(obj)?;
        loop {
            match ty {
                SsaType::User(name, _, _) => {
                    return self
                        .structs
                        .get(name)?
                        .fields
                        .iter()
                        .find(|f| f.name == field)
                        .map(|f| lower_type_hir(&f.field_type, self.enums, self.structs));
                }
                SsaType::Pointer(_, i) | SsaType::Owned(i) => ty = i.as_ref(),
                _ => return None,
            }
        }
    }

    pub(crate) fn lower_init_operand(
        &mut self,
        expr: &HirExpr<'a, 'bump>,
        field_ty: &SsaType,
        span: SourceSpan<'a>,
    ) -> FieldInitVal {
        match expr {
            HirExpr::Null(_) => FieldInitVal::Null,
            HirExpr::Uninit { .. } => FieldInitVal::Uninit,
            other => FieldInitVal::Val(self.lower_expr_expected(other, field_ty, span)),
        }
    }

    pub(crate) fn store_init(
        &mut self,
        base: Value,
        offset: usize,
        field_ty: &SsaType,
        init: FieldInitVal,
        span: SourceSpan<'a>,
    ) {
        match init {
            FieldInitVal::Uninit => {}
            FieldInitVal::Null => self.store_null_field(base, offset, field_ty),
            FieldInitVal::Val(v) => self.store_field_value(base, offset, field_ty, v, span),
        }
    }

    fn as_address_word(&mut self, v: Value, span: SourceSpan<'a>) -> Value {
        match self.value_type(v).cloned() {
            Some(ty) if Self::is_aggregate_ssa_type(&ty) => {
                let ptr_ty = SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(ty));
                let dest = self.new_value();
                self.emit(Instruction::Cast {
                    dest,
                    value: Operand::Value(v),
                    kind: cast_kind(&ptr_ty, &ptr_ty, span),
                });
                self.current_block_data.value_types.insert(dest, ptr_ty);
                dest
            }
            _ => v,
        }
    }

    pub(crate) fn store_ref_field_value(
        &mut self,
        base: Value,
        offset: usize,
        addr: Value,
        span: SourceSpan<'a>,
    ) {
        let addr = self.as_address_word(addr, span);
        self.emit(Instruction::StoreField {
            base: Operand::Value(base),
            offset,
            value: Operand::Value(addr),
        });
    }

    pub(crate) fn store_field_value(
        &mut self,
        base: Value,
        offset: usize,
        field_ty: &SsaType,
        val: Value,
        span: SourceSpan<'a>,
    ) {
        if matches!(field_ty, SsaType::Pointer(_, _))
            && matches!(
                self.current_block_data.value_types.get(&val),
                Some(
                    SsaType::User(..)
                        | SsaType::Enum { .. }
                        | SsaType::Tuple(_)
                        | SsaType::Array(..)
                        | SsaType::Interface(..)
                )
            )
        {
            self.store_ref_field_value(base, offset, val, span);
            return;
        }
        if let SsaType::Nullable(inner) = field_ty {
            if field_ty.is_tagged_nullable() {
                let target = TargetInfo { ptr_bytes: 8 };
                match self.current_block_data.value_types.get(&val).cloned() {
                    Some(SsaType::Null) => self.store_const_u8(base, offset, 0),
                    Some(SsaType::Nullable(_)) => {
                        // already a tagged nullable (pointer to tag+payload): copy the whole slot
                        let size = ir::layout::sizeof_ssa(field_ty, target)
                            .expect("store_field_value: nullable has no known size");
                        let dst = self.field_addr(base, offset, field_ty);
                        let n = self.current_block_data.fresh_value();
                        self.emit(Instruction::Const {
                            dest: n,
                            ty: SsaType::Usize,
                            value: Operand::ConstInt(size as i64),
                        });
                        self.current_block_data
                            .value_types
                            .insert(n, SsaType::Usize);
                        self.emit_memcpy(dst, val, n);
                    }
                    _ => {
                        let payload_offset = offset
                            + ir::layout::nullable_payload_offset(inner, target)
                                .unwrap_or_else(|e| panic!("nullable payload offset: {:?}", e));
                        self.store_const_u8(base, offset, 1);
                        self.store_field_value(base, payload_offset, inner, val, span);
                    }
                }
            } else {
                // pointer-optimized: the bits are the pointer (or 0)
                let val = self.as_address_word(val, span);
                let val = self.retype_nullable_ptr_bits(val, field_ty, span);
                self.emit(Instruction::StoreField {
                    base: Operand::Value(base),
                    offset,
                    value: Operand::Value(val),
                });
            }
            return;
        }

        let words = match field_ty {
            SsaType::Slice(_) | SsaType::String => 2,
            SsaType::Owned(i) if matches!(i.as_ref(), SsaType::Slice(_)) => 3,
            _ => 0,
        };
        if words > 0 {
            for w in 0..words {
                let word = self.current_block_data.fresh_value();
                self.emit(Instruction::LoadField {
                    dest: word,
                    base: Operand::Value(val),
                    offset: w * 8,
                });
                let wty = if w == 0 {
                    SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(SsaType::I8))
                } else {
                    SsaType::Usize
                };
                self.current_block_data.value_types.insert(word, wty);
                self.emit(Instruction::StoreField {
                    base: Operand::Value(base),
                    offset: offset + w * 8,
                    value: Operand::Value(word),
                });
            }
            return;
        }

        if matches!(
            field_ty,
            SsaType::User(..)
                | SsaType::Enum { .. }
                | SsaType::Tuple(_)
                | SsaType::Array(..)
                | SsaType::Interface(..)
        ) {
            let size = ir::layout::sizeof_ssa(field_ty, TargetInfo { ptr_bytes: 8 })
                .expect("store_field_value: aggregate has no known size");
            if size == 0 {
                return; // ZST (Mallocator {}, capture-less closure env): nothing to store
            }
            let dst = self.field_addr(base, offset, field_ty);
            let n = self.current_block_data.fresh_value();
            self.emit(Instruction::Const {
                dest: n,
                ty: SsaType::Usize,
                value: Operand::ConstInt(size as i64),
            });
            self.current_block_data
                .value_types
                .insert(n, SsaType::Usize);
            self.emit_memcpy(dst, val, n);
            return;
        }

        self.emit(Instruction::StoreField {
            base: Operand::Value(base),
            offset,
            value: Operand::Value(val),
        });
    }

    pub(crate) fn classify_indexed_container(ty: &SsaType) -> Option<IndexedContainer> {
        match ty {
            SsaType::Array(_, len) => Some(IndexedContainer::Array(*len)),
            SsaType::Slice(_) => Some(IndexedContainer::BorrowedSlice),
            SsaType::Owned(inner) if matches!(inner.as_ref(), SsaType::Slice(_)) => {
                Some(IndexedContainer::OwnedSlice)
            }
            SsaType::Pointer(_, inner) => Self::classify_indexed_container(inner),
            _ => None,
        }
    }

    pub(crate) fn narrowed_field_value(&self, expr: &HirExpr<'a, 'bump>) -> Option<Value> {
        let (root, path) = self.static_field_path_mir(expr)?;
        if self.is_static_name(&root) {
            return None; // statics can change behind our back: always re-read memory
        }
        self.narrowed_fields.get(&(root, path)).copied()
    }

    pub(crate) fn param_types_of(&self, name: &StrId) -> Vec<SsaType> {
        self.funcs
            .get(name)
            .or_else(|| self.global_funcs.get(name))
            .map(|f| f.params.iter().map(|(_, t)| t.clone()).collect())
            .unwrap_or_default()
    }

    pub(crate) fn is_static_name(&self, name: &StrId) -> bool {
        !self.var_map.contains_key(name) && self.registry.statics.read().unwrap().contains_key(name)
    }

    pub(crate) fn lower_static_assign(
        &mut self,
        target: &HirExpr<'a, 'bump>,
        name: StrId,
        op: AssignmentOperator,
        value: &HirExpr<'a, 'bump>,
        span: SourceSpan<'a>,
    ) -> Value {
        let (addr, ty) = self.lower_static_addr(name).expect("static vanished");
        if !matches!(op, AssignmentOperator::Assign) {
            let rhs = self.lower_expr(value, span);
            return self.handle_deref_assign(addr, rhs, op); // load, binop, store
        }
        self.record_move_if_any(value);
        self.narrowed_fields.retain(|(root, _), _| *root != name);
        // Evaluate the new value BEFORE dropping the old one.
        let init = self.lower_init_operand(value, &ty, span);

        let flag_name = ir::registry::global_registry::static_flag_name(&self.context, name);
        if let Some((flag, _)) = self.lower_static_addr(flag_name) {
            let kind = self.drop_kind_for_ssa_type(&ty, target);
            if kind.is_droppable() {
                self.emit_if_flag(flag, 0, |s| s.emit_indexed_element_drop(&kind, addr, span));
            }
            let now_init = !matches!(init, FieldInitVal::Uninit);
            self.store_const_u8(flag, 0, if now_init { 1 } else { 0 });
        }

        let result = match &init {
            FieldInitVal::Val(v) => *v,
            _ => addr,
        };
        self.store_init(addr, 0, &ty, init, span); // Uninit => no store
        result
    }

    pub(super) fn expr_key(expr: &HirExpr<'_, '_>) -> usize {
        expr as *const _ as usize
    }

    /// `foo().a.b` -> returns the call node, with `out = [a, b]`.
    fn temp_place_path<'e>(
        object: &'e HirExpr<'a, 'bump>,
        field: StrId,
        out: &mut Vec<StrId>,
    ) -> Option<&'e HirExpr<'a, 'bump>> {
        match object {
            HirExpr::Call { .. } | HirExpr::InterfaceCall { .. } => {
                out.push(field);
                Some(object)
            }
            HirExpr::FieldAccess {
                object: o,
                field: f,
                ..
            }
            | HirExpr::Get {
                object: o,
                field: f,
                ..
            } => {
                let call = Self::temp_place_path(o, *f, out)?;
                out.push(field);
                Some(call)
            }
            _ => None,
        }
    }

    fn struct_of_ssa(ty: &SsaType) -> Option<StrId> {
        match ty {
            SsaType::User(n, _, _) => Some(*n),
            SsaType::Pointer(_, i) | SsaType::Owned(i) => Self::struct_of_ssa(i),
            _ => None,
        }
    }

    /// Type of the field reached by `path` starting at struct `root`.
    fn chain_final_type(&self, root: StrId, path: &[StrId]) -> Option<HirType<'a, 'bump>> {
        let mut name = root;
        let mut ty = None;
        for (i, f) in path.iter().enumerate() {
            let fld = self
                .structs
                .get(&name)?
                .fields
                .iter()
                .find(|x| x.name == *f)?;
            ty = Some(fld.field_type);
            if i + 1 < path.len() {
                name = fld.field_type.nominal_type_name()?;
            }
        }
        ty
    }

    /// Lowers the root call of `object.field` once and, if it owns a droppable value,
    /// adopts it as a hidden temp. Returns None if there is no root call, or an outer
    /// frame already handled it.
    pub(super) fn begin_temp_place(
        &mut self,
        object: &HirExpr<'a, 'bump>,
        field: StrId,
        for_move: bool,
        span: SourceSpan<'a>,
    ) -> Option<TempPlace> {
        let mut path = Vec::new();
        let call = Self::temp_place_path(object, field, &mut path)?;
        let key = Self::expr_key(call);
        if self.expr_overrides.contains_key(&key) {
            return None;
        }
        let v = self.lower_expr(call, span);
        self.expr_overrides.insert(key, v);

        let owned = self.owned_call_results.get(&v).copied();
        let root_struct = match owned {
            Some(CallOwn::Struct(n)) => Some(n),
            _ => self
                .current_block_data
                .value_types
                .get(&v)
                .and_then(Self::struct_of_ssa),
        };
        let adopt = match (owned, for_move) {
            (None, _) => false,
            (Some(_), false) => true,
            (Some(CallOwn::Struct(_)), true) => true,
            // by-value read through an owned pointer: only safe for plain scalars,
            // since an inline aggregate would be carried by address into freed memory
            (Some(CallOwn::Callee(_)), true) => root_struct
                .and_then(|r| self.chain_final_type(r, &path))
                .is_some_and(|t| Self::is_plain_scalar(&t)),
        };
        let tmp = if adopt {
            self.adopt_call_temp(call, v)
        } else {
            None
        };
        if let Some(t) = tmp {
            self.call_temps.insert(key, t);
        }
        Some(TempPlace {
            key,
            tmp,
            path,
            root_struct,
        })
    }

    /// Does a by-value read of this place move something droppable out of the temp?
    /// Unknown => assume yes (leak, don't double-free).
    pub(super) fn temp_field_moves_out(&self, tp: &TempPlace) -> bool {
        let Some(root) = tp.root_struct else {
            return true;
        };
        match self.chain_final_type(root, &tp.path) {
            Some(t) => !matches!(t.try_drop_kind_with(None), Some(DropKind::Undroppable)),
            None => true,
        }
    }

    pub(super) fn end_temp_place(&mut self, tp: TempPlace, moved_out: bool) {
        self.expr_overrides.remove(&tp.key);
        if moved_out {
            if let Some(tmp) = tp.tmp {
                // Only first-level fields are tracked. Moving `foo().a.b` marks `a` moved,
                // which leaks a's other fields instead of risking a double free.
                self.drop_state.mark_field_moved(tmp, tp.path[0]);
            }
        }
    }

    /// For `foo().a.consume()` where `consume` takes `this` by value.
    pub(super) fn mark_temp_place_moved(&mut self, place: &HirExpr<'a, 'bump>) {
        let (HirExpr::FieldAccess { object, field, .. } | HirExpr::Get { object, field, .. }) =
            place
        else {
            return;
        };
        let mut path = Vec::new();
        let Some(call) = Self::temp_place_path(object, *field, &mut path) else {
            return;
        };
        if let Some(&tmp) = self.call_temps.get(&Self::expr_key(call)) {
            self.drop_state.mark_field_moved(tmp, path[0]);
        }
    }
}
