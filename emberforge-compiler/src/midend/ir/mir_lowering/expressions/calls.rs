use ir::{
    hir::{HirExpr, StrId},
    ir_conversion::lower_type_hir,
    span::SourceSpan,
    ssa_ir::{Instruction, Operand, SsaType, Value},
};
use smallvec::SmallVec;

use crate::midend::ir::mir_lowering::FunctionLowerer;

impl<'f, 's, 'a, 'bump, 'r> FunctionLowerer<'f, 's, 'a, 'bump, 'r> {
    pub(crate) fn lower_call_args(
        &mut self,
        args: &[HirExpr<'a, 'bump>],
        param_types: &[SsaType],
        param_offset: usize,
        span: SourceSpan<'a>,
    ) -> SmallVec<Operand, 8> {
        let mut ops: SmallVec<Operand, 8> = SmallVec::new();
        for (i, a) in args.iter().enumerate() {
            let pty = param_types.get(i + param_offset).cloned();
            if pty.as_ref().is_some_and(|t| Self::is_move_by_value(t)) {
                self.record_arg_move(a);
            }
            let v = match &pty {
                Some(t) => self.lower_arg_expected(a, t, span),
                None => self.lower_expr(a, span),
            };
            if matches!(pty, Some(SsaType::Pointer(..))) {
                self.adopt_call_temp(a, v);
            }
            ops.push(Operand::Value(v));
        }
        ops
    }

    pub(crate) fn lower_arg_expected(
        &mut self,
        arg: &HirExpr<'a, 'bump>,
        param_ty: &SsaType,
        span: SourceSpan<'a>,
    ) -> Value {
        self.lower_expr_expected(arg, param_ty, span)
    }

    pub(crate) fn lower_call_expr(
        &mut self,
        callee: &HirExpr<'a, 'bump>,
        args: &[HirExpr<'a, 'bump>],
        span: SourceSpan<'a>,
    ) -> Value {
        if let Some(mangled) = self.try_flatten_module_path(callee) {
            let param_types = self.param_types_of(&mangled);
            let arg_ops = self.lower_call_args(args, &param_types, 0, span);

            let dest = self.current_block_data.fresh_value();
            self.emit(Instruction::Call {
                dest: Some(dest),
                func: Operand::FunctionRef(mangled),
                args: arg_ops,
            });

            let func = self
                .funcs
                .get(&mangled)
                .or_else(|| self.global_funcs.get(&mangled));

            let ret_ty = func
                .map(|f| f.ret_type.clone())
                .unwrap_or_else(|| {
                    panic!(
                        "lower_call_expr: unknown non-extern function `{:?}`, not in funcs table or global_funcs at {span}",
                        mangled
                    )
                });
            self.note_call_result(dest, &ret_ty, mangled);
            self.current_block_data.value_types.insert(dest, ret_ty);
            return dest;
        }

        match callee {
            HirExpr::Ident(fname, ident_span) => {
                if let Some(&ptr_val) = self.var_map.get(fname) {
                    let ptr_ty = self.current_block_data.value_types.get(&ptr_val).cloned();

                    // Closure call: the local's type is a hoisted `__closure_env_N` struct,
                    // whose call fn is registered as its `__call` method.
                    let call_name = StrId::from_static("__call");
                    let is_closure = ptr_ty
                        .as_ref()
                        .and_then(|ty| match ty {
                            SsaType::User(name, _, _) => Some(*name),
                            other => self.resolve_receiver_target_key(other),
                        })
                        .and_then(|key| self.struct_mangled_map.get(&key))
                        .is_some_and(|m| m.contains_key(&call_name));
                    if is_closure {
                        return self.lower_method_call_expr(callee, call_name, args, ident_span);
                    }

                    let (param_types, ret_ty) = match ptr_ty.as_ref() {
                        Some(SsaType::FuncPointer {
                            params,
                            return_type,
                        }) => (params.clone(), (**return_type).clone()),
                        other => panic!(
                            "lower_call: `{}` is called but its value type isn't a function pointer: {:?}",
                            fname, other
                        ),
                    };

                    let arg_ops = self.lower_call_args(args, &param_types, 0, span);

                    let dest = self.current_block_data.fresh_value();
                    self.emit(Instruction::Call {
                        dest: Some(dest),
                        func: Operand::Value(ptr_val),
                        args: arg_ops,
                    });
                    self.current_block_data.value_types.insert(dest, ret_ty);
                    return dest;
                }

                let param_types = self.param_types_of(fname);
                let arg_ops = self.lower_call_args(args, &param_types, 0, span);

                let dest = self.current_block_data.fresh_value();
                self.emit(Instruction::Call {
                    dest: Some(dest),
                    func: Operand::FunctionRef(*fname),
                    args: arg_ops,
                });

                let ret_ty = self
                    .funcs
                    .get(fname)
                    .or_else(|| self.global_funcs.get(fname))
                    .map(|f| f.ret_type.clone())
                    .unwrap_or_else(|| {
                        panic!(
                            "lower_call: unknown function `{:?}`, not in funcs table",
                            fname
                        )
                    });
                self.current_block_data.value_types.insert(dest, ret_ty);
                dest
            }

            HirExpr::FieldAccess {
                object,
                field,
                span,
            }
            | HirExpr::Get {
                object,
                field,
                span,
            } => self.lower_method_call_expr(object, *field, args, span),

            HirExpr::ModuleAccess(acc) if acc.path.len() == 1 => {
                self.lower_static_call(acc.path[0], acc.member, args, span)
            }

            other => unimplemented!(
                "Non-identifier callee not yet supported in Call: {:?}",
                other
            ),
        }
    }

    pub(crate) fn lookup_method_mangled(&self, cls: StrId, method: StrId) -> Option<StrId> {
        if let Some(&m) = self
            .struct_mangled_map
            .get(&cls)
            .and_then(|mm| mm.get(&method))
        {
            return Some(m);
        }
        self.instantiated_struct_methods
            .read()
            .unwrap()
            .get(&cls)
            .and_then(|mm| mm.get(&method))
            .copied()
    }

    pub(crate) fn lower_method_call_expr(
        &mut self,
        object: &HirExpr<'a, 'bump>,
        field: StrId,
        args: &[HirExpr<'a, 'bump>],
        span: &SourceSpan<'a>,
    ) -> Value {
        if let HirExpr::Ident(scope_name, _) = object {
            if !self.var_map.contains_key(scope_name)
                && !self.is_static_name(scope_name)
                && !self.constants.contains_bare(self.module_idx, *scope_name)
            {
                let mangled_struct_name = self
                    .resolve_static_receiver_struct_name(*scope_name, field)
                    .or_else(|| self.primitive_type_key(*scope_name));

                let direct_name: Option<StrId> = mangled_struct_name
                    .and_then(|cls| self.struct_mangled_map.get(&cls))
                    .and_then(|mmap| mmap.get(&field))
                    .copied()
                    .or_else(|| self.resolve_module_access_callee(&[*scope_name], field));

                let Some(direct_name) = direct_name else {
                    panic!(
                        "lower_method_call (static): could not resolve `{}.{}` to a mangled \
                         function via struct_mangled_map. resolved struct key: {:?} at span {}",
                        scope_name, field, mangled_struct_name, span,
                    );
                };

                let param_types: Vec<SsaType> = self
                    .funcs
                    .get(&direct_name)
                    .map(|f| f.params.iter().map(|(_, ty)| ty.clone()).collect())
                    .unwrap_or_default();

                let operands = self.lower_call_args(args, &param_types, 0, *span);

                let dest: Value = self.current_block_data.fresh_value();
                self.emit(Instruction::Call {
                    dest: Some(dest),
                    func: Operand::FunctionRef(direct_name),
                    args: operands,
                });

                let ret_ty = self
                    .funcs
                    .get(&direct_name)
                    .or_else(|| self.global_funcs.get(&direct_name))
                    .map(|f| f.ret_type.clone())
                    .unwrap_or_else(|| {
                        unreachable!(
                            "lower_method_call (static): resolved `{}` via struct_mangled_map but \
                             it isn't in funcs or global_funcs; registry inconsistency",
                            direct_name
                        )
                    });
                self.current_block_data.value_types.insert(dest, ret_ty);
                return dest;
            }
        }

        let raw_recv = self.lower_expr_as_receiver_raw(object, *span);
        let obj_val = self.canonicalize_receiver(raw_recv, *span);
        let mut operands: SmallVec<Operand, 8> = SmallVec::new();

        let maybe_cls_name_ssa: Option<SsaType> =
            self.current_block_data.value_types.get(&obj_val).cloned();

        if let Some(prim) = self.slice_primitive_of(field) {
            if maybe_cls_name_ssa
                .as_ref()
                .and_then(Self::classify_indexed_container)
                .is_some()
            {
                let r = self.lower_slice_primitive(prim, object, obj_val, args, *span);
                self.adopt_call_temp(object, raw_recv);
                return r;
            }
        }

        if let Some(iface) = maybe_cls_name_ssa.as_ref().and_then(Self::interface_of) {
            self.adopt_call_temp(object, raw_recv);
            return self.emit_interface_call(obj_val, iface, field, args, *span);
        }

        let cls_name_id: Option<StrId> = maybe_cls_name_ssa
            .as_ref()
            .and_then(|ty| self.resolve_receiver_target_key(ty));

        if let Some(cls_name) = cls_name_id {
            let field_ty: Option<SsaType> = self
                .structs
                .get(&cls_name)
                .and_then(|s| s.fields.iter().find(|f| f.name == field))
                .map(|f| lower_type_hir(&f.field_type, self.enums, self.structs));

            if let Some(field_ssa_ty) = field_ty {
                match &field_ssa_ty {
                    SsaType::FuncPointer {
                        params,
                        return_type,
                    } => {
                        let field_val = self.field_access_from_value(obj_val, field, *span);
                        let operands: SmallVec<Operand, 8> =
                            self.lower_call_args(args, params, 0, *span);
                        let dest = self.current_block_data.fresh_value();
                        self.emit(Instruction::Call {
                            dest: Some(dest),
                            func: Operand::Value(field_val),
                            args: operands,
                        });
                        self.current_block_data
                            .value_types
                            .insert(dest, (**return_type).clone());
                        return dest;
                    }
                    other => {
                        // A generic field monomorphized to a closure environment is
                        // called the same way a closure-typed local is: dispatch to
                        // its registered `__call` method.
                        let call_name = StrId::from_static("__call");
                        let env_cls = self.resolve_receiver_target_key(other);
                        let is_closure_env = env_cls
                            .and_then(|key| self.struct_mangled_map.get(&key))
                            .is_some_and(|m| m.contains_key(&call_name));
                        if is_closure_env {
                            let field_val = self.field_access_from_value(obj_val, field, *span);
                            let param_types: Vec<SsaType> = cls_name_id
                                .and_then(|cls| self.lookup_method_mangled(cls, field))
                                .and_then(|mangled| self.funcs.get(&mangled))
                                .map(|f| f.params.iter().map(|(_, ty)| ty.clone()).collect())
                                .unwrap_or_default();
                            let mut operands: SmallVec<Operand, 8> = SmallVec::new();
                            operands.push(Operand::Value(field_val));
                            operands.extend(self.lower_call_args(args, &param_types, 0, *span));
                            if let Some(value) =
                                self.emit_call_expr(call_name, field_val, &mut operands, env_cls)
                            {
                                return value;
                            }
                        }
                    }
                }
            }
        }

        let param_types: Vec<SsaType> = cls_name_id
            .and_then(|cls| self.struct_mangled_map.get(&cls))
            .and_then(|mmap| mmap.get(&field))
            .and_then(|mangled| self.funcs.get(mangled))
            .map(|f| f.params.iter().map(|(_, ty)| ty.clone()).collect())
            .unwrap_or_default();

        if let Some(_) = cls_name_id {
            let receiver_is_moved = param_types
                .first()
                .map(|ty| matches!(ty, SsaType::User(_, _, _)))
                .unwrap_or(false);
            if receiver_is_moved {
                self.record_arg_move(object);
                self.mark_temp_place_moved(object);
            } else if !param_types.is_empty() {
                self.adopt_call_temp(object, raw_recv);
            }
        }

        let recv_arg = match (object, param_types.first()) {
            (HirExpr::Ident(n, _), Some(SsaType::Pointer(..))) if self.is_static_name(n) => {
                let (addr, ty) = self.lower_static_addr(*n).expect("static vanished");
                if Self::is_aggregate_ssa_type(&ty) {
                    obj_val
                } else {
                    addr // real address
                }
            }
            _ => obj_val,
        };
        operands.push(Operand::Value(recv_arg));
        operands.extend(self.lower_call_args(args, &param_types, 1, *span));

        if let Some(value) = self.emit_call_expr(field, obj_val, &mut operands, cls_name_id) {
            return value;
        }

        panic!(
            "[lower_method_call] no method `{}` on struct `{:?}` at span {}.",
            field, cls_name_id, span
        );
    }

    pub(crate) fn lower_static_call(
        &mut self,
        type_name: StrId,
        method: StrId,
        args: &[HirExpr<'a, 'bump>],
        span: SourceSpan<'a>,
    ) -> Value {
        let direct_name = self
            .resolve_static_receiver_struct_name(type_name, method)
            .and_then(|struct_key| {
                self.struct_mangled_map
                    .get(&struct_key)
                    .and_then(|mmap| mmap.get(&method))
                    .copied()
            })
            .or_else(|| {
                self.primitive_type_key(type_name).and_then(|struct_key| {
                    self.struct_mangled_map
                        .get(&struct_key)
                        .and_then(|mmap| mmap.get(&method))
                        .copied()
                })
            })
            .or_else(|| {
                let type_module_idx = self
                    .module_named_imports
                    .get(&self.module_idx)
                    .and_then(|named| named.get(&type_name))
                    .copied()
                    .unwrap_or(self.module_idx);

                let mangled = self.dep_graph.borrow().get_graph().mangle_type_name_id(
                    type_module_idx,
                    type_name,
                    &self.context,
                );

                self.struct_mangled_map
                    .get(&mangled)
                    .and_then(|mmap| mmap.get(&method))
                    .copied()
            })
            .or_else(|| {
                let instantiated = self.instantiated_struct_methods.read().unwrap();

                if let Some(mmap) = instantiated.get(&type_name) {
                    if let Some(&name) = mmap.get(&method) {
                        return Some(name);
                    }
                }

                instantiated.iter().find_map(|(key, mmap)| {
                    let matches_type = *key == type_name;

                    matches_type.then(|| mmap.get(&method).copied()).flatten()
                })
            })
            .unwrap_or_else(|| {
                panic!(
                    "[lower_static_call] could not resolve static method {}.{}",
                    type_name, method,
                )
            });

        let param_types: Vec<SsaType> = self
            .funcs
            .get(&direct_name)
            .map(|f| f.params.iter().map(|(_, ty)| ty.clone()).collect())
            .unwrap_or_default();

        let arg_ops = self.lower_call_args(args, &param_types, 0, span);

        let dest = self.current_block_data.fresh_value();

        self.emit(Instruction::Call {
            dest: Some(dest),
            func: Operand::FunctionRef(direct_name),
            args: arg_ops,
        });

        let ret_ty = self
            .funcs
            .get(&direct_name)
            .or_else(|| self.global_funcs.get(&direct_name))
            .map(|f| f.ret_type.clone())
            .unwrap_or_else(|| {
                println!(
                    "all funcs: {:?}",
                    self.funcs.iter().map(|f| f.0).collect::<Vec<_>>()
                );
                panic!(
                    "[lower_static_call] resolved `{}` but it isn't in funcs or global_funcs",
                    direct_name
                )
            });

        self.current_block_data.value_types.insert(dest, ret_ty);

        dest
    }

    pub(crate) fn emit_call_expr(
        &mut self,
        field: StrId,
        _obj_val: Value,
        operands: &mut SmallVec<Operand, 8>,
        maybe_cls_name: Option<StrId>,
    ) -> Option<Value> {
        let Some(cls_name) = maybe_cls_name else {
            return None;
        };

        let mangled_name = self.lookup_method_mangled(cls_name, field).or_else(|| {
            self.struct_mangled_map
                .get(&cls_name)
                .and_then(|mmap| mmap.iter().find_map(|(k, v)| (*k == field).then_some(*v)))
        });

        if let Some(mangled_name) = mangled_name {
            let actual_func_name = if self.funcs.contains_key(&mangled_name) {
                mangled_name
            } else {
                panic!(
                    "uh oh. failed with {mangled_name} \n\n{:?}",
                    self.funcs.keys()
                )
            };

            let dest = self.current_block_data.fresh_value();
            self.emit(Instruction::Call {
                dest: Some(dest),
                func: Operand::FunctionRef(actual_func_name),
                args: operands.clone(),
            });

            let ret_ty = self
                .funcs
                .get(&actual_func_name)
                .map(|f| f.ret_type.clone())
                .unwrap_or(SsaType::I64);
            self.note_call_result(dest, &ret_ty, actual_func_name);
            self.current_block_data.value_types.insert(dest, ret_ty);
            return Some(dest);
        }

        None
    }

    fn primitive_type_key(&self, name: StrId) -> Option<StrId> {
        const PRIMS: &[&str] = &[
            "i8", "i16", "i32", "i64", "i128", "u8", "u16", "u32", "u64", "u128", "usize", "isize",
            "f32", "f64", "bool", "char", "str",
        ];
        PRIMS.contains(&name.as_str()).then_some(name)
    }

    /// The callee takes `this` by pointer (`&this`, `*mut this`, ...) but the
    /// receiver lowered to a plain scalar SSA value (an rvalue such as a call
    /// result or literal, or a by-value local). Spill it to a stack slot and
    /// pass the slot's address instead of the value itself.
    pub(crate) fn coerce_receiver_to_param(
        &mut self,
        obj_val: Value,
        param0: Option<&SsaType>,
    ) -> Value {
        let Some(SsaType::Pointer(_, _)) = param0 else {
            return obj_val;
        };
        let Some(have) = self.current_block_data.value_types.get(&obj_val).cloned() else {
            return obj_val;
        };

        let is_scalar = have.is_integer() || have.is_float() || have == SsaType::Bool;
        if !is_scalar {
            return obj_val;
        }

        let slot = self.current_block_data.fresh_value();
        self.emit(Instruction::StackAlloc {
            dest: slot,
            ty: have.clone(),
            count: 1,
        });
        self.current_block_data.value_types.insert(
            slot,
            SsaType::Pointer(ir::ssa_ir::SsaPointerKind::UnsafeMut, Box::new(have)),
        );
        self.emit(Instruction::Store {
            ptr: Operand::Value(slot),
            value: Operand::Value(obj_val),
        });
        slot
    }
}
