//! Interface values and dynamic dispatch.
//!
//! An interface value is a 16-byte aggregate, `{ data, vtable }`. Like every
//! other aggregate it is represented by its address, so `dyn T` and `&dyn T`
//! are read the same way. It borrows the concrete value; it never owns it.
//!
//! A vtable is a list of function symbols, one per non-generic interface
//! method, in declaration order. There is one per (concrete type, interface),
//! recorded the first time that pair is upcast.

use ir::{
    hir::{HirExpr, StrId},
    span::SourceSpan,
    ssa_ir::{CastKind, Instruction, Operand, SsaPointerKind, SsaType, Value},
};
use smallvec::SmallVec;
use zetaruntime::intern_fmt;

use crate::midend::ir::mir_lowering::FunctionLowerer;

const VTABLE_OFFSET: usize = 8;
const SLOT_SIZE: usize = 8;

pub struct IfaceMethod {
    /// Mangled name of the method as declared on the interface.
    pub name: StrId,
    pub unmangled_name: StrId,
    /// Parameter types, not counting the receiver.
    pub params: Vec<SsaType>,
    pub ret: SsaType,
    /// Why this method can't be called through an interface value, if it can't.
    pub not_dispatchable: Option<&'static str>,
}

pub struct IfaceInfo {
    /// Index in this list == vtable slot.
    pub methods: Vec<IfaceMethod>,
}

impl<'f, 's, 'a, 'bump, 'r> FunctionLowerer<'f, 's, 'a, 'bump, 'r> {
    /// The interface named by `dyn T`, `&dyn T` and friends.
    pub(crate) fn interface_of(ty: &SsaType) -> Option<StrId> {
        match ty {
            SsaType::Interface(name, _) => Some(*name),
            SsaType::Pointer(_, inner) => Self::interface_of(inner),
            _ => None,
        }
    }

    /// If `expected` is an interface and `v` is a concrete value, wrap `v` into
    /// a `{ data, vtable }` pair. Otherwise `v` is returned unchanged.
    pub(crate) fn coerce_to_interface(
        &mut self,
        v: Value,
        expected: &SsaType,
        span: SourceSpan<'a>,
    ) -> Value {
        let Some(iface) = Self::interface_of(expected) else {
            return v;
        };
        let Some(have) = self.value_type(v).cloned() else {
            return v;
        };
        if Self::interface_of(&have).is_some() {
            return v;
        }

        let concrete_ty = match &have {
            SsaType::Pointer(_, inner) | SsaType::Owned(inner) => inner.as_ref(),
            other => other,
        };
        let concrete = self
            .resolve_receiver_target_key(concrete_ty)
            .unwrap_or_else(|| {
                panic!("cannot turn a value of type {have:?} into `{iface}` at {span}")
            });

        // Scalars live in SSA values; give them an address first.
        let data = self.coerce_receiver_to_param(
            v,
            Some(&SsaType::Pointer(
                SsaPointerKind::UnsafeMut,
                Box::new(SsaType::U8),
            )),
        );
        let data = self.as_raw_pointer(data);
        let vtable = self.vtable_address(concrete, iface, span);

        let fat = self.new_value();
        self.emit(Instruction::StackAlloc {
            dest: fat,
            ty: SsaType::Interface(iface, iface),
            count: 1,
        });
        self.current_block_data
            .value_types
            .insert(fat, expected.clone());
        self.emit(Instruction::StoreField {
            base: Operand::Value(fat),
            offset: 0,
            value: Operand::Value(data),
        });
        self.emit(Instruction::StoreField {
            base: Operand::Value(fat),
            offset: VTABLE_OFFSET,
            value: Operand::Value(vtable),
        });
        fat
    }

    /// Retype an address as `*u8`, so that `StoreField` stores the address
    /// itself instead of copying the aggregate behind it.
    fn as_raw_pointer(&mut self, v: Value) -> Value {
        let dest = self.new_value();
        self.emit(Instruction::Cast {
            dest,
            value: Operand::Value(v),
            kind: CastKind::Bitcast,
        });
        self.current_block_data.value_types.insert(
            dest,
            SsaType::Pointer(SsaPointerKind::UnsafeMut, Box::new(SsaType::U8)),
        );
        dest
    }

    fn vtable_address(&mut self, concrete: StrId, iface: StrId, span: SourceSpan<'a>) -> Value {
        let ifaces = self.ifaces;
        let info = ifaces
            .get(&iface)
            .unwrap_or_else(|| panic!("unknown interface `{iface}` at {span}"));

        let methods: Vec<StrId> = info
            .methods
            .iter()
            .map(|m| {
                self.lookup_method_mangled(concrete, m.unmangled_name)
                    .unwrap_or_else(|| {
                        panic!(
                            "`{concrete}` does not provide `{}` required by `{iface}` at {span}",
                            m.unmangled_name
                        )
                    })
            })
            .collect();

        let dest = self.new_value();
        let (ty, value) = if methods.is_empty() {
            // No data symbol is emitted for an empty vtable.
            (SsaType::Usize, Operand::ConstInt(0))
        } else {
            let symbol = StrId(intern_fmt!(
                self.context,
                "__zeta_vtable_{}_{}",
                concrete,
                iface
            ));
            self.vtables.insert(symbol, methods);
            (
                SsaType::Pointer(SsaPointerKind::UnsafeMut, Box::new(SsaType::U8)),
                Operand::GlobalRef(symbol),
            )
        };
        self.emit(Instruction::Const {
            dest,
            ty: ty.clone(),
            value,
        });
        self.current_block_data.value_types.insert(dest, ty);
        dest
    }

    fn load_word(&mut self, base: Value, offset: usize, ty: SsaType) -> Value {
        let dest = self.new_value();
        self.current_block_data.value_types.insert(dest, ty);
        self.emit(Instruction::LoadField {
            dest,
            base: Operand::Value(base),
            offset,
        });
        dest
    }

    /// `object.field(args)` where `object` holds an interface value: load the
    /// function pointer out of the vtable and call it like any other.
    pub(crate) fn emit_interface_call(
        &mut self,
        object: Value,
        iface: StrId,
        field: StrId,
        args: &[HirExpr<'a, 'bump>],
        span: SourceSpan<'a>,
    ) -> Value {
        let ifaces = self.ifaces;
        let info = ifaces
            .get(&iface)
            .unwrap_or_else(|| panic!("unknown interface `{iface}` at {span}"));
        let (slot, method) = info
            .methods
            .iter()
            .enumerate()
            .find(|(_, m)| m.unmangled_name == field || m.name == field)
            .unwrap_or_else(|| panic!("`{iface}` has no method `{field}` at {span}"));
        if let Some(reason) = method.not_dispatchable {
            panic!("`{iface}.{field}` can't be called on an interface value: {reason} at {span}");
        }

        let raw = SsaType::Pointer(SsaPointerKind::UnsafeMut, Box::new(SsaType::U8));
        let data = self.load_word(object, 0, raw.clone());
        let vtable = self.load_word(object, VTABLE_OFFSET, raw.clone());
        let fn_ty = SsaType::FuncPointer {
            params: std::iter::once(raw)
                .chain(method.params.iter().cloned())
                .collect(),
            return_type: Box::new(method.ret.clone()),
        };
        let func_ptr = self.load_word(vtable, slot * SLOT_SIZE, fn_ty);

        let mut operands: SmallVec<Operand, 8> = SmallVec::new();
        operands.push(Operand::Value(data));
        for op in self.lower_call_args(args, &method.params, 0, span) {
            operands.push(op);
        }

        let dest = self.new_value();
        self.emit(Instruction::Call {
            dest: Some(dest),
            func: Operand::Value(func_ptr),
            args: operands,
        });
        self.note_call_result(dest, &method.ret, method.name);
        self.current_block_data
            .value_types
            .insert(dest, method.ret.clone());
        dest
    }
}
