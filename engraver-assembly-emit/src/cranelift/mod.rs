use cranelift::prelude::types;
use cranelift_codegen::ir::Type;
use ir::ssa_ir::SsaType;

pub mod cranelift_backend;
mod cranelift_intrinsics;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("unsupported target: {0}")]
    UnsupportedTarget(#[from] cranelift_codegen::isa::LookupError),

    #[error("failed to construct target ISA: {0}")]
    Isa(#[source] cranelift_codegen::CodegenError),

    #[error("failed to configure Cranelift settings: {0}")]
    Settings(#[from] cranelift_codegen::settings::SetError),

    #[error("failed to create object module: {0}")]
    ObjectBuilder(#[from] cranelift_module::ModuleError),
}

fn clif_type(ty: &SsaType) -> Type {
    match ty {
        SsaType::I8 => types::I8,
        SsaType::U8 => types::I8, // Cranelift uses i8 for both signed and unsigned
        SsaType::I16 => types::I16,
        SsaType::U16 => types::I16,
        SsaType::I32 => types::I32,
        SsaType::U32 => types::I32,
        SsaType::I64 => types::I64,
        SsaType::U64 => types::I64,
        SsaType::I128 => types::I128,
        SsaType::U128 => types::I128,
        SsaType::Isize => types::I64, // Assuming 64-bit
        SsaType::Usize => types::I64, // Assuming 64-bit
        SsaType::F32 => types::F32,
        SsaType::F64 => types::F64,
        SsaType::Bool => types::I8, // Using i8 for bool
        SsaType::String => clif_type(&SsaType::Pointer(
            ir::ssa_ir::SsaPointerKind::UnsafeMut,
            Box::new(SsaType::I8),
        )),
        SsaType::Void => unimplemented!(),
        SsaType::User(_, _, _) => types::I64, // User types passed by reference
        SsaType::Enum { .. } => types::I64,   // Tagged union, passed by reference
        SsaType::Tuple(_) => types::I64,      // Tuples passed by reference
        SsaType::Pointer(_, _) => types::I64, // Pointers are 64-bit
        SsaType::Dyn => types::I64,           // Interface object (fat pointer)
        SsaType::Slice(_) => types::I64,      // Slice (fat pointer)
        SsaType::Null => types::I64,
        SsaType::Char => types::I32,
        SsaType::Interface(..) => types::I64,
        SsaType::Nullable(_ssa_type) => types::I64, // pointer
        SsaType::Array(_, _) => types::I64,         // pointer
        SsaType::Owned(_) => types::I64,            // Pointers are 64-bit
        SsaType::FuncPointer { .. } => types::I64,
    }
}
