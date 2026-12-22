use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::io;
use std::mem::discriminant;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use engraver_assembly_emit::cranelift::cranelift_backend::{CraneliftBackend, ObjectUnit};
use ir::ast::ExternModifier;
use ir::hir::StrId;
use ir::ir_hasher::HashMap;
use ir::registry::global_registry::StaticInit;
use ir::ssa_ir::{Function, Instruction, Module, Operand, SsaType};
use rayon::prelude::*;
use zetaruntime::string_pool::StringPool;
use zetaruntime::target::spec::Target;

const SHARED: &str = "shared";
const ARGS_INIT: &str = "_Z_zetaF4zeta3sys4args4init";

pub struct Objects {
    pub paths: Vec<PathBuf>,
    pub reused: usize,
    pub built: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn emit_objects(
    mir: &Module,
    owners: &HashMap<StrId, String>,
    obj_dir: &Path,
    seed: u64,
    pool: &Arc<StringPool>,
    optimize: bool,
    verbose: bool,
    target: &Target,
) -> io::Result<Objects> {
    let mut units: BTreeMap<&str, BTreeMap<&str, StrId>> = BTreeMap::new();
    units.entry(SHARED).or_default();
    for (name, func) in &mir.functions {
        if is_true_extern(func) {
            continue;
        }
        let stem = owners.get(name).map_or(SHARED, String::as_str);
        units.entry(stem).or_default().insert(name.as_str(), *name);
    }

    let units: Vec<(&str, BTreeMap<&str, StrId>)> = units.into_iter().collect();

    let planned: Vec<Planned> = units
        .par_iter()
        .map(|(stem, functions)| plan_unit(mir, stem, functions, obj_dir, seed, pool))
        .collect();

    let built: Vec<io::Result<bool>> = planned
        .par_iter()
        .map(|unit| {
            if unit.path.is_file() {
                return Ok(false);
            }
            let mut backend: CraneliftBackend =
                CraneliftBackend::new(pool.clone(), optimize, verbose, target).unwrap();
            backend.emit_partition(
                mir,
                &ObjectUnit {
                    functions: &unit.defined,
                    imports: &unit.imports,
                    vtables: &unit.vtables,
                    statics: &unit.statics,
                    define_statics: unit.defines_statics,
                },
            );
            if let Some(parent) = unit.path.parent() {
                fs::create_dir_all(parent)?;
            }

            let tmp = unit.path.with_extension("tmp");
            backend.finish_object(&tmp).map_err(io::Error::other)?;
            fs::rename(&tmp, &unit.path)?;
            Ok(true)
        })
        .collect();

    let mut out = Objects {
        paths: Vec::with_capacity(planned.len()),
        reused: 0,
        built: 0,
    };
    for (unit, built) in planned.into_iter().zip(built) {
        if built? {
            out.built += 1;
        } else {
            out.reused += 1;
        }
        out.paths.push(unit.path);
    }

    remove_stale(obj_dir, &out.paths.iter().map(PathBuf::as_path).collect())?;
    Ok(out)
}

struct Planned {
    path: PathBuf,
    defined: Vec<StrId>,
    imports: Vec<StrId>,
    vtables: Vec<StrId>,
    statics: Vec<StrId>,
    defines_statics: bool,
}

fn plan_unit(
    mir: &Module,
    stem: &str,
    functions: &BTreeMap<&str, StrId>,
    obj_dir: &Path,
    seed: u64,
    pool: &Arc<StringPool>,
) -> Planned {
    let defines_statics = stem == SHARED;
    let mut h = DefaultHasher::new();
    seed.hash(&mut h);

    let mut refs = Refs::default();
    for &name in functions.values() {
        let func = &mir.functions[&name];
        hash_signature(&mut h, func);
        hash_body(&mut h, func, &mut refs);
        if name.as_str() == "main" {
            refs.functions
                .insert(ARGS_INIT, StrId(pool.intern(ARGS_INIT)));
        }
    }

    let mut vtables = Vec::new();
    for (&text, &name) in &refs.globals {
        let Some(methods) = mir.vtables.get(&name) else {
            continue;
        };
        vtables.push(name);
        text.hash(&mut h);
        methods.len().hash(&mut h);
        for method in methods {
            method.as_str().hash(&mut h);
            refs.functions.insert(method.as_str(), *method);
        }
    }

    let mut imports = Vec::new();
    for (&text, &name) in &refs.functions {
        if functions.contains_key(text) {
            continue;
        }
        if let Some(func) = mir.functions.get(&name) {
            hash_signature(&mut h, func);
            imports.push(name);
        }
    }

    let mut statics = Vec::new();
    if defines_statics {
        hash_statics(&mut h, mir);
    } else {
        for (&text, &name) in &refs.statics {
            text.hash(&mut h);
            statics.push(name);
        }
    }

    Planned {
        path: obj_dir.join(format!("{stem}.{:016x}.o", h.finish())),
        defined: functions.values().copied().collect(),
        imports,
        vtables,
        statics,
        defines_statics,
    }
}

fn remove_stale(dir: &Path, keep: &HashSet<&Path>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            remove_stale(&path, keep)?;
        } else if path.extension().is_some_and(|x| x == "o" || x == "tmp")
            && !keep.contains(path.as_path())
        {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

#[derive(Default)]
struct Refs<'s> {
    functions: BTreeMap<&'s str, StrId>,
    globals: BTreeMap<&'s str, StrId>,
    statics: BTreeMap<&'s str, StrId>,
}

fn has_body(f: &Function) -> bool {
    !f.blocks.is_empty() && !(f.blocks.len() == 1 && f.blocks[0].instructions.is_empty())
}

fn is_extern_abi(f: &Function) -> bool {
    matches!(f.function_metadata.extern_modifier, ExternModifier::Abi(_))
}

fn is_true_extern(f: &Function) -> bool {
    is_extern_abi(f) && !has_body(f)
}

fn hash_signature(h: &mut DefaultHasher, f: &Function) {
    f.name.as_str().hash(h);
    is_extern_abi(f).hash(h);
    has_body(f).hash(h);
    f.params.len().hash(h);
    for (value, ty) in &f.params {
        value.hash(h);
        hash_type(h, ty);
    }
    hash_type(h, &f.ret_type);
}

fn hash_statics(h: &mut DefaultHasher, mir: &Module) {
    let sorted: BTreeMap<&str, _> = mir
        .statics
        .iter()
        .map(|(name, def)| (name.as_str(), def))
        .collect();
    for (name, def) in sorted {
        name.hash(h);
        hash_type(h, &def.ty);
        discriminant(&def.init).hash(h);
        match &def.init {
            StaticInit::Zero => {}
            StaticInit::Bytes(bytes) => bytes.hash(h),
            StaticInit::Relocated { bytes, relocs } => {
                bytes.hash(h);
                relocs.len().hash(h);
                for r in relocs {
                    r.offset.hash(h);
                    r.string.as_str().hash(h);
                }
            }
        }
    }
}

fn hash_types(h: &mut DefaultHasher, types: &[SsaType]) {
    types.len().hash(h);
    for t in types {
        hash_type(h, t);
    }
}

fn hash_type(h: &mut DefaultHasher, ty: &SsaType) {
    use SsaType as T;
    discriminant(ty).hash(h);
    match ty {
        T::I8 | T::U8 | T::I16 | T::U16 | T::I32 | T::U32 | T::I64 | T::U64 | T::I128 => {}
        T::U128 | T::F32 | T::F64 | T::Isize | T::Usize | T::Null => {}
        T::Bool | T::String | T::Void | T::Dyn | T::Char => {}
        T::User(name, unmangled, fields) => {
            name.as_str().hash(h);
            unmangled.as_str().hash(h);
            hash_types(h, fields);
        }
        T::Interface(name, unmangled) => {
            name.as_str().hash(h);
            unmangled.as_str().hash(h);
        }
        T::Enum {
            name,
            unmangled_name,
            variants,
        } => {
            name.as_str().hash(h);
            unmangled_name.as_str().hash(h);
            variants.len().hash(h);
            for v in variants {
                hash_types(h, v);
            }
        }
        T::Tuple(items) => hash_types(h, items),
        T::Pointer(kind, inner) => {
            discriminant(kind).hash(h);
            hash_type(h, inner);
        }
        T::Owned(inner) | T::Slice(inner) | T::Nullable(inner) => hash_type(h, inner),
        T::Array(inner, len) => {
            len.hash(h);
            hash_type(h, inner);
        }
        T::FuncPointer {
            params,
            return_type,
        } => {
            hash_types(h, params);
            hash_type(h, return_type);
        }
    }
}

fn hash_operand<'s>(h: &mut DefaultHasher, op: &'s Operand, refs: &mut Refs<'s>) {
    discriminant(op).hash(h);
    match op {
        Operand::Value(v) => v.hash(h),
        Operand::ConstInt(i) => i.hash(h),
        Operand::ConstFloat(f) => f.to_bits().hash(h),
        Operand::ConstBool(b) => b.hash(h),
        Operand::ConstString(s) => s.as_str().hash(h),
        Operand::FunctionRef(s) => {
            s.as_str().hash(h);
            refs.functions.insert(s.as_str(), *s);
        }
        Operand::GlobalRef(s) => {
            s.as_str().hash(h);
            refs.globals.insert(s.as_str(), *s);
        }
    }
}

fn hash_operands<'s>(h: &mut DefaultHasher, ops: &'s [Operand], refs: &mut Refs<'s>) {
    ops.len().hash(h);
    for op in ops {
        hash_operand(h, op, refs);
    }
}

fn hash_body<'s>(h: &mut DefaultHasher, f: &'s Function, refs: &mut Refs<'s>) {
    f.entry.hash(h);
    let mut types: Vec<_> = f.value_types.iter().collect();
    types.sort_by_key(|(v, _)| v.0);
    for (value, ty) in types {
        value.hash(h);
        hash_type(h, ty);
    }
    f.blocks.len().hash(h);
    for block in &f.blocks {
        block.id.hash(h);
        block.instructions.len().hash(h);
        for inst in &block.instructions {
            hash_instruction(h, inst, refs);
        }
    }
}

fn hash_instruction<'s>(h: &mut DefaultHasher, inst: &'s Instruction, refs: &mut Refs<'s>) {
    use Instruction as I;
    discriminant(inst).hash(h);
    match inst {
        I::Intrinsic {
            dest,
            op,
            query_ty,
            args,
        } => {
            dest.hash(h);
            op.hash(h);
            query_ty.is_some().hash(h);
            if let Some(t) = query_ty {
                hash_type(h, t);
            }
            hash_operands(h, args, refs);
        }
        I::Binary {
            dest,
            op,
            left,
            right,
        } => {
            dest.hash(h);
            discriminant(op).hash(h);
            hash_operand(h, left, refs);
            hash_operand(h, right, refs);
        }
        I::Cast { dest, value, kind } => {
            dest.hash(h);
            discriminant(kind).hash(h);
            hash_operand(h, value, refs);
        }
        I::Undef { dest, ty } => {
            dest.hash(h);
            hash_type(h, ty);
        }
        I::Unary { dest, op, operand } => {
            dest.hash(h);
            discriminant(op).hash(h);
            hash_operand(h, operand, refs);
        }
        I::Phi { dest, incoming } => {
            dest.hash(h);
            incoming.len().hash(h);
            for (block, value) in incoming {
                block.hash(h);
                value.hash(h);
            }
        }
        I::Call { dest, func, args } => {
            dest.hash(h);
            hash_operand(h, func, refs);
            hash_operands(h, args, refs);
        }
        I::InterfaceDispatch {
            dest,
            object,
            method_slot,
            args,
        } => {
            dest.hash(h);
            object.hash(h);
            method_slot.hash(h);
            hash_operands(h, args, refs);
        }
        I::UpcastToInterface {
            dest,
            object,
            interface_id,
        } => {
            dest.hash(h);
            object.hash(h);
            interface_id.hash(h);
        }
        I::StackAlloc { dest, ty, count } => {
            dest.hash(h);
            count.hash(h);
            hash_type(h, ty);
        }
        I::StoreField {
            base,
            offset,
            value,
        } => {
            offset.hash(h);
            hash_operand(h, base, refs);
            hash_operand(h, value, refs);
        }
        I::LoadField { dest, base, offset } | I::FieldAddr { dest, base, offset } => {
            dest.hash(h);
            offset.hash(h);
            hash_operand(h, base, refs);
        }
        I::Jump { target } => target.hash(h),
        I::Branch {
            cond,
            then_bb,
            else_bb,
        } => {
            then_bb.hash(h);
            else_bb.hash(h);
            hash_operand(h, cond, refs);
        }
        I::Ret { value } => {
            value.is_some().hash(h);
            if let Some(v) = value {
                hash_operand(h, v, refs);
            }
        }
        I::Const { dest, ty, value } => {
            dest.hash(h);
            hash_type(h, ty);
            hash_operand(h, value, refs);
        }
        I::AddressOf { dest, source } => {
            dest.hash(h);
            source.hash(h);
        }
        I::Load { dest, ptr } => {
            dest.hash(h);
            hash_operand(h, ptr, refs);
        }
        I::Store { ptr, value } => {
            hash_operand(h, ptr, refs);
            hash_operand(h, value, refs);
        }
        I::GlobalAddr { dest, name } => {
            dest.hash(h);
            name.as_str().hash(h);
            refs.statics.insert(name.as_str(), *name);
        }
    }
}
