use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand};

use codex_dependency_graph::file_loader::choose_file_loader;
use codex_dependency_graph::project_scanner::token_fingerprint;
use mimalloc::MiMalloc;
use zeta_compiler_api::{Compiler, CompilerTimings, ReachableStatus};

use zeta_compiler_api::build_cache::{
    BuildCache, BuildFlags, CheckPlan, Inputs, project_dir, raw_digest,
};
use zeta_compiler_api::file_handling::compiler_lib_path;
use zeta_compiler_api::function_cache::FunctionCache;
use zetaruntime::arena::GrowableAtomicBump;
use zetaruntime::string_pool::StringPool;
use zetaruntime::target::registry::TargetRegistry;
use zetaruntime::target::spec::{Target, TargetError};

const AUTO_IMPORTED: &[&str] = &["prelude", "io", "env", "threads", "process"];

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Cli {
    #[arg(short, long, global = true)]
    verbose: bool,

    #[arg(long, global = true, default_value = "true")]
    link_libc: bool,

    #[arg(long, global = true)]
    lib: Option<PathBuf>,

    #[arg(long, global = true)]
    no_incremental: bool,

    #[command(subcommand)]
    command: Commands,

    /// Target triple, e.g. x86_64-unknown-linux-gnu.
    /// Defaults to the host target.
    #[arg(long, global = true)]
    target: Option<String>,

    #[arg(short = 'D', long = "define", global = true)]
    define: Vec<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Build Zeta source files
    Build {
        path: Option<PathBuf>,

        /// Defaults to `PROJECT_DIR/build`.
        #[arg(long)]
        out_dir: Option<PathBuf>,

        #[arg(short, long)]
        optimize: bool,

        #[arg(long)]
        emit_obj: bool,

        #[arg(long)]
        reachable: bool,
    },

    /// Run Zeta source files directly
    Run {
        path: Option<PathBuf>,

        #[arg(short, long)]
        optimize: bool,

        #[arg(last = true)]
        args: Vec<String>,

        #[arg(long)]
        reachable: bool,
    },

    /// Type check and borrow check without generating code
    Check {
        path: Option<PathBuf>,

        #[arg(long)]
        reachable: bool,
    },
}

fn main() -> ExitCode {
    let total_general = Instant::now();
    let cli = Cli::parse();

    match run(cli, total_general) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli, total_general: Instant) -> Result<ExitCode, String> {
    let verbose = cli.verbose;
    let lib_override = cli.lib;
    let incremental = !cli.no_incremental;
    let define = cli.define;

    match cli.command {
        Commands::Build {
            path,
            out_dir,
            optimize,
            emit_obj,
            reachable,
        } => {
            let target = resolve_target(cli.target.as_deref())?;

            let source_path = path.clone().unwrap_or_else(|| PathBuf::from("./src"));
            let out_dir = out_dir.unwrap_or_else(|| default_out_dir(&source_path));
            let out_dir = config_dir(out_dir, &target, &define);
            if verbose {
                println!("Building from: {}", source_path.display());
                println!("Output directory: {}", out_dir.display());
                println!("Optimization: {}", optimize);
            }
            run_compiler(
                path,
                &out_dir,
                optimize,
                verbose,
                emit_obj,
                cli.link_libc,
                &target,
                &define,
                lib_override,
                total_general,
                incremental,
                reachable,
            )?;
            Ok(ExitCode::SUCCESS)
        }

        Commands::Run {
            path,
            args,
            optimize,
            reachable,
        } => {
            let target = resolve_target(cli.target.as_deref())?;

            if target.triple != Target::host().map_err(|e| e.to_string())?.triple {
                return Err(format!(
                    "`run` cannot execute a cross-compiled target: {}",
                    target.triple
                ));
            }

            let source_path = path.clone().unwrap_or_else(|| PathBuf::from("./src"));
            let out_dir = config_dir(default_out_dir(&source_path), &target, &define);
            if verbose {
                println!("Running from: {}", source_path.display());
                if !args.is_empty() {
                    println!("Arguments: {:?}", args);
                }
            }

            let program_path = run_compiler(
                path,
                &out_dir,
                optimize,
                verbose,
                false,
                cli.link_libc,
                &target,
                &define,
                lib_override,
                total_general,
                incremental,
                reachable,
            )?;

            if verbose {
                println!("Executing: {}", program_path.display());
            }

            let status = Command::new(&program_path)
                .args(&args)
                .status()
                .map_err(|e| format!("failed to execute {}: {e}", program_path.display()))?;

            Ok(if status.success() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(
                    status
                        .code()
                        .and_then(|c| u8::try_from(c).ok())
                        .unwrap_or(1),
                )
            })
        }

        Commands::Check { path, reachable } => {
            let target = resolve_target(cli.target.as_deref())?;
            if verbose {
                let source_path = path.clone().unwrap_or_else(|| PathBuf::from("./src"));
                println!("Checking: {}", source_path.display());
            }
            check_compiler(
                path,
                &target,
                &define,
                lib_override,
                verbose,
                total_general,
                incremental,
                reachable,
            )?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn resolve_stdlib_path(lib_override: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(custom) = lib_override {
        Ok(custom)
    } else {
        compiler_lib_path().map_err(|e| e.to_string())
    }
}

fn default_out_dir(source_path: &Path) -> PathBuf {
    project_dir(source_path).join("build")
}

/// One directory per target and define set, so no cache crosses configurations.
fn config_dir(base: PathBuf, target: &Target, defines: &[String]) -> PathBuf {
    let mut sorted = defines.to_vec();
    sorted.sort();
    let mut h = DefaultHasher::new();
    sorted.hash(&mut h);
    base.join(format!("{}-{:016x}", target.triple, h.finish()))
}

/// The directory whose `.zeta` files belong to the program.
fn source_dir_of(source_path: &Path) -> PathBuf {
    if !source_path.is_file() {
        return source_path.to_path_buf();
    }
    match source_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// No stage ran, so each reads zero; only the overall time is real.
fn cached_timings(total_general: Instant) -> CompilerTimings {
    let mut timings = CompilerTimings::default();
    timings.total_general = total_general.elapsed();
    timings
}

/// A broken cache must never fail a successful run.
fn save_cache(cache: &BuildCache) {
    if let Err(e) = cache.save() {
        eprintln!("warning: could not save the incremental cache: {e}");
    }
}

fn load_and_check<'a, 'bump>(
    compiler: &mut Compiler<'a, 'bump>,
    source_path: &Path,
    stdlib_path: &Path,
    target: &Target,
    define: &[String],
) -> Result<(), String>
where
    'bump: 'a,
    'a: 'bump,
{
    let file_loader = choose_file_loader();
    let source_dir = source_dir_of(source_path);
    compiler
        .prescan(&file_loader, &[stdlib_path, &source_dir], target, define)
        .map_err(|e| e.to_string())?;

    let only: ReachableStatus = match find_entry(source_path) {
        Some(entry) => {
            compiler.configure_units(stdlib_path, &source_dir);
            match compiler.reachable_files(
                choose_file_loader,
                &entry,
                &auto_import_seeds(stdlib_path),
            ) {
                Ok(_) => ReachableStatus::Reachable,
                Err(e) => {
                    eprintln!(
                        "warning: import scan from {} failed, compiling everything: {e}",
                        entry.display()
                    );
                    ReachableStatus::Unreachable
                }
            }
        }
        None => ReachableStatus::Unreachable,
    };

    let stdlib_diags = compiler
        .load_directory(&file_loader, stdlib_path, true, only)
        .map_err(|e| format!("could not load the standard library: {e}"))?;
    if stdlib_diags.has_errors() {
        stdlib_diags.report_all();
        return Err("the standard library has errors".into());
    }

    let user_diags = compiler
        .load_directory(&file_loader, &source_dir, false, only)
        .map_err(|e| e.to_string())?;
    if user_diags.has_errors() {
        user_diags.report_all();
        return Err("type checking failed".into());
    }

    Ok(())
}

/// [`load_and_check`], then writes out the function cache.
fn load_and_save<'a, 'bump>(
    compiler: &mut Compiler<'a, 'bump>,
    source_path: &Path,
    stdlib_path: &Path,
    target: &Target,
    define: &[String],
) -> Result<(), String>
where
    'bump: 'a,
    'a: 'bump,
{
    let result = load_and_check(compiler, source_path, stdlib_path, target, define);
    // Saved after a failed run too, so what did pass is not redone.
    if let Some(mut functions) = compiler.take_function_cache() {
        if result.is_ok() {
            functions.complete();
        }
        if let Err(e) = functions.save() {
            eprintln!("warning: could not save the function cache: {e}");
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn run_compiler(
    path: Option<PathBuf>,
    out_dir: &Path,
    optimize: bool,
    verbose: bool,
    emit_obj: bool,
    link_libc: bool,
    target: &Target,
    define: &[String],
    lib_override: Option<PathBuf>,
    total_general: Instant,
    incremental: bool,
    reachable: bool,
) -> Result<PathBuf, String> {
    let source_path = path.unwrap_or_else(|| PathBuf::from("./src"));
    let stdlib_path = resolve_stdlib_path(lib_override)?;

    let cloned_dir = out_dir.to_path_buf();
    let no_incremental_handle: Option<std::thread::JoinHandle<()>> = if !incremental {
        Some(std::thread::spawn(move || {
            let _ = std::fs::remove_dir_all(cloned_dir.join("obj"));
        }))
    } else {
        None
    };
    let flags = BuildFlags {
        optimize,
        emit_obj,
        reachable,
    };
    let mut cache = BuildCache::open(out_dir);

    let inputs = incremental
        .then(|| scan_inputs(&stdlib_path, &source_path))
        .flatten();

    if let Some(output) = inputs
        .as_ref()
        .and_then(|i| cache.up_to_date_build(i, flags))
    {
        if verbose {
            println!("Up to date: {}", output.display());
        }
        let timings = cached_timings(total_general);
        if emit_obj {
            timings.report();
        } else {
            timings.report_with_linking();
        }
        return Ok(output);
    }

    let bump = GrowableAtomicBump::new();
    let dep_graph = RefCell::new(Compiler::new_graph_db());

    let mut compiler = Compiler::new(&bump, &dep_graph)
        .map_err(|e| format!("failed to start the compiler: {e}"))?;

    // In its own directory, because `check` also keeps checker results, which this would drop.
    if incremental {
        compiler.set_analysis_cache(FunctionCache::open(&out_dir.join("analysis")));
    }
    compiler.set_reachable_only(reachable);
    load_and_save(&mut compiler, &source_path, &stdlib_path, target, define)?;
    // Overlaps with codegen and linking -- it only touches files this compiler owns.
    if let Some(no_incremental_handle) = no_incremental_handle {
        let _ = no_incremental_handle.join();
    };
    let gc = incremental.then(|| zeta_compiler_api::build_gc::spawn_current(out_dir.to_path_buf()));
    let output = compiler
        .emit(
            out_dir,
            optimize,
            verbose,
            emit_obj,
            target,
            link_libc,
            total_general,
        )
        .map_err(|e| e.to_string())?;

    if let Some(inputs) = &inputs {
        cache.record_build(inputs, &compiler.find_checked_modules(), flags, &output);
        save_cache(&cache);
    }
    if let Some(gc) = gc {
        let _ = gc.join();
    }
    Ok(output)
}

fn scan_inputs(stdlib_path: &Path, source_path: &Path) -> Option<Inputs> {
    let pool = Arc::new(StringPool::new().ok()?);
    let digest = |bytes: &[u8]| match std::str::from_utf8(bytes) {
        Ok(text) => token_fingerprint(text, &pool),
        Err(_) => raw_digest(bytes),
    };
    Inputs::scan(
        stdlib_path,
        &source_dir_of(source_path),
        source_path,
        &digest,
    )
    .ok()
}

fn check_compiler(
    path: Option<PathBuf>,
    target: &Target,
    define: &[String],
    lib_override: Option<PathBuf>,
    verbose: bool,
    total_general: Instant,
    incremental: bool,
    reachable: bool,
) -> Result<(), String> {
    let source_path = path.unwrap_or_else(|| PathBuf::from("./src"));
    let stdlib_path = resolve_stdlib_path(lib_override)?;
    let cache_dir = config_dir(default_out_dir(&source_path), target, define);
    let mut cache = BuildCache::open(&cache_dir);
    let inputs = incremental
        .then(|| scan_inputs(&stdlib_path, &source_path))
        .flatten();

    let unchanged = inputs
        .as_ref()
        .is_some_and(|i| matches!(cache.plan_check(i), CheckPlan::UpToDate));
    if unchanged {
        cached_timings(total_general).report_check();
        println!("No errors found.");
        return Ok(());
    }

    let bump = GrowableAtomicBump::new();
    let dep_graph = RefCell::new(Compiler::new_graph_db());

    let mut compiler = Compiler::new(&bump, &dep_graph)
        .map_err(|e| format!("failed to start the compiler: {e}"))?;

    if incremental {
        compiler.set_function_cache(FunctionCache::open(&cache_dir));
    }
    compiler.set_reachable_only(reachable);
    load_and_save(&mut compiler, &source_path, &stdlib_path, target, define)?;

    if let Some(inputs) = &inputs {
        cache.record_check(inputs, &compiler.find_checked_modules());
        save_cache(&cache);
    }
    if verbose {
        println!(
            "Functions reused from the cache: {}",
            compiler.get_reused_functions()
        );
    }

    compiler.timings.total_general += total_general.elapsed();
    compiler.report_check_timings();
    println!("No errors found.");
    Ok(())
}

fn find_entry(source: &Path) -> Option<PathBuf> {
    if source.is_file() {
        return Some(source.to_path_buf());
    }
    ["main.zeta", "input.zeta"]
        .iter()
        .map(|n| source.join(n))
        .find(|p| p.is_file())
}

fn collect_zeta(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_zeta(&p, out);
        } else if p.extension().is_some_and(|x| x == "zeta") {
            out.push(p);
        }
    }
}

fn auto_import_seeds(stdlib: &Path) -> Vec<PathBuf> {
    let mut seeds = Vec::new();
    for name in AUTO_IMPORTED {
        let file = stdlib.join("zeta").join(format!("{name}.zeta"));
        if file.is_file() {
            seeds.push(file);
        }
        collect_zeta(&stdlib.join("zeta").join(name), &mut seeds);
    }
    seeds
}

fn resolve_target(requested: Option<&str>) -> Result<Target, String> {
    let registry: TargetRegistry = TargetRegistry::builtins().map_err(|e| match e {
        TargetError::InvalidTriple(s) => s,
        TargetError::UnsupportedPointerWidth(s) => s,
        TargetError::DuplicateTarget(s) => s,
        TargetError::UnknownTarget(s) => s,
        TargetError::UnsupportedHostToolchain(s) => s,
    })?;

    match requested {
        Some(triple) => registry
            .get(triple)
            .ok()
            .cloned()
            .ok_or_else(|| format!("unsupported target: {triple}")),

        None => {
            let host =
                Target::host().map_err(|e| format!("could not determine host target: {e}"))?;

            registry
                .get(&host.triple.to_string())
                .ok()
                .cloned()
                .ok_or_else(|| format!("host target is not registered: {}", host.triple))
        }
    }
}
