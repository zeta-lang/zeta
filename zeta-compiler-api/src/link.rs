use std::env;
use std::path::PathBuf;
use std::process::Command;

use zetaruntime::target::{spec::Target, toolchain::LinkerFlavor};

use crate::main_structs::CompilerError;

pub fn link<'a>(
    target: &Target,
    objects: &[&str],
    output: &str,
    link_libc: bool,
) -> Result<(), CompilerError<'a>> {
    let mut cmd = Command::new(&target.toolchain.linker);

    cmd.args(&target.toolchain.linker_args);

    match target.toolchain.linker_flavor {
        LinkerFlavor::Gnu | LinkerFlavor::Lld => {
            if target.toolchain.linker_flavor == LinkerFlavor::Lld {
                cmd.arg("-fuse-ld=lld");
            }

            cmd.args(objects);

            if let Some(runtime) = runtime_object(target) {
                cmd.arg(runtime);
            }

            cmd.arg("-o").arg(output);

            if !link_libc {
                cmd.arg("-nostdlib");
            }
        }

        LinkerFlavor::Msvc => {
            cmd.args(objects);

            if let Some(runtime) = runtime_object(target) {
                cmd.arg(runtime);
            }

            cmd.arg(format!("/OUT:{output}"));

            if !link_libc {
                cmd.arg("/NODEFAULTLIB");
            }
        }
    }

    let status = cmd.status().map_err(|_| CompilerError::LinkFailed)?;

    if !status.success() {
        return Err(CompilerError::LinkFailed);
    }

    Ok(())
}

fn runtime_object(target: &Target) -> Option<PathBuf> {
    // Explicit override.
    if let Some(path) = env::var_os("ZETA_RUNTIME") {
        return Some(PathBuf::from(path));
    }

    let root = zeta_data_dir()?;

    let filename = match target.toolchain.linker_flavor {
        LinkerFlavor::Msvc => "zeta_rt.obj",
        LinkerFlavor::Gnu | LinkerFlavor::Lld => "zeta_rt.o",
    };

    let runtime = root
        .join("runtimes")
        .join(target.triple_string())
        .join(filename);

    if runtime.is_file() {
        return Some(runtime);
    }

    // Backwards compatibility with the previous Linux installation layout.
    if target.triple == target_lexicon::Triple::host() {
        let legacy = root.join("zeta_rt.o");

        if legacy.is_file() {
            return Some(legacy);
        }
    }

    None
}

fn zeta_data_dir() -> Option<PathBuf> {
    if let Some(path) = env::var_os("ZETA_HOME") {
        return Some(PathBuf::from(path));
    }

    #[cfg(target_os = "windows")]
    {
        env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("Zeta"))
    }

    #[cfg(target_os = "macos")]
    {
        env::var_os("HOME").map(|p| {
            PathBuf::from(p)
                .join("Library")
                .join("Application Support")
                .join("Zeta")
        })
    }

    #[cfg(target_os = "linux")]
    {
        env::var_os("HOME").map(|p| PathBuf::from(p).join(".local").join("share").join("zeta"))
    }

    #[cfg(all(
        not(target_os = "windows"),
        not(target_os = "macos"),
        not(target_os = "linux")
    ))]
    {
        panic!("Unsupported OS for linking.")
    }
}
