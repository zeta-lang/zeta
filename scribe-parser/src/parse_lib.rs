#[test]
fn parse_all_lib_zeta_files() {
    use std::{path::Path, sync::Arc};

    use zetaruntime::{arena::GrowableAtomicBump, string_pool::StringPool, target::spec::Target};

    use crate::{
        parser::descent_parser::DescentParser,
        tokenizer::lexer::Lexer,
        when_eval::{CompileConfig, prescan::prescan_config},
    };

    fn collect_zeta_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_zeta_files(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("zeta") {
                out.push(p);
            }
        }
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lib_dir = manifest_dir.parent().unwrap().join("lib");
    let mut files = Vec::new();
    collect_zeta_files(&lib_dir, &mut files);
    assert!(!files.is_empty());

    let pool = Arc::new(StringPool::new().unwrap());
    let lexer = Lexer::new(pool.clone());

    let mut lexed = Vec::new();
    let mut decls = Vec::new();
    for path in &files {
        let src: &'static str = Box::leak(std::fs::read_to_string(path).unwrap().into_boxed_str());
        let file_name: &'static str =
            Box::leak(path.to_string_lossy().into_owned().into_boxed_str());
        let tokens = lexer.tokenize(src, file_name);
        decls.extend(
            prescan_config(&tokens).unwrap_or_else(|e| panic!("{}: {e:?}", path.display())),
        );
        lexed.push((path, tokens));
    }

    let target = Target::host().unwrap_or_else(|e| panic!("no host target: {e}"));
    let config = Arc::new(
        CompileConfig::build(&target, &pool, decls.iter(), &[])
            .unwrap_or_else(|e| panic!("invalid configuration: {e:?}")),
    );

    let mut failures = Vec::new();
    for (path, tokens) in lexed {
        let bump = Box::leak(Box::new(
            GrowableAtomicBump::with_capacity_and_aligned(4096, 8).unwrap(),
        ));
        let (_stmts, errors, _warnings) =
            DescentParser::parse(pool.clone(), bump, tokens, config.clone());
        if !errors.is_empty() {
            failures.push(format!("{}: {:?}", path.display(), errors));
        }
    }

    assert!(
        failures.is_empty(),
        "Parse errors in lib:\n{}",
        failures.join("\n")
    );
    println!(
        "Successfully parsed {} .zeta files under lib/ with 0 errors",
        files.len()
    );
}
