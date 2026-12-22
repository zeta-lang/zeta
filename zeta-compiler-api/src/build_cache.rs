use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use rayon::iter::{IntoParallelIterator, ParallelIterator};

const FILE_NAME: &str = ".zeta-cache";
const HEADER: &str = "zeta-cache 3";

pub type Digest<'f> = &'f (dyn Fn(&[u8]) -> u64 + Sync);

pub fn raw_digest(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

pub fn project_dir(source: &Path) -> PathBuf {
    let dir = if source.is_file() {
        non_empty_parent(source)
    } else {
        source.to_path_buf()
    };
    if dir.file_name().is_some_and(|n| n == "src") {
        non_empty_parent(&dir)
    } else {
        dir
    }
}

fn non_empty_parent(p: &Path) -> PathBuf {
    match p.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

#[derive(Clone, Copy, Hash)]
pub struct ContentHash {
    pub content_hash: u64,
    pub is_stdlib: bool,
}

/// A collection of every source file that could take part in a compilation.
pub struct Inputs {
    files: BTreeMap<String, ContentHash>,
    entry: String,
}

impl Inputs {
    pub fn scan(
        stdlib: &Path,
        source_dir: &Path,
        entry: &Path,
        digest: Digest<'_>,
    ) -> io::Result<Self> {
        let mut listed: BTreeMap<String, bool> = BTreeMap::new();

        // User first, so a file under both roots counts as stdlib
        list_dir(source_dir, false, &mut listed)?;
        list_dir(stdlib, true, &mut listed)?;

        let files: BTreeMap<String, ContentHash> = listed
            .into_iter()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(path, is_stdlib)| -> io::Result<_> {
                let bytes = fs::read(&path)?;
                Ok((
                    path,
                    ContentHash {
                        content_hash: digest(&bytes),
                        is_stdlib,
                    },
                ))
            })
            .collect::<io::Result<Vec<_>>>()?
            .into_iter()
            .collect();

        let entry = utf8(&fs::canonicalize(entry)?)?;
        Ok(Self { files, entry })
    }

    fn digest(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.files.hash(&mut h);
        h.finish()
    }
}

fn list_dir(dir: &Path, stdlib: bool, out: &mut BTreeMap<String, bool>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            list_dir(&path, stdlib, out)?;
        } else if path.extension().is_some_and(|x| x == "zeta") {
            out.insert(utf8(&fs::canonicalize(&path)?)?, stdlib);
        }
    }
    Ok(())
}

fn utf8(p: &Path) -> io::Result<String> {
    match p.to_str() {
        Some(s) if !s.contains(['\n', '\r']) => Ok(s.to_owned()),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("cannot cache path {}", p.display()),
        )),
    }
}

#[derive(Clone, Copy)]
pub struct BuildFlags {
    pub optimize: bool,
    pub emit_obj: bool,
    pub reachable: bool,
}

/// A module the compiler loaded during a successful run.
pub struct CheckedModule {
    pub path: PathBuf,
    pub global: bool,
}

/// What an incremental `check` may skip.
#[derive(Debug, Default)]
pub struct CheckScope {
    /// Checked successfully last time and unchanged since.
    pub clean: HashSet<PathBuf>,
    pub global: HashSet<PathBuf>,
}

#[derive(Debug)]
pub enum CheckPlan {
    UpToDate,
    Incremental(CheckScope),
    Full,
}

#[derive(Clone, PartialEq, Eq)]
struct FileStamp {
    hash: u64,
    stdlib: bool,
    checked: bool,
    global: bool,
}

#[derive(Clone, PartialEq, Eq)]
struct BuildStamp {
    digest: u64,
    entry: String,
    optimize: bool,
    emit_obj: bool,
    output: String,
    output_len: u64,
    output_mtime: u128,
    reachable: bool,
}

#[derive(Default)]
struct State {
    check_entry: Option<String>,
    files: BTreeMap<String, FileStamp>,
    build: Option<BuildStamp>,
}

pub struct BuildCache {
    path: PathBuf,
    tool: u64,
    state: State,
}

impl BuildCache {
    pub fn open(dir: &Path) -> Self {
        Self::open_as(dir, tool_id())
    }

    fn open_as(dir: &Path, tool: u64) -> Self {
        let path = dir.join(FILE_NAME);
        let state = fs::read_to_string(&path)
            .ok()
            .and_then(|text| parse(&text, tool))
            .unwrap_or_default();
        Self { path, tool, state }
    }

    /// The previous output, if it is still exactly what this build would make.
    pub fn up_to_date_build(&self, inputs: &Inputs, flags: BuildFlags) -> Option<PathBuf> {
        let b = self.state.build.as_ref()?;
        let same = b.digest == inputs.digest()
            && b.entry == inputs.entry
            && b.optimize == flags.optimize
            && b.emit_obj == flags.emit_obj
            && (flags.reachable || !b.reachable);
        let output = PathBuf::from(&b.output);
        // Deleted or overwritten by something else (a failed link, say).
        let intact = stat(&output).is_ok_and(|s| s == (b.output_len, b.output_mtime));
        (same && intact).then_some(output)
    }

    pub fn plan_check(&self, inputs: &Inputs) -> CheckPlan {
        let old = &self.state.files;
        if old.is_empty() || !old.keys().eq(inputs.files.keys()) {
            return CheckPlan::Full;
        }

        let mut scope = CheckScope::default();
        let mut changed = false;
        for (path, stamp) in old {
            let ContentHash {
                content_hash,
                is_stdlib,
            } = inputs.files[path];
            let same = stamp.hash == content_hash && stamp.stdlib == is_stdlib;
            // Stdlib modules are auto-imported, so no import edge finds their users.
            if !same && (is_stdlib || stamp.stdlib || stamp.global) {
                return CheckPlan::Full;
            }
            changed |= !same;
            if same && stamp.checked {
                scope.clean.insert(PathBuf::from(path));
            }
            if stamp.checked && stamp.global {
                scope.global.insert(PathBuf::from(path));
            }
        }

        if !changed && self.state.check_entry.as_deref() == Some(&inputs.entry) {
            CheckPlan::UpToDate
        } else {
            CheckPlan::Incremental(scope)
        }
    }

    pub fn record_check(&mut self, inputs: &Inputs, modules: &[CheckedModule]) {
        let loaded: BTreeMap<&Path, bool> = modules
            .iter()
            .map(|m| (m.path.as_path(), m.global))
            .collect();
        self.state.files = inputs
            .files
            .iter()
            .map(|(path, content_hash)| {
                let module = loaded.get(Path::new(path));
                let stamp = FileStamp {
                    hash: content_hash.content_hash,
                    stdlib: content_hash.is_stdlib,
                    checked: module.is_some(),
                    global: module.copied().unwrap_or(false),
                };
                (path.clone(), stamp)
            })
            .collect();
        self.state.check_entry = Some(inputs.entry.clone());
    }

    pub fn record_build(
        &mut self,
        inputs: &Inputs,
        modules: &[CheckedModule],
        flags: BuildFlags,
        output: &Path,
    ) {
        if !flags.reachable {
            self.record_check(inputs, modules);
        }
        self.state.build = match (utf8(output), stat(output)) {
            (Ok(path), Ok((len, mtime))) => Some(BuildStamp {
                digest: inputs.digest(),
                entry: inputs.entry.clone(),
                optimize: flags.optimize,
                emit_obj: flags.emit_obj,
                output: path,
                output_len: len,
                output_mtime: mtime,
                reachable: flags.reachable,
            }),
            _ => None,
        };
    }

    pub fn save(&self) -> io::Result<()> {
        if let Some(dir) = self.path.parent() {
            fs::create_dir_all(dir)?;
        }
        let tmp = self
            .path
            .with_extension(format!("tmp{}", std::process::id()));
        fs::write(&tmp, render(&self.state, self.tool))?;
        fs::rename(&tmp, &self.path)
    }
}

pub(crate) fn tool_id() -> u64 {
    let mut h = DefaultHasher::new();
    env!("CARGO_PKG_VERSION").hash(&mut h);
    std::env::current_exe()
        .and_then(|p| stat(&p))
        .ok()
        .hash(&mut h);
    h.finish()
}

fn stat(p: &Path) -> io::Result<(u64, u128)> {
    let meta = fs::metadata(p)?;
    let mtime = meta
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    Ok((meta.len(), mtime))
}

fn render(state: &State, tool: u64) -> String {
    let mut out = format!("{HEADER}\ntool {tool}\n");
    if let Some(entry) = &state.check_entry {
        let _ = writeln!(out, "check-entry {entry}");
    }
    if let Some(b) = &state.build {
        let _ = writeln!(
            out,
            "build {} {} {} {} {} {}",
            b.digest,
            b.optimize as u8,
            b.emit_obj as u8,
            b.reachable as u8,
            b.output_len,
            b.output_mtime
        );
        let _ = writeln!(out, "build-entry {}", b.entry);
        let _ = writeln!(out, "build-output {}", b.output);
    }
    for (path, f) in &state.files {
        let _ = writeln!(
            out,
            "file {} {} {} {} {path}",
            f.hash, f.stdlib as u8, f.checked as u8, f.global as u8
        );
    }
    let _ = writeln!(out, "end");
    out
}

fn parse(text: &str, tool: u64) -> Option<State> {
    let mut lines = text.lines();
    if lines.next()? != HEADER || lines.next()?.strip_prefix("tool ")?.parse() != Ok(tool) {
        return None;
    }
    let mut state = State::default();
    let mut build: Option<BuildStamp> = None;
    for line in lines {
        if line == "end" {
            state.build = build.filter(|b| !b.output.is_empty());
            return Some(state);
        }
        let (tag, rest) = line.split_once(' ')?;
        match tag {
            "check-entry" => state.check_entry = Some(rest.to_owned()),
            "build" => {
                let mut f = rest.split(' ');
                build = Some(BuildStamp {
                    digest: f.next()?.parse().ok()?,
                    optimize: f.next()? == "1",
                    emit_obj: f.next()? == "1",
                    reachable: f.next()? == "1",
                    output_len: f.next()?.parse().ok()?,
                    output_mtime: f.next()?.parse().ok()?,
                    entry: String::new(),
                    output: String::new(),
                });
            }
            "build-entry" => build.as_mut()?.entry = rest.to_owned(),
            "build-output" => build.as_mut()?.output = rest.to_owned(),
            "file" => {
                let mut f = rest.splitn(5, ' ');
                let stamp = FileStamp {
                    hash: f.next()?.parse().ok()?,
                    stdlib: f.next()? == "1",
                    checked: f.next()? == "1",
                    global: f.next()? == "1",
                };
                state.files.insert(f.next()?.to_owned(), stamp);
            }
            _ => return None,
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use codex_dependency_graph::project_scanner::token_fingerprint;
    use zetaruntime::string_pool::StringPool;

    use super::*;

    struct Project {
        root: PathBuf,
    }

    impl Project {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir().join(format!("zc-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(root.join("my src")).unwrap();
            fs::create_dir_all(root.join("lib")).unwrap();
            let p = Self { root };
            p.write("my src/main.zeta", "main");
            p.write("my src/util.zeta", "util");
            p.write("lib/io.zeta", "io");
            p
        }

        fn write(&self, rel: &str, text: &str) {
            fs::write(self.root.join(rel), text).unwrap();
        }

        fn inputs(&self) -> Inputs {
            let src = self.root.join("my src");
            let lib = self.root.join("lib");
            let pool = Arc::new(StringPool::new().expect("string pool"));
            let digest = |bytes: &[u8]| match std::str::from_utf8(bytes) {
                Ok(text) => token_fingerprint(text, &pool),
                Err(_) => raw_digest(bytes),
            };
            Inputs::scan(&lib, &src, &src, &digest).unwrap()
        }

        fn cache(&self) -> BuildCache {
            BuildCache::open_as(&self.root.join("build"), 7)
        }

        fn modules(&self, global: &str) -> Vec<CheckedModule> {
            ["my src/main.zeta", "my src/util.zeta", "lib/io.zeta"]
                .iter()
                .map(|r| CheckedModule {
                    path: fs::canonicalize(self.root.join(r)).unwrap(),
                    global: *r == global,
                })
                .collect()
        }

        fn record(&self, modules: &[CheckedModule]) {
            let mut c = self.cache();
            c.record_check(&self.inputs(), modules);
            c.save().unwrap();
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn comments_and_blank_lines_do_not_invalidate() {
        let p = Project::new("tokens");
        p.record(&p.modules(""));

        p.write("my src/util.zeta", "// a note\n\n\nutil\n\n");
        assert!(matches!(
            p.cache().plan_check(&p.inputs()),
            CheckPlan::UpToDate
        ));

        p.write("my src/util.zeta", "util2");
        assert!(matches!(
            p.cache().plan_check(&p.inputs()),
            CheckPlan::Incremental(_)
        ));
    }

    #[test]
    fn check_plans() {
        let p = Project::new("plans");
        assert!(matches!(p.cache().plan_check(&p.inputs()), CheckPlan::Full));
        p.record(&p.modules(""));
        assert!(matches!(
            p.cache().plan_check(&p.inputs()),
            CheckPlan::UpToDate
        ));

        p.write("my src/util.zeta", "util2");
        let CheckPlan::Incremental(scope) = p.cache().plan_check(&p.inputs()) else {
            panic!("expected incremental");
        };
        assert_eq!(scope.clean.len(), 2);

        p.write("lib/io.zeta", "io2");
        assert!(matches!(p.cache().plan_check(&p.inputs()), CheckPlan::Full));
    }

    #[test]
    fn full_when_files_or_global_modules_change() {
        let p = Project::new("global");
        p.record(&p.modules("my src/util.zeta"));
        p.write("my src/util.zeta", "util2");
        assert!(matches!(p.cache().plan_check(&p.inputs()), CheckPlan::Full));

        p.record(&p.modules(""));
        p.write("my src/new.zeta", "new");
        assert!(matches!(p.cache().plan_check(&p.inputs()), CheckPlan::Full));
    }

    #[test]
    fn never_loaded_file_is_not_clean() {
        let p = Project::new("unloaded");
        let mut modules = p.modules("");
        modules.remove(1);
        p.record(&modules);
        p.write("my src/main.zeta", "main now imports util");
        let CheckPlan::Incremental(scope) = p.cache().plan_check(&p.inputs()) else {
            panic!("expected incremental");
        };
        assert_eq!(scope.clean.len(), 1);
    }

    #[test]
    fn build_reuse() {
        let p = Project::new("build");
        let flags = BuildFlags {
            optimize: false,
            emit_obj: false,
            reachable: false,
        };
        let out = p.root.join("program");
        p.write("program", "bin");
        let mut c = p.cache();
        c.record_build(&p.inputs(), &p.modules(""), flags, &out);
        c.save().unwrap();

        assert_eq!(
            p.cache().up_to_date_build(&p.inputs(), flags),
            Some(out.clone())
        );
        let opt = BuildFlags {
            optimize: true,
            ..flags
        };
        assert_eq!(p.cache().up_to_date_build(&p.inputs(), opt), None);
        assert_eq!(
            BuildCache::open_as(&p.root.join("build"), 8).up_to_date_build(&p.inputs(), flags),
            None
        );

        p.write("my src/util.zeta", "util2");
        p.record(&p.modules(""));
        assert_eq!(p.cache().up_to_date_build(&p.inputs(), flags), None);
        p.write("my src/util.zeta", "util");
        assert_eq!(
            p.cache().up_to_date_build(&p.inputs(), flags),
            Some(out.clone())
        );

        p.write("program", "damaged");
        assert_eq!(p.cache().up_to_date_build(&p.inputs(), flags), None);
    }

    #[test]
    fn truncated_cache_is_ignored() {
        let p = Project::new("trunc");
        p.record(&p.modules(""));
        let file = p.root.join("build").join(FILE_NAME);
        let text = fs::read_to_string(&file).unwrap();
        fs::write(&file, &text[..text.len() - 10]).unwrap();
        assert!(matches!(p.cache().plan_check(&p.inputs()), CheckPlan::Full));
    }
}
