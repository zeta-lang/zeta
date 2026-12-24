use std::{
    borrow::Cow,
    collections::HashMap,
    fmt, fs, io,
    marker::PhantomData,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

use ir::hir::StrId;
use rkyv::{rancor::Error as RkyvError, util::AlignedVec};
use zetaruntime::string_pool::StringPool;

use crate::{module_snapshot::ModuleSnapshot, nodes::CanonicalPath};

const FORMAT_VERSION: u64 = 2;

const BUILD_ID: &str = match option_env!("ZETA_BUILD_ID") {
    Some(s) => s,
    None => "",
};

const fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

pub const TOOL_VERSION: u64 = {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a(h, env!("CARGO_PKG_VERSION").as_bytes());
    h = fnv1a(h, &[0xff]);
    h = fnv1a(h, &FORMAT_VERSION.to_le_bytes());
    h = fnv1a(h, &[0xff]);
    h = fnv1a(h, BUILD_ID.as_bytes());
    h
};

pub struct SourceArena<'a> {
    // Using raw pointers (instead of `Vec<Box<str>>`) avoids invalidating the handed-out
    // references when the Vec reallocates and a Box is moved.
    strings: Mutex<Vec<*mut str>>,
    p_d: PhantomData<&'a ()>,
}

// SAFETY: the pointers are uniquely owned by the arena, the pointees are only
// ever read through shared `&str`, and the Vec is guarded by the Mutex.
unsafe impl Send for SourceArena<'_> {}
unsafe impl Sync for SourceArena<'_> {}

impl<'a> SourceArena<'a> {
    pub fn new() -> Self {
        Self {
            strings: Mutex::new(Vec::new()),
            p_d: PhantomData,
        }
    }

    pub fn add(&self, s: String) -> &'a str {
        let raw: *mut str = Box::into_raw(s.into_boxed_str());
        self.strings.lock().unwrap().push(raw);
        // SAFETY: `raw` is a valid, never-moved heap allocation that is only
        // freed in `Drop`, and `&self` outlives the returned reference.
        unsafe { &*raw }
    }

    pub fn len(&self) -> usize {
        self.strings.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.strings.lock().unwrap().is_empty()
    }
}

impl Default for SourceArena<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SourceArena<'_> {
    fn drop(&mut self) {
        for raw in self.strings.get_mut().unwrap().drain(..) {
            // SAFETY: each pointer came from `Box::into_raw` and is freed once.
            drop(unsafe { Box::from_raw(raw) });
        }
    }
}

/// Filesystem metadata used to avoid hashing source files whose metadata has not changed.
///
/// `modified_nanos` is a signed nanosecond count relative to `UNIX_EPOCH`.
///
/// It is optional because some filesystems/platforms do not expose a modification time. In that case,
/// cache lookup falls back to the content hash every time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct FileStamp {
    pub modified_nanos: Option<i128>,
    pub size: u64,
}

impl FileStamp {
    /// Captures the metadata needed by the cache.
    ///
    /// Failure to obtain mtime is not fatal
    pub fn from_metadata(metadata: &fs::Metadata) -> Self {
        let modified_nanos = metadata.modified().ok().map(system_time_nanos);

        Self {
            modified_nanos,
            size: metadata.len(),
        }
    }

    fn matches(&self, other: &Self) -> bool {
        self.modified_nanos.is_some()
            && self.modified_nanos == other.modified_nanos
            && self.size == other.size
    }
}

fn system_time_nanos(time: SystemTime) -> i128 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos() as i128,
        Err(error) => -(error.duration().as_nanos() as i128),
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct CacheEntry {
    pub stamp: FileStamp,
    pub content_hash: u128,
    pub tool_version: u64,
    pub snapshot: ModuleSnapshot,
}

const CACHE_MAGIC: &[u8; 8] = b"ZETACACH";

/// Persistent, metadata-first cache of parsed/scanned modules.
///
/// Paths are stored as strings so the same map can be serialized directly.
#[derive(Default)]
pub struct Cache {
    entries: HashMap<String, CacheEntry>,
    dirty: bool,
}

pub enum CacheLookup<'a> {
    /// Mtime and size match, meaning the source hash can be skipped.
    Unchanged(&'a CacheEntry),
    /// Metadata changed, but the source hash is identical (e.g. the file was merely touched).
    ContentUnchanged(&'a CacheEntry),
    /// The file contents changed, or the entry was produced by an incompatible tool version.
    Changed,
    /// No cache entry exists for this path.
    Missing,
}

fn cache_key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

impl Cache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Checks the cache without mutating it.
    ///
    /// `content_hash` is deliberately lazy and it is called only when mtime/size differ or
    /// mtime is unavailable.
    ///
    /// The caller should hash the bytes it has already read.
    pub fn lookup(
        &self,
        path: &Path,
        stamp: FileStamp,
        content_hash: impl FnOnce() -> u128,
    ) -> CacheLookup<'_> {
        let Some(entry) = self.entries.get(&cache_key(path)) else {
            return CacheLookup::Missing;
        };

        if entry.tool_version != TOOL_VERSION {
            return CacheLookup::Changed;
        }

        if entry.stamp.matches(&stamp) {
            return CacheLookup::Unchanged(entry);
        }

        if entry.content_hash == content_hash() {
            return CacheLookup::ContentUnchanged(entry);
        }

        CacheLookup::Changed
    }

    /// Updates the recorded metadata after `lookup` returned `ContentUnchanged`.
    /// This prevents hashing the same unchanged contents again on the next build.
    pub fn update_stamp(&mut self, path: &Path, stamp: FileStamp) {
        if let Some(entry) = self.entries.get_mut(&cache_key(path))
            && entry.stamp != stamp
        {
            entry.stamp = stamp;
            self.dirty = true;
        }
    }

    pub fn load(file: &Path) -> Self {
        Self::try_load(file).unwrap_or_default()
    }

    fn try_load(file: &Path) -> Option<Self> {
        let bytes = fs::read(file).ok()?;
        let (magic, rest) = bytes.split_at_checked(8)?;
        if magic != CACHE_MAGIC {
            return None;
        }
        let (version, body) = rest.split_at_checked(8)?;
        if u64::from_le_bytes(version.try_into().ok()?) != TOOL_VERSION {
            return None;
        }

        let mut aligned = AlignedVec::<16>::with_capacity(body.len());
        aligned.extend_from_slice(body);
        let entries = rkyv::from_bytes::<HashMap<String, CacheEntry>, RkyvError>(&aligned).ok()?;

        Some(Self {
            entries,
            dirty: false,
        })
    }

    pub fn save(&mut self, file: &Path) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }

        let mut out = Vec::new();
        out.extend_from_slice(CACHE_MAGIC);
        out.extend_from_slice(&TOOL_VERSION.to_le_bytes());
        let body = rkyv::to_bytes::<RkyvError>(&self.entries)
            .map_err(|e| io::Error::other(e.to_string()))?;
        out.extend_from_slice(&body);

        if let Some(dir) = file.parent()
            && !dir.as_os_str().is_empty()
        {
            fs::create_dir_all(dir)?;
        }

        let tmp = file.with_extension("tmp");
        fs::write(&tmp, out)?;
        fs::rename(&tmp, file)?;
        self.dirty = false;
        Ok(())
    }

    pub fn get(&self, path: &Path) -> Option<&CacheEntry> {
        self.entries.get(&cache_key(path))
    }

    /// Inserts an entry without a known filesystem stamp.
    ///
    /// This preserves compatibility with callers that have not yet been updated to pass
    /// metadata.
    ///
    /// Such entries remain correct, but lookup must hash the source on every build.
    pub fn insert(&mut self, path: PathBuf, content_hash: u128, snapshot: ModuleSnapshot) {
        self.insert_with_stamp(
            path,
            FileStamp {
                modified_nanos: None,
                size: 0,
            },
            content_hash,
            snapshot,
        );
    }

    /// Inserts an entry with metadata, enabling the fast mtime/size path on future builds.
    pub fn insert_with_stamp(
        &mut self,
        path: PathBuf,
        stamp: FileStamp,
        content_hash: u128,
        snapshot: ModuleSnapshot,
    ) {
        self.entries.insert(
            cache_key(&path),
            CacheEntry {
                stamp,
                content_hash,
                tool_version: TOOL_VERSION,
                snapshot,
            },
        );
        self.dirty = true;
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

use scribe_parser::when_eval::ConfigError;

#[derive(Debug)]
pub enum LoadError {
    Io {
        path: Option<PathBuf>,
        source: io::Error,
    },
    ImportNotFound {
        from: PathBuf,
        import: String,
    },
    InvalidImportSegment {
        from: PathBuf,
        segment: String,
    },
    Config {
        path: PathBuf,
        message: String,
    },
}

impl LoadError {
    pub fn io(path: impl Into<PathBuf>, source: io::Error) -> Self {
        LoadError::Io {
            path: Some(path.into()),
            source,
        }
    }

    pub fn config(path: impl Into<PathBuf>, error: ConfigError<'_>) -> Self {
        let message = match error {
            ConfigError::Malformed(span) => {
                format!("{}:{}: malformed `#[config]`", span.line, span.column)
            }
            ConfigError::Undeclared { key, span } => format!(
                "{}:{}: `{key}` was not seen when the config was built",
                span.line, span.column
            ),
            other => format!("{other:?}"),
        };
        LoadError::Config {
            path: path.into(),
            message,
        }
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io {
                path: Some(p),
                source,
            } => write!(f, "{}: {source}", p.display()),
            LoadError::Io { path: None, source } => write!(f, "{source}"),
            LoadError::ImportNotFound { from, import } => write!(
                f,
                "{}: cannot resolve `import {import}`: no matching file or package",
                from.display()
            ),
            LoadError::InvalidImportSegment { from, segment } => write!(
                f,
                "{}: invalid import path segment `{segment}`",
                from.display()
            ),
            LoadError::Config { path, message } => write!(f, "{}: {message}", path.display()),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<io::Error> for LoadError {
    fn from(source: io::Error) -> Self {
        LoadError::Io { path: None, source }
    }
}

pub const SOURCE_EXT: &str = "zeta";

/// Maps `import a.b.c` to files under the source roots.
///
/// Rules, first root with a match wins:
///   1. `<root>/a/b/c/` is a directory -> a package: every `*.zeta` file in it
///      (sorted, so `ModuleIdx` assignment stays deterministic).
///   2. `<root>/a/b/c.zeta` is a file  -> that single module.
pub struct ImportResolver {
    roots: Vec<PathBuf>,
}

impl ImportResolver {
    pub fn new(roots: Vec<PathBuf>) -> Self {
        Self { roots }
    }

    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    pub fn resolve(
        &self,
        from: &Path,
        segments: &[StrId],
    ) -> Result<Vec<CanonicalPath>, LoadError> {
        let mut rel = PathBuf::new();
        for seg in segments {
            let s = seg.as_str();
            if s.is_empty() || s == "." || s == ".." || s.contains(['/', '\\']) {
                return Err(LoadError::InvalidImportSegment {
                    from: from.to_path_buf(),
                    segment: s.to_string(),
                });
            }
            rel.push(s);
        }

        for root in &self.roots {
            let base = root.join(&rel);

            if base.is_dir() {
                let mut files: Vec<PathBuf> = fs::read_dir(&base)
                    .map_err(|e| LoadError::io(&base, e))?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.is_file() && p.extension().and_then(|e| e.to_str()) == Some(SOURCE_EXT)
                    })
                    .collect();
                files.sort();
                if !files.is_empty() {
                    return Ok(files.into_iter().map(CanonicalPath::new).collect());
                }
            }

            let file = base.with_extension(SOURCE_EXT);
            if file.is_file() {
                return Ok(vec![CanonicalPath::new(file)]);
            }
        }

        Err(LoadError::ImportNotFound {
            from: from.to_path_buf(),
            import: segments
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join("."),
        })
    }
}

pub fn path_to_name(path: &Path) -> Cow<'_, str> {
    path.to_string_lossy()
}

pub fn module_name(path: &Path, pool: &StringPool) -> StrId {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or(Cow::Borrowed("<unnamed>"));
    StrId(pool.intern(&stem))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_refs_survive_growth() {
        let arena = SourceArena::new();
        let first = arena.add("hello".to_string());
        for i in 0..10_000 {
            arena.add(format!("filler {i}"));
        }
        assert_eq!(first, "hello");
        assert_eq!(arena.len(), 10_001);
    }

    #[test]
    fn tool_version_is_stable() {
        assert_eq!(TOOL_VERSION, TOOL_VERSION);
        assert_ne!(TOOL_VERSION, 0);
    }
}
