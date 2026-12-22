use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ir::ir_hasher::HashSet;

const FILE_NAME: &str = ".zeta-functions";
const HEADER: &str = "zeta-functions 2";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallSet {
    pub hash: u64,
    pub callees: Vec<(String, u64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Saved {
    pub line: usize,
    pub column: usize,
    pub end_line: usize,
    pub end_column: usize,
    pub message: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Record {
    /// Stamp after lowering, which the checker's result is for.
    pub hash: u64,
    /// Stamp before lowering, which is what graph analysis sees.
    pub graph_hash: u64,
    /// Hash of the file it is declared in.
    pub file: u64,
    pub graph_clean: bool,
    /// The checker finished with it and `errors` is all it reported.
    pub checked: bool,
    pub errors: Vec<Saved>,
    pub calls: Option<CallSet>,
}

pub struct FunctionCache {
    path: PathBuf,
    tool: u64,
    old: BTreeMap<String, Record>,
    new: BTreeMap<String, Record>,
    new_calls: BTreeMap<String, CallSet>,
    complete: bool,
}

impl FunctionCache {
    pub fn open(dir: &Path) -> Self {
        Self::open_as(dir, crate::build_cache::tool_id())
    }

    fn open_as(dir: &Path, tool: u64) -> Self {
        let path = dir.join(FILE_NAME);
        let old = fs::read_to_string(&path)
            .ok()
            .and_then(|text| parse(&text, tool))
            .unwrap_or_default();
        Self {
            path,
            tool,
            old,
            new: BTreeMap::new(),
            new_calls: BTreeMap::new(),
            complete: false,
        }
    }

    pub fn graph_clean(&self, id: &str, graph_hash: u64) -> bool {
        self.old
            .get(id)
            .is_some_and(|r| r.graph_clean && r.graph_hash == graph_hash)
    }

    pub fn get_earlier_checked(&self, id: &str, hash: u64, file: u64) -> Option<&Record> {
        self.old
            .get(id)
            .filter(|r| r.checked && r.hash == hash && (r.errors.is_empty() || r.file == file))
    }

    pub fn get_cache_dir(&self) -> &Path {
        self.path.parent().unwrap_or(Path::new("."))
    }

    pub fn record(&mut self, id: String, record: Record) {
        self.new.insert(id, record);
    }

    pub fn complete(&mut self) {
        self.complete = true;
    }

    pub fn get_recorded_calls_of(&self, id: &str, hash: u64) -> Option<&[(String, u64)]> {
        let set = self
            .new_calls
            .get(id)
            .or(self.old.get(id)?.calls.as_ref())?;
        (set.hash == hash).then_some(set.callees.as_slice())
    }

    pub fn record_calls(&mut self, id: String, hash: u64, mut callees: Vec<(String, u64)>) {
        callees.sort();
        callees.dedup();
        self.new_calls.insert(id, CallSet { hash, callees });
    }

    pub fn is_callee_stale(&self, id: &str, hash: u64, now: &dyn Fn(&str) -> Option<u64>) -> bool {
        let Some(first) = self.get_recorded_calls_of(id, hash) else {
            return true;
        };
        let mut seen: HashSet<&str> = HashSet::default();
        let mut stack = vec![first];
        while let Some(edges) = stack.pop() {
            for (callee, then) in edges {
                if !seen.insert(callee.as_str()) {
                    continue;
                }
                if now(callee) != Some(*then) {
                    return true;
                }
                match self.get_recorded_calls_of(callee, *then) {
                    Some(next) => stack.push(next),
                    None => return true,
                }
            }
        }
        false
    }

    pub fn save(&self) -> io::Result<()> {
        if let Some(dir) = self.path.parent() {
            fs::create_dir_all(dir)?;
        }
        let mut merged: BTreeMap<String, Record> = BTreeMap::new();
        if !self.complete {
            merged.extend(self.old.clone());
        }
        for (id, r) in &self.new {
            let mut r = r.clone();
            if r.calls.is_none() {
                r.calls = self.old.get(id).and_then(|o| o.calls.clone());
            }
            merged.insert(id.clone(), r);
        }
        for (id, set) in &self.new_calls {
            merged.entry(id.clone()).or_default().calls = Some(set.clone());
        }
        let refs: BTreeMap<&String, &Record> = merged.iter().collect();
        let tmp = self
            .path
            .with_extension(format!("tmp{}", std::process::id()));
        fs::write(&tmp, render(&refs, self.tool))?;
        fs::rename(&tmp, &self.path)
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

fn render(records: &BTreeMap<&String, &Record>, tool: u64) -> String {
    let mut out = format!("{HEADER}\ntool {tool}\n");
    for (id, r) in records {
        let _ = writeln!(
            out,
            "fn {} {} {} {} {} {}",
            r.hash,
            r.graph_hash,
            r.file,
            r.graph_clean as u8,
            r.checked as u8,
            escape(id)
        );
        if let Some(c) = &r.calls {
            let _ = writeln!(out, "calls {}", c.hash);
            for (callee, h) in &c.callees {
                let _ = writeln!(out, "call {h} {}", escape(callee));
            }
        }
        for d in &r.errors {
            let _ = writeln!(
                out,
                "error {} {} {} {} {}",
                d.line,
                d.column,
                d.end_line,
                d.end_column,
                escape(&d.message)
            );
        }
    }
    out.push_str("end\n");
    out
}

fn parse(text: &str, tool: u64) -> Option<BTreeMap<String, Record>> {
    let mut lines = text.lines();
    if lines.next()? != HEADER || lines.next()?.strip_prefix("tool ")?.parse() != Ok(tool) {
        return None;
    }
    let mut records = BTreeMap::new();
    let mut current: Option<(String, Record)> = None;
    for line in lines {
        if line == "end" {
            records.extend(current);
            return Some(records);
        }
        let (tag, rest) = line.split_once(' ')?;
        match tag {
            "fn" => {
                records.extend(current.take());
                let mut f = rest.splitn(6, ' ');
                let record = Record {
                    hash: f.next()?.parse().ok()?,
                    graph_hash: f.next()?.parse().ok()?,
                    file: f.next()?.parse().ok()?,
                    graph_clean: f.next()? == "1",
                    checked: f.next()? == "1",
                    errors: Vec::new(),
                    calls: None,
                };
                current = Some((unescape(f.next()?), record));
            }
            "error" => {
                let mut f = rest.splitn(5, ' ');
                current.as_mut()?.1.errors.push(Saved {
                    line: f.next()?.parse().ok()?,
                    column: f.next()?.parse().ok()?,
                    end_line: f.next()?.parse().ok()?,
                    end_column: f.next()?.parse().ok()?,
                    message: unescape(f.next()?),
                });
            }
            "calls" => {
                current.as_mut()?.1.calls = Some(CallSet {
                    hash: rest.parse().ok()?,
                    callees: Vec::new(),
                });
            }
            "call" => {
                let (h, id) = rest.split_once(' ')?;
                current
                    .as_mut()?
                    .1
                    .calls
                    .as_mut()?
                    .callees
                    .push((h.to_owned(), unescape(id).parse().ok()?));
            }
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("zf-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn record(hash: u64, message: Option<&str>) -> Record {
        Record {
            hash,
            graph_hash: 9,
            file: 5,
            graph_clean: true,
            checked: true,
            errors: message
                .map(|m| Saved {
                    line: 3,
                    column: 4,
                    end_line: 3,
                    end_column: 9,
                    message: m.into(),
                })
                .into_iter()
                .collect(),
            calls: None,
        }
    }

    #[test]
    fn records_survive_a_round_trip() {
        let d = dir("round");
        let mut c = FunctionCache::open_as(&d, 1);
        let bad = record(1, Some("expected `a\\b`\nfound c "));
        c.record("/my src/a.zeta 5 f 0".into(), bad.clone());
        c.save().unwrap();
        let c = FunctionCache::open_as(&d, 1);
        assert_eq!(
            c.get_earlier_checked("/my src/a.zeta 5 f 0", 1, 5),
            Some(&bad)
        );
        assert!(c.graph_clean("/my src/a.zeta 5 f 0", 9));
        assert!(!c.graph_clean("/my src/a.zeta 5 f 0", 8));
        assert!(FunctionCache::open_as(&d, 2).old.is_empty());
    }

    #[test]
    fn diagnostics_need_an_unchanged_file_and_clean_results_do_not() {
        let d = dir("file");
        let mut c = FunctionCache::open_as(&d, 1);
        c.record("bad".into(), record(1, Some("x")));
        c.record("good".into(), record(1, None));
        c.save().unwrap();
        let c = FunctionCache::open_as(&d, 1);
        assert!(c.get_earlier_checked("bad", 1, 6).is_none());
        assert!(c.get_earlier_checked("good", 1, 6).is_some());
        assert!(c.get_earlier_checked("good", 2, 5).is_none());
    }

    #[test]
    fn an_unfinished_run_keeps_what_it_did_not_visit() {
        let d = dir("partial");
        let mut c = FunctionCache::open_as(&d, 1);
        c.record("a".into(), record(1, None));
        c.save().unwrap();
        let mut c = FunctionCache::open_as(&d, 1);
        c.record("b".into(), record(2, None));
        c.save().unwrap();
        assert_eq!(FunctionCache::open_as(&d, 1).old.len(), 2);
        let mut c = FunctionCache::open_as(&d, 1);
        c.record("b".into(), record(2, None));
        c.complete();
        c.save().unwrap();
        assert_eq!(FunctionCache::open_as(&d, 1).old.len(), 1);
    }
}
