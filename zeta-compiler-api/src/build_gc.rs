use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime};

const STATE_FILES: &[&str] = &[".zeta-cache", ".zeta-functions", ".zeta-walk"];
const TEMP_AGE: Duration = Duration::from_secs(10 * 60);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    pub removed: usize,
    pub bytes: u64,
}

pub fn spawn(out_dir: PathBuf, tool: u64) -> JoinHandle<Report> {
    thread::spawn(move || collect(&out_dir, tool, SystemTime::now()))
}

pub fn spawn_current(out_dir: PathBuf) -> JoinHandle<Report> {
    spawn(out_dir, crate::build_cache::tool_id())
}

pub fn collect(out_dir: &Path, tool: u64, now: SystemTime) -> Report {
    let mut report = Report::default();
    for dir in [out_dir.to_path_buf(), out_dir.join("analysis")] {
        let _ = state_dir(&dir, tool, now, &mut report);
    }
    let _ = object_dir(&out_dir.join("obj"), now, &mut report);
    report
}

fn state_dir(dir: &Path, tool: u64, now: SystemTime, report: &mut Report) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !entry.file_type()?.is_file() {
            continue;
        }
        let ours = STATE_FILES.contains(&name.as_str());
        let temp = STATE_FILES.iter().any(|s| {
            name.strip_prefix(s)
                .is_some_and(|rest| rest.starts_with(".tmp"))
        });
        if (ours && !current(&path, tool)) || (temp && abandoned(&entry, now)) {
            remove(&path, report);
        }
    }
    Ok(())
}

fn object_dir(dir: &Path, now: SystemTime, report: &mut Report) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let stale = if name.ends_with(".tmp") {
            abandoned(&entry, now)
        } else if let Some(stem) = name.strip_suffix(".o") {
            !stem
                .rsplit_once('.')
                .is_some_and(|(_, h)| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        } else {
            false
        };
        if stale {
            remove(&path, report);
        }
    }
    Ok(())
}

fn current(path: &Path, tool: u64) -> bool {
    let Ok(text) = fs::read_to_string(path) else {
        return true;
    };
    let mut lines = text.lines();
    let header = lines.next().unwrap_or("");
    header.starts_with("zeta-") && lines.next() == Some(&format!("tool {tool}"))
        || !header.starts_with("zeta-")
}

fn abandoned(entry: &fs::DirEntry, now: SystemTime) -> bool {
    entry
        .metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| now.duration_since(t).ok())
        .is_some_and(|age| age >= TEMP_AGE)
}

fn remove(path: &Path, report: &mut Report) {
    let size = fs::metadata(path).map_or(0, |m| m.len());
    if fs::remove_file(path).is_ok() {
        report.removed += 1;
        report.bytes += size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("zg-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(d.join("analysis")).unwrap();
        fs::create_dir_all(d.join("obj")).unwrap();
        d
    }

    #[test]
    fn keeps_what_is_current_and_removes_what_is_not() {
        let d = dir("state");
        fs::write(d.join(".zeta-cache"), "zeta-cache 1\ntool 7\nx\n").unwrap();
        fs::write(
            d.join("analysis/.zeta-functions"),
            "zeta-functions 1\ntool 6\n",
        )
        .unwrap();
        fs::write(d.join("analysis/.zeta-walk"), "zeta-walk 1\ntool 7\n").unwrap();
        fs::write(d.join("program"), "not ours").unwrap();
        fs::write(d.join("notes.txt"), "not ours").unwrap();
        let later = SystemTime::now() + Duration::from_secs(3600);
        let r = collect(&d, 7, later);
        assert_eq!(r.removed, 1);
        assert!(d.join(".zeta-cache").exists());
        assert!(!d.join("analysis/.zeta-functions").exists());
        assert!(d.join("analysis/.zeta-walk").exists());
        assert!(d.join("program").exists() && d.join("notes.txt").exists());
    }

    #[test]
    fn temporary_files_are_taken_only_when_old() {
        let d = dir("tmp");
        fs::write(d.join(".zeta-cache.tmp123"), "half").unwrap();
        fs::write(d.join("obj/a.tmp"), "half").unwrap();
        assert_eq!(collect(&d, 7, SystemTime::now()).removed, 0);
        let later = SystemTime::now() + TEMP_AGE + Duration::from_secs(1);
        assert_eq!(collect(&d, 7, later).removed, 2);
        assert!(!d.join("obj/a.tmp").exists());
    }

    #[test]
    fn objects_not_named_like_ours_go() {
        let d = dir("obj");
        fs::write(d.join("obj/app.main.0123456789abcdef.o"), "o").unwrap();
        fs::write(d.join("obj/app.main.c3.0123456789abcdef.o"), "o").unwrap();
        fs::write(d.join("obj/old.o"), "o").unwrap();
        fs::write(d.join("obj/readme"), "keep").unwrap();
        let r = collect(&d, 7, SystemTime::now());
        assert_eq!(r.removed, 1);
        assert!(d.join("obj/app.main.0123456789abcdef.o").exists());
        assert!(d.join("obj/readme").exists());
    }

    #[test]
    fn a_missing_directory_is_fine() {
        assert_eq!(
            collect(Path::new("/no/such/dir"), 1, SystemTime::now()),
            Report::default()
        );
    }
}
