use std::io;
use std::path::Path;

pub trait FileLoader: Sync {
    fn load_file(&self, path: &Path) -> io::Result<String>;
}

#[derive(Clone, Copy)]
pub struct StdFileLoader;

impl FileLoader for StdFileLoader {
    fn load_file(&self, path: &Path) -> io::Result<String> {
        std::fs::read_to_string(path)
    }
}

pub fn choose_file_loader() -> StdFileLoader {
    StdFileLoader
}
