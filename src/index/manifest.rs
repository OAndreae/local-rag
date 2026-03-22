use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileEntry {
    pub hash: [u8; 32],
    pub chunk_ids: Vec<u64>,
    pub last_modified: SystemTime,
}

#[derive(Serialize, Deserialize)]
struct ManifestData {
    files: Vec<(PathBuf, FileEntry)>,
    last_indexed: SystemTime,
    git_commit: Option<String>,
}

pub struct Manifest {
    files: HashMap<PathBuf, FileEntry>,
    last_indexed: SystemTime,
    git_commit: Option<String>,
    path: PathBuf,
}

impl Manifest {
    pub fn open_or_create(path: &Path) -> Result<Self> {
        if path.exists() {
            let data = std::fs::read(path)
                .with_context(|| format!("Failed to read {}", path.display()))?;
            let manifest_data: ManifestData = rmp_serde::from_slice(&data)
                .with_context(|| format!("Failed to deserialize {}", path.display()))?;
            Ok(Manifest {
                files: manifest_data.files.into_iter().collect(),
                last_indexed: manifest_data.last_indexed,
                git_commit: manifest_data.git_commit,
                path: path.to_path_buf(),
            })
        } else {
            Ok(Manifest {
                files: HashMap::new(),
                last_indexed: SystemTime::now(),
                git_commit: None,
                path: path.to_path_buf(),
            })
        }
    }

    pub fn get_file(&self, path: &Path) -> Option<&FileEntry> {
        self.files.get(path)
    }

    pub fn insert_file(&mut self, path: PathBuf, hash: [u8; 32], chunk_ids: Vec<u64>) {
        self.files.insert(
            path,
            FileEntry {
                hash,
                chunk_ids,
                last_modified: SystemTime::now(),
            },
        );
    }

    pub fn remove_file(&mut self, path: &Path) {
        self.files.remove(path);
    }

    pub fn files(&self) -> &HashMap<PathBuf, FileEntry> {
        &self.files
    }

    pub fn save(&mut self) -> Result<()> {
        self.last_indexed = SystemTime::now();
        let data = ManifestData {
            files: self.files.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            last_indexed: self.last_indexed,
            git_commit: self.git_commit.clone(),
        };
        let bytes = rmp_serde::to_vec(&data).context("Failed to serialize manifest")?;

        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&self.path, bytes)
            .with_context(|| format!("Failed to write {}", self.path.display()))?;

        Ok(())
    }

    /// Return the highest chunk ID referenced by any file entry, or `None` if empty.
    /// Used to advance `ChunkStore::next_id` after an interrupted run.
    pub fn max_chunk_id(&self) -> Option<u64> {
        self.files
            .values()
            .flat_map(|e| e.chunk_ids.iter().copied())
            .max()
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn total_chunks(&self) -> usize {
        self.files.values().map(|e| e.chunk_ids.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_get() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.msgpack");
        let mut m = Manifest::open_or_create(&path).unwrap();

        m.insert_file(PathBuf::from("test.md"), [0u8; 32], vec![1, 2, 3]);
        let entry = m.get_file(Path::new("test.md")).unwrap();
        assert_eq!(entry.chunk_ids, vec![1, 2, 3]);
    }

    #[test]
    fn test_save_and_reload() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.msgpack");

        {
            let mut m = Manifest::open_or_create(&path).unwrap();
            m.insert_file(PathBuf::from("test.md"), [1u8; 32], vec![10]);
            m.save().unwrap();
        }

        let m = Manifest::open_or_create(&path).unwrap();
        assert_eq!(m.file_count(), 1);
        assert_eq!(m.get_file(Path::new("test.md")).unwrap().hash, [1u8; 32]);
    }

    #[test]
    fn test_remove() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.msgpack");
        let mut m = Manifest::open_or_create(&path).unwrap();

        m.insert_file(PathBuf::from("a.md"), [0u8; 32], vec![1]);
        m.insert_file(PathBuf::from("b.md"), [0u8; 32], vec![2]);
        m.remove_file(Path::new("a.md"));
        assert_eq!(m.file_count(), 1);
        assert!(m.get_file(Path::new("a.md")).is_none());
    }
}
