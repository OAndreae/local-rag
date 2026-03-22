use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::chunker::Chunk;

#[derive(Serialize, Deserialize)]
struct ChunkStoreData {
    next_id: u64,
    chunks: Vec<(u64, Chunk)>,
}

pub struct ChunkStore {
    chunks: HashMap<u64, Chunk>,
    next_id: u64,
    path: PathBuf,
}

impl ChunkStore {
    pub fn open_or_create(path: &Path) -> Result<Self> {
        if path.exists() {
            let data = std::fs::read(path)
                .with_context(|| format!("Failed to read {}", path.display()))?;
            let store_data: ChunkStoreData = rmp_serde::from_slice(&data)
                .with_context(|| format!("Failed to deserialize {}", path.display()))?;
            Ok(ChunkStore {
                chunks: store_data.chunks.into_iter().collect(),
                next_id: store_data.next_id,
                path: path.to_path_buf(),
            })
        } else {
            Ok(ChunkStore {
                chunks: HashMap::new(),
                next_id: 0,
                path: path.to_path_buf(),
            })
        }
    }

    /// Insert a chunk and return its assigned ID.
    pub fn insert(&mut self, chunk: Chunk) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.chunks.insert(id, chunk);
        id
    }

    /// Remove a chunk by ID.
    pub fn remove(&mut self, id: u64) {
        self.chunks.remove(&id);
    }

    /// Get a chunk by ID.
    pub fn get(&self, id: u64) -> Option<&Chunk> {
        self.chunks.get(&id)
    }

    /// Remove all chunks associated with a file. Returns removed IDs.
    pub fn remove_by_file(&mut self, file: &Path) -> Vec<u64> {
        let ids: Vec<u64> = self
            .chunks
            .iter()
            .filter(|(_, chunk)| chunk.meta.file == file)
            .map(|(&id, _)| id)
            .collect();

        for &id in &ids {
            self.chunks.remove(&id);
        }

        ids
    }

    /// Find the ID of a chunk by matching text and file path.
    pub fn find_id_by_text_and_file(&self, text: &str, file: &Path) -> Option<u64> {
        self.chunks
            .iter()
            .find(|(_, chunk)| chunk.text == text && chunk.meta.file == file)
            .map(|(&id, _)| id)
    }

    /// Save to disk.
    pub fn save(&self) -> Result<()> {
        let data = ChunkStoreData {
            next_id: self.next_id,
            chunks: self.chunks.iter().map(|(&id, c)| (id, c.clone())).collect(),
        };
        let bytes = rmp_serde::to_vec(&data).context("Failed to serialize chunk store")?;

        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&self.path, bytes)
            .with_context(|| format!("Failed to write {}", self.path.display()))?;

        Ok(())
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::ChunkMeta;

    fn test_chunk(text: &str, file: &str) -> Chunk {
        Chunk {
            text: text.to_string(),
            meta: ChunkMeta {
                file: PathBuf::from(file),
                heading_path: vec![],
                line_start: 1,
                line_end: 1,
            },
        }
    }

    #[test]
    fn test_insert_and_get() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunks.msgpack");
        let mut store = ChunkStore::open_or_create(&path).unwrap();

        let id = store.insert(test_chunk("hello world", "test.md"));
        assert_eq!(store.get(id).unwrap().text, "hello world");
    }

    #[test]
    fn test_remove_by_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunks.msgpack");
        let mut store = ChunkStore::open_or_create(&path).unwrap();

        store.insert(test_chunk("chunk1", "a.md"));
        store.insert(test_chunk("chunk2", "a.md"));
        store.insert(test_chunk("chunk3", "b.md"));

        let removed = store.remove_by_file(Path::new("a.md"));
        assert_eq!(removed.len(), 2);
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn test_save_and_reload() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunks.msgpack");

        {
            let mut store = ChunkStore::open_or_create(&path).unwrap();
            store.insert(test_chunk("hello", "test.md"));
            store.save().unwrap();
        }

        let store = ChunkStore::open_or_create(&path).unwrap();
        assert_eq!(store.len(), 1);
    }
}
