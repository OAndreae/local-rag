use std::collections::HashMap;
use std::io::{Read as IoRead, Write};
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

/// Write-only handle for appending chunks to disk one record at a time.
///
/// Each record is length-prefixed:
/// `[id: u64 (8 bytes)][len: u64 (8 bytes)][msgpack bytes: len bytes]`
pub struct ChunkAppendFile {
    file: std::fs::File,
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

    /// Advance `next_id` to at least `min`, preventing collisions with IDs
    /// already written to an append file from a previous interrupted run.
    pub fn advance_next_id(&mut self, min: u64) {
        if min > self.next_id {
            self.next_id = min;
        }
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
}

impl ChunkAppendFile {
    /// Open (or create) the append file at `path` for writing.
    /// Does **not** load the existing main store file into memory.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("Failed to open chunk append file {}", path.display()))?;
        Ok(ChunkAppendFile { file })
    }

    /// Write one `(id, chunk)` record to the append file immediately.
    pub fn append(&mut self, id: u64, chunk: &Chunk) -> Result<()> {
        let payload = rmp_serde::to_vec(chunk).context("Failed to serialize chunk")?;
        let len = payload.len() as u64;
        self.file.write_all(&id.to_le_bytes())?;
        self.file.write_all(&len.to_le_bytes())?;
        self.file.write_all(&payload)?;
        Ok(())
    }
}

impl ChunkStore {
    /// Merge `append_path` into `main_path`, omitting any IDs in `deleted_ids`.
    ///
    /// Steps:
    /// 1. Load the existing main file (if present) into a `HashMap`.
    /// 2. Read every record from the append file and insert it.
    /// 3. Remove all `deleted_ids` from the merged map.
    /// 4. Compute the new `next_id` as `max(existing_next_id, max(appended_ids) + 1)`.
    /// 5. Write the merged map back to `main_path` in the usual MessagePack format.
    /// 6. Delete the append file.
    pub fn compact(
        main_path: &Path,
        append_path: &Path,
        deleted_ids: &[u64],
    ) -> Result<()> {
        // Step 1 — load existing main file.
        let (mut chunks, mut next_id): (HashMap<u64, Chunk>, u64) = if main_path.exists() {
            let data = std::fs::read(main_path)
                .with_context(|| format!("Failed to read {}", main_path.display()))?;
            let store_data: ChunkStoreData = rmp_serde::from_slice(&data)
                .with_context(|| format!("Failed to deserialize {}", main_path.display()))?;
            (store_data.chunks.into_iter().collect(), store_data.next_id)
        } else {
            (HashMap::new(), 0)
        };

        // Step 2 — read append file records.
        if append_path.exists() {
            let mut f = std::fs::File::open(append_path)
                .with_context(|| format!("Failed to open chunk append file {}", append_path.display()))?;
            let mut header = [0u8; 16];
            loop {
                let n = read_exact_or_eof(&mut f, &mut header)?;
                if n == 0 {
                    break;
                }
                anyhow::ensure!(
                    n == 16,
                    "Truncated header in chunk append file (got {} bytes, expected 16)",
                    n
                );
                let id = u64::from_le_bytes(header[..8].try_into().unwrap());
                let len = u64::from_le_bytes(header[8..].try_into().unwrap()) as usize;
                let mut payload = vec![0u8; len];
                let m = read_exact_or_eof(&mut f, &mut payload)?;
                anyhow::ensure!(
                    m == len,
                    "Truncated payload in chunk append file (got {} bytes, expected {})",
                    m,
                    len
                );
                let chunk: Chunk = rmp_serde::from_slice(&payload)
                    .context("Failed to deserialize chunk from append file")?;
                chunks.insert(id, chunk);
                // Keep next_id ahead of every inserted id.
                if id >= next_id {
                    next_id = id + 1;
                }
            }
        }

        // Step 3 — apply deletions.
        for id in deleted_ids {
            chunks.remove(id);
        }

        // Steps 4-5 — write merged data.
        let data = ChunkStoreData {
            next_id,
            chunks: chunks.into_iter().collect(),
        };
        let bytes = rmp_serde::to_vec(&data).context("Failed to serialize chunk store")?;
        if let Some(parent) = main_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(main_path, bytes)
            .with_context(|| format!("Failed to write {}", main_path.display()))?;

        // Step 6 — remove append file.
        if append_path.exists() {
            std::fs::remove_file(append_path)
                .with_context(|| format!("Failed to delete chunk append file {}", append_path.display()))?;
        }

        Ok(())
    }
}

/// Read exactly `buf.len()` bytes from `r`, returning the number of bytes read.
/// Returns 0 only on a clean EOF at the very start of a record.
fn read_exact_or_eof<R: IoRead>(r: &mut R, buf: &mut [u8]) -> Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match r.read(&mut buf[total..])? {
            0 => return Ok(total),
            n => total += n,
        }
    }
    Ok(total)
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

    // ── incremental-append tests ──────────────────────────────────────────────

    #[test]
    fn test_chunk_append_writes_readable_record() {
        let dir = tempfile::tempdir().unwrap();
        let append_path = dir.path().join("chunks.append");
        let main_path = dir.path().join("chunks.msgpack");

        let chunk = test_chunk("hello world", "a.md");
        let mut af = ChunkAppendFile::open(&append_path).unwrap();
        af.append(7, &chunk).unwrap();
        drop(af);

        ChunkStore::compact(&main_path, &append_path, &[]).unwrap();

        assert!(!append_path.exists());

        let store = ChunkStore::open_or_create(&main_path).unwrap();
        assert_eq!(store.len(), 1);
        assert_eq!(store.get(7).unwrap().text, "hello world");
    }

    #[test]
    fn test_chunk_compact_merges_append_into_main() {
        let dir = tempfile::tempdir().unwrap();
        let main_path = dir.path().join("chunks.msgpack");
        let append_path = dir.path().join("chunks.append");

        {
            let mut store = ChunkStore::open_or_create(&main_path).unwrap();
            store.insert(test_chunk("existing", "a.md"));
            store.save().unwrap();
        }

        let mut af = ChunkAppendFile::open(&append_path).unwrap();
        af.append(1, &test_chunk("new", "b.md")).unwrap();
        drop(af);

        ChunkStore::compact(&main_path, &append_path, &[]).unwrap();

        let store = ChunkStore::open_or_create(&main_path).unwrap();
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn test_chunk_compact_removes_deleted_ids() {
        let dir = tempfile::tempdir().unwrap();
        let main_path = dir.path().join("chunks.msgpack");
        let append_path = dir.path().join("chunks.append");

        {
            let mut store = ChunkStore::open_or_create(&main_path).unwrap();
            store.insert(test_chunk("keep", "a.md")); // id 0
            store.insert(test_chunk("delete me", "b.md")); // id 1
            store.save().unwrap();
        }

        // Append id=2, delete id=1.
        let mut af = ChunkAppendFile::open(&append_path).unwrap();
        af.append(2, &test_chunk("also new", "c.md")).unwrap();
        drop(af);

        ChunkStore::compact(&main_path, &append_path, &[1]).unwrap();

        let store = ChunkStore::open_or_create(&main_path).unwrap();
        assert_eq!(store.len(), 2); // ids 0 and 2
        assert!(store.get(1).is_none());
        assert!(store.get(0).is_some());
        assert!(store.get(2).is_some());
    }

    #[test]
    fn test_chunk_compact_handles_missing_append_file() {
        let dir = tempfile::tempdir().unwrap();
        let main_path = dir.path().join("chunks.msgpack");
        let append_path = dir.path().join("chunks.append");

        {
            let mut store = ChunkStore::open_or_create(&main_path).unwrap();
            store.insert(test_chunk("hello", "test.md"));
            store.save().unwrap();
        }

        ChunkStore::compact(&main_path, &append_path, &[]).unwrap();

        let store = ChunkStore::open_or_create(&main_path).unwrap();
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn test_chunk_round_trip_append_compact_load() {
        let dir = tempfile::tempdir().unwrap();
        let main_path = dir.path().join("chunks.msgpack");
        let append_path = dir.path().join("chunks.append");

        let mut af = ChunkAppendFile::open(&append_path).unwrap();
        af.append(10, &test_chunk("alpha", "a.md")).unwrap();
        af.append(20, &test_chunk("beta", "b.md")).unwrap();
        af.append(30, &test_chunk("gamma", "c.md")).unwrap();
        drop(af);

        ChunkStore::compact(&main_path, &append_path, &[]).unwrap();

        let store = ChunkStore::open_or_create(&main_path).unwrap();
        assert_eq!(store.len(), 3);
        assert_eq!(store.get(10).unwrap().text, "alpha");
        assert_eq!(store.get(20).unwrap().text, "beta");
        assert_eq!(store.get(30).unwrap().text, "gamma");
    }
}
