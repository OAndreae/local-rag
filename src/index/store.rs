use std::collections::HashMap;
use std::io::{Read as IoRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// A simple brute-force vector store.
///
/// For small-to-medium indices (< 100k vectors), brute-force cosine similarity
/// is fast enough and avoids the usearch C++ dependency. Can be swapped for
/// an HNSW index later without changing the API.
pub struct VectorStore {
    vectors: HashMap<u64, Vec<f32>>,
    dim: usize,
    path: PathBuf,
}

/// Write-only handle for appending vectors to disk one record at a time.
///
/// Each record is fixed-size: `[id: u64 (8 bytes)][vector: dim × f32 (dim × 4 bytes)]`.
pub struct VectorAppendFile {
    file: std::fs::File,
    dim: usize,
}

#[derive(Serialize, Deserialize)]
struct VectorStoreData {
    dim: usize,
    entries: Vec<(u64, Vec<f32>)>,
}

impl VectorStore {
    /// Create a new empty vector store.
    pub fn create(path: &Path, dim: usize) -> Result<Self> {
        Ok(VectorStore {
            vectors: HashMap::new(),
            dim,
            path: path.to_path_buf(),
        })
    }

    /// Open an existing vector store from disk, or create a new one.
    pub fn open_or_create(path: &Path, dim: usize) -> Result<Self> {
        if path.exists() {
            let data = std::fs::read(path)
                .with_context(|| format!("Failed to read {}", path.display()))?;
            let store_data: VectorStoreData = rmp_serde::from_slice(&data)
                .with_context(|| format!("Failed to deserialize {}", path.display()))?;
            Ok(VectorStore {
                vectors: store_data.entries.into_iter().collect(),
                dim: store_data.dim,
                path: path.to_path_buf(),
            })
        } else {
            Self::create(path, dim)
        }
    }

    /// Add a vector with a given ID.
    pub fn add(&mut self, id: u64, vector: &[f32]) -> Result<()> {
        anyhow::ensure!(
            vector.len() == self.dim,
            "Vector dimension mismatch: expected {}, got {}",
            self.dim,
            vector.len()
        );
        self.vectors.insert(id, vector.to_vec());
        Ok(())
    }

    /// Remove a vector by ID.
    pub fn remove(&mut self, id: u64) {
        self.vectors.remove(&id);
    }

    /// Search for the top-k most similar vectors by cosine similarity.
    /// Returns (id, similarity_score) pairs sorted by descending similarity.
    pub fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<(u64, f32)>> {
        anyhow::ensure!(
            query.len() == self.dim,
            "Query dimension mismatch: expected {}, got {}",
            self.dim,
            query.len()
        );

        let mut scores: Vec<(u64, f32)> = self
            .vectors
            .iter()
            .map(|(&id, vec)| (id, cosine_similarity(query, vec)))
            .collect();

        // Sort descending by score
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(top_k);

        Ok(scores)
    }

    /// Save to disk.
    pub fn save(&self) -> Result<()> {
        let data = VectorStoreData {
            dim: self.dim,
            entries: self.vectors.iter().map(|(&id, v)| (id, v.clone())).collect(),
        };
        let bytes = rmp_serde::to_vec(&data).context("Failed to serialize vector store")?;

        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&self.path, bytes)
            .with_context(|| format!("Failed to write {}", self.path.display()))?;

        Ok(())
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }
}

impl VectorAppendFile {
    /// Open (or create) the append file at `path` for writing.
    /// Does **not** load the existing main store file into memory.
    pub fn open(path: &Path, dim: usize) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("Failed to open append file {}", path.display()))?;
        Ok(VectorAppendFile { file, dim })
    }

    /// Write one `(id, vector)` record to the append file immediately.
    pub fn append(&mut self, id: u64, vector: &[f32]) -> Result<()> {
        anyhow::ensure!(
            vector.len() == self.dim,
            "Vector dimension mismatch: expected {}, got {}",
            self.dim,
            vector.len()
        );
        self.file.write_all(&id.to_le_bytes())?;
        for &v in vector {
            self.file.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

impl VectorStore {
    /// Merge `append_path` into `main_path`, omitting any IDs in `deleted_ids`.
    ///
    /// Steps:
    /// 1. Load the existing main file (if present) into a `HashMap`.
    /// 2. Read every record from the append file and insert it, overwriting any
    ///    existing entry with the same ID.
    /// 3. Remove all `deleted_ids` from the merged map.
    /// 4. Write the merged map back to `main_path` in the usual MessagePack format.
    /// 5. Delete the append file.
    ///
    /// If `append_path` does not exist (no new entries were produced), the function
    /// still rewrites `main_path` after applying deletions.
    pub fn compact(
        main_path: &Path,
        append_path: &Path,
        dim: usize,
        deleted_ids: &[u64],
    ) -> Result<()> {
        // Step 1 — load existing main file.
        let mut vectors: HashMap<u64, Vec<f32>> = if main_path.exists() {
            let data = std::fs::read(main_path)
                .with_context(|| format!("Failed to read {}", main_path.display()))?;
            let store_data: VectorStoreData = rmp_serde::from_slice(&data)
                .with_context(|| format!("Failed to deserialize {}", main_path.display()))?;
            store_data.entries.into_iter().collect()
        } else {
            HashMap::new()
        };

        // Step 2 — read append file records.
        if append_path.exists() {
            let mut f = std::fs::File::open(append_path)
                .with_context(|| format!("Failed to open append file {}", append_path.display()))?;
            let record_size = 8 + dim * 4;
            let mut buf = vec![0u8; record_size];
            loop {
                let n = read_exact_or_eof(&mut f, &mut buf)?;
                if n == 0 {
                    break;
                }
                anyhow::ensure!(
                    n == record_size,
                    "Truncated record in append file (got {} bytes, expected {})",
                    n,
                    record_size
                );
                let id = u64::from_le_bytes(buf[..8].try_into().unwrap());
                let vector: Vec<f32> = buf[8..]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                vectors.insert(id, vector);
            }
        }

        // Step 3 — apply deletions.
        for id in deleted_ids {
            vectors.remove(id);
        }

        // Step 4 — write merged data.
        let data = VectorStoreData {
            dim,
            entries: vectors.into_iter().collect(),
        };
        let bytes = rmp_serde::to_vec(&data).context("Failed to serialize vector store")?;
        if let Some(parent) = main_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(main_path, bytes)
            .with_context(|| format!("Failed to write {}", main_path.display()))?;

        // Step 5 — remove append file.
        if append_path.exists() {
            std::fs::remove_file(append_path)
                .with_context(|| format!("Failed to delete append file {}", append_path.display()))?;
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

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_and_search() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.idx");
        let mut store = VectorStore::create(&path, 3).unwrap();

        store.add(1, &[1.0, 0.0, 0.0]).unwrap();
        store.add(2, &[0.0, 1.0, 0.0]).unwrap();
        store.add(3, &[0.9, 0.1, 0.0]).unwrap();

        let results = store.search(&[1.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, 1); // exact match
        assert_eq!(results[1].0, 3); // close match
    }

    #[test]
    fn test_save_and_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.idx");

        {
            let mut store = VectorStore::create(&path, 3).unwrap();
            store.add(1, &[1.0, 0.0, 0.0]).unwrap();
            store.add(2, &[0.0, 1.0, 0.0]).unwrap();
            store.save().unwrap();
        }

        let store = VectorStore::open_or_create(&path, 3).unwrap();
        assert_eq!(store.len(), 2);
        let results = store.search(&[1.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn test_remove() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.idx");
        let mut store = VectorStore::create(&path, 3).unwrap();

        store.add(1, &[1.0, 0.0, 0.0]).unwrap();
        store.add(2, &[0.0, 1.0, 0.0]).unwrap();
        store.remove(1);
        assert_eq!(store.len(), 1);
    }

    // ── incremental-append tests ──────────────────────────────────────────────

    #[test]
    fn test_append_writes_readable_record() {
        let dir = tempfile::tempdir().unwrap();
        let append_path = dir.path().join("vectors.append");
        let main_path = dir.path().join("vectors.idx");

        let mut af = VectorAppendFile::open(&append_path, 3).unwrap();
        af.append(42, &[1.0, 2.0, 3.0]).unwrap();
        drop(af);

        // Compact with no main file and no deletions.
        VectorStore::compact(&main_path, &append_path, 3, &[]).unwrap();

        // Append file should be gone.
        assert!(!append_path.exists());

        // Main file should contain the record.
        let store = VectorStore::open_or_create(&main_path, 3).unwrap();
        assert_eq!(store.len(), 1);
        let results = store.search(&[1.0, 2.0, 3.0], 1).unwrap();
        assert_eq!(results[0].0, 42);
    }

    #[test]
    fn test_compact_merges_append_into_main() {
        let dir = tempfile::tempdir().unwrap();
        let main_path = dir.path().join("vectors.idx");
        let append_path = dir.path().join("vectors.append");

        // Create an existing main file with id=1.
        {
            let mut store = VectorStore::create(&main_path, 3).unwrap();
            store.add(1, &[1.0, 0.0, 0.0]).unwrap();
            store.save().unwrap();
        }

        // Append id=2.
        let mut af = VectorAppendFile::open(&append_path, 3).unwrap();
        af.append(2, &[0.0, 1.0, 0.0]).unwrap();
        drop(af);

        VectorStore::compact(&main_path, &append_path, 3, &[]).unwrap();

        let store = VectorStore::open_or_create(&main_path, 3).unwrap();
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn test_compact_removes_deleted_ids() {
        let dir = tempfile::tempdir().unwrap();
        let main_path = dir.path().join("vectors.idx");
        let append_path = dir.path().join("vectors.append");

        // Pre-populate main with ids 1 and 2.
        {
            let mut store = VectorStore::create(&main_path, 3).unwrap();
            store.add(1, &[1.0, 0.0, 0.0]).unwrap();
            store.add(2, &[0.0, 1.0, 0.0]).unwrap();
            store.save().unwrap();
        }

        // Append id=3 but mark id=1 as deleted.
        let mut af = VectorAppendFile::open(&append_path, 3).unwrap();
        af.append(3, &[0.0, 0.0, 1.0]).unwrap();
        drop(af);

        VectorStore::compact(&main_path, &append_path, 3, &[1]).unwrap();

        let store = VectorStore::open_or_create(&main_path, 3).unwrap();
        assert_eq!(store.len(), 2); // ids 2 and 3
        assert!(store.search(&[1.0, 0.0, 0.0], 3).unwrap().iter().all(|(id, _)| *id != 1));
    }

    #[test]
    fn test_compact_handles_missing_append_file() {
        let dir = tempfile::tempdir().unwrap();
        let main_path = dir.path().join("vectors.idx");
        let append_path = dir.path().join("vectors.append");

        {
            let mut store = VectorStore::create(&main_path, 3).unwrap();
            store.add(1, &[1.0, 0.0, 0.0]).unwrap();
            store.save().unwrap();
        }

        // No append file exists — compact should still work and apply deletions.
        VectorStore::compact(&main_path, &append_path, 3, &[]).unwrap();

        let store = VectorStore::open_or_create(&main_path, 3).unwrap();
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn test_round_trip_append_compact_load() {
        let dir = tempfile::tempdir().unwrap();
        let main_path = dir.path().join("vectors.idx");
        let append_path = dir.path().join("vectors.append");

        let mut af = VectorAppendFile::open(&append_path, 2).unwrap();
        af.append(10, &[1.0, 0.0]).unwrap();
        af.append(20, &[0.0, 1.0]).unwrap();
        af.append(30, &[0.5, 0.5]).unwrap();
        drop(af);

        VectorStore::compact(&main_path, &append_path, 2, &[]).unwrap();

        let store = VectorStore::open_or_create(&main_path, 2).unwrap();
        assert_eq!(store.len(), 3);
        // Searching for [1,0] should rank id=10 first.
        let results = store.search(&[1.0, 0.0], 3).unwrap();
        assert_eq!(results[0].0, 10);
    }
}
