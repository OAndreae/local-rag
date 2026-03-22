use std::collections::HashMap;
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
}
