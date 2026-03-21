use std::path::PathBuf;

use anyhow::{Context, Result};

use crate::config::Config;
use crate::index::chunks::ChunkStore;
use crate::index::store::VectorStore;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub repo_name: String,
    pub file: PathBuf,
    pub heading_path: Vec<String>,
    pub text: String,
    pub score: f32,
    pub line_start: u32,
    pub line_end: u32,
}

/// Search across repos for the nearest chunks to a query embedding.
pub fn search_repos(
    config: &Config,
    repos: &[(String, PathBuf)],
    query_embedding: &[f32],
    top_k: usize,
    repo_filter: Option<&str>,
) -> Result<Vec<SearchResult>> {
    let mut all_results = Vec::new();

    for (name, _source_path) in repos {
        if let Some(filter) = repo_filter {
            if name != filter {
                continue;
            }
        }

        let repo_dir = config.repo_data_dir(name);
        let vectors_path = repo_dir.join("vectors.idx");
        let chunks_path = repo_dir.join("chunks.msgpack");

        if !vectors_path.exists() || !chunks_path.exists() {
            continue;
        }

        let dim = query_embedding.len();
        let vector_store = VectorStore::open_or_create(&vectors_path, dim)
            .with_context(|| format!("Failed to open vector store for repo '{name}'"))?;
        let chunk_store = ChunkStore::open_or_create(&chunks_path)
            .with_context(|| format!("Failed to open chunk store for repo '{name}'"))?;

        let matches = vector_store.search(query_embedding, top_k)?;

        for (id, score) in matches {
            if let Some(chunk) = chunk_store.get(id) {
                all_results.push(SearchResult {
                    repo_name: name.clone(),
                    file: chunk.meta.file.clone(),
                    heading_path: chunk.meta.heading_path.clone(),
                    text: chunk.text.clone(),
                    score,
                    line_start: chunk.meta.line_start,
                    line_end: chunk.meta.line_end,
                });
            }
        }
    }

    // Sort by score descending, take top_k
    all_results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    all_results.truncate(top_k);

    Ok(all_results)
}
