use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use crate::chunker::ChunkerConfig;
use crate::config::Config;
use crate::embedder::Embedder;
use crate::index::chunks::ChunkStore;
use crate::index::manifest::Manifest;
use crate::index::store::VectorStore;
use crate::query::format::{format_results, OutputFormat};
use crate::query::search;
use crate::repo;
use crate::sync::scanner;

#[derive(Clone, Debug)]
pub enum IndexSource {
    Url(String),
    Path(PathBuf),
}

impl std::str::FromStr for IndexSource {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        if s.starts_with("https://") {
            return Ok(IndexSource::Url(s.to_string()));
        }
        if s.contains("://") {
            return Err(format!(
                "unsupported URL scheme in `{s}`; only HTTPS URLs are supported"
            ));
        }
        Ok(IndexSource::Path(PathBuf::from(s)))
    }
}

impl std::fmt::Display for IndexSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexSource::Url(u) => write!(f, "{u}"),
            IndexSource::Path(p) => write!(f, "{}", p.display()),
        }
    }
}

#[derive(Parser)]
#[command(name = "rag", version, about = "Local RAG — semantic search over your documentation")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Index a repository's markdown files
    Index {
        /// Path or HTTPS URL to a repository
        #[arg(value_parser = clap::value_parser!(IndexSource))]
        source: IndexSource,
        /// Where to clone the repository (only valid with a URL source; default: derived from repo name)
        #[arg(long)]
        dest: Option<PathBuf>,
        /// Embedding profile: "fast" (arctic-embed-s, 384d) or "quality" (future)
        #[arg(long, default_value = "fast")]
        profile: String,
        /// Optional display name for the repo
        #[arg(long)]
        name: Option<String>,
    },
    /// Query indexed documentation
    Query {
        /// The search query text
        query: String,
        /// Number of results to return
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        /// Restrict to a specific repo by name
        #[arg(long)]
        repo: Option<String>,
        /// Output format: "text" or "json"
        #[arg(long, default_value = "text")]
        format: String,
    },
    /// Manage indexed repositories
    Repos {
        #[command(subcommand)]
        action: RepoAction,
    },
    /// Remove orphaned index data
    Gc,
}

#[derive(Subcommand)]
pub enum RepoAction {
    /// List all indexed repositories
    List,
    /// Show details about a specific repository
    Info { name: String },
    /// Remove a repository's index data
    Remove { name: String },
}

pub fn run(cli: Cli) -> Result<()> {
    let config = Config::load_or_create()?;

    match cli.command {
        Commands::Index {
            source,
            dest,
            profile: _profile,
            name,
        } => cmd_index(&config, source, dest, name),
        Commands::Query {
            query,
            top_k,
            repo: repo_filter,
            format,
        } => cmd_query(&config, &query, top_k, repo_filter.as_deref(), &format),
        Commands::Repos { action } => match action {
            RepoAction::List => repo::cmd_list(&config),
            RepoAction::Info { name } => repo::cmd_info(&config, &name),
            RepoAction::Remove { name } => repo::cmd_remove(&config, &name),
        },
        Commands::Gc => repo::cmd_gc(&config),
    }
}

fn cmd_index(
    config: &Config,
    source: IndexSource,
    dest: Option<PathBuf>,
    name: Option<String>,
) -> Result<()> {
    if let IndexSource::Path(_) = &source {
        if dest.is_some() {
            anyhow::bail!("`--dest` is only valid when indexing a URL source");
        }
    }

    let unresolved_path = match source {
        IndexSource::Path(p) => p,
        IndexSource::Url(url) => {
            let d = match dest {
                Some(d) => d,
                None => crate::clone::derive_dest(&url)?,
            };
            crate::clone::clone_repo(&url, &d)?;
            d
        }
    };

    let path = std::fs::canonicalize(&unresolved_path)
        .with_context(|| format!("Cannot resolve path: {}", unresolved_path.display()))?;

    let repo_name = name.unwrap_or_else(|| {
        path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unnamed".to_string())
    });

    let repo_dir = config.repo_data_dir(&repo_name);
    std::fs::create_dir_all(&repo_dir)?;

    // Save repo registration
    repo::register_repo(config, &repo_name, &path)?;

    // Load stores
    let mut manifest = Manifest::open_or_create(&repo_dir.join("manifest.msgpack"))?;
    let mut chunk_store = ChunkStore::open_or_create(&repo_dir.join("chunks.msgpack"))?;

    // Scan for changes
    let scan = scanner::scan(&path, &manifest)?;

    if scan.is_empty() {
        println!("Nothing to index — all files are up to date.");
        return Ok(());
    }

    println!(
        "Scanning: {} new, {} changed, {} deleted, {} unchanged",
        scan.new_files.len(),
        scan.changed_files.len(),
        scan.deleted_files.len(),
        scan.unchanged_files.len(),
    );

    // Remove chunks for deleted + changed files
    let mut removed_ids = Vec::new();
    for file in scan.deleted_files.iter().chain(scan.changed_files.iter()) {
        let ids = chunk_store.remove_by_file(file);
        removed_ids.extend(ids);
        manifest.remove_file(file);
    }

    // Chunk new + changed files
    let chunker_config = ChunkerConfig::default();
    let files_to_index: Vec<PathBuf> = scan
        .new_files
        .iter()
        .chain(scan.changed_files.iter())
        .cloned()
        .collect();

    // Load embedder
    let mut embedder = Embedder::load(&config.models_dir())?;
    let dim = embedder.dim();
    let mut vector_store = VectorStore::create(&repo_dir.join("vectors.idx"), dim)?;

    // Chunk and embed new + changed files
    for file in &files_to_index {
        let relative = file.strip_prefix(&path).unwrap_or(file);
        let content = std::fs::read_to_string(file)
            .with_context(|| format!("Failed to read {}", file.display()))?;
        let chunks = crate::chunker::markdown::chunk_markdown(&content, relative, &chunker_config);

        let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
        let embeddings = embedder.embed_batch(&texts)?;

        let hash = scanner::hash_file(file)?;
        let mut chunk_ids = Vec::new();
        for (chunk, embedding) in chunks.into_iter().zip(embeddings.iter()) {
            let id = chunk_store.insert(chunk);
            vector_store.add(id, embedding)?;
            chunk_ids.push(id);
        }

        manifest.insert_file(file.clone(), hash, chunk_ids);
    }

    // Re-embed unchanged file chunks into the new vector store
    for file in &scan.unchanged_files {
        if let Some(entry) = manifest.get_file(file) {
            for &id in &entry.chunk_ids {
                if let Some(chunk) = chunk_store.get(id) {
                    let emb = embedder.embed_one(&chunk.text)?;
                    vector_store.add(id, &emb)?;
                }
            }
        }
    }

    vector_store.save()?;
    chunk_store.save()?;
    manifest.save()?;

    println!(
        "Indexed {} files ({} new, {} updated, {} deleted). Total: {} chunks.",
        files_to_index.len() + scan.unchanged_files.len(),
        scan.new_files.len(),
        scan.changed_files.len(),
        scan.deleted_files.len(),
        chunk_store.len(),
    );

    Ok(())
}

fn cmd_query(
    config: &Config,
    query: &str,
    top_k: usize,
    repo_filter: Option<&str>,
    format: &str,
) -> Result<()> {
    let output_format = match format {
        "json" => OutputFormat::Json,
        _ => OutputFormat::Text,
    };

    let repos = repo::list_repos(config)?;
    if repos.is_empty() {
        anyhow::bail!("No indexed repositories. Run `rag index <path>` first.");
    }

    let mut embedder = Embedder::load(&config.models_dir())?;
    let query_embedding = embedder.embed_one(query)?;

    let results = search::search_repos(config, &repos, &query_embedding, top_k, repo_filter)?;

    let output = format_results(&results, output_format);
    println!("{output}");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_index_source_parses_https_url() {
        let src = "https://github.com/foo/bar".parse::<IndexSource>().unwrap();
        assert!(matches!(src, IndexSource::Url(_)));
    }

    #[test]
    fn test_index_source_parses_local_path() {
        let src = "docs/react".parse::<IndexSource>().unwrap();
        assert!(matches!(src, IndexSource::Path(_)));
    }

    #[test]
    fn test_index_source_rejects_http() {
        let err = "http://github.com/foo/bar"
            .parse::<IndexSource>()
            .unwrap_err();
        assert!(err.contains("unsupported URL scheme in `http://github.com/foo/bar`"));
        assert!(err.contains("only HTTPS URLs are supported"));
    }

    #[test]
    fn test_index_source_rejects_ftp() {
        let err = "ftp://example.com/repo"
            .parse::<IndexSource>()
            .unwrap_err();
        assert!(err.contains("unsupported URL scheme in `ftp://example.com/repo`"));
        assert!(err.contains("only HTTPS URLs are supported"));
    }

    #[test]
    fn test_index_source_rejects_git_scheme() {
        let err = "git://github.com/foo/bar"
            .parse::<IndexSource>()
            .unwrap_err();
        assert!(err.contains("unsupported URL scheme in `git://github.com/foo/bar`"));
        assert!(err.contains("only HTTPS URLs are supported"));
    }
}
