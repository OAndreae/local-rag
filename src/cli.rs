use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use globset::{GlobBuilder, GlobSetBuilder};

use crate::chunker::ChunkerConfig;
use crate::config::Config;
use crate::embedder::Embedder;
use crate::index::chunks::{ChunkAppendFile, ChunkStore};
use crate::index::manifest::Manifest;
use crate::index::store::{VectorAppendFile, VectorStore};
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
    /// Enable debug logging
    #[arg(long, global = true)]
    pub debug: bool,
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
        /// Optional display name for the repo
        #[arg(long)]
        name: Option<String>,
        /// Only index files matching at least one of these glob patterns
        /// (relative to the repo root, e.g. "docs/**"). Can be repeated.
        /// When omitted, all .md/.mdx files are indexed.
        #[arg(long, value_name = "PATTERN")]
        include: Vec<String>,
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
            name,
            include,
        } => cmd_index(&config, source, dest, name, include, cli.debug),
        Commands::Query {
            query,
            top_k,
            repo: repo_filter,
            format,
        } => cmd_query(&config, &query, top_k, repo_filter.as_deref(), &format, cli.debug),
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
    include: Vec<String>,
    debug: bool,
) -> Result<()> {
    let started_at = std::time::Instant::now();
    if let IndexSource::Path(_) = &source {
        if dest.is_some() {
            anyhow::bail!("`--dest` is only valid when indexing a URL source");
        }
    }

    let unresolved_path = match source {
        IndexSource::Path(p) => p,
        IndexSource::Url(url) => match dest {
            Some(d) => {
                crate::clone::clone_repo(&url, &d)?;
                d
            }
            None => {
                let d = crate::clone::derive_dest(&url)?;
                let abs_dest = std::env::current_dir()?.join(&d);
                if abs_dest.exists() {
                    println!("Repository already cloned — pulling latest changes...");
                    crate::clone::pull_repo(&d)?;
                } else {
                    crate::clone::clone_repo(&url, &d)?;
                }
                d
            }
        },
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

    let mut manifest = Manifest::open_or_create(&repo_dir.join("manifest.msgpack"))?;

    // Load embedder early — dim is needed to read vector append files during
    // the startup compact, before the scan runs.
    tracing::debug!("Loading embedder");
    let mut embedder = Embedder::load(&config.models_dir())?;
    tracing::debug!("Embedder loaded (dim={})", embedder.dim());
    let dim = embedder.dim();

    let vector_main_path = repo_dir.join("vectors.idx");
    let vector_append_path = repo_dir.join("vectors.append");
    let chunk_main_path = repo_dir.join("chunks.msgpack");
    let chunk_append_path = repo_dir.join("chunks.append");

    // Merge any append files left by a previous interrupted run before scanning.
    // Without this, a run that saves all per-file manifests but crashes before
    // compact would leave the scanner returning "nothing to index" while the
    // embedded data sits stranded in the append files indefinitely.
    if vector_append_path.exists() || chunk_append_path.exists() {
        tracing::debug!("Merging leftover append files from interrupted run");
        VectorStore::compact(&vector_main_path, &vector_append_path, dim, &[])?;
        ChunkStore::compact(&chunk_main_path, &chunk_append_path, &[])?;
    }

    // Load chunk_store after any startup compact so it reflects up-to-date state.
    let mut chunk_store = ChunkStore::open_or_create(&chunk_main_path)?;

    // If a previous run was interrupted mid-loop (before all per-file manifests
    // were saved), the manifest may reference IDs beyond what chunks.msgpack
    // recorded. Advance next_id past them to avoid collisions.
    if let Some(max_id) = manifest.max_chunk_id() {
        chunk_store.advance_next_id(max_id + 1);
    }

    // Compile include patterns into a GlobSet. An empty set means "no filter".
    let include_globs = {
        let mut builder = GlobSetBuilder::new();
        for pattern in &include {
            let glob = GlobBuilder::new(pattern)
                .literal_separator(true)
                .build()
                .with_context(|| format!("Invalid glob pattern: `{pattern}`"))?;
            builder.add(glob);
        }
        builder.build()?
    };

    // Scan for changes
    tracing::debug!("Scanning {}", path.display());
    let scan = scanner::scan(&path, &manifest, &include_globs)?;
    tracing::debug!(
        "Scan complete: {} new, {} changed, {} deleted, {} unchanged",
        scan.new_files.len(),
        scan.changed_files.len(),
        scan.deleted_files.len(),
        scan.unchanged_files.len(),
    );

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
        tracing::debug!("Removing stale chunks for {}", file.display());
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

    // Open append files for write-through saving during indexing.
    let mut vector_append = VectorAppendFile::open(&vector_append_path, dim)?;
    let mut chunk_append = ChunkAppendFile::open(&chunk_append_path)?;

    // Chunk and embed new + changed files, writing each record to disk immediately.
    let total = files_to_index.len();
    let progress = indicatif::ProgressBar::new(total as u64);
    progress.set_style(
        indicatif::ProgressStyle::with_template(
            "Embedding  [{bar:40}] {pos}/{len} files",
        )
        .unwrap()
        .progress_chars("=> "),
    );
    for (i, file) in files_to_index.iter().enumerate() {
        let relative = file.strip_prefix(&path).unwrap_or(file);
        tracing::debug!("[{}/{}] Chunking {}", i + 1, total, relative.display());
        let content = std::fs::read_to_string(file)
            .with_context(|| format!("Failed to read {}", file.display()))?;
        let chunks = crate::chunker::markdown::chunk_markdown(&content, relative, &chunker_config);
        tracing::debug!(
            "[{}/{}] Embedding {} chunks for {}",
            i + 1,
            total,
            chunks.len(),
            relative.display()
        );

        let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
        let embeddings = embedder.embed_batch(&texts)?;

        let hash = scanner::hash_file(file)?;
        let mut chunk_ids = Vec::new();
        for (chunk, embedding) in chunks.into_iter().zip(embeddings.iter()) {
            let id = chunk_store.insert(chunk.clone());
            chunk_append.append(id, &chunk)?;
            vector_append.append(id, embedding)?;
            chunk_ids.push(id);
        }
        manifest.insert_file(file.clone(), hash, chunk_ids);
        // Save after each file so an interrupted run leaves the manifest in a
        // consistent state. On restart, the scanner will see these files as
        // unchanged and skip them, reusing the data already in the append files.
        manifest.save()?;
        progress.inc(1);
    }
    progress.finish_and_clear();

    // Flush append files (drop closes the underlying file handles).
    drop(vector_append);
    drop(chunk_append);

    // Compact: merge append files into main store files, applying deletions.
    tracing::debug!("Compacting index data");
    VectorStore::compact(&vector_main_path, &vector_append_path, dim, &removed_ids)?;
    ChunkStore::compact(&chunk_main_path, &chunk_append_path, &removed_ids)?;

    // The manifest is small — save it in the original single-write style.
    tracing::debug!("Saving manifest");
    manifest.save()?;

    println!(
        "Indexed {} files ({} new, {} updated, {} deleted). Total: {} chunks.",
        files_to_index.len() + scan.unchanged_files.len(),
        scan.new_files.len(),
        scan.changed_files.len(),
        scan.deleted_files.len(),
        chunk_store.len(),
    );
    if debug {
        println!("Indexed in {:.2?}", started_at.elapsed());
    }

    Ok(())
}

fn cmd_query(
    config: &Config,
    query: &str,
    top_k: usize,
    repo_filter: Option<&str>,
    format: &str,
    debug: bool,
) -> Result<()> {
    let started_at = std::time::Instant::now();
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
    if debug {
        println!("Queried in {:.2?}", started_at.elapsed());
    }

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
