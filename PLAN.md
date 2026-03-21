# Local RAG CLI — Implementation Plan

## Project Setup

### Step 0: Scaffold the Rust Project

```
local-rag/
├── Cargo.toml
├── Cargo.lock
├── build.rs                    # Model download/embedding at build time
├── src/
│   ├── main.rs                 # Entry point, clap CLI definition
│   ├── cli.rs                  # Subcommand routing
│   ├── config.rs               # Global config (paths, defaults)
│   ├── chunker/
│   │   ├── mod.rs
│   │   ├── markdown.rs         # Markdown-aware AST splitter
│   │   └── token_counter.rs    # Token counting for chunk sizing
│   ├── embedder/
│   │   ├── mod.rs
│   │   ├── model.rs            # ONNX model loading + inference
│   │   ├── tokenizer.rs        # HuggingFace tokenizer wrapper
│   │   └── download.rs         # Model download + cache management
│   ├── index/
│   │   ├── mod.rs
│   │   ├── store.rs            # usearch HNSW wrapper
│   │   ├── chunks.rs           # Chunk text + metadata storage (msgpack)
│   │   └── manifest.rs         # File hash manifest for incremental sync
│   ├── query/
│   │   ├── mod.rs
│   │   ├── search.rs           # Embed query → ANN → rank → return
│   │   └── format.rs           # JSON and human-readable formatters
│   ├── sync/
│   │   ├── mod.rs
│   │   ├── scanner.rs          # Directory walker + blake3 hashing
│   │   ├── git.rs              # Git-aware diff optimisation
│   │   └── watcher.rs          # notify-based file watcher (Phase 2)
│   └── repo.rs                 # Repo registration + management
├── models/                     # Downloaded/bundled ONNX models (gitignored)
└── tests/
    ├── chunker_test.rs
    ├── embedder_test.rs
    ├── index_test.rs
    ├── query_test.rs
    └── fixtures/
        └── sample_docs/        # Test markdown files
```

### Cargo.toml — Initial Dependencies

```toml
[package]
name = "rag"
version = "0.1.0"
edition = "2021"

[dependencies]
# CLI
clap = { version = "4", features = ["derive"] }

# Markdown parsing
pulldown-cmark = "0.12"

# Tokeniser
tokenizers = { version = "0.21", default-features = false }

# ONNX inference
ort = { version = "2", features = ["download-binaries"] }
ndarray = "0.16"

# Vector index
usearch = "2"

# Hashing
blake3 = "1"

# Serialisation
serde = { version = "1", features = ["derive"] }
serde_json = "1"
rmp-serde = "1"

# File watching (Phase 2, behind feature flag)
notify = { version = "7", optional = true }
notify-debouncer-mini = { version = "0.5", optional = true }

# HTTP for model download
ureq = { version = "3", features = ["tls"] }

# Logging
tracing = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter"] }

# Parallelism
rayon = "1"

# Misc
anyhow = "1"
dirs = "6"
tempfile = "3"

[features]
default = ["download-model"]
download-model = []
bundle-model = []
watch = ["notify", "notify-debouncer-mini"]

[profile.release]
lto = true
codegen-units = 1
strip = true
```

---

## Phase 1: Core MVP

Goal: `rag index <path>` and `rag query <text>` work end-to-end.

### Step 1: CLI Skeleton & Config

**Files:** `src/main.rs`, `src/cli.rs`, `src/config.rs`

Define the clap CLI with all subcommands (only `index` and `query` functional initially). Set up the data directory at `~/.local/share/rag/` using the `dirs` crate. Define the `Config` struct loaded from `config.toml` with defaults.

```rust
// src/cli.rs — target subcommands
#[derive(clap::Subcommand)]
enum Commands {
    /// Index a repository's markdown files
    Index {
        path: PathBuf,
        #[arg(long, default_value = "fast")]
        profile: String,    // "fast" or "quality"
        #[arg(long)]
        name: Option<String>, // optional repo display name
    },
    /// Query indexed documentation
    Query {
        query: String,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        #[arg(long)]
        repo: Option<String>,
        #[arg(long, default_value = "text")]
        format: String,     // "json" or "text"
    },
    /// Manage indexed repositories
    Repos {
        #[command(subcommand)]
        action: RepoAction,
    },
    /// Remove orphaned data
    Gc,
    /// Watch for changes and re-index (Phase 2)
    Watch { path: PathBuf },
}
```

**Acceptance:** `rag --help` prints usage. `rag index` and `rag query` dispatch to stubs that print "not yet implemented". Data directory is created on first run.

---

### Step 2: Markdown-Aware Chunker

**Files:** `src/chunker/mod.rs`, `src/chunker/markdown.rs`, `src/chunker/token_counter.rs`

Parse markdown into an AST with `pulldown-cmark`. Walk the AST, maintaining a heading stack. Split into chunks respecting heading boundaries, paragraph boundaries, and code block atomicity.

**Key types:**

```rust
pub struct Chunk {
    pub text: String,
    pub meta: ChunkMeta,
}

pub struct ChunkMeta {
    pub file: PathBuf,
    pub heading_path: Vec<String>,
    pub line_start: u32,
    pub line_end: u32,
}

pub struct ChunkerConfig {
    pub max_tokens: usize,      // 512
    pub overlap_tokens: usize,  // 64
}
```

**Algorithm:**
1. Parse markdown → AST events via `pulldown-cmark::Parser`
2. Accumulate text within each heading section, tracking line positions
3. When a section exceeds `max_tokens`, sub-split on paragraph → sentence boundaries
4. Code blocks are atomic — never split mid-block; if a code block alone exceeds `max_tokens`, keep it whole and log a warning
5. Prepend overlap from the previous chunk's tail

**Token counting:** Use the model's tokeniser (loaded from `tokenizer.json`) for accurate counts. Fall back to whitespace splitting (÷0.75 heuristic) if the tokeniser isn't loaded yet.

**Tests:** Unit tests with fixture markdown files covering: headings, nested headings, long paragraphs, code blocks, front matter, tables, edge cases (empty files, heading-only files).

---

### Step 3: Embedding Model Download & Inference

**Files:** `src/embedder/mod.rs`, `src/embedder/model.rs`, `src/embedder/tokenizer.rs`, `src/embedder/download.rs`

**3a: Model download (`download.rs`)**

On first run, download `snowflake-arctic-embed-s` ONNX model + tokenizer.json from HuggingFace to `~/.local/share/rag/models/snowflake-arctic-embed-s/`. Show a progress bar. Skip if files already exist. Verify integrity with a hardcoded SHA-256 hash.

For `bundle-model` feature: use `include_bytes!()` in `build.rs` to embed model weights at compile time.

**3b: Tokenizer (`tokenizer.rs`)**

Wrap the HuggingFace `tokenizers` crate. Load `tokenizer.json` from the model directory. Provide `encode(text) -> Vec<u32>` and `encode_batch(texts) -> Vec<Vec<u32>>`. Handle padding and truncation to model's max sequence length (512 tokens for arctic-embed-s).

**3c: ONNX inference (`model.rs`)**

Load the ONNX model via `ort::Session`. Run inference on tokenised input. Handle batching — process chunks in batches of 32 for throughput. Apply mean pooling + L2 normalisation to the token embeddings to produce the final embedding vector.

```rust
pub struct Embedder {
    session: ort::Session,
    tokenizer: Tokenizer,
    dim: usize,             // 384 for arctic-embed-s
}

impl Embedder {
    pub fn new(model_dir: &Path) -> Result<Self>;
    pub fn embed_one(&self, text: &str) -> Result<Vec<f32>>;
    pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
}
```

**Tests:** Embed a known string, verify output dimension is 384. Embed two semantically similar strings, verify cosine similarity > 0.8. Embed two unrelated strings, verify cosine similarity < 0.5.

---

### Step 4: Vector Store (usearch)

**Files:** `src/index/mod.rs`, `src/index/store.rs`, `src/index/chunks.rs`, `src/index/manifest.rs`

**4a: HNSW index (`store.rs`)**

Wrap `usearch::Index`. Create or open a memory-mapped index file. Support add, remove, and search operations. Use cosine similarity metric. Configure HNSW parameters: `connectivity = 16`, `expansion_add = 128`, `expansion_search = 64`.

```rust
pub struct VectorStore {
    index: usearch::Index,
    path: PathBuf,
}

impl VectorStore {
    pub fn open_or_create(path: &Path, dim: usize) -> Result<Self>;
    pub fn add(&mut self, id: u64, vector: &[f32]) -> Result<()>;
    pub fn remove(&mut self, id: u64) -> Result<()>;
    pub fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<(u64, f32)>>;
    pub fn save(&self) -> Result<()>;
}
```

**4b: Chunk storage (`chunks.rs`)**

Store chunk text and metadata in a MessagePack-serialised file. Map chunk IDs (u64) to `Chunk` structs. Support append, remove, and lookup by ID. Use a simple auto-incrementing ID counter persisted in the file header.

```rust
pub struct ChunkStore {
    chunks: HashMap<u64, Chunk>,
    next_id: u64,
    path: PathBuf,
}

impl ChunkStore {
    pub fn open_or_create(path: &Path) -> Result<Self>;
    pub fn insert(&mut self, chunk: Chunk) -> u64;       // returns assigned ID
    pub fn remove(&mut self, id: u64);
    pub fn get(&self, id: u64) -> Option<&Chunk>;
    pub fn remove_by_file(&mut self, file: &Path) -> Vec<u64>; // returns removed IDs
    pub fn save(&self) -> Result<()>;
}
```

**4c: File manifest (`manifest.rs`)**

Track which files have been indexed and their blake3 hashes. Determine what needs re-indexing.

```rust
pub struct Manifest {
    pub files: HashMap<PathBuf, FileEntry>,
    pub last_indexed: SystemTime,
    pub git_commit: Option<String>,
}

pub struct FileEntry {
    pub hash: [u8; 32],
    pub chunk_ids: Vec<u64>,
    pub last_modified: SystemTime,
}
```

**Tests:** Round-trip add/search on synthetic vectors. Verify chunk store insert/remove/get. Verify manifest diff detection (new, changed, deleted files).

---

### Step 5: Directory Scanner & Incremental Sync

**Files:** `src/sync/mod.rs`, `src/sync/scanner.rs`

Walk a directory tree, collect `.md` and `.mdx` files, compute blake3 hashes, and diff against the manifest.

```rust
pub struct ScanResult {
    pub new_files: Vec<PathBuf>,
    pub changed_files: Vec<PathBuf>,
    pub deleted_files: Vec<PathBuf>,
    pub unchanged_files: Vec<PathBuf>,
}

pub fn scan(root: &Path, manifest: &Manifest) -> Result<ScanResult>;
```

Respect `.gitignore` patterns (use the `ignore` crate or manual `.ragignore` file). Skip hidden directories, `node_modules`, `target/`, etc.

**Tests:** Create a temp directory with markdown files, scan, modify one, scan again, verify diff.

---

### Step 6: Index Pipeline (Wire It All Together)

**File:** `src/cli.rs` (the `index` subcommand handler)

The full indexing pipeline for `rag index <path>`:

```
1. Resolve path, determine repo name
2. Load or create repo data dir (~/.local/share/rag/repos/<hash>/)
3. Load manifest, chunk store, vector store
4. Scan directory → ScanResult
5. For deleted files:
   a. Get chunk IDs from manifest
   b. Remove from chunk store and vector store
6. For new + changed files:
   a. Read file content
   b. Chunk with markdown chunker
   c. Insert chunks into chunk store (get IDs)
   d. Batch embed all new chunks
   e. Add embeddings to vector store with corresponding IDs
7. Update manifest with new hashes
8. Save all stores to disk
9. Print summary: "Indexed N files (A new, B updated, C deleted). Total: M chunks."
```

Use `rayon` to parallelise step 6b (chunking) and batch step 6d (embedding in batches of 32).

Show a progress bar for large repos using `indicatif`.

**Tests:** End-to-end test: create temp dir with markdown → run index → verify stores contain expected data.

---

### Step 7: Query Pipeline

**Files:** `src/query/mod.rs`, `src/query/search.rs`, `src/query/format.rs`

The query pipeline for `rag query <text>`:

```
1. Load embedder (ONNX model)
2. Load vector store(s) — either a specific repo or all repos
3. Embed the query string
4. Search the vector store(s) for top-k nearest neighbours
5. Load corresponding chunks from chunk store(s)
6. Format and output results
```

**Multi-repo search:** If `--repo` is specified, search only that repo's index. Otherwise, search all repos, merge results by score, and return the top-k globally.

**Output formatting (`format.rs`):**

```rust
pub enum OutputFormat {
    Json,
    Text,
}

pub fn format_results(results: &[SearchResult], format: OutputFormat) -> String;
```

JSON output matches the schema from the analysis. Text output is human-readable with scores and heading breadcrumbs.

**Tests:** End-to-end: index sample docs → query → verify relevant results appear in top-k.

---

### Step 8: Repo Management

**File:** `src/repo.rs`, wired into `src/cli.rs`

```
rag repos list          # List all indexed repos with stats
rag repos info <name>   # Show details: path, file count, chunk count, last indexed
rag repos remove <name> # Delete a repo's index data
rag gc                  # Remove data for repos whose source paths no longer exist
```

**Tests:** Register a repo via `index`, list it, remove it, verify data is cleaned up.

---

## Phase 2: Polish

### Step 9: Git-Aware Incremental Indexing

**File:** `src/sync/git.rs`

When the indexed path is a git repo:
1. Read the last-indexed commit from the manifest
2. Run `git diff --name-only <last-commit>..HEAD` to get changed files
3. Only scan/hash those files instead of the full tree
4. Update the stored commit hash after indexing

Fall back to full-scan if git is unavailable or the commit is missing (e.g., after a force push).

---

### Step 10: Watch Mode

**Files:** `src/sync/watcher.rs`, wired into `src/cli.rs`

Use `notify` crate to watch the repo directory. Debounce events (500ms). On change:
1. Determine affected files
2. Re-chunk and re-embed only those files
3. Atomically swap the index (write to temp file, rename)
4. Log what was updated

Run as a foreground daemon with `rag watch <path>`. Can be backgrounded by the user or a Claude Code hook.

---

### Step 11: Hybrid Search (BM25 + Semantic)

**Files:** New `src/query/bm25.rs`, update `src/query/search.rs`

Add an optional BM25 index via `tantivy`. At index time, also insert chunk text into a tantivy index. At query time:
1. Run ANN search (top-20)
2. Run BM25 search (top-20)
3. Combine scores using Reciprocal Rank Fusion (RRF): `score = Σ 1/(k + rank)` with k=60
4. Return top-k from the fused ranking

This improves retrieval for exact keyword matches (e.g., function names, config keys) that pure semantic search can miss.

Gate behind a `--hybrid` flag (default off in Phase 2, potentially default on later after benchmarking).

---

### Step 12: Quality Model Profile

**File:** Update `src/embedder/download.rs`, `src/config.rs`

Add `nomic-embed-text-v1.5` as the `quality` profile. Handle:
- Different model download URL and hash
- Different tokenizer
- 768-dim vectors (or Matryoshka-truncated to 256)
- 8192-token max sequence length
- Prefix requirement: `"search_query: "` / `"search_document: "` prefixes

Users select via `rag index --profile quality <path>`. The profile is stored per-repo so queries automatically use the matching model.

---

### Step 13: Index Garbage Collection

**File:** Update `src/cli.rs` (`gc` subcommand)

1. Scan all repo data dirs
2. For each, check if the source path still exists
3. If not, prompt to remove (or remove with `--force`)
4. Within each repo, check for orphaned chunk IDs (in chunk store but not in manifest) and clean them
5. Rebuild the usearch index if significant removals occurred (optional compaction)

---

## Phase 3: Integration

### Step 14: Claude Code Skill Definition

Create the skill file and document usage:

```markdown
# .claude/skills/rag-search.md
---
name: rag-search
description: Search local documentation using semantic retrieval
---

Use the `rag` CLI to search indexed documentation repositories.

\`\`\`bash
rag query --format json --top-k 5 "$QUERY"
\`\`\`
```

Document: how to install, how to index repos, how to add the skill.

---

### Step 15: Session-Start Hook for Auto-Watch

Create a Claude Code hook that starts `rag watch` on session start:

```json
{
  "hooks": {
    "SessionStart": [{
      "command": "rag watch ~/repos/my-docs --daemon",
      "timeout": 1000
    }]
  }
}
```

This requires adding a `--daemon` flag to `rag watch` that forks to background and writes a PID file.

---

### Step 16: Cross-Platform CI/CD

GitHub Actions workflow:
- Build for `x86_64-unknown-linux-musl`, `x86_64-apple-darwin`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`
- Run tests on all platforms
- Create GitHub releases with prebuilt binaries
- Both standard and `bundle-model` variants

---

### Step 17: Benchmarks & Tuning

Create a benchmark suite:
- Measure chunking throughput (files/sec)
- Measure embedding throughput (chunks/sec) at various batch sizes
- Measure query latency (p50, p95, p99) at various index sizes
- Measure incremental re-index time after N file changes
- Compare `fast` vs `quality` profiles on a real documentation corpus
- Validate retrieval quality: manually curate 50 query/answer pairs from real docs, measure recall@5 and recall@10

Tune HNSW parameters, batch sizes, and chunk sizes based on results.

---

## Milestone Summary

| Milestone | Steps | Deliverable |
|---|---|---|
| **M1: Skeleton** | 1 | CLI parses commands, data dir created |
| **M2: Chunker** | 2 | Markdown → chunks with metadata |
| **M3: Embedder** | 3 | Model download + batch inference |
| **M4: Storage** | 4 | Vector index + chunk store + manifest |
| **M5: Index Pipeline** | 5–6 | `rag index <path>` works end-to-end |
| **M6: Query Pipeline** | 7 | `rag query <text>` returns results |
| **M7: Repo Management** | 8 | `rag repos list/info/remove`, `rag gc` |
| **M8: Git-Aware Sync** | 9 | Fast re-index after git pull |
| **M9: Watch Mode** | 10 | Live re-indexing on file changes |
| **M10: Hybrid Search** | 11 | BM25 + semantic fusion |
| **M11: Quality Profile** | 12 | nomic-embed-text-v1.5 option |
| **M12: GC & Compaction** | 13 | Index maintenance |
| **M13: Claude Code** | 14–15 | Skill + auto-watch hook |
| **M14: Distribution** | 16 | Cross-platform binaries via CI |
| **M15: Benchmarks** | 17 | Performance validated and tuned |

---

## Open Questions

1. **Matryoshka truncation for nomic-embed-text-v1.5** — Should we default to 256-dim (faster, smaller index) or 768-dim (better quality)? Needs benchmarking on real docs to decide.
2. **Multi-language support** — The current model choices are English-only. If multilingual docs are needed, consider `multilingual-e5-small` as a third profile.
3. **Chunk overlap strategy** — 64-token overlap is a starting point. May need tuning — too much overlap wastes storage, too little loses context at chunk boundaries.
4. **usearch vs hnsw_rs** — usearch has broader adoption but is a C++ dependency. `hnsw_rs` is pure Rust but less mature. Prototype with usearch, switch only if linking issues arise.
5. **Stale index behaviour** — On query, if the index is stale, should we: (a) warn and return results anyway, (b) auto-refresh then query, or (c) make it configurable? Leaning toward (a) with a `--auto-refresh` flag for (b).
