# Local RAG CLI in Rust — Design & Analysis

## 1. Overview

A standalone CLI tool written in Rust that indexes markdown documentation from local repositories into vector embeddings, keeps them in sync, and provides fast semantic retrieval. The primary consumer is a Claude Code skill, so latency from query to results must be minimal — ideally under 200ms for retrieval.

### Design Goals

| Goal | Rationale |
|---|---|
| Single static binary | Zero install friction; ship to any Linux/macOS/Windows machine |
| Fast embedding & retrieval | Used interactively inside Claude Code; every millisecond counts |
| Offline-capable | Embeddings generated locally; no network calls at query time |
| Incremental sync | Only re-embed changed files; watch for changes |
| Low memory footprint | Runs alongside an IDE, Claude Code, and an LLM |

---

## 2. Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│  CLI Entry   │────▶│  Indexer      │────▶│  Embedding Model │
│  (clap)      │     │  (crawl/diff) │     │  (ONNX Runtime)  │
└──────┬───────┘     └──────┬───────┘     └────────┬─────────┘
       │                    │                       │
       │                    ▼                       ▼
       │             ┌──────────────┐     ┌──────────────────┐
       │             │  Chunker     │     │  Vector Store     │
       │             │  (markdown-  │     │  (usearch / hnsw) │
       │             │   aware)     │     └────────┬─────────┘
       │             └──────────────┘              │
       │                                           ▼
       └──────────────────────────────────▶ ┌──────────────┐
                                            │  Query Engine │
                                            │  (search +   │
                                            │   rerank)     │
                                            └──────────────┘
```

### 2.1 Component Breakdown

**CLI Layer** — `clap` for argument parsing. Subcommands:

```
rag index   <path>          # Index a repo (or re-index changed files)
rag query   <query> [--top-k N] [--repo <name>]
rag watch   <path>          # Daemon mode: watch for file changes, re-index
rag repos   list|remove|info
rag gc                      # Remove orphaned embeddings
```

**Indexer** — Walks the directory tree, filters to `.md`/`.mdx` files, computes file hashes (blake3), and compares against the stored manifest to determine which files need re-embedding.

**Chunker** — Markdown-aware splitting. Respects heading boundaries, code blocks, and list structures. Target chunk size: 256–512 tokens with configurable overlap (default 64 tokens). Metadata preserved per chunk: file path, heading hierarchy, line range.

**Embedding Model** — Runs locally via ONNX Runtime. Model weights bundled or downloaded on first run. Details in §4.

**Vector Store** — HNSW-based approximate nearest neighbour index stored on disk. Candidates: usearch (single-header C++ with Rust bindings) or roll a minimal HNSW using `hnsw_rs`. Stores vectors + chunk metadata in a single memory-mapped file.

**Query Engine** — Embeds the query with the same model, performs ANN search, optionally re-ranks with a cross-encoder or BM25 hybrid score, and returns results as structured JSON (for Claude Code) or formatted text (for humans).

---

## 3. Embedding Model Analysis

The model is the most critical choice. Requirements:

1. **Small size** — must fit in a standalone binary or be a one-time download of < 100 MB
2. **Fast inference** — < 10ms per chunk on CPU (batch of 32 chunks < 100ms)
3. **Good retrieval quality on technical/documentation text**
4. **Rust-compatible runtime** — ONNX Runtime or candle (pure Rust)
5. **Permissive licence**

### 3.1 Candidate Models

| Model | Params | Dim | Size (ONNX, quantised) | MTEB Retrieval Avg | Licence | Notes |
|---|---|---|---|---|---|---|
| **all-MiniLM-L6-v2** | 22M | 384 | ~23 MB (int8) | 41.9 | Apache 2.0 | Battle-tested, very fast. Lower quality. |
| **bge-small-en-v1.5** | 33M | 384 | ~34 MB (int8) | 51.7 | MIT | Good quality-to-size ratio. |
| **bge-base-en-v1.5** | 109M | 768 | ~110 MB (int8) | 53.3 | MIT | Noticeable quality bump, still fast. |
| **gte-small** | 33M | 384 | ~34 MB (int8) | 49.5 | MIT | Competitive with bge-small. |
| **nomic-embed-text-v1.5** | 137M | 768 | ~70 MB (int8) | 55.2 | Apache 2.0 | Matryoshka dimensions (64–768), long context (8192 tokens). |
| **snowflake-arctic-embed-s** | 33M | 384 | ~34 MB (int8) | 53.1 | Apache 2.0 | Excellent quality at small size. |
| **snowflake-arctic-embed-m** | 109M | 768 | ~110 MB (int8) | 54.9 | Apache 2.0 | Strong overall. |
| **jina-embeddings-v3** | 572M | 1024 | ~300 MB (int8) | 58.4 | Apache 2.0 | Too large for bundling; best quality. |
| **mxbai-embed-large-v1** | 335M | 1024 | ~170 MB (int8) | 54.4 | Apache 2.0 | Good but large. |

### 3.2 Recommendation: Tiered Approach

Offer two built-in profiles with the default optimised for the Claude Code use case:

| Profile | Model | Why |
|---|---|---|
| **`fast` (default)** | **snowflake-arctic-embed-s** | 384-dim, 33M params, ~34 MB. Achieves 53.1 MTEB retrieval — comparable to models 3× its size. Inference is extremely fast on CPU (~3ms/query). Best quality-to-size-to-speed ratio for this use case. |
| **`quality`** | **nomic-embed-text-v1.5** | 768-dim (or truncated to 256 via Matryoshka), 8192-token context window handles full documentation pages. ~70 MB quantised. Slightly slower but meaningful quality gain. |

**Why snowflake-arctic-embed-s as default:**
- It punches well above its weight class on retrieval benchmarks, particularly on technical text
- At 33M parameters it embeds a 512-token chunk in ~2–4ms on a modern CPU
- 384-dimensional vectors keep the index small (a 100k-chunk corpus fits in ~150 MB of vector storage)
- Apache 2.0 licence with no usage restrictions
- ONNX export is straightforward and well-tested

**Why nomic-embed-text-v1.5 as quality option:**
- Matryoshka representation learning means you can store 256-dim vectors for speed but embed at 768-dim for quality — truncation is lossless by design
- 8192-token context means fewer chunks needed per document, reducing index size and improving coherence
- Only ~2× the latency of the small model

### 3.3 Runtime: ONNX Runtime vs Candle

| | ONNX Runtime | Candle |
|---|---|---|
| **Maturity** | Production-grade, wide model support | Newer, growing ecosystem |
| **Performance** | Highly optimised; int8/int4 quantisation | Good; f16 on supported hardware |
| **Bundling** | Requires shipping `libonnxruntime` (~20 MB) as a dynamic lib, or static linking via `ort` crate | Pure Rust; compiles into the binary |
| **Model support** | Any ONNX model | Must implement each architecture |
| **Ease of use** | `ort` crate is solid | Lower-level, more manual work |

**Recommendation: ONNX Runtime via the `ort` crate.**

The `ort` crate (v2+) supports static linking of ONNX Runtime into the Rust binary, achieving the "single binary" goal. It provides int8 quantisation out of the box and is the most reliable path for transformer model inference in Rust today. Candle is promising but would require manually implementing the tokeniser pipeline and model architecture, adding maintenance burden for marginal benefit.

---

## 4. Chunking Strategy

Markdown documentation has rich structure that naive token-based splitting destroys. The chunker should be markdown-aware:

### 4.1 Algorithm

```
1. Parse markdown into AST (pulldown-cmark or comrak)
2. Walk the AST, maintaining a heading stack (h1 > h2 > h3...)
3. Split on heading boundaries first (each section = candidate chunk)
4. If a section exceeds max_tokens (512):
   a. Split on paragraph boundaries
   b. If a single paragraph exceeds max_tokens, split on sentence boundaries
   c. Never split inside a code block — treat as atomic
5. Add overlap: prepend the last `overlap_tokens` (64) from the previous chunk
6. Attach metadata: { file, heading_path, line_start, line_end, repo }
```

### 4.2 Chunk Metadata Schema

```rust
struct ChunkMeta {
    repo: String,           // e.g. "anthropic/claude-code"
    file: PathBuf,          // relative path within repo
    heading_path: Vec<String>, // ["Getting Started", "Installation", "Linux"]
    line_start: u32,
    line_end: u32,
    chunk_hash: [u8; 32],   // blake3 of chunk content
    last_modified: u64,      // unix timestamp of source file
}
```

This metadata enables:
- Filtering results by repo or file path
- Displaying the heading breadcrumb in search results
- Opening the exact source location from Claude Code
- Deduplication across re-indexes

---

## 5. Vector Storage & Indexing

### 5.1 Approach: usearch

[usearch](https://github.com/unum-cloud/usearch) is a single-header HNSW implementation with Rust bindings (`usearch` crate). Advantages:

- Memory-mapped file-backed index (no need to load entire index into RAM)
- Supports cosine similarity, inner product, L2
- Handles millions of vectors with sub-millisecond query times
- Compact on disk: a 100k × 384-dim float32 index is ~160 MB
- With scalar quantisation (float32 → int8): ~40 MB
- Can be compiled into the binary (no external dependencies)

### 5.2 Storage Layout

```
~/.local/share/rag/
├── config.toml                  # Global config
├── repos/
│   ├── <repo-hash>/
│   │   ├── manifest.json        # File hashes, last-indexed timestamps
│   │   ├── index.usearch        # HNSW vector index
│   │   ├── chunks.bin           # Chunk text + metadata (msgpack)
│   │   └── meta.json            # Repo name, path, settings
```

### 5.3 Index Operations Performance (Estimated)

| Operation | 10k chunks | 100k chunks |
|---|---|---|
| Build index | ~2s | ~20s |
| Query (top-10) | <1ms | ~2ms |
| Add 100 new chunks | ~50ms | ~100ms |
| Disk size (384-dim, int8) | ~8 MB | ~80 MB |

---

## 6. Incremental Sync & Freshness

### 6.1 File Change Detection

```
1. Walk directory, collect all .md/.mdx files
2. For each file, compute blake3 hash
3. Compare against manifest.json:
   - New file → chunk & embed
   - Changed hash → re-chunk & re-embed, remove old vectors
   - Deleted file → remove vectors & chunks
   - Unchanged → skip
4. Update manifest.json
```

Blake3 hashing is extremely fast (~3 GB/s on modern CPUs), so scanning even large repos is near-instantaneous.

### 6.2 Watch Mode

Use the `notify` crate for filesystem events. On file change:
1. Debounce events (500ms window)
2. Re-index only affected files
3. Hot-swap the index (atomic rename of temp index file)

### 6.3 Git-Aware Optimisation

When the indexed path is a git repository:
1. Use `git diff --name-only HEAD <last-indexed-commit>` to get changed files
2. Only hash and potentially re-embed those files
3. Store the commit hash in the manifest

This makes re-indexing after a `git pull` nearly free — typically only a handful of files change per pull.

---

## 7. Query Pipeline

```
User Query
    │
    ▼
┌─────────────┐
│ Embed Query  │  (~3ms with snowflake-arctic-embed-s)
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ ANN Search   │  top-k=20, (~1ms with usearch)
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ BM25 Re-rank     │  optional: combine semantic + lexical scores
│ (tantivy-based)  │  for hybrid search
└──────┬──────────┘
       │
       ▼
┌─────────────┐
│ Return top-N │  as JSON or formatted markdown
└─────────────┘
```

### 7.1 Output Formats

**For Claude Code (JSON):**
```json
{
  "results": [
    {
      "score": 0.87,
      "text": "To install Claude Code, run...",
      "file": "docs/getting-started.md",
      "heading": ["Getting Started", "Installation"],
      "lines": [42, 68],
      "repo": "anthropic/claude-code"
    }
  ]
}
```

**For humans (formatted):**
```
[1] docs/getting-started.md > Getting Started > Installation (0.87)
    To install Claude Code, run...

[2] docs/configuration.md > Configuration > API Keys (0.82)
    Set your API key with...
```

---

## 8. Dependency Strategy for Single Binary

### 8.1 Crate Selection

| Component | Crate | Static-link compatible | Notes |
|---|---|---|---|
| CLI | `clap` | Yes (pure Rust) | |
| Markdown parsing | `pulldown-cmark` | Yes (pure Rust) | |
| Tokeniser | `tokenizers` (HF) | Yes (Rust + C) | Or `tiktoken-rs` |
| ONNX inference | `ort` | Yes (bundles libonnxruntime) | Use `download-binaries` feature |
| Vector index | `usearch` | Yes (C++ compiled in) | |
| Hashing | `blake3` | Yes (pure Rust + SIMD) | |
| File watching | `notify` | Yes (pure Rust) | |
| Serialisation | `serde` + `rmp-serde` | Yes (pure Rust) | MessagePack for chunks |
| BM25 (optional) | `tantivy` | Yes (pure Rust) | Hybrid search |
| HTTP (model download) | `ureq` | Yes (pure Rust TLS via `rustls`) | Only for first-run model fetch |
| Logging | `tracing` | Yes (pure Rust) | |

### 8.2 Model Bundling Options

**Option A: Download on first run (recommended)**
- Binary size: ~15–25 MB
- First run downloads the model (~34 MB) to `~/.local/share/rag/models/`
- Subsequent runs are fully offline
- Pro: smaller binary, can update models independently
- Con: requires network on first use

**Option B: Embed in binary**
- Use `include_bytes!()` to bake the ONNX model into the binary
- Binary size: ~50–60 MB
- Pro: truly zero-dependency, works offline immediately
- Con: larger binary, model updates require recompilation

**Recommendation:** Default to Option A with a `--bundle-model` build flag for Option B. The build system should support both:

```toml
[features]
default = ["download-model"]
bundle-model = []  # include_bytes!() the ONNX weights
```

### 8.3 Build & Distribution

```bash
# Standard build (model downloaded at runtime)
cargo build --release

# Fully self-contained build (model embedded)
cargo build --release --features bundle-model

# Cross-compile for other targets
cross build --release --target x86_64-unknown-linux-musl
cross build --release --target aarch64-apple-darwin
```

Target binary sizes:
- Without bundled model: ~20–30 MB (stripped)
- With bundled model: ~55–65 MB (stripped)

---

## 9. Claude Code Skill Integration

The CLI is designed to be called from a Claude Code skill. Example skill definition:

```toml
# .claude/skills/rag-search.toml
name = "rag-search"
description = "Search local documentation"
command = "rag query --format json --top-k 5"
```

### 9.1 Performance Budget (Query Path)

| Step | Target | Notes |
|---|---|---|
| CLI startup | <5ms | Rust binary, no runtime |
| Load index (mmap) | <1ms | Memory-mapped, no deserialization |
| Embed query | <5ms | Quantised small model on CPU |
| ANN search | <2ms | usearch HNSW |
| Load chunk text | <1ms | mmap + offset lookup |
| Format output | <1ms | |
| **Total** | **<15ms** | |

This is fast enough that the RAG retrieval adds negligible latency to a Claude Code skill invocation.

### 9.2 Keeping Indexes Fresh

For Claude Code integration, indexes should stay current without manual intervention:

1. **Git hook integration**: Add a `post-merge` hook that runs `rag index --incremental <path>`
2. **Watch mode**: `rag watch` as a background process (launched from a Claude Code session-start hook)
3. **Stale detection**: On query, check if the last index time is older than the most recent file modification; if so, warn or auto-refresh

---

## 10. Implementation Phases

### Phase 1: Core (MVP)
- CLI skeleton with `clap`
- Markdown-aware chunker
- ONNX embedding with snowflake-arctic-embed-s
- usearch vector index (build + query)
- Basic incremental indexing via file hashes
- JSON and text output formats

### Phase 2: Polish
- Watch mode with `notify`
- Git-aware incremental indexing
- Hybrid BM25 + semantic search
- Quality model profile (nomic-embed-text-v1.5)
- Index compaction / garbage collection

### Phase 3: Integration
- Claude Code skill definition and documentation
- Session-start hook for auto-watch
- Multi-repo management
- Index statistics and diagnostics
- Cross-platform binary releases (CI/CD)

---

## 11. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| ONNX Runtime static linking issues | Binary won't build | `ort` v2 has solved most of these; fallback to dynamic linking + ship as a tarball |
| Model quality insufficient for code docs | Poor retrieval | Test on real documentation corpora early; upgrade to `quality` profile if needed |
| Large repos (>100k chunks) slow to index | Bad first-run experience | Show progress bar; parallelize embedding with rayon; batch ONNX inference |
| usearch API instability | Breaking changes | Pin version; the core HNSW algorithm is stable |
| Tokenizer mismatch | Embedding quality degradation | Ship the exact tokenizer.json alongside the model; verify at build time |

---

## 12. Summary

The recommended stack:

- **Language**: Rust (single static binary, excellent performance)
- **Default model**: snowflake-arctic-embed-s (best quality-at-size, 384-dim, ~34 MB, Apache 2.0)
- **Quality model**: nomic-embed-text-v1.5 (Matryoshka dims, 8192 context, ~70 MB)
- **Runtime**: ONNX Runtime via `ort` crate (static linking, int8 quantisation)
- **Vector store**: usearch (memory-mapped HNSW, sub-millisecond queries)
- **Chunking**: Markdown-AST-aware splitting via pulldown-cmark
- **Sync**: Blake3 file hashing + git-aware diffing for incremental updates
- **Target query latency**: <15ms end-to-end

This design prioritises the Claude Code skill use case: fast, offline, low-friction retrieval from local documentation with zero runtime dependencies.
