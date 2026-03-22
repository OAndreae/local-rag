# rag

A command-line tool for semantic search over local and remote documentation.
Index markdown files from a directory or GitHub repository, then query them with natural-language questions.

---

## Installation

```sh
# Hash-based embedder (no model required — good for testing)
cargo build --release

# ONNX embedder — downloads snowflake-arctic-embed-s at first run
cargo build --features onnx --release

# Self-contained binary — model baked in at compile time (see Embedding Models)
MODEL_REPO=Snowflake/snowflake-arctic-embed-s MODEL_DIM=384 \
  cargo build --features embed-model --release
```

The binary is written to `target/release/rag`.

---

## Usage

### Index a local directory

```sh
rag index ./docs
rag index ./docs --name my-docs
```

Only markdown files (`.md`, `.mdx`) are indexed. Files that have not changed since the last run are skipped.

### Index a remote repository

```sh
rag index https://github.com/owner/repo
rag index https://github.com/owner/repo --dest ./local-clone --name my-repo
```

The repository is cloned with `git` before indexing. `--dest` controls where it is cloned; if omitted, a directory is derived from the repo name. `--name` sets the display name used in search results and repo management commands.

### Query

```sh
rag query "how do I configure authentication"
rag query "pagination" --top-k 10
rag query "error handling" --repo my-docs
rag query "deployment" --format json
```

| Flag | Default | Description |
|---|---|---|
| `--top-k <n>` | `5` | Number of results to return |
| `--repo <name>` | *(all)* | Restrict search to a single indexed repository |
| `--format <fmt>` | `text` | Output format: `text` or `json` |

### Manage repositories

```sh
rag repos list            # list all indexed repositories
rag repos info <name>     # show file count, chunk count, and data size
rag repos remove <name>   # delete index data for a repository
rag gc                    # remove index data for repositories whose source path no longer exists
```

---

## Embedding models

### Feature flags

| Feature | Embedder | Binary size | Runtime network |
|---|---|---|---|
| *(none)* | Hash-based (384-d) | small | none |
| `onnx` | ONNX, downloaded on first run | small | first run only |
| `embed-model` | ONNX, baked into binary | large | none |

The hash-based embedder produces deterministic, lexically-similar vectors without a trained model. It is useful for development and CI but will not return semantically meaningful results.

### Using a different model (`embed-model` only)

Set the following environment variables at build time:

| Variable | Default | Description |
|---|---|---|
| `MODEL_REPO` | `Snowflake/snowflake-arctic-embed-s` | HuggingFace repository (`owner/name`) |
| `MODEL_ONNX_PATH` | `onnx/model.onnx` | Path to the ONNX file within the repo |
| `MODEL_TOKENIZER_PATH` | `tokenizer.json` | Path to the tokenizer file within the repo |
| `MODEL_DIM` | `384` | Embedding dimension of the model |
| `MODEL_MAX_SEQ_LEN` | `512` | Maximum token sequence length |

Downloaded model files are cached at `~/.cache/rag-models/` and reused on subsequent builds.

---

## Data directory

Index data is stored in `~/.local/share/rag/` by default (follows the XDG base directory spec on Linux; uses the platform equivalent on macOS and Windows). Override with the `RAG_DATA_DIR` environment variable.

```
~/.local/share/rag/
├── registry.json          # registered repositories
├── models/                # downloaded ONNX models (onnx feature)
└── repos/
    └── <repo-name>/
        ├── manifest.msgpack   # per-file hashes and chunk IDs
        ├── chunks.msgpack     # chunk text and metadata
        └── vectors.idx        # embedding vectors
```

---

## Architecture

**Chunking** — markdown files are split into chunks of up to 512 tokens. Splits respect heading hierarchy, keep code blocks atomic, and overlap adjacent chunks by 64 tokens to preserve context across boundaries.

**Embedding** — chunks are embedded with [Snowflake Arctic Embed S](https://huggingface.co/Snowflake/snowflake-arctic-embed-s) (384 dimensions) via ONNX Runtime, or a deterministic hash-based fallback when built without the `onnx` feature. Embeddings are L2-normalised before storage.

**Indexing** — embeddings are stored in a flat in-memory index serialised with MessagePack. Search is brute-force cosine similarity (dot product of normalised vectors), which is efficient up to ~100k chunks. Incremental re-indexing skips unchanged files using BLAKE3 content hashes.

**Storage** — all data is serialised with MessagePack ([rmp-serde](https://docs.rs/rmp-serde)). The vector index records the embedding dimension in its header and validates it on every write.
