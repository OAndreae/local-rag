# API Reference

## Commands

### `rag index`

Index markdown files in a directory for semantic search.

**Arguments:**
- `path` — Path to the directory to index
- `--profile` — Embedding profile: `fast` or `quality`
- `--name` — Custom name for the repository

### `rag query`

Search indexed documentation with natural language.

**Arguments:**
- `query` — The search text
- `--top-k` — Number of results to return (default: 5)
- `--format` — Output format: `text` or `json`
- `--repo` — Restrict search to a specific repository
