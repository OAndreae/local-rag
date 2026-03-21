# URL Indexing Design

## Overview

Extend the existing `rag index` command to accept either a local path or an HTTPS URL. When given a URL, the CLI clones the repository to a local destination and then indexes it using the existing pipeline.

## CLI Interface

The positional `path` argument is replaced by `source: IndexSource`, parsed via a custom clap `ValueParser`:

```rust
enum IndexSource {
    Url(String),
    Path(PathBuf),
}
```

The parser checks if the input starts with `https://`; if so it constructs `Url`, otherwise `Path`.

An optional `--dest <path>` flag overrides where a URL is cloned.

### Usage

```
rag index https://github.com/reactjs/react.dev             # dest auto-derived → ./react.dev
rag index https://github.com/reactjs/react.dev --dest docs/react
rag index docs/react                                        # existing behavior unchanged
```

## New Module: `src/clone.rs`

Handles all git clone operations. Public interface:

```rust
pub fn clone_repo(url: &str, dest: &Path) -> Result<()>
```

- Shells out to `git clone --depth=1 <url> <dest>`
- Extensibility: a `CloneMethod` enum with a single `Https` variant; adding `Ssh` later is a one-variant addition
- Auto-derives destination from the URL's last path segment, stripping any `.git` suffix
  - e.g. `https://github.com/reactjs/react.dev` → `react.dev`
- Errors clearly if the destination already exists rather than overwriting

## Integration in `cmd_index`

`cmd_index` resolves `IndexSource` to a local path before the existing indexing logic runs:

```rust
let path = match source {
    IndexSource::Path(p) => p,
    IndexSource::Url(url) => {
        let dest = dest.unwrap_or_else(|| derive_dest(&url));
        clone::clone_repo(&url, &dest)?;
        dest
    }
};
```

Everything after this point is unchanged — the indexing pipeline always operates on a local path. The `--name` auto-derivation continues to use the final path component, working correctly for both paths and cloned repos.

## Files Changed

- `src/cli.rs` — replace `path: PathBuf` with `source: IndexSource`, add `--dest` flag, add `IndexSource` enum and `ValueParser`
- `src/clone.rs` — new module with `clone_repo` and `CloneMethod`
- `src/main.rs` — declare `mod clone`

## Out of Scope

- SSH URL support (reserved for future `CloneMethod::Ssh` variant)
- Deleting the cloned repo after indexing
- Re-cloning if the destination already exists
