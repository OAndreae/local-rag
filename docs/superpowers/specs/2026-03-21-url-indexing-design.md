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

The parser checks the input against known URL schemes:
- Starts with `https://` → `IndexSource::Url`
- Starts with `http://` → parser returns a clear error: "only HTTPS URLs are supported"
- Anything else → `IndexSource::Path`

An optional `--dest <path>` flag overrides where a URL is cloned. Both auto-derived and explicit destinations are resolved relative to the process CWD.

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

Internally, `clone_repo` inspects the URL scheme and dispatches to the appropriate `CloneMethod`:

```rust
enum CloneMethod {
    Https,
    // Ssh,  // future
}
```

`CloneMethod` is an internal enum — the caller does not pass it. The public function derives it from the URL scheme. Adding `Ssh` later means adding a variant and handling `ssh://` / `git@` URLs in the dispatch logic, with no change to the public interface.

The `Https` implementation shells out to `git clone --depth=1 <url> <dest>`:
- **`git` not found**: if the process fails to spawn, surface a clear error: "`git` is required but was not found on PATH"
- **Non-zero exit**: capture stderr and include it in the `anyhow::Error` message so the user sees the actual git failure reason
- **Destination already exists**: `clone_repo` resolves `dest` against the process CWD (`std::env::current_dir()?.join(dest)`) before checking existence, then errors with: "destination `<dest>` already exists; remove it or use `--dest` to choose a different path"

### Auto-deriving the destination

`derive_dest` strips the URL's last path segment and removes any `.git` suffix:

```
https://github.com/reactjs/react.dev  →  react.dev   (CWD-relative)
https://github.com/foo/bar.git        →  bar          (CWD-relative)
```

If the URL has no path segment or the derived name is empty (e.g. `https://github.com`), `derive_dest` returns an error: "cannot derive a destination name from URL `<url>`; use `--dest` to specify one explicitly".

The derived name may contain a `.` (e.g. `react.dev`). This is intentional and accepted. If an unadorned name is preferred, the user can override with `--dest`.

## Integration in `cmd_index`

`cmd_index` takes `source: IndexSource` by value (required so `IndexSource::Url(url)` can move `url` into `clone_repo` and `derive_dest`) and `dest: Option<PathBuf>`. Before the existing indexing logic runs, it resolves the source to a local path.

`derive_dest` returns `Result<PathBuf>`, so `?` propagation must be handled before the match:

```rust
let local_path = match source {
    IndexSource::Path(p) => p,
    IndexSource::Url(url) => {
        let dest = match dest {
            Some(d) => d,
            None => derive_dest(&url)?,  // propagates error if URL has no usable path segment
        };
        clone::clone_repo(&url, &dest)?;
        dest
    }
};
```

The existing `canonicalize` call then operates on `local_path`, which is guaranteed to exist on the filesystem because `clone_repo` succeeded. Everything after that point is unchanged.

The `--name` auto-derivation uses the final component of `local_path` after `canonicalize`, so it works correctly for both paths and cloned repos. For auto-derived destinations like `./react.dev`, the name will be `react.dev` — this is intentional.

## Files Changed

- `src/cli.rs`:
  - Add `IndexSource` enum and its `ValueParser`
  - Update `Commands::Index` variant: replace `path: PathBuf` with `source: IndexSource`, add `dest: Option<PathBuf>`
  - Update the `run()` match arm for `Commands::Index` to destructure the new fields and pass them to `cmd_index`
  - Update `cmd_index` signature to accept `source: IndexSource` and `dest: Option<PathBuf>`
- `src/clone.rs` — new module with `clone_repo`, `CloneMethod`, and `derive_dest`
- `src/main.rs` — declare `mod clone` in alphabetical order with the existing module declarations

## Out of Scope

- SSH URL support (reserved for future `CloneMethod::Ssh` variant)
- Deleting the cloned repo after indexing
- Re-cloning if the destination already exists
