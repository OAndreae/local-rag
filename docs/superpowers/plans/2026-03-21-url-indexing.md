# URL Indexing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend `rag index` to accept an HTTPS URL, clone the repo to a local destination, and index it using the existing pipeline.

**Architecture:** A new `src/clone.rs` module handles all git operations. `src/cli.rs` gains a type-safe `IndexSource` enum (parsed by a custom clap `ValueParser`) that replaces the positional `path: PathBuf` argument. `cmd_index` resolves `IndexSource` to a local path before the existing indexing pipeline, which is otherwise unchanged.

**Tech Stack:** Rust, clap 4 (custom `ValueParser`), `std::process::Command` for shelling out to `git`

---

### Task 1: Create `src/clone.rs` with `derive_dest` and unit tests

**Files:**
- Create: `src/clone.rs`

- [ ] **Step 1: Write failing unit tests for `derive_dest`**

Add to `src/clone.rs`:

```rust
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

/// Derives a CWD-relative clone destination from an HTTPS URL by stripping
/// the last path segment and removing any `.git` suffix.
pub(crate) fn derive_dest(url: &str) -> Result<PathBuf> {
    let segment = url
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("")
        .trim_end_matches(".git");

    if segment.is_empty() {
        bail!(
            "cannot derive a destination name from URL `{url}`; \
             use `--dest` to specify one explicitly"
        );
    }

    Ok(PathBuf::from(segment))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_derive_dest_standard() {
        assert_eq!(
            derive_dest("https://github.com/reactjs/react.dev").unwrap(),
            PathBuf::from("react.dev")
        );
    }

    #[test]
    fn test_derive_dest_strips_git_suffix() {
        assert_eq!(
            derive_dest("https://github.com/foo/bar.git").unwrap(),
            PathBuf::from("bar")
        );
    }

    #[test]
    fn test_derive_dest_trailing_slash() {
        assert_eq!(
            derive_dest("https://github.com/foo/bar/").unwrap(),
            PathBuf::from("bar")
        );
    }

    #[test]
    fn test_derive_dest_no_path_segment_errors() {
        let err = derive_dest("https://github.com").unwrap_err();
        assert!(err.to_string().contains("cannot derive a destination name"));
    }

    #[test]
    fn test_derive_dest_empty_segment_errors() {
        let err = derive_dest("https://github.com/").unwrap_err();
        assert!(err.to_string().contains("cannot derive a destination name"));
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cargo test derive_dest 2>&1 | head -20
```

Expected: compile error — `derive_dest` doesn't exist yet.

- [ ] **Step 3: Implement `derive_dest`**

The code in Step 1 already contains the implementation. Confirm the file is saved with both the function and tests.

- [ ] **Step 4: Run tests to verify they pass**

```bash
cargo test derive_dest
```

Expected: 5 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/clone.rs
git commit -m "feat: add clone module with derive_dest"
```

---

### Task 2: Add `clone_repo` to `src/clone.rs` with error handling

**Files:**
- Modify: `src/clone.rs`

- [ ] **Step 1: Write failing unit tests for `clone_repo` error cases**

Append to the `tests` module in `src/clone.rs`:

```rust
    #[test]
    fn test_clone_repo_dest_already_exists_errors() {
        let dir = tempfile::tempdir().unwrap();
        // dest already exists — clone_repo should error before touching git
        let err = clone_repo("https://github.com/foo/bar", dir.path()).unwrap_err();
        assert!(err.to_string().contains("already exists"));
    }
```

Also add `tempfile` to the `[dev-dependencies]` section of `Cargo.toml` — it's already there, so no change needed.

- [ ] **Step 2: Run test to verify it fails**

```bash
cargo test clone_repo_dest_already_exists
```

Expected: compile error — `clone_repo` doesn't exist yet.

- [ ] **Step 3: Implement `clone_repo`**

Add above the `#[cfg(test)]` block in `src/clone.rs`:

```rust
enum CloneMethod {
    Https,
    // Ssh,  // future: handle ssh:// and git@ URLs
}

impl CloneMethod {
    fn from_url(url: &str) -> Result<Self> {
        if url.starts_with("https://") {
            return Ok(CloneMethod::Https);
        }
        bail!("unsupported URL scheme in `{url}`")
    }
}

/// Clone a git repository at `url` into `dest`.
///
/// `dest` is resolved against the process CWD before the existence check.
/// Errors if `dest` already exists, `git` is not on PATH, or the clone fails.
pub fn clone_repo(url: &str, dest: &Path) -> Result<()> {
    let method = CloneMethod::from_url(url)?;

    let abs_dest = std::env::current_dir()?.join(dest);
    if abs_dest.exists() {
        bail!(
            "destination `{}` already exists; \
             remove it or use `--dest` to choose a different path",
            dest.display()
        );
    }

    match method {
        CloneMethod::Https => clone_https(url, &abs_dest),
    }
}

fn clone_https(url: &str, dest: &Path) -> Result<()> {
    let output = std::process::Command::new("git")
        .args(["clone", "--depth=1", url, dest.to_str().unwrap()])
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                anyhow::anyhow!("`git` is required but was not found on PATH")
            } else {
                anyhow::anyhow!("failed to run git: {e}")
            }
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("git clone failed:\n{stderr}");
    }

    Ok(())
}
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cargo test --lib
```

Expected: all tests pass (the dest-exists test passes without needing network).

- [ ] **Step 5: Commit**

```bash
git add src/clone.rs
git commit -m "feat: implement clone_repo with git subprocess and error handling"
```

---

### Task 3: Add `IndexSource` to `src/cli.rs` and wire into `cmd_index`

**Files:**
- Modify: `src/cli.rs`
- Modify: `src/main.rs`

- [ ] **Step 1: Write a unit test for `IndexSource` parsing**

Add to the bottom of `src/cli.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_index_source_parses_https_url() {
        let src = IndexSource::from_str("https://github.com/foo/bar").unwrap();
        assert!(matches!(src, IndexSource::Url(_)));
    }

    #[test]
    fn test_index_source_parses_local_path() {
        let src = IndexSource::from_str("docs/react").unwrap();
        assert!(matches!(src, IndexSource::Path(_)));
    }

    #[test]
    fn test_index_source_rejects_http() {
        let err = IndexSource::from_str("http://github.com/foo/bar").unwrap_err();
        assert!(err.contains("only HTTPS URLs are supported"));
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cargo test index_source
```

Expected: compile error — `IndexSource` and `from_str` don't exist yet.

- [ ] **Step 3: Add `IndexSource` enum and `ValueParser` to `src/cli.rs`**

Add these imports at the top of `src/cli.rs`:

```rust
use std::str::FromStr;
```

Add the enum and parser after the existing `use` block, before `#[derive(Parser)]`:

```rust
#[derive(Clone, Debug)]
pub enum IndexSource {
    Url(String),
    Path(PathBuf),
}

impl IndexSource {
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        if s.starts_with("https://") {
            return Ok(IndexSource::Url(s.to_string()));
        }
        if s.starts_with("http://") {
            return Err("only HTTPS URLs are supported".to_string());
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

fn parse_index_source(s: &str) -> std::result::Result<IndexSource, String> {
    IndexSource::from_str(s)
}
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cargo test index_source
```

Expected: 3 tests pass.

- [ ] **Step 5: Update `Commands::Index` variant**

Replace the existing `Index` variant in the `Commands` enum:

```rust
    /// Index a repository's markdown files
    Index {
        /// Path or HTTPS URL to a repository
        #[arg(value_parser = parse_index_source)]
        source: IndexSource,
        /// Where to clone a URL (default: derived from repo name)
        #[arg(long)]
        dest: Option<PathBuf>,
        /// Embedding profile: "fast" (arctic-embed-s, 384d) or "quality" (future)
        #[arg(long, default_value = "fast")]
        profile: String,
        /// Optional display name for the repo
        #[arg(long)]
        name: Option<String>,
    },
```

- [ ] **Step 6: Update the `run()` match arm for `Commands::Index`**

Replace the existing `Commands::Index` arm in `run()`:

```rust
        Commands::Index {
            source,
            dest,
            profile: _profile,
            name,
        } => cmd_index(&config, source, dest, name),
```

- [ ] **Step 7: Update `cmd_index` to resolve `IndexSource` to a local path**

Replace the `cmd_index` function signature and opening:

```rust
fn cmd_index(
    config: &Config,
    source: IndexSource,
    dest: Option<PathBuf>,
    name: Option<String>,
) -> Result<()> {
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
    // ... rest of the function unchanged from line 98 onwards
```

Note: the rest of `cmd_index` from the `repo_name` derivation onwards is unchanged.

- [ ] **Step 8: Register `mod clone` in `src/main.rs`**

Insert `mod clone;` between `mod chunker;` and `mod cli;` (alphabetical order):

```rust
mod chunker;
mod clone;
mod cli;
// ... rest unchanged
```

- [ ] **Step 9: Verify the project compiles**

```bash
cargo build
```

Expected: compiles cleanly with no errors or warnings.

- [ ] **Step 10: Commit**

```bash
git add src/cli.rs src/main.rs
git commit -m "feat: extend index command to accept HTTPS URLs"
```

---

### Task 4: Add integration tests for the URL feature

**Files:**
- Modify: `tests/integration_test.rs`

- [ ] **Step 1: Write integration tests for URL error cases**

Append to `tests/integration_test.rs`:

```rust
#[test]
fn test_index_rejects_http_url() {
    let data_dir = tempfile::tempdir().unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .env("RAG_DATA_DIR", data_dir.path())
        .args(["index", "http://github.com/foo/bar"])
        .output()
        .expect("Failed to run rag index");

    assert!(
        !output.status.success(),
        "rag index should reject http:// URLs"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("only HTTPS URLs are supported"),
        "Expected helpful error message, got: {stderr}"
    );
}

#[test]
fn test_index_url_dest_already_exists_errors() {
    let data_dir = tempfile::tempdir().unwrap();
    let dest_dir = tempfile::tempdir().unwrap();

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .env("RAG_DATA_DIR", data_dir.path())
        .args([
            "index",
            "https://github.com/foo/bar",
            "--dest",
            dest_dir.path().to_str().unwrap(),
        ])
        .output()
        .expect("Failed to run rag index");

    assert!(
        !output.status.success(),
        "rag index should error when dest already exists"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("already exists"),
        "Expected 'already exists' error, got: {stderr}"
    );
}

#[test]
fn test_index_help_shows_dest_flag() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .args(["index", "--help"])
        .output()
        .expect("Failed to run rag index --help");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success());
    assert!(
        stdout.contains("--dest"),
        "Expected --dest flag in help output, got: {stdout}"
    );
}
```

- [ ] **Step 2: Run all tests**

```bash
cargo test
```

Expected: all tests pass. The `test_index_rejects_http_url` and `test_index_url_dest_already_exists_errors` tests require no network access.

- [ ] **Step 3: Commit**

```bash
git add tests/integration_test.rs
git commit -m "test: add integration tests for URL indexing error cases"
```

---

### Task 5: Manual smoke test

- [ ] **Step 1: Build the release binary**

```bash
cargo build --release
```

- [ ] **Step 2: Test http:// rejection**

```bash
./target/release/rag index http://github.com/reactjs/react.dev
```

Expected: error message containing "only HTTPS URLs are supported".

- [ ] **Step 3: Test explicit `--dest`**

```bash
./target/release/rag index https://github.com/reactjs/react.dev --dest /tmp/react-smoke-test
```

Expected: clones to `/tmp/react-smoke-test` and indexes successfully.

- [ ] **Step 4: Test auto-derived destination**

```bash
./target/release/rag index https://github.com/reactjs/react.dev
```

Expected: clones to `./react.dev` in the CWD and indexes successfully. The registered repo name will be `react.dev`.

- [ ] **Step 5: Verify repos are registered**

```bash
./target/release/rag repos list
```

Expected: both `react-smoke-test` and `react.dev` appear in the list.

- [ ] **Step 6: Run a query**

```bash
./target/release/rag query "how to use hooks" --repo react-smoke-test
```

Expected: results returned from the cloned React docs.

- [ ] **Step 7: Clean up smoke test data**

```bash
rm -rf /tmp/react-smoke-test react.dev
./target/release/rag repos remove react-smoke-test
./target/release/rag repos remove react.dev
```
