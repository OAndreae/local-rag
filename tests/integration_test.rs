use tempfile::TempDir;

// We test the library modules directly since they're not yet exposed as a lib crate.
// Instead, we test via the CLI binary.

#[test]
fn test_index_and_query_end_to_end() {
    let docs_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();

    // Create sample markdown files
    std::fs::write(
        docs_dir.path().join("getting-started.md"),
        r#"# Getting Started

## Installation

Install the CLI tool with cargo:

```bash
cargo install rag
```

## Quick Start

Run `rag index .` to index the current directory.
Then use `rag query "your question"` to search.

## Configuration

The config file is stored at `~/.config/rag/config.toml`.
You can customize chunk sizes and embedding profiles.
"#,
    )
    .unwrap();

    std::fs::write(
        docs_dir.path().join("api-reference.md"),
        r#"# API Reference

## Indexing API

The `index` command accepts a path and optional flags:

- `--profile`: Choose between "fast" and "quality"
- `--name`: Give the repository a custom name

## Query API

The `query` command searches indexed documentation:

- `--top-k`: Number of results (default: 5)
- `--format`: Output as "text" or "json"
- `--repo`: Filter to a specific repository
"#,
    )
    .unwrap();

    std::fs::write(
        docs_dir.path().join("troubleshooting.md"),
        r#"# Troubleshooting

## Common Issues

### Model Download Fails

If the model download fails, check your network connection.
You can manually download the model files from HuggingFace.

### Slow Indexing

For large repositories, use the `--profile fast` flag.
The quality profile is more accurate but significantly slower.

### Out of Memory

Reduce the batch size in the config file if you run out of memory.
The default batch size of 32 works well for most systems.
"#,
    )
    .unwrap();

    // Also create a non-markdown file that should be ignored
    std::fs::write(docs_dir.path().join("data.json"), "{}").unwrap();

    // Run the index command
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .env("RAG_DATA_DIR", data_dir.path())
        .args(["index", docs_dir.path().to_str().unwrap()])
        .output()
        .expect("Failed to run rag index");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "rag index failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        stdout.contains("Indexed"),
        "Expected 'Indexed' in output, got: {stdout}"
    );
    assert!(
        stdout.contains("3 new"),
        "Expected '3 new' files, got: {stdout}"
    );

    // Run a query
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .env("RAG_DATA_DIR", data_dir.path())
        .args(["query", "how to install", "--format", "json"])
        .output()
        .expect("Failed to run rag query");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "rag query failed:\nstdout: {stdout}\nstderr: {stderr}"
    );

    // Verify JSON output parses
    let results: Vec<serde_json::Value> =
        serde_json::from_str(&stdout).expect("Query output should be valid JSON");
    assert!(
        !results.is_empty(),
        "Expected at least one result for 'how to install'"
    );
    assert!(
        results[0]["score"].as_f64().unwrap() > 0.0,
        "Score should be positive"
    );

    // Run repos list
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .env("RAG_DATA_DIR", data_dir.path())
        .args(["repos", "list"])
        .output()
        .expect("Failed to run rag repos list");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success());
    assert!(
        stdout.contains("NAME"),
        "Expected table header in repos list"
    );

    // Re-index (should detect unchanged files)
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .env("RAG_DATA_DIR", data_dir.path())
        .args(["index", docs_dir.path().to_str().unwrap()])
        .output()
        .expect("Failed to run rag index");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success());
    assert!(
        stdout.contains("Nothing to index"),
        "Re-index should find nothing to do, got: {stdout}"
    );

    // Modify a file and re-index
    std::fs::write(
        docs_dir.path().join("getting-started.md"),
        "# Getting Started\n\nUpdated content about Kubernetes deployment.\n",
    )
    .unwrap();

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .env("RAG_DATA_DIR", data_dir.path())
        .args(["index", docs_dir.path().to_str().unwrap()])
        .output()
        .expect("Failed to run rag index");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success());
    assert!(
        stdout.contains("1 changed"),
        "Should detect 1 changed file, got: {stdout}"
    );
}

#[test]
fn test_help_flag() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rag"))
        .arg("--help")
        .output()
        .expect("Failed to run rag --help");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success());
    assert!(stdout.contains("Local RAG"));
    assert!(stdout.contains("index"));
    assert!(stdout.contains("query"));
    assert!(stdout.contains("repos"));
}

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
