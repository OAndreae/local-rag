use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use globset::GlobSet;

use crate::index::manifest::Manifest;

pub struct ScanResult {
    pub new_files: Vec<PathBuf>,
    pub changed_files: Vec<PathBuf>,
    pub deleted_files: Vec<PathBuf>,
    pub unchanged_files: Vec<PathBuf>,
}

impl ScanResult {
    pub fn is_empty(&self) -> bool {
        self.new_files.is_empty() && self.changed_files.is_empty() && self.deleted_files.is_empty()
    }
}

/// Skip these directory names during scanning.
const SKIP_DIRS: &[&str] = &[
    "node_modules",
    "target",
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".tox",
    "vendor",
    "dist",
    "build",
];

/// Supported file extensions for indexing.
const SUPPORTED_EXTENSIONS: &[&str] = &["md", "mdx"];

/// Scan a directory tree and diff against the manifest.
///
/// If `include` is non-empty, only files whose path (relative to `root`)
/// matches at least one pattern are indexed. An empty `GlobSet` skips
/// filtering entirely (the default when `--include` is not specified).
pub fn scan(root: &Path, manifest: &Manifest, include: &GlobSet) -> Result<ScanResult> {
    let mut found_files: Vec<PathBuf> = Vec::new();
    walk_dir(root, root, &mut found_files, include)?;

    let mut new_files = Vec::new();
    let mut changed_files = Vec::new();
    let mut unchanged_files = Vec::new();

    for file in &found_files {
        match manifest.get_file(file) {
            Some(entry) => {
                let hash = hash_file(file)?;
                if hash != entry.hash {
                    changed_files.push(file.clone());
                } else {
                    unchanged_files.push(file.clone());
                }
            }
            None => {
                new_files.push(file.clone());
            }
        }
    }

    // Files in manifest but not on disk
    let deleted_files: Vec<PathBuf> = manifest
        .files()
        .keys()
        .filter(|path| !found_files.contains(path))
        .cloned()
        .collect();

    Ok(ScanResult {
        new_files,
        changed_files,
        deleted_files,
        unchanged_files,
    })
}

fn walk_dir(root: &Path, dir: &Path, files: &mut Vec<PathBuf>, include: &GlobSet) -> Result<()> {
    tracing::debug!("Walking {}", dir.display());
    let entries = std::fs::read_dir(dir)
        .with_context(|| format!("Failed to read directory {}", dir.display()))?;

    for entry in entries {
        let entry = entry?;
        let path = entry.path();

        if path.is_dir() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            // Skip hidden directories and known junk directories
            if name_str.starts_with('.') || SKIP_DIRS.contains(&name_str.as_ref()) {
                tracing::debug!("Skipping directory {}", path.display());
                continue;
            }
            walk_dir(root, &path, files, include)?;
        } else if path.is_file() {
            if let Some(ext) = path.extension() {
                if SUPPORTED_EXTENSIONS.contains(&ext.to_string_lossy().as_ref()) {
                    let relative = path.strip_prefix(root).unwrap_or(&path);
                    if include.is_empty() || include.is_match(relative) {
                        tracing::debug!("Found {}", path.display());
                        files.push(path);
                    } else {
                        tracing::debug!("Skipping (not matched by --include) {}", path.display());
                    }
                }
            }
        }
    }

    Ok(())
}

/// Compute the blake3 hash of a file. Returns the 32-byte hash.
pub fn hash_file(path: &Path) -> Result<[u8; 32]> {
    let content = std::fs::read(path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    Ok(*blake3::hash(&content).as_bytes())
}

#[cfg(test)]
mod tests {
    use globset::{GlobBuilder, GlobSetBuilder};

    use super::*;

    fn no_filter() -> GlobSet {
        GlobSetBuilder::new().build().unwrap()
    }

    fn include(patterns: &[&str]) -> GlobSet {
        let mut builder = GlobSetBuilder::new();
        for pattern in patterns {
            builder.add(
                GlobBuilder::new(pattern)
                    .literal_separator(true)
                    .build()
                    .unwrap(),
            );
        }
        builder.build().unwrap()
    }

    #[test]
    fn test_scan_new_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("readme.md"), "# Hello").unwrap();
        std::fs::write(dir.path().join("guide.md"), "# Guide").unwrap();
        std::fs::write(dir.path().join("data.json"), "{}").unwrap(); // should be skipped

        let manifest_path = dir.path().join("manifest.msgpack");
        let manifest = Manifest::open_or_create(&manifest_path).unwrap();

        let result = scan(dir.path(), &manifest, &no_filter()).unwrap();
        assert_eq!(result.new_files.len(), 2);
        assert!(result.changed_files.is_empty());
        assert!(result.deleted_files.is_empty());
    }

    #[test]
    fn test_scan_changed_files() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("readme.md");
        std::fs::write(&file_path, "# Hello").unwrap();

        let manifest_path = dir.path().join("manifest.msgpack");
        let mut manifest = Manifest::open_or_create(&manifest_path).unwrap();
        manifest.insert_file(file_path.clone(), [0u8; 32], vec![1]); // wrong hash

        let result = scan(dir.path(), &manifest, &no_filter()).unwrap();
        assert_eq!(result.changed_files.len(), 1);
        assert!(result.new_files.is_empty());
    }

    #[test]
    fn test_scan_deleted_files() {
        let dir = tempfile::tempdir().unwrap();

        let manifest_path = dir.path().join("manifest.msgpack");
        let mut manifest = Manifest::open_or_create(&manifest_path).unwrap();
        manifest.insert_file(
            dir.path().join("gone.md"),
            [0u8; 32],
            vec![1],
        );

        let result = scan(dir.path(), &manifest, &no_filter()).unwrap();
        assert_eq!(result.deleted_files.len(), 1);
    }

    #[test]
    fn test_scan_unchanged_files() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("readme.md");
        std::fs::write(&file_path, "# Hello").unwrap();

        let hash = hash_file(&file_path).unwrap();

        let manifest_path = dir.path().join("manifest.msgpack");
        let mut manifest = Manifest::open_or_create(&manifest_path).unwrap();
        manifest.insert_file(file_path.clone(), hash, vec![1]);

        let result = scan(dir.path(), &manifest, &no_filter()).unwrap();
        assert_eq!(result.unchanged_files.len(), 1);
        assert!(result.new_files.is_empty());
        assert!(result.changed_files.is_empty());
    }

    #[test]
    fn test_skips_hidden_dirs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".hidden")).unwrap();
        std::fs::write(dir.path().join(".hidden/secret.md"), "# Secret").unwrap();
        std::fs::write(dir.path().join("visible.md"), "# Visible").unwrap();

        let manifest_path = dir.path().join("manifest.msgpack");
        let manifest = Manifest::open_or_create(&manifest_path).unwrap();

        let result = scan(dir.path(), &manifest, &no_filter()).unwrap();
        assert_eq!(result.new_files.len(), 1);
    }

    #[test]
    fn test_include_restricts_to_matching_dir() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("docs")).unwrap();
        std::fs::create_dir_all(dir.path().join("api")).unwrap();
        std::fs::write(dir.path().join("docs/guide.md"), "# Guide").unwrap();
        std::fs::write(dir.path().join("api/reference.md"), "# API").unwrap();

        let manifest_path = dir.path().join("manifest.msgpack");
        let manifest = Manifest::open_or_create(&manifest_path).unwrap();

        let result = scan(dir.path(), &manifest, &include(&["docs/**"])).unwrap();
        assert_eq!(result.new_files.len(), 1);
        assert!(result.new_files[0].ends_with("docs/guide.md"));
    }

    #[test]
    fn test_include_multiple_patterns() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("docs")).unwrap();
        std::fs::create_dir_all(dir.path().join("api")).unwrap();
        std::fs::create_dir_all(dir.path().join("other")).unwrap();
        std::fs::write(dir.path().join("docs/a.md"), "# A").unwrap();
        std::fs::write(dir.path().join("api/b.md"), "# B").unwrap();
        std::fs::write(dir.path().join("other/c.md"), "# C").unwrap();

        let manifest_path = dir.path().join("manifest.msgpack");
        let manifest = Manifest::open_or_create(&manifest_path).unwrap();

        let result = scan(dir.path(), &manifest, &include(&["docs/**", "api/**"])).unwrap();
        assert_eq!(result.new_files.len(), 2);
        assert!(!result.new_files.iter().any(|f| f.ends_with("other/c.md")));
    }

    #[test]
    fn test_include_empty_indexes_all() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("docs")).unwrap();
        std::fs::create_dir_all(dir.path().join("api")).unwrap();
        std::fs::write(dir.path().join("docs/a.md"), "# A").unwrap();
        std::fs::write(dir.path().join("api/b.md"), "# B").unwrap();

        let manifest_path = dir.path().join("manifest.msgpack");
        let manifest = Manifest::open_or_create(&manifest_path).unwrap();

        let result = scan(dir.path(), &manifest, &no_filter()).unwrap();
        assert_eq!(result.new_files.len(), 2);
    }
}
