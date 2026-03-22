use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::index::manifest::Manifest;

#[derive(Serialize, Deserialize, Clone)]
struct RepoEntry {
    name: String,
    source_path: PathBuf,
}

#[derive(Serialize, Deserialize, Default)]
struct Registry {
    repos: HashMap<String, RepoEntry>,
}

fn load_registry(config: &Config) -> Result<Registry> {
    let path = config.registry_path();
    if path.exists() {
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let registry: Registry = serde_json::from_str(&data)
            .with_context(|| format!("Failed to parse {}", path.display()))?;
        Ok(registry)
    } else {
        Ok(Registry::default())
    }
}

fn save_registry(config: &Config, registry: &Registry) -> Result<()> {
    let path = config.registry_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let data = serde_json::to_string_pretty(registry)?;
    std::fs::write(&path, data)?;
    Ok(())
}

/// Register a repo in the global registry.
pub fn register_repo(config: &Config, name: &str, source_path: &Path) -> Result<()> {
    let mut registry = load_registry(config)?;
    registry.repos.insert(
        name.to_string(),
        RepoEntry {
            name: name.to_string(),
            source_path: source_path.to_path_buf(),
        },
    );
    save_registry(config, &registry)
}

/// List all registered repos. Returns (name, source_path) pairs.
pub fn list_repos(config: &Config) -> Result<Vec<(String, PathBuf)>> {
    let registry = load_registry(config)?;
    Ok(registry
        .repos
        .values()
        .map(|e| (e.name.clone(), e.source_path.clone()))
        .collect())
}

/// Print a list of all indexed repos.
pub fn cmd_list(config: &Config) -> Result<()> {
    let repos = list_repos(config)?;
    if repos.is_empty() {
        println!("No indexed repositories.");
        return Ok(());
    }

    println!("{:<20} {}", "NAME", "PATH");
    println!("{:<20} {}", "----", "----");
    for (name, path) in &repos {
        println!("{:<20} {}", name, path.display());
    }
    Ok(())
}

/// Print info about a specific repo.
pub fn cmd_info(config: &Config, name: &str) -> Result<()> {
    let registry = load_registry(config)?;
    let entry = registry
        .repos
        .get(name)
        .with_context(|| format!("Repo '{name}' not found"))?;

    let repo_dir = config.repo_data_dir(name);
    let manifest_path = repo_dir.join("manifest.msgpack");

    println!("Name:        {}", entry.name);
    println!("Source path: {}", entry.source_path.display());
    println!("Data dir:    {}", repo_dir.display());

    if manifest_path.exists() {
        let manifest = Manifest::open_or_create(&manifest_path)?;
        println!("Files:       {}", manifest.file_count());
        println!("Chunks:      {}", manifest.total_chunks());
    } else {
        println!("Status:      Not indexed yet");
    }

    Ok(())
}

/// Remove a repo's index data.
pub fn cmd_remove(config: &Config, name: &str) -> Result<()> {
    let mut registry = load_registry(config)?;
    if registry.repos.remove(name).is_none() {
        anyhow::bail!("Repo '{name}' not found");
    }
    save_registry(config, &registry)?;

    let repo_dir = config.repo_data_dir(name);
    if repo_dir.exists() {
        std::fs::remove_dir_all(&repo_dir)
            .with_context(|| format!("Failed to remove {}", repo_dir.display()))?;
    }

    println!("Removed repo '{name}'.");
    Ok(())
}

/// Garbage collect: remove repos whose source paths no longer exist.
pub fn cmd_gc(config: &Config) -> Result<()> {
    let mut registry = load_registry(config)?;
    let mut removed = Vec::new();

    let names: Vec<String> = registry.repos.keys().cloned().collect();
    for name in &names {
        if let Some(entry) = registry.repos.get(name) {
            if !entry.source_path.exists() {
                removed.push(name.clone());
            }
        }
    }

    for name in &removed {
        registry.repos.remove(name);
        let repo_dir = config.repo_data_dir(name);
        if repo_dir.exists() {
            std::fs::remove_dir_all(&repo_dir)?;
        }
        println!("Removed stale repo '{name}' (source path no longer exists).");
    }

    if removed.is_empty() {
        println!("No stale repos found.");
    }

    save_registry(config, &registry)?;
    Ok(())
}
