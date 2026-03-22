use std::path::PathBuf;

use anyhow::Result;

pub struct Config {
    pub data_dir: PathBuf,
}

impl Config {
    pub fn load_or_create() -> Result<Self> {
        let data_dir = if let Ok(dir) = std::env::var("RAG_DATA_DIR") {
            PathBuf::from(dir)
        } else {
            dirs::data_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join("rag")
        };
        std::fs::create_dir_all(&data_dir)?;
        Ok(Config { data_dir })
    }

    pub fn repos_dir(&self) -> PathBuf {
        self.data_dir.join("repos")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.data_dir.join("models")
    }

    pub fn repo_data_dir(&self, name: &str) -> PathBuf {
        self.repos_dir().join(name)
    }

    pub fn registry_path(&self) -> PathBuf {
        self.data_dir.join("registry.json")
    }
}
