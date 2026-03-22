use std::fs;
use std::io::{self, Write};
use std::path::Path;

use anyhow::{Context, Result};

const MODEL_REPO: &str = "Snowflake/snowflake-arctic-embed-s";
const MODEL_FILE: &str = "onnx/model.onnx";
const TOKENIZER_FILE: &str = "tokenizer.json";

fn hf_url(repo: &str, file: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/main/{file}")
}

/// Download the snowflake-arctic-embed-s model to the given directory.
pub fn download_model(model_dir: &Path) -> Result<()> {
    fs::create_dir_all(model_dir)?;

    let model_path = model_dir.join("model.onnx");
    let tokenizer_path = model_dir.join("tokenizer.json");

    if !model_path.exists() {
        eprintln!("Downloading model from HuggingFace...");
        download_file(
            &hf_url(MODEL_REPO, MODEL_FILE),
            &model_path,
        )?;
        eprintln!("Model downloaded.");
    }

    if !tokenizer_path.exists() {
        eprintln!("Downloading tokenizer...");
        download_file(
            &hf_url(MODEL_REPO, TOKENIZER_FILE),
            &tokenizer_path,
        )?;
        eprintln!("Tokenizer downloaded.");
    }

    Ok(())
}

fn download_file(url: &str, dest: &Path) -> Result<()> {
    let response = ureq::get(url)
        .call()
        .with_context(|| format!("Failed to download {url}"))?;

    let tmp_path = dest.with_extension("tmp");
    let mut file = fs::File::create(&tmp_path)
        .with_context(|| format!("Failed to create {}", tmp_path.display()))?;

    io::copy(&mut response.into_body().into_reader(), &mut file)
        .context("Failed to write download to file")?;

    file.flush()?;
    drop(file);

    fs::rename(&tmp_path, dest)
        .with_context(|| format!("Failed to move {} to {}", tmp_path.display(), dest.display()))?;

    Ok(())
}
