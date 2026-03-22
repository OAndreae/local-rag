use std::env;
use std::fs;
use std::io;
use std::io::Write;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=MODEL_REPO");
    println!("cargo:rerun-if-env-changed=MODEL_ONNX_PATH");
    println!("cargo:rerun-if-env-changed=MODEL_TOKENIZER_PATH");
    println!("cargo:rerun-if-env-changed=MODEL_DIM");
    println!("cargo:rerun-if-env-changed=MODEL_MAX_SEQ_LEN");
    println!("cargo:rerun-if-env-changed=HF_ENDPOINT");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    if env::var("CARGO_FEATURE_EMBED_MODEL").is_err() {
        fs::write(out_dir.join("model_config.rs"), "")
            .unwrap_or_else(|e| panic!("Failed to write empty model_config.rs: {e}"));
        return;
    }

    let model_repo = env::var("MODEL_REPO")
        .unwrap_or_else(|_| "sentence-transformers/all-MiniLM-L6-v2".to_string());

    let model_onnx_path = env::var("MODEL_ONNX_PATH")
        .unwrap_or_else(|_| "onnx/model.onnx".to_string());

    let model_tokenizer_path = env::var("MODEL_TOKENIZER_PATH")
        .unwrap_or_else(|_| "tokenizer.json".to_string());

    let model_dim: usize = env::var("MODEL_DIM")
        .unwrap_or_else(|_| "384".to_string())
        .parse()
        .unwrap_or_else(|e| panic!("Invalid MODEL_DIM: {e}"));

    let model_max_seq_len: usize = env::var("MODEL_MAX_SEQ_LEN")
        .unwrap_or_else(|_| "512".to_string())
        .parse()
        .unwrap_or_else(|e| panic!("Invalid MODEL_MAX_SEQ_LEN: {e}"));

    let repo_slug = model_repo.replace('/', "__");

    let cache_dir = match env::var("HOME") {
        Ok(home) => PathBuf::from(home)
            .join(".cache")
            .join("rag-models")
            .join(&repo_slug),
        Err(_) => {
            let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
            PathBuf::from(manifest_dir)
                .join(".rag-model-cache")
                .join(&repo_slug)
        }
    };

    fs::create_dir_all(&cache_dir)
        .unwrap_or_else(|e| panic!("Failed to create cache directory {cache_dir:?}: {e}"));

    let cached_onnx = cache_dir.join("model.onnx");
    let cached_tokenizer = cache_dir.join("tokenizer.json");

    let hf_base = env::var("HF_ENDPOINT")
        .unwrap_or_else(|_| "https://huggingface.co".to_string());

    let onnx_url = format!("{hf_base}/{model_repo}/resolve/main/{model_onnx_path}");
    let tokenizer_url = format!("{hf_base}/{model_repo}/resolve/main/{model_tokenizer_path}");

    download_if_missing(&cached_onnx, &onnx_url, "ONNX model");
    download_if_missing(&cached_tokenizer, &tokenizer_url, "tokenizer");

    let out_onnx = out_dir.join("model.onnx");
    let out_tokenizer = out_dir.join("tokenizer.json");

    fs::copy(&cached_onnx, &out_onnx)
        .unwrap_or_else(|e| panic!("Failed to copy ONNX model to OUT_DIR: {e}"));

    fs::copy(&cached_tokenizer, &out_tokenizer)
        .unwrap_or_else(|e| panic!("Failed to copy tokenizer to OUT_DIR: {e}"));

    let model_config = format!(
        "pub const MODEL_ONNX_BYTES: &[u8] = include_bytes!({out_onnx:?});\n\
         pub const MODEL_TOKENIZER_BYTES: &[u8] = include_bytes!({out_tokenizer:?});\n\
         pub const EMBEDDING_DIM: usize = {model_dim};\n\
         pub const MODEL_MAX_SEQ_LEN: usize = {model_max_seq_len};\n\
         pub const MODEL_REPO_ID: &str = {model_repo:?};\n"
    );

    fs::write(out_dir.join("model_config.rs"), model_config)
        .unwrap_or_else(|e| panic!("Failed to write model_config.rs: {e}"));
}

fn download_if_missing(dest: &PathBuf, url: &str, label: &str) {
    if dest.exists() {
        println!("cargo:warning=Using cached {label}: {dest:?}");
        return;
    }

    println!("cargo:warning=Downloading {label} from {url}");

    let response = ureq::get(url)
        .call()
        .unwrap_or_else(|e| panic!("Failed to download {label} from {url}: {e}"));

    let tmp_path = dest.with_file_name(format!(
        "{}.tmp",
        dest.file_name().unwrap().to_string_lossy()
    ));

    let mut tmp_file = fs::File::create(&tmp_path)
        .unwrap_or_else(|e| panic!("Failed to create temp file {tmp_path:?}: {e}"));

    let (_, body) = response.into_parts();
    let mut reader = body.into_reader();

    io::copy(&mut reader, &mut tmp_file)
        .unwrap_or_else(|e| panic!("Failed to write {label} to temp file: {e}"));

    tmp_file
        .flush()
        .unwrap_or_else(|e| panic!("Failed to flush temp file for {label}: {e}"));

    drop(tmp_file);

    fs::rename(&tmp_path, dest)
        .unwrap_or_else(|e| panic!("Failed to rename temp file to {dest:?}: {e}"));

    println!("cargo:warning=Downloaded {label} to {dest:?}");
}
