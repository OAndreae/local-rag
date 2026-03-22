#[cfg(feature = "onnx")]
pub mod download;
#[cfg(feature = "onnx")]
pub mod model;
#[cfg(feature = "onnx")]
pub mod tokenizer;

mod hash_embedder;

use std::path::Path;

use anyhow::Result;

/// Unified embedder interface.
/// Uses ONNX model when compiled with `--features onnx`, otherwise falls back
/// to a deterministic hash-based embedder that produces useful (though less
/// semantically rich) vectors for testing and development.
pub struct Embedder {
    inner: EmbedderInner,
}

enum EmbedderInner {
    #[cfg(feature = "onnx")]
    Onnx {
        model: model::OnnxModel,
        tokenizer: tokenizer::Tokenizer,
    },
    Hash(hash_embedder::HashEmbedder),
}

impl Embedder {
    /// Load the embedder. With `onnx` feature, downloads and loads the ONNX model.
    /// Without it, uses a hash-based fallback.
    pub fn load(models_dir: &Path) -> Result<Self> {
        #[cfg(feature = "onnx")]
        {
            let model_dir = models_dir.join("snowflake-arctic-embed-s");
            if !model_dir.join("model.onnx").exists() || !model_dir.join("tokenizer.json").exists() {
                download::download_model(&model_dir)?;
            }
            let tokenizer = tokenizer::Tokenizer::load(&model_dir.join("tokenizer.json"))?;
            let model = model::OnnxModel::load(&model_dir.join("model.onnx"))?;
            Ok(Embedder {
                inner: EmbedderInner::Onnx { model, tokenizer },
            })
        }

        #[cfg(not(feature = "onnx"))]
        {
            let _ = models_dir;
            tracing::info!("ONNX feature not enabled; using hash-based embedder");
            Ok(Embedder {
                inner: EmbedderInner::Hash(hash_embedder::HashEmbedder::new(384)),
            })
        }
    }

    pub fn dim(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "onnx")]
            EmbedderInner::Onnx { model, .. } => model.dim(),
            EmbedderInner::Hash(h) => h.dim(),
        }
    }

    pub fn embed_one(&mut self, text: &str) -> Result<Vec<f32>> {
        match &mut self.inner {
            #[cfg(feature = "onnx")]
            EmbedderInner::Onnx { model, tokenizer } => {
                let enc = tokenizer.encode(text)?;
                model.infer(&enc.ids, &enc.attention_mask)
            }
            EmbedderInner::Hash(h) => Ok(h.embed(text)),
        }
    }

    pub fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        match &mut self.inner {
            #[cfg(feature = "onnx")]
            EmbedderInner::Onnx { model, tokenizer } => {
                let encodings = tokenizer.encode_batch(texts)?;
                let mut results = Vec::with_capacity(texts.len());
                for enc in &encodings {
                    let emb = model.infer(&enc.ids, &enc.attention_mask)?;
                    results.push(emb);
                }
                Ok(results)
            }
            EmbedderInner::Hash(h) => Ok(texts.iter().map(|t| h.embed(t)).collect()),
        }
    }
}
