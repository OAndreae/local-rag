#[cfg(feature = "onnx")]
pub mod download;
#[cfg(feature = "onnx")]
pub mod model;
#[cfg(feature = "onnx")]
pub mod tokenizer;

#[cfg(feature = "embed-model")]
include!(concat!(env!("OUT_DIR"), "/model_config.rs"));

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
    /// Load the embedder.
    ///
    /// - With `embed-model` feature: uses the model embedded at compile time (no I/O).
    /// - With `onnx` only: downloads and loads the ONNX model at runtime.
    /// - With neither: falls back to a hash-based embedder.
    pub fn load(models_dir: &Path) -> Result<Self> {
        // Branch 1: model embedded at compile time.
        #[cfg(feature = "embed-model")]
        {
            let _ = models_dir;
            let tokenizer =
                tokenizer::Tokenizer::from_bytes(MODEL_TOKENIZER_BYTES, MODEL_MAX_SEQ_LEN)?;
            let model = model::OnnxModel::from_bytes(MODEL_ONNX_BYTES, EMBEDDING_DIM)?;
            return Ok(Embedder {
                inner: EmbedderInner::Onnx { model, tokenizer },
            });
        }

        // Branch 2: ONNX with runtime download (existing behaviour).
        #[cfg(all(feature = "onnx", not(feature = "embed-model")))]
        {
            let model_dir = models_dir.join("snowflake-arctic-embed-s");
            if !model_dir.join("model.onnx").exists()
                || !model_dir.join("tokenizer.json").exists()
            {
                download::download_model(&model_dir)?;
            }
            let tokenizer = tokenizer::Tokenizer::load(&model_dir.join("tokenizer.json"))?;
            let model = model::OnnxModel::load(&model_dir.join("model.onnx"))?;
            return Ok(Embedder {
                inner: EmbedderInner::Onnx { model, tokenizer },
            });
        }

        // Branch 3: no ONNX — hash-based fallback.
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
