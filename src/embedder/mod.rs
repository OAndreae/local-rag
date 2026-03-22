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
            tracing::debug!("Using embedded model: {MODEL_REPO_ID}");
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
            let model_dir = models_dir.join("all-MiniLM-L6-v2");
            tracing::debug!("Using ONNX model: {}", download::MODEL_REPO);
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
        // Cap sub-batch size so the ONNX BFCArena reaches its high-water mark on
        // the first call and stays stable, rather than growing with every new
        // largest batch encountered.
        const MAX_BATCH: usize = 8;
        match &mut self.inner {
            #[cfg(feature = "onnx")]
            EmbedderInner::Onnx { model, tokenizer } => {
                let mut results = Vec::with_capacity(texts.len());
                for sub_batch in texts.chunks(MAX_BATCH) {
                    let encodings = tokenizer.encode_batch(sub_batch)?;
                    results.extend(model.infer_batch(&encodings)?);
                }
                Ok(results)
            }
            EmbedderInner::Hash(h) => Ok(texts.iter().map(|t| h.embed(t)).collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embed_batch_returns_one_embedding_per_text() {
        let mut embedder = Embedder {
            inner: EmbedderInner::Hash(hash_embedder::HashEmbedder::new(384)),
        };
        let texts = vec!["hello", "world", "foo"];
        let embeddings = embedder.embed_batch(&texts).unwrap();
        assert_eq!(embeddings.len(), texts.len());
        for emb in &embeddings {
            assert_eq!(emb.len(), 384);
        }
    }
}
