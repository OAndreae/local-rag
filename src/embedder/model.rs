use std::path::Path;

use anyhow::Result;
use ndarray::Array2;
use ort::session::Session;
use ort::value::Tensor;

pub struct OnnxModel {
    session: Session,
    dim: usize,
}

impl OnnxModel {
    pub fn load(model_path: &Path) -> Result<Self> {
        let mut builder = Session::builder()
            .map_err(|e| anyhow::anyhow!("Failed to create ONNX session builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("Failed to set thread count: {e}"))?;

        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load ONNX model from {}: {e}", model_path.display()))?;

        // For snowflake-arctic-embed-s the output dimension is 384
        let dim = 384;

        Ok(OnnxModel { session, dim })
    }

    #[cfg(feature = "embed-model")]
    pub fn from_bytes(bytes: &'static [u8], dim: usize) -> Result<Self> {
        let session = Session::builder()
            .map_err(|e| anyhow::anyhow!("Failed to create ONNX session builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("Failed to set thread count: {e}"))?
            .commit_from_memory(bytes)
            .map_err(|e| anyhow::anyhow!("Failed to load ONNX model from bytes: {e}"))?;

        Ok(OnnxModel { session, dim })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Run inference on tokenised input, return the embedding vector.
    /// Applies mean pooling over token embeddings and L2 normalisation.
    pub fn infer(&mut self, input_ids: &[u32], attention_mask: &[u32]) -> Result<Vec<f32>> {
        let seq_len = input_ids.len();

        let ids_i64: Vec<i64> = input_ids.iter().map(|&x| x as i64).collect();
        let mask_i64: Vec<i64> = attention_mask.iter().map(|&x| x as i64).collect();
        let token_type_ids: Vec<i64> = vec![0i64; seq_len];

        let ids_array = Array2::from_shape_vec((1, seq_len), ids_i64)
            .map_err(|e| anyhow::anyhow!("Failed to create input_ids array: {e}"))?;
        let mask_array = Array2::from_shape_vec((1, seq_len), mask_i64)
            .map_err(|e| anyhow::anyhow!("Failed to create attention_mask array: {e}"))?;
        let type_array = Array2::from_shape_vec((1, seq_len), token_type_ids)
            .map_err(|e| anyhow::anyhow!("Failed to create token_type_ids array: {e}"))?;

        let ids_tensor = Tensor::<i64>::from_array(ids_array)
            .map_err(|e| anyhow::anyhow!("Failed to create ids tensor: {e}"))?;
        let mask_tensor = Tensor::<i64>::from_array(mask_array)
            .map_err(|e| anyhow::anyhow!("Failed to create mask tensor: {e}"))?;
        let type_tensor = Tensor::<i64>::from_array(type_array)
            .map_err(|e| anyhow::anyhow!("Failed to create type_ids tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![ids_tensor, mask_tensor, type_tensor])
            .map_err(|e| anyhow::anyhow!("ONNX inference failed: {e}"))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract output tensor: {e}"))?;

        // shape is &[i64] via Deref
        let ndim = shape.len();

        if ndim == 3 {
            // Output shape: (1, seq_len, dim) — token embeddings, apply mean pooling
            let actual_seq = shape[1] as usize;
            let actual_dim = shape[2] as usize;

            let mask_f32: Vec<f32> = attention_mask.iter().map(|&x| x as f32).collect();
            let mask_sum: f32 = mask_f32.iter().sum::<f32>().max(1.0);

            let mut pooled = vec![0f32; actual_dim];
            for (token_idx, &mask_val) in mask_f32.iter().enumerate().take(actual_seq) {
                if mask_val > 0.0 {
                    let offset = token_idx * actual_dim;
                    for d in 0..actual_dim {
                        pooled[d] += data[offset + d];
                    }
                }
            }

            for v in &mut pooled {
                *v /= mask_sum;
            }

            l2_normalize(&mut pooled);
            Ok(pooled)
        } else if ndim == 2 {
            // Already pooled: (1, dim)
            let actual_dim = shape[1] as usize;
            let mut embedding: Vec<f32> = data[..actual_dim].to_vec();
            l2_normalize(&mut embedding);
            Ok(embedding)
        } else {
            anyhow::bail!("Unexpected output shape: {:?}", &shape[..]);
        }
    }
}

fn l2_normalize(vec: &mut [f32]) {
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in vec.iter_mut() {
            *v /= norm;
        }
    }
}
