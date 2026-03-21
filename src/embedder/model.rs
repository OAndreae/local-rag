use std::path::Path;

use anyhow::{Context, Result};
use ndarray::{Array1, Array2, Axis};
use ort::session::Session;

pub struct OnnxModel {
    session: Session,
    dim: usize,
}

impl OnnxModel {
    pub fn load(model_path: &Path) -> Result<Self> {
        let session = Session::builder()
            .context("Failed to create ONNX session builder")?
            .with_intra_threads(4)
            .context("Failed to set thread count")?
            .commit_from_file(model_path)
            .with_context(|| format!("Failed to load ONNX model from {}", model_path.display()))?;

        // Determine output dimension from model metadata
        // For snowflake-arctic-embed-s it's 384
        let dim = 384;

        Ok(OnnxModel { session, dim })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Run inference on tokenised input, return the embedding vector.
    /// Applies mean pooling over token embeddings and L2 normalisation.
    pub fn infer(&self, input_ids: &[u32], attention_mask: &[u32]) -> Result<Vec<f32>> {
        let seq_len = input_ids.len();

        let ids_i64: Vec<i64> = input_ids.iter().map(|&x| x as i64).collect();
        let mask_i64: Vec<i64> = attention_mask.iter().map(|&x| x as i64).collect();
        let token_type_ids: Vec<i64> = vec![0i64; seq_len];

        let ids_array = Array2::from_shape_vec((1, seq_len), ids_i64)
            .context("Failed to create input_ids array")?;
        let mask_array = Array2::from_shape_vec((1, seq_len), mask_i64)
            .context("Failed to create attention_mask array")?;
        let type_array = Array2::from_shape_vec((1, seq_len), token_type_ids)
            .context("Failed to create token_type_ids array")?;

        let outputs = self
            .session
            .run(ort::inputs![ids_array, mask_array, type_array]?)
            .context("ONNX inference failed")?;

        // Output shape: (1, seq_len, dim) — token embeddings
        let output = outputs[0]
            .try_extract_tensor::<f32>()
            .context("Failed to extract output tensor")?;

        let output_view = output.view();
        let shape = output_view.shape();

        if shape.len() == 3 {
            // Mean pooling: average over tokens, weighted by attention mask
            let embeddings = output_view.index_axis(Axis(0), 0); // (seq_len, dim)
            let mask_f32: Vec<f32> = attention_mask.iter().map(|&x| x as f32).collect();
            let mask_sum: f32 = mask_f32.iter().sum::<f32>().max(1.0);

            let mut pooled = vec![0f32; self.dim];
            for (token_idx, &mask_val) in mask_f32.iter().enumerate() {
                if mask_val > 0.0 {
                    for d in 0..self.dim {
                        pooled[d] += embeddings[[token_idx, d]];
                    }
                }
            }

            // Divide by mask sum
            for v in &mut pooled {
                *v /= mask_sum;
            }

            // L2 normalise
            l2_normalize(&mut pooled);

            Ok(pooled)
        } else if shape.len() == 2 {
            // Already pooled: (1, dim)
            let mut embedding: Vec<f32> = output_view
                .index_axis(Axis(0), 0)
                .iter()
                .copied()
                .collect();
            l2_normalize(&mut embedding);
            Ok(embedding)
        } else {
            anyhow::bail!("Unexpected output shape: {:?}", shape);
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
