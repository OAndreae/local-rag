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
            .with_intra_threads(intra_thread_count())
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
            .with_intra_threads(intra_thread_count())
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

    /// Run inference on a batch of tokenised inputs.
    /// Sequences are padded to the length of the longest sequence in the batch.
    /// Returns one embedding vector per input.
    pub fn infer_batch(
        &mut self,
        encodings: &[crate::embedder::tokenizer::Encoding],
    ) -> Result<Vec<Vec<f32>>> {
        if encodings.is_empty() {
            return Ok(vec![]);
        }

        let batch_size = encodings.len();
        let max_len = encodings.iter().map(|e| e.ids.len()).max().unwrap_or(0);

        // Pad all sequences to max_len
        let mut ids_flat: Vec<i64> = Vec::with_capacity(batch_size * max_len);
        let mut mask_flat: Vec<i64> = Vec::with_capacity(batch_size * max_len);
        let type_flat: Vec<i64> = vec![0i64; batch_size * max_len];

        for enc in encodings {
            let seq_len = enc.ids.len();
            for &id in &enc.ids {
                ids_flat.push(id as i64);
            }
            ids_flat.extend(std::iter::repeat(0i64).take(max_len - seq_len));

            for &m in &enc.attention_mask {
                mask_flat.push(m as i64);
            }
            mask_flat.extend(std::iter::repeat(0i64).take(max_len - seq_len));
        }

        let ids_array = Array2::from_shape_vec((batch_size, max_len), ids_flat)
            .map_err(|e| anyhow::anyhow!("Failed to create batched input_ids: {e}"))?;
        let mask_array = Array2::from_shape_vec((batch_size, max_len), mask_flat)
            .map_err(|e| anyhow::anyhow!("Failed to create batched attention_mask: {e}"))?;
        let type_array = Array2::from_shape_vec((batch_size, max_len), type_flat)
            .map_err(|e| anyhow::anyhow!("Failed to create batched token_type_ids: {e}"))?;

        let ids_tensor = Tensor::<i64>::from_array(ids_array)
            .map_err(|e| anyhow::anyhow!("Failed to create ids tensor: {e}"))?;
        let mask_tensor = Tensor::<i64>::from_array(mask_array)
            .map_err(|e| anyhow::anyhow!("Failed to create mask tensor: {e}"))?;
        let type_tensor = Tensor::<i64>::from_array(type_array)
            .map_err(|e| anyhow::anyhow!("Failed to create type_ids tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![ids_tensor, mask_tensor, type_tensor])
            .map_err(|e| anyhow::anyhow!("Batched ONNX inference failed: {e}"))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract batched output tensor: {e}"))?;

        // shape is (batch_size, seq_len, dim) or (batch_size, dim)
        let mut embeddings = Vec::with_capacity(batch_size);

        if shape.len() == 3 {
            let actual_dim = shape[2] as usize;
            for (i, enc) in encodings.iter().enumerate() {
                let mask_f32: Vec<f32> = enc.attention_mask.iter().map(|&x| x as f32).collect();
                let mask_sum = mask_f32.iter().sum::<f32>().max(1.0);
                let mut pooled = vec![0f32; actual_dim];
                for (token_idx, &mask_val) in mask_f32.iter().enumerate() {
                    if mask_val > 0.0 {
                        let offset = i * max_len * actual_dim + token_idx * actual_dim;
                        for d in 0..actual_dim {
                            pooled[d] += data[offset + d];
                        }
                    }
                }
                for v in &mut pooled {
                    *v /= mask_sum;
                }
                l2_normalize(&mut pooled);
                embeddings.push(pooled);
            }
        } else if shape.len() == 2 {
            let actual_dim = shape[1] as usize;
            for i in 0..batch_size {
                let offset = i * actual_dim;
                let mut emb = data[offset..offset + actual_dim].to_vec();
                l2_normalize(&mut emb);
                embeddings.push(emb);
            }
        } else {
            anyhow::bail!("Unexpected batched output shape: {:?}", &shape[..]);
        }

        Ok(embeddings)
    }
}

fn intra_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

fn l2_normalize(vec: &mut [f32]) {
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in vec.iter_mut() {
            *v /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::tokenizer::Encoding;

    fn dummy_encoding(ids: Vec<u32>) -> Encoding {
        let len = ids.len();
        Encoding {
            ids,
            attention_mask: vec![1u32; len],
        }
    }

    #[test]
    fn intra_thread_count_is_positive() {
        assert!(intra_thread_count() >= 1);
    }

    #[test]
    fn intra_thread_count_matches_available_parallelism() {
        let expected = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        assert_eq!(intra_thread_count(), expected);
    }

    #[test]
    #[ignore = "requires downloaded ONNX model"]
    fn infer_batch_matches_individual_infer() {
        let model_dir = std::path::PathBuf::from(env!("HOME"))
            .join(".local/share/local-rag/models/snowflake-arctic-embed-s");
        let mut model = OnnxModel::load(&model_dir.join("model.onnx")).unwrap();

        let enc_a = dummy_encoding(vec![101, 7592, 102]);
        let enc_b = dummy_encoding(vec![101, 2088, 102]);

        let single_a = model.infer(&enc_a.ids, &enc_a.attention_mask).unwrap();
        let single_b = model.infer(&enc_b.ids, &enc_b.attention_mask).unwrap();

        let batched = model.infer_batch(&[enc_a, enc_b]).unwrap();

        let eps = 1e-5f32;
        for (s, b) in single_a.iter().zip(batched[0].iter()) {
            assert!((s - b).abs() < eps, "batch[0] diverges from single: {s} vs {b}");
        }
        for (s, b) in single_b.iter().zip(batched[1].iter()) {
            assert!((s - b).abs() < eps, "batch[1] diverges from single: {s} vs {b}");
        }
    }

    #[test]
    #[ignore = "requires downloaded ONNX model"]
    fn infer_batch_handles_empty_input() {
        let model_dir = std::path::PathBuf::from(env!("HOME"))
            .join(".local/share/local-rag/models/snowflake-arctic-embed-s");
        let mut model = OnnxModel::load(&model_dir.join("model.onnx")).unwrap();
        let result = model.infer_batch(&[]).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    #[ignore = "requires downloaded ONNX model"]
    fn infer_batch_handles_variable_length_sequences() {
        let model_dir = std::path::PathBuf::from(env!("HOME"))
            .join(".local/share/local-rag/models/snowflake-arctic-embed-s");
        let mut model = OnnxModel::load(&model_dir.join("model.onnx")).unwrap();

        let short = dummy_encoding(vec![101, 102]);
        let long = dummy_encoding(vec![101, 2054, 2003, 4010, 102]);

        let result = model.infer_batch(&[short, long]).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].len(), 384);
        assert_eq!(result[1].len(), 384);
    }
}
