/// A deterministic hash-based embedder that maps text to fixed-dimension vectors.
///
/// This is NOT a semantic embedder — it uses character n-gram hashing to produce
/// vectors that capture lexical similarity. It serves as a functional fallback
/// when the ONNX runtime is unavailable (e.g., CI, development, testing).
///
/// Properties:
/// - Deterministic: same input always produces same output
/// - Lexically similar texts produce somewhat similar vectors
/// - No external dependencies or model downloads needed
/// - Vectors are L2-normalized
pub struct HashEmbedder {
    dim: usize,
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        HashEmbedder { dim }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Embed text into a fixed-dimension vector using n-gram hashing.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dim];
        let text_lower = text.to_lowercase();

        // Use character trigrams hashed into the vector space
        let chars: Vec<char> = text_lower.chars().collect();
        if chars.len() < 3 {
            // For very short text, hash the whole thing
            let hash = blake3::hash(text_lower.as_bytes());
            let hash_bytes = hash.as_bytes();
            for (i, chunk) in hash_bytes.chunks(4).enumerate() {
                if i < self.dim {
                    let val = i32::from_le_bytes([
                        chunk[0],
                        chunk.get(1).copied().unwrap_or(0),
                        chunk.get(2).copied().unwrap_or(0),
                        chunk.get(3).copied().unwrap_or(0),
                    ]);
                    vec[i] = val as f32;
                }
            }
        } else {
            // Hash each trigram and accumulate
            for window in chars.windows(3) {
                let trigram: String = window.iter().collect();
                let hash = blake3::hash(trigram.as_bytes());
                let hash_bytes = hash.as_bytes();

                // Use first 8 bytes for index and value
                let idx_bytes = [hash_bytes[0], hash_bytes[1]];
                let val_bytes = [hash_bytes[2], hash_bytes[3], hash_bytes[4], hash_bytes[5]];

                let idx = u16::from_le_bytes(idx_bytes) as usize % self.dim;
                let val = i32::from_le_bytes([val_bytes[0], val_bytes[1], val_bytes[2], val_bytes[3]]);
                vec[idx] += val as f32 / i32::MAX as f32;
            }

            // Also add word-level unigrams for better coverage
            for word in text_lower.split_whitespace() {
                let hash = blake3::hash(word.as_bytes());
                let hash_bytes = hash.as_bytes();
                let idx = u16::from_le_bytes([hash_bytes[0], hash_bytes[1]]) as usize % self.dim;
                let val = i32::from_le_bytes([hash_bytes[2], hash_bytes[3], hash_bytes[4], hash_bytes[5]]);
                vec[idx] += val as f32 / i32::MAX as f32;
            }
        }

        // L2 normalize
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }

        vec
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deterministic() {
        let emb = HashEmbedder::new(128);
        let v1 = emb.embed("hello world");
        let v2 = emb.embed("hello world");
        assert_eq!(v1, v2);
    }

    #[test]
    fn test_correct_dimension() {
        let emb = HashEmbedder::new(384);
        let v = emb.embed("test text");
        assert_eq!(v.len(), 384);
    }

    #[test]
    fn test_normalized() {
        let emb = HashEmbedder::new(384);
        let v = emb.embed("some text to embed");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "Vector should be L2-normalized, got norm={norm}");
    }

    #[test]
    fn test_similar_texts_closer() {
        let emb = HashEmbedder::new(384);
        let v1 = emb.embed("the quick brown fox");
        let v2 = emb.embed("the quick brown dog");
        let v3 = emb.embed("quantum mechanics theory");

        let sim_close = cosine_sim(&v1, &v2);
        let sim_far = cosine_sim(&v1, &v3);
        assert!(
            sim_close > sim_far,
            "Similar texts should have higher cosine similarity: close={sim_close} vs far={sim_far}"
        );
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}
