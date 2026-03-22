use std::path::Path;

use anyhow::{Context, Result};

pub struct Encoding {
    pub ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
}

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    max_length: usize,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;

        Ok(Tokenizer {
            inner,
            max_length: 512, // arctic-embed-s max sequence length
        })
    }

    #[cfg(feature = "embed-model")]
    pub fn from_bytes(bytes: &[u8], max_length: usize) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer from bytes: {e}"))?;

        Ok(Tokenizer { inner, max_length })
    }

    pub fn encode(&self, text: &str) -> Result<Encoding> {
        let encoding = self
            .inner
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;

        let mut ids: Vec<u32> = encoding.get_ids().to_vec();
        let mut attention_mask: Vec<u32> = encoding.get_attention_mask().iter().map(|&x| x as u32).collect();

        // Truncate to max_length
        ids.truncate(self.max_length);
        attention_mask.truncate(self.max_length);

        Ok(Encoding {
            ids,
            attention_mask,
        })
    }

    pub fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Encoding>> {
        let encodings = self
            .inner
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("Batch tokenization failed: {e}"))?;

        let mut results = Vec::with_capacity(encodings.len());
        for encoding in &encodings {
            let mut ids: Vec<u32> = encoding.get_ids().to_vec();
            let mut attention_mask: Vec<u32> = encoding.get_attention_mask().iter().map(|&x| x as u32).collect();
            ids.truncate(self.max_length);
            attention_mask.truncate(self.max_length);
            results.push(Encoding {
                ids,
                attention_mask,
            });
        }
        Ok(results)
    }

    /// Count tokens in a text string.
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;
        Ok(encoding.get_ids().len())
    }
}
