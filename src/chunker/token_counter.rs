/// Estimate token count using whitespace heuristic.
/// Roughly 1 token per 0.75 words for English text.
pub fn estimate_tokens(text: &str) -> usize {
    let words = text.split_whitespace().count();
    // Slightly over-estimate to be safe
    (words as f64 * 1.33).ceil() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_tokens_empty() {
        assert_eq!(estimate_tokens(""), 0);
    }

    #[test]
    fn test_estimate_tokens_single_word() {
        assert!(estimate_tokens("hello") >= 1);
    }

    #[test]
    fn test_estimate_tokens_sentence() {
        let count = estimate_tokens("The quick brown fox jumps over the lazy dog");
        // 9 words → ~12 tokens
        assert!(count >= 9);
        assert!(count <= 20);
    }
}
