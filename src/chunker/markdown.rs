use std::path::Path;

use pulldown_cmark::{Event, HeadingLevel, Parser, Tag, TagEnd};

use super::token_counter::estimate_tokens;
use super::{Chunk, ChunkMeta, ChunkerConfig};

/// Parse markdown and split into semantic chunks.
///
/// Respects heading boundaries, keeps code blocks atomic, and splits
/// long sections on paragraph boundaries.
pub fn chunk_markdown(content: &str, file: &Path, config: &ChunkerConfig) -> Vec<Chunk> {
    let parser = Parser::new(content);

    let mut chunks = Vec::new();
    let mut heading_stack: Vec<(HeadingLevel, String)> = Vec::new();
    let mut current_text = String::new();
    let mut current_line_start = 1u32;
    let mut line_counter = 1u32;
    let mut in_heading = false;
    let mut current_heading_text = String::new();
    let mut current_heading_level: Option<HeadingLevel> = None;
    let mut in_code_block = false;
    let mut code_block_text = String::new();

    for event in parser {
        match event {
            Event::Start(Tag::Heading { level, .. }) => {
                // Flush current section before starting a new heading
                if !current_text.is_empty() {
                    flush_section(
                        &mut chunks,
                        &current_text,
                        file,
                        &heading_stack,
                        current_line_start,
                        line_counter,
                        config,
                    );
                    current_text.clear();
                }
                in_heading = true;
                current_heading_text.clear();
                current_heading_level = Some(level);
                current_line_start = line_counter;
            }
            Event::End(TagEnd::Heading(_)) => {
                in_heading = false;
                if let Some(level) = current_heading_level.take() {
                    // Pop headings of same or lower level
                    while heading_stack
                        .last()
                        .is_some_and(|(l, _)| *l >= level)
                    {
                        heading_stack.pop();
                    }
                    heading_stack.push((level, current_heading_text.clone()));
                }
                // Add heading text to current section
                current_text.push_str("# ");
                current_text.push_str(&current_heading_text);
                current_text.push('\n');
            }
            Event::Start(Tag::CodeBlock(_)) => {
                in_code_block = true;
                code_block_text.clear();
                code_block_text.push_str("```\n");
            }
            Event::End(TagEnd::CodeBlock) => {
                in_code_block = false;
                code_block_text.push_str("```\n");
                current_text.push_str(&code_block_text);
                code_block_text.clear();
            }
            Event::Text(text) | Event::Code(text) => {
                let text_str = text.as_ref();
                line_counter += text_str.matches('\n').count() as u32;

                if in_heading {
                    current_heading_text.push_str(text_str);
                } else if in_code_block {
                    code_block_text.push_str(text_str);
                } else {
                    current_text.push_str(text_str);
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                line_counter += 1;
                if in_heading {
                    current_heading_text.push(' ');
                } else if in_code_block {
                    code_block_text.push('\n');
                } else {
                    current_text.push('\n');
                }
            }
            Event::End(TagEnd::Paragraph) => {
                if !in_code_block && !in_heading {
                    current_text.push_str("\n\n");
                }
            }
            _ => {}
        }
    }

    // Flush remaining content
    if !current_text.is_empty() {
        flush_section(
            &mut chunks,
            &current_text,
            file,
            &heading_stack,
            current_line_start,
            line_counter,
            config,
        );
    }

    // Handle edge case: empty file produces no chunks
    if chunks.is_empty() && !content.trim().is_empty() {
        chunks.push(Chunk {
            text: content.to_string(),
            meta: ChunkMeta {
                file: file.to_path_buf(),
                heading_path: vec![],
                line_start: 1,
                line_end: content.lines().count() as u32,
            },
        });
    }

    chunks
}

fn flush_section(
    chunks: &mut Vec<Chunk>,
    text: &str,
    file: &Path,
    heading_stack: &[(HeadingLevel, String)],
    line_start: u32,
    line_end: u32,
    config: &ChunkerConfig,
) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }

    let tokens = estimate_tokens(trimmed);
    let heading_path: Vec<String> = heading_stack.iter().map(|(_, h)| h.clone()).collect();

    if tokens <= config.max_tokens {
        chunks.push(Chunk {
            text: trimmed.to_string(),
            meta: ChunkMeta {
                file: file.to_path_buf(),
                heading_path,
                line_start,
                line_end,
            },
        });
    } else {
        // Split on paragraph boundaries
        split_large_section(chunks, trimmed, file, &heading_path, line_start, config);
    }
}

fn split_large_section(
    chunks: &mut Vec<Chunk>,
    text: &str,
    file: &Path,
    heading_path: &[String],
    base_line: u32,
    config: &ChunkerConfig,
) {
    let paragraphs: Vec<&str> = text.split("\n\n").collect();
    let mut current_chunk = String::new();
    let mut chunk_line_start = base_line;
    let mut current_line = base_line;

    for para in paragraphs {
        let para_tokens = estimate_tokens(para);
        let current_tokens = estimate_tokens(&current_chunk);

        if current_tokens + para_tokens > config.max_tokens && !current_chunk.is_empty() {
            // Flush current chunk
            let trimmed = current_chunk.trim();
            if !trimmed.is_empty() {
                chunks.push(Chunk {
                    text: trimmed.to_string(),
                    meta: ChunkMeta {
                        file: file.to_path_buf(),
                        heading_path: heading_path.to_vec(),
                        line_start: chunk_line_start,
                        line_end: current_line,
                    },
                });
            }
            // Start new chunk, optionally with overlap
            let overlap = get_overlap_text(trimmed, config.overlap_tokens);
            current_chunk = overlap;
            chunk_line_start = current_line;
        }

        if !current_chunk.is_empty() {
            current_chunk.push_str("\n\n");
        }
        current_chunk.push_str(para);
        current_line += para.matches('\n').count() as u32 + 2;
    }

    // Flush remainder
    let trimmed = current_chunk.trim();
    if !trimmed.is_empty() {
        chunks.push(Chunk {
            text: trimmed.to_string(),
            meta: ChunkMeta {
                file: file.to_path_buf(),
                heading_path: heading_path.to_vec(),
                line_start: chunk_line_start,
                line_end: current_line,
            },
        });
    }
}

/// Get the last `target_tokens` worth of text from a string for overlap.
fn get_overlap_text(text: &str, target_tokens: usize) -> String {
    if target_tokens == 0 {
        return String::new();
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    // Approximate: target_tokens ≈ words * 1.33, so words ≈ target_tokens * 0.75
    let word_count = (target_tokens as f64 * 0.75).ceil() as usize;
    if words.len() <= word_count {
        return text.to_string();
    }
    words[words.len() - word_count..].join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_markdown() {
        let md = "# Hello\n\nThis is a paragraph.\n\n## World\n\nAnother paragraph.\n";
        let config = ChunkerConfig::default();
        let chunks = chunk_markdown(md, Path::new("test.md"), &config);
        assert!(chunks.len() >= 2, "Expected at least 2 chunks, got {}", chunks.len());
        assert!(chunks[0].text.contains("Hello"));
        assert!(chunks[1].text.contains("World"));
    }

    #[test]
    fn test_code_block_atomic() {
        let md = "# Code\n\n```rust\nfn main() {\n    println!(\"hello\");\n}\n```\n";
        let config = ChunkerConfig::default();
        let chunks = chunk_markdown(md, Path::new("test.md"), &config);
        assert!(!chunks.is_empty());
        // Code block should be in a single chunk
        let code_chunk = chunks.iter().find(|c| c.text.contains("fn main")).unwrap();
        assert!(code_chunk.text.contains("println!"));
    }

    #[test]
    fn test_heading_path() {
        let md = "# Top\n\n## Sub\n\nContent here.\n";
        let config = ChunkerConfig::default();
        let chunks = chunk_markdown(md, Path::new("test.md"), &config);
        let sub_chunk = chunks.iter().find(|c| c.text.contains("Content")).unwrap();
        assert_eq!(sub_chunk.meta.heading_path, vec!["Top", "Sub"]);
    }

    #[test]
    fn test_empty_file() {
        let config = ChunkerConfig::default();
        let chunks = chunk_markdown("", Path::new("empty.md"), &config);
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_large_section_splits() {
        let mut md = "# Big Section\n\n".to_string();
        for i in 0..100 {
            md.push_str(&format!("This is paragraph number {i} with enough words to take up some token budget in our estimation system.\n\n"));
        }
        let config = ChunkerConfig {
            max_tokens: 100,
            overlap_tokens: 10,
        };
        let chunks = chunk_markdown(&md, Path::new("big.md"), &config);
        assert!(
            chunks.len() > 1,
            "Large section should be split into multiple chunks"
        );
    }
}
