use serde::Serialize;

use super::search::SearchResult;

pub enum OutputFormat {
    Json,
    Text,
}

#[derive(Serialize)]
struct JsonResult {
    repo: String,
    file: String,
    heading_path: Vec<String>,
    text: String,
    score: f32,
    line_start: u32,
    line_end: u32,
}

pub fn format_results(results: &[SearchResult], format: OutputFormat) -> String {
    match format {
        OutputFormat::Json => format_json(results),
        OutputFormat::Text => format_text(results),
    }
}

fn format_json(results: &[SearchResult]) -> String {
    let json_results: Vec<JsonResult> = results
        .iter()
        .map(|r| JsonResult {
            repo: r.repo_name.clone(),
            file: r.file.to_string_lossy().into_owned(),
            heading_path: r.heading_path.clone(),
            text: r.text.clone(),
            score: r.score,
            line_start: r.line_start,
            line_end: r.line_end,
        })
        .collect();

    serde_json::to_string_pretty(&json_results).unwrap_or_else(|_| "[]".to_string())
}

fn format_text(results: &[SearchResult]) -> String {
    if results.is_empty() {
        return "No results found.".to_string();
    }

    let mut output = String::new();
    for (i, r) in results.iter().enumerate() {
        output.push_str(&format!("--- Result {} (score: {:.4}) ---\n", i + 1, r.score));
        output.push_str(&format!(
            "File: {}:{}-{}\n",
            r.file.display(),
            r.line_start,
            r.line_end
        ));
        if !r.heading_path.is_empty() {
            output.push_str(&format!("Section: {}\n", r.heading_path.join(" > ")));
        }
        output.push_str(&format!("Repo: {}\n\n", r.repo_name));
        output.push_str(&r.text);
        output.push_str("\n\n");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn sample_results() -> Vec<SearchResult> {
        vec![
            SearchResult {
                repo_name: "test-repo".to_string(),
                file: PathBuf::from("docs/guide.md"),
                heading_path: vec!["Getting Started".to_string(), "Install".to_string()],
                text: "Run cargo install rag".to_string(),
                score: 0.95,
                line_start: 10,
                line_end: 12,
            },
            SearchResult {
                repo_name: "test-repo".to_string(),
                file: PathBuf::from("docs/api.md"),
                heading_path: vec!["API".to_string()],
                text: "The query endpoint accepts text.".to_string(),
                score: 0.82,
                line_start: 5,
                line_end: 7,
            },
        ]
    }

    #[test]
    fn test_format_text() {
        let results = sample_results();
        let output = format_text(&results);
        assert!(output.contains("Result 1"));
        assert!(output.contains("0.9500"));
        assert!(output.contains("Getting Started > Install"));
    }

    #[test]
    fn test_format_json() {
        let results = sample_results();
        let output = format_json(&results);
        let parsed: Vec<serde_json::Value> = serde_json::from_str(&output).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0]["score"], 0.95);
    }

    #[test]
    fn test_format_empty() {
        let output = format_text(&[]);
        assert_eq!(output, "No results found.");
    }
}
