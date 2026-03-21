use std::path::PathBuf;

use anyhow::{bail, Result};

/// Derives a CWD-relative clone destination from an HTTPS URL by stripping
/// the last path segment and removing any `.git` suffix.
pub(crate) fn derive_dest(url: &str) -> Result<PathBuf> {
    // Strip the scheme (e.g. "https://") to isolate host + path.
    let after_scheme = url
        .find("://")
        .map(|i| &url[i + 3..])
        .unwrap_or(url);

    // The first component is the host; everything after is the path.
    let path_part = after_scheme
        .trim_end_matches('/')
        .splitn(2, '/')
        .nth(1)
        .unwrap_or("");

    let segment = path_part
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("")
        .trim_end_matches(".git");

    if segment.is_empty() {
        bail!(
            "cannot derive a destination name from URL `{url}`; \
             use `--dest` to specify one explicitly"
        );
    }

    Ok(PathBuf::from(segment))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_derive_dest_standard() {
        assert_eq!(
            derive_dest("https://github.com/reactjs/react.dev").unwrap(),
            PathBuf::from("react.dev")
        );
    }

    #[test]
    fn test_derive_dest_strips_git_suffix() {
        assert_eq!(
            derive_dest("https://github.com/foo/bar.git").unwrap(),
            PathBuf::from("bar")
        );
    }

    #[test]
    fn test_derive_dest_trailing_slash() {
        assert_eq!(
            derive_dest("https://github.com/foo/bar/").unwrap(),
            PathBuf::from("bar")
        );
    }

    #[test]
    fn test_derive_dest_no_path_segment_errors() {
        let err = derive_dest("https://github.com").unwrap_err();
        assert!(err.to_string().contains("cannot derive a destination name"));
    }

    #[test]
    fn test_derive_dest_empty_segment_errors() {
        let err = derive_dest("https://github.com/").unwrap_err();
        assert!(err.to_string().contains("cannot derive a destination name"));
    }
}
