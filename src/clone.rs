use std::path::{Path, PathBuf};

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

    let raw_segment = path_part
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("");

    let segment = raw_segment.strip_suffix(".git").unwrap_or(raw_segment);

    if segment.is_empty() {
        bail!(
            "cannot derive a destination name from URL `{url}`; \
             use `--dest` to specify one explicitly"
        );
    }

    Ok(PathBuf::from(segment))
}

enum CloneMethod {
    Https,
    // Ssh,  // future: handle ssh:// and git@ URLs
}

impl CloneMethod {
    fn from_url(url: &str) -> Result<Self> {
        if url.starts_with("https://") {
            return Ok(CloneMethod::Https);
        }
        bail!("unsupported URL scheme in `{url}`")
    }
}

/// Pull the latest changes into an existing git repository at `dest`.
///
/// `dest` is resolved against the process CWD.
/// Errors if `git` is not on PATH or the pull fails.
pub(crate) fn pull_repo(dest: &Path) -> Result<()> {
    let abs_dest = std::env::current_dir()?.join(dest);
    tracing::debug!("git -C {} pull", abs_dest.display());
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(&abs_dest)
        .arg("pull")
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                anyhow::anyhow!("`git` is required but was not found on PATH")
            } else {
                anyhow::anyhow!("failed to run git: {e}")
            }
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("git pull failed:\n{stderr}");
    }

    Ok(())
}

/// Clone a git repository at `url` into `dest`.
///
/// `dest` is resolved against the process CWD before the existence check.
/// Errors if `dest` already exists, `git` is not on PATH, or the clone fails.
pub(crate) fn clone_repo(url: &str, dest: &Path) -> Result<()> {
    let method = CloneMethod::from_url(url)?;

    let abs_dest = std::env::current_dir()?.join(dest);
    if abs_dest.exists() {
        bail!(
            "destination `{}` already exists; \
             remove it or use `--dest` to choose a different path",
            abs_dest.display()
        );
    }

    match method {
        CloneMethod::Https => clone_https(url, &abs_dest),
    }
}

fn clone_https(url: &str, dest: &Path) -> Result<()> {
    tracing::debug!("git clone --depth=1 {} {}", url, dest.display());
    let output = std::process::Command::new("git")
        .args(["clone", "--depth=1", url])
        .arg(dest)
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                anyhow::anyhow!("`git` is required but was not found on PATH")
            } else {
                anyhow::anyhow!("failed to run git: {e}")
            }
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("git clone failed:\n{stderr}");
    }

    Ok(())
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

    #[test]
    fn test_derive_dest_no_false_trim_of_git_chars() {
        // A repo literally named "git" must not be incorrectly trimmed to "".
        assert_eq!(
            derive_dest("https://github.com/foo/git").unwrap(),
            PathBuf::from("git")
        );
    }

    #[test]
    fn test_clone_repo_dest_already_exists_errors() {
        let dir = tempfile::tempdir().unwrap();
        // dest already exists — clone_repo should error before touching git
        let err = clone_repo("https://github.com/foo/bar", dir.path()).unwrap_err();
        assert!(err.to_string().contains("already exists"));
    }
}
