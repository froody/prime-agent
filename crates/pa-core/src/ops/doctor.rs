//! Offline environment and security self-check (`prime-agent doctor --env`):
//! zero network calls, zero API cost.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::auth::AuthStorage;

/// Disk usage threshold above which `doctor` emits a warning pointing to `gc`.
pub const DISK_WARN_BYTES: u64 = 1_000_000_000;

/// Pass/warn/fail outcome for one doctor check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DoctorStatus {
    Pass,
    Warn,
    Fail,
}

impl DoctorStatus {
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Pass => "✓",
            Self::Warn => "!",
            Self::Fail => "✗",
        }
    }
}

/// One diagnostic row in [`DoctorReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DoctorCheck {
    pub label: String,
    pub status: DoctorStatus,
    pub detail: String,
}

/// Complete offline environment diagnostic report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    /// Render the human-readable table for terminal display.
    #[must_use]
    pub fn format_text(&self, header: &str) -> String {
        let mut lines = Vec::with_capacity(self.checks.len() + 1);
        lines.push(header.to_string());
        for check in &self.checks {
            lines.push(format!(
                "  {} {:<16} {}",
                check.status.symbol(),
                check.label,
                check.detail
            ));
        }
        lines.join("\n")
    }
}

/// Remove credentials from a proxy URL before displaying it in support output.
/// Masks everything between `scheme://` and the last `@`, so passwords
/// containing `#`, `?`, `/`, or `@` are still redacted without URL parsing.
#[must_use]
pub fn redact_proxy_url(value: &str) -> String {
    let start = scheme_prefix_len(value);
    if let Some(at) = value.rfind('@') {
        if at >= start {
            return format!("{}***{}", &value[..start], &value[at..]);
        }
    }
    value.to_string()
}

fn scheme_prefix_len(value: &str) -> usize {
    let Some(pos) = value.find("://") else {
        return 0;
    };
    let scheme = &value[..pos];
    let mut chars = scheme.chars();
    let Some(first) = chars.next() else {
        return 0;
    };
    if !first.is_ascii_alphabetic() {
        return 0;
    }
    if chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) {
        pos + 3
    } else {
        0
    }
}

/// Format a byte count using compact binary units.
#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    let mut value = bytes as f64;
    for unit in ["B", "KB", "MB", "GB", "TB"] {
        if value < 1024.0 || unit == "TB" {
            if unit == "B" {
                return format!("{bytes} B");
            }
            return format!("{value:.1} {unit}");
        }
        value /= 1024.0;
    }
    format!("{bytes} B")
}

/// Recursively measure disk usage under `path` without following symlinks.
#[must_use]
pub fn dir_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        return 0;
    }
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let entry_path = entry.path();
            let Ok(entry_meta) = std::fs::symlink_metadata(&entry_path) else {
                continue;
            };
            if entry_meta.file_type().is_symlink() {
                continue;
            }
            if entry_meta.is_dir() {
                stack.push(entry_path);
            } else if entry_meta.is_file() {
                total = total.saturating_add(entry_meta.len());
            }
        }
    }
    total
}

fn find_on_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{binary}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

fn push_check(
    checks: &mut Vec<DoctorCheck>,
    ok: &mut bool,
    label: &str,
    status: DoctorStatus,
    detail: String,
) {
    if status == DoctorStatus::Fail {
        *ok = false;
    }
    checks.push(DoctorCheck {
        label: label.to_string(),
        status,
        detail,
    });
}

/// Run the offline environment, permissions, proxy, tools, and disk self-check
/// scoped to `agent_dir`. Makes zero network calls.
#[must_use]
pub fn run_env_doctor(agent_dir: &Path) -> DoctorReport {
    let mut checks = Vec::new();
    let mut ok = true;

    // 1. Git
    if let Some(git_bin) = find_on_path("git") {
        let version = Command::new(&git_bin)
            .arg("--version")
            .output()
            .ok()
            .filter(|out| out.status.success())
            .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| git_bin.display().to_string());
        push_check(&mut checks, &mut ok, "git", DoctorStatus::Pass, version);
    } else {
        push_check(
            &mut checks,
            &mut ok,
            "git",
            DoctorStatus::Warn,
            "not found on PATH".to_string(),
        );
    }

    // 2. Shell
    let shell_bin = find_on_path("bash").or_else(|| find_on_path("sh"));
    match shell_bin {
        Some(path) => push_check(
            &mut checks,
            &mut ok,
            "shell",
            DoctorStatus::Pass,
            path.display().to_string(),
        ),
        None => push_check(
            &mut checks,
            &mut ok,
            "shell",
            DoctorStatus::Fail,
            "neither bash nor sh found on PATH".to_string(),
        ),
    }

    // 3. Credentials & private file permissions
    let auth_path = agent_dir.join("auth.json");
    let has_stored_auth = auth_path.is_file() && !AuthStorage::create(auth_path).list().is_empty();
    let has_env_auth = [
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "PRIME_API_KEY",
        "OPENROUTER_API_KEY",
    ]
    .iter()
    .any(|var| std::env::var(var).is_ok_and(|v| !v.trim().is_empty()));

    if has_stored_auth || has_env_auth {
        let source = match (has_stored_auth, has_env_auth) {
            (true, true) => "configured (stored + environment)",
            (true, false) => "configured (stored)",
            (false, true) => "configured (environment)",
            (false, false) => unreachable!(),
        };
        push_check(
            &mut checks,
            &mut ok,
            "credentials",
            DoctorStatus::Pass,
            source.to_string(),
        );
    } else {
        push_check(
            &mut checks,
            &mut ok,
            "credentials",
            DoctorStatus::Warn,
            "no stored credentials or standard provider API key detected".to_string(),
        );
    }

    check_private_file_permissions(agent_dir, &mut checks, &mut ok);

    // 4. Proxy (redacted)
    let proxy_vars = ["HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY"];
    let proxies: Vec<String> = proxy_vars
        .iter()
        .filter_map(|key| {
            let val = std::env::var(key).ok().filter(|v| !v.trim().is_empty())?;
            Some(format!("{key}={}", redact_proxy_url(&val)))
        })
        .collect();
    push_check(
        &mut checks,
        &mut ok,
        "proxy",
        DoctorStatus::Pass,
        if proxies.is_empty() {
            "none".to_string()
        } else {
            proxies.join(", ")
        },
    );

    // 5. Tools
    let editor = std::env::var("VISUAL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            std::env::var("EDITOR")
                .ok()
                .filter(|v| !v.trim().is_empty())
        })
        .unwrap_or_else(|| "unset".to_string());
    let clipboard = if cfg!(target_os = "macos") {
        "pbpaste/osascript"
    } else if find_on_path("wl-paste").is_some() {
        "wl-paste"
    } else if find_on_path("xclip").is_some() {
        "xclip"
    } else {
        "none"
    };
    let uv = if find_on_path("uv").is_some() {
        "yes"
    } else {
        "no"
    };
    let node = if find_on_path("node").is_some() {
        "yes"
    } else {
        "no"
    };
    push_check(
        &mut checks,
        &mut ok,
        "tools",
        DoctorStatus::Pass,
        format!("editor={editor}, clipboard={clipboard}, uv={uv}, node={node}"),
    );

    // 6. Disk usage under agent_dir
    let buckets = ["sessions", "session-artifacts", "traces", "logs", "trash"];
    let mut total_bytes = 0u64;
    let mut parts = Vec::new();
    for bucket in buckets {
        let size = dir_bytes(&agent_dir.join(bucket));
        total_bytes = total_bytes.saturating_add(size);
        if size > 0 {
            parts.push(format!("{bucket} {}", format_bytes(size)));
        }
    }
    let disk_detail = if parts.is_empty() {
        "0 B (empty)".to_string()
    } else {
        let suffix = if total_bytes > DISK_WARN_BYTES {
            " — run `prime-agent gc`"
        } else {
            ""
        };
        format!(
            "{} ({}){suffix}",
            format_bytes(total_bytes),
            parts.join(", ")
        )
    };
    let disk_status = if total_bytes > DISK_WARN_BYTES {
        DoctorStatus::Warn
    } else {
        DoctorStatus::Pass
    };
    push_check(&mut checks, &mut ok, "disk", disk_status, disk_detail);

    DoctorReport { ok, checks }
}

#[cfg(unix)]
fn check_private_file_permissions(agent_dir: &Path, checks: &mut Vec<DoctorCheck>, ok: &mut bool) {
    use std::os::unix::fs::PermissionsExt;

    for name in ["auth.json", "mcp-oauth.json"] {
        let path = agent_dir.join(name);
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let mode = meta.permissions().mode() & 0o777;
        let safe = mode.trailing_zeros() >= 6;
        let detail = if safe {
            format!("mode 0o{mode:03o}")
        } else {
            format!(
                "mode 0o{mode:03o} (too open; run `chmod 600 {}`)",
                path.display()
            )
        };
        push_check(
            checks,
            ok,
            name,
            if safe {
                DoctorStatus::Pass
            } else {
                DoctorStatus::Fail
            },
            detail,
        );
    }
}

#[cfg(not(unix))]
fn check_private_file_permissions(
    _agent_dir: &Path,
    _checks: &mut Vec<DoctorCheck>,
    _ok: &mut bool,
) {
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn proxy_url_redacts_credentials_including_special_chars() {
        assert_eq!(
            redact_proxy_url("http://alice:s3cr@t#/?@proxy.corp:8080"),
            "http://***@proxy.corp:8080"
        );
        assert_eq!(
            redact_proxy_url("https://proxy.corp:8080"),
            "https://proxy.corp:8080"
        );
        assert_eq!(
            redact_proxy_url("user:pass@proxy.corp:3128"),
            "***@proxy.corp:3128"
        );
    }

    #[cfg(unix)]
    #[test]
    fn doctor_flags_world_readable_auth_file_and_reports_disk_usage() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().expect("tempdir");
        let auth_path = dir.path().join("auth.json");
        std::fs::write(
            &auth_path,
            r#"{"openai":{"type":"api_key","key":"sk-test"}}"#,
        )
        .expect("write auth");
        std::fs::set_permissions(&auth_path, std::fs::Permissions::from_mode(0o644))
            .expect("chmod 644");

        let sessions = dir.path().join("sessions");
        std::fs::create_dir_all(&sessions).expect("mkdir sessions");
        std::fs::write(sessions.join("s1.jsonl"), vec![b'a'; 2048]).expect("write session");

        let report = run_env_doctor(dir.path());
        assert!(!report.ok, "0o644 auth.json must fail doctor");
        let auth_check = report
            .checks
            .iter()
            .find(|c| c.label == "auth.json")
            .expect("auth.json check");
        assert_eq!(auth_check.status, DoctorStatus::Fail);
        assert!(auth_check.detail.contains("chmod 600"));

        let disk_check = report
            .checks
            .iter()
            .find(|c| c.label == "disk")
            .expect("disk check");
        assert_eq!(disk_check.status, DoctorStatus::Pass);
        assert!(disk_check.detail.contains("sessions 2.0 KB"));

        // Tightening permissions to 0o600 clears the failure.
        std::fs::set_permissions(&auth_path, std::fs::Permissions::from_mode(0o600))
            .expect("chmod 600");
        let clean = run_env_doctor(dir.path());
        assert!(clean.ok, "0o600 auth.json should pass: {clean:?}");
    }
}
