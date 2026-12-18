//! Ambient environment scrubbing for daemon e2e tests that spawn
//! `pa-daemon` child processes inside a live Prime Agent session or shell with
//! AWS profiles configured.

use std::process::Command;

const AMBIENT_AWS_ENV_VARS: &[&str] = &[
    "AWS_PROFILE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_CONFIG_FILE",
];

const PRESERVED_PRIME_AGENT_ENV_VARS: &[&str] = &[
    "PRIME_AGENT_REFUSE_ACCOUNT_KERNEL_VENV",
    "PRIME_AGENT_KERNEL_PYTHON",
    "PRIME_AGENT_KERNEL_VENV",
    "PRIME_AGENT_TELEMETRY",
];

/// Remove ambient `PRIME_AGENT_*` (except safety/kernel/telemetry knobs),
/// `RLM_*`, and AWS credential/profile vars from a spawned daemon command.
/// Call before test-specific `.env(...)` overrides so explicit settings win.
pub fn scrub_daemon_command(command: &mut Command) -> &mut Command {
    for (key, _) in std::env::vars_os() {
        let Some(name) = key.to_str() else {
            continue;
        };
        let scrub = (name.starts_with("PRIME_AGENT_")
            && !PRESERVED_PRIME_AGENT_ENV_VARS.contains(&name))
            || name.starts_with("RLM_")
            || AMBIENT_AWS_ENV_VARS.contains(&name);
        if scrub {
            command.env_remove(name);
        }
    }
    command
}
