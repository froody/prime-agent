//! CLI subcommands for operational diagnostics and maintenance:
//! - `prime-agent doctor --env [--json]` (offline environment/security/disk check)
//! - `prime-agent gc [--days N] [--dry-run] [--json]`
//! - `prime-agent stats [--days N] [--by-model] [--json]`

use crate::config::{get_agent_dir, version, APP_NAME};

#[derive(Debug, Default, PartialEq)]
struct GcCommandArgs {
    days: f64,
    dry_run: bool,
    json: bool,
}

#[derive(Debug, Default, PartialEq)]
struct StatsCommandArgs {
    days: f64,
    by_model: bool,
    json: bool,
}

fn parse_positive_days(raw: &str) -> Result<f64, String> {
    let val: f64 = raw
        .parse()
        .map_err(|_| format!("--days expects a non-negative number, got {raw:?}"))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!("--days expects a non-negative number, got {raw:?}"));
    }
    Ok(val)
}

fn parse_gc_args(args: &[String]) -> Result<GcCommandArgs, String> {
    let mut parsed = GcCommandArgs {
        days: 30.0,
        dry_run: false,
        json: false,
    };
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--dry-run" => parsed.dry_run = true,
            "--json" => parsed.json = true,
            "--days" => {
                let Some(val) = rest.next() else {
                    return Err("--days requires a value".to_string());
                };
                parsed.days = parse_positive_days(val)?;
            }
            other => {
                if let Some(val) = other.strip_prefix("--days=") {
                    parsed.days = parse_positive_days(val)?;
                } else {
                    return Err(format!("unknown option {other:?}"));
                }
            }
        }
    }
    Ok(parsed)
}

fn parse_stats_args(args: &[String]) -> Result<StatsCommandArgs, String> {
    let mut parsed = StatsCommandArgs {
        days: 7.0,
        by_model: false,
        json: false,
    };
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--by-model" => parsed.by_model = true,
            "--json" => parsed.json = true,
            "--days" => {
                let Some(val) = rest.next() else {
                    return Err("--days requires a value".to_string());
                };
                parsed.days = parse_positive_days(val)?;
            }
            other => {
                if let Some(val) = other.strip_prefix("--days=") {
                    parsed.days = parse_positive_days(val)?;
                } else {
                    return Err(format!("unknown option {other:?}"));
                }
            }
        }
    }
    Ok(parsed)
}

/// Run the offline environment/security/disk doctor report and return exit code
/// (`0` if healthy/warnings only, `1` if any check failed).
pub fn run_doctor_env(json: bool) -> i32 {
    let report = pa_core::ops::run_env_doctor(&get_agent_dir());
    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(error) => {
                eprintln!("Error: {error}");
                return 1;
            }
        }
    } else {
        let header = format!(
            "Prime Agent {} doctor ({}, {})",
            version(),
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        println!("{}", report.format_text(&header));
    }
    i32::from(!report.ok)
}

/// Run `prime-agent gc [--days N] [--dry-run] [--json]`.
pub fn run_gc_command(args: &[String]) -> i32 {
    let parsed = match parse_gc_args(args) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("Error: {error}");
            eprintln!("Run `{APP_NAME} help gc` for usage.");
            return 1;
        }
    };
    let report = pa_core::ops::run_gc(
        &get_agent_dir(),
        pa_core::ops::GcOptions {
            days: parsed.days,
            dry_run: parsed.dry_run,
        },
    );
    if parsed.json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(error) => {
                eprintln!("Error: {error}");
                return 1;
            }
        }
    } else {
        println!("{}", report.format_text());
    }
    0
}

/// Run `prime-agent stats [--days N] [--by-model] [--json]`.
pub fn run_stats_command(args: &[String]) -> i32 {
    let parsed = match parse_stats_args(args) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("Error: {error}");
            eprintln!("Run `{APP_NAME} help stats` for usage.");
            return 1;
        }
    };
    let options =
        pa_core::ops::StatsOptions::for_agent_dir(get_agent_dir(), parsed.days, parsed.by_model);
    let report = pa_core::ops::collect_stats(&options);
    if parsed.json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(error) => {
                eprintln!("Error: {error}");
                return 1;
            }
        }
    } else {
        println!("{}", report.format_text());
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gc_and_stats_flags() {
        assert_eq!(
            parse_gc_args(&[
                "--days".to_string(),
                "14".to_string(),
                "--dry-run".to_string(),
                "--json".to_string()
            ]),
            Ok(GcCommandArgs {
                days: 14.0,
                dry_run: true,
                json: true,
            })
        );
        assert_eq!(
            parse_gc_args(&["--days=0".to_string()]),
            Ok(GcCommandArgs {
                days: 0.0,
                dry_run: false,
                json: false,
            })
        );
        assert!(parse_gc_args(&["--days".to_string(), "-1".to_string()]).is_err());

        assert_eq!(
            parse_stats_args(&[
                "--days=30".to_string(),
                "--by-model".to_string(),
                "--json".to_string()
            ]),
            Ok(StatsCommandArgs {
                days: 30.0,
                by_model: true,
                json: true,
            })
        );
        assert!(parse_stats_args(&["--bogus".to_string()]).is_err());
    }
}
