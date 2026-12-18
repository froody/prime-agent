use std::path::{Path, PathBuf};

use super::{duplicate_marker, elide, scrub, transform, Limits, TransformOptions};

fn big_output(lines: usize) -> String {
    let x = "x".repeat(80);
    (0..lines)
        .map(|i| format!("line {i} {x}"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn scrub_strips_escapes_and_trailing_whitespace() {
    assert_eq!(
        scrub("\x1b[31mFAIL\x1b[0m test_foo  \t\n\x1b]0;title\x07plain \r\nend"),
        "FAIL test_foo\nplain\r\nend"
    );
}

#[test]
fn scrub_collapses_repeats_and_blank_runs() {
    let repeated = ["WARN: retrying connection"; 10].join("\n");
    assert_eq!(
        scrub(&format!("{repeated}\n\n\n\n\ny")),
        "WARN: retrying connection\n... [chisle: line repeated 10×] ...\n\ny"
    );
    let short_repeats = "a\na\na\n\nb";
    assert_eq!(scrub(short_repeats), short_repeats);
}

#[test]
fn scrub_minifies_pretty_json_preserving_strings_and_big_integers() {
    let pretty = "{\n  \"id\": 1234567890123456789,\n  \"label\": \"a  b \\\"c\\\"\",\n  \"items\": [\n    1,\n    2\n  ]\n}";
    assert_eq!(
        scrub(pretty),
        r#"{"id":1234567890123456789,"label":"a  b \"c\"","items":[1,2]}"#
    );
    let invalid = "{ not json\n  at all }";
    assert_eq!(scrub(invalid), invalid);
}

#[test]
fn scrub_collapses_passing_and_progress_runs_unless_broken_by_salvage() {
    let mut lines = vec![" FAIL  test/price.test.js".to_string()];
    for i in 0..8 {
        lines.push(format!("    ✓ case {i} (1 ms)"));
    }
    lines.push("    ✓ error handling test PASSED".to_string());
    for i in 0..5 {
        lines.push(format!("  Compiling crate_{i} v0.1.0"));
    }
    lines.push("Tests: 1 failed, 9 passed".to_string());
    let expected = [
        " FAIL  test/price.test.js",
        "    ✓ case 0 (1 ms)",
        "    ✓ case 1 (1 ms)",
        "... [chisle: 5 more passing/progress lines like these] ...",
        "    ✓ case 7 (1 ms)",
        "    ✓ error handling test PASSED",
        "  Compiling crate_0 v0.1.0",
        "  Compiling crate_1 v0.1.0",
        "  Compiling crate_2 v0.1.0",
        "  Compiling crate_3 v0.1.0",
        "  Compiling crate_4 v0.1.0",
        "Tests: 1 failed, 9 passed",
    ]
    .join("\n");
    assert_eq!(scrub(&lines.join("\n")), expected);
    // Data rows that merely look alike are never collapsed.
    let csv = (0..10)
        .map(|i| format!("2026-01-{:02},cust{i},{}", i + 1, i * 13))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(scrub(&csv), csv);
}

#[test]
fn elide_keeps_head_tail_and_salvages_error_lines() {
    let mut lines: Vec<String> = big_output(500).split('\n').map(str::to_owned).collect();
    lines[250] = "FATAL ERROR: connection refused at db.js:42".to_owned();
    lines[300] = "an earlier marker said error-like, all good".to_owned();
    let limits = Limits::DEFAULT;
    let spill = Path::new("/tmp/spill/bash-1.txt");
    let out = elide(&lines.join("\n"), limits, Some(spill)).expect("shrinks");
    let expected = [
        lines[..60].join("\n"),
        "... [chisle: elided 400 lines, kept first 60, last 40, and 1 error-like line(s) below. \
         Full output: /tmp/spill/bash-1.txt (grep it, do not re-run)] ..."
            .to_owned(),
        lines[250].clone(),
        lines[460..].join("\n"),
    ]
    .join("\n");
    assert_eq!(out, expected);
}

#[test]
fn elide_salvages_underscored_codes_and_npm_err_bang() {
    let mut lines: Vec<String> = big_output(500).split('\n').map(str::to_owned).collect();
    lines[200] = "probe: FATAL_MEMORY_PROBE triggered".to_owned();
    lines[210] = "status: APP_ERROR_CODE=42".to_owned();
    lines[220] = "npm ERR! code ERESOLVE".to_owned();
    lines[230] = "benign: myfatal2 stderr! unfailing".to_owned();
    let out = elide(&lines.join("\n"), Limits::DEFAULT, None).expect("shrinks");
    let expected = [
        lines[..60].join("\n"),
        "... [chisle: elided 400 lines, kept first 60, last 40, and 3 error-like line(s) below.] ..."
            .to_owned(),
        lines[200].clone(),
        lines[210].clone(),
        lines[220].clone(),
        lines[460..].join("\n"),
    ]
    .join("\n");
    assert_eq!(out, expected);
}

#[test]
fn elide_returns_none_without_a_win() {
    assert_eq!(elide("short", Limits::DEFAULT, None), None);
}

#[test]
fn elide_char_cuts_a_huge_line_with_thousands_commas() {
    let text = "y".repeat(50_000);
    let half = "y".repeat(4000);
    assert_eq!(
        elide(&text, Limits::DEFAULT, None),
        Some(format!(
            "{half}\n... [chisle: elided 42,000 chars from the middle.] ...\n{half}"
        ))
    );
}

#[test]
fn elide_never_splits_multibyte_chars() {
    let text = format!(
        "{}😀{}😀{}",
        "a".repeat(3999),
        "b".repeat(5000),
        "c".repeat(3999)
    );
    let head = format!("{}😀", "a".repeat(3999));
    let tail = format!("😀{}", "c".repeat(3999));
    assert_eq!(
        elide(&text, Limits::DEFAULT, None),
        Some(format!(
            "{head}\n... [chisle: elided 5,000 chars from the middle.] ...\n{tail}"
        ))
    );
}

#[test]
fn elide_windows_long_diagnostics_around_the_match() {
    let mut lines: Vec<String> = big_output(500).split('\n').map(str::to_owned).collect();
    let smiles = "😀".repeat(1000);
    lines[250] = format!("{smiles} FATAL LATE_ERROR {smiles}");
    let out = elide(&lines.join("\n"), Limits::DEFAULT, None).expect("shrinks");
    let salvaged = out.split('\n').nth(61).expect("salvaged line");
    // 298 content chars centred on "FATAL": 146 before it, 147 after its 5 chars.
    let expected = format!(
        "…{} FATAL LATE_ERROR {}…",
        "😀".repeat(145),
        "😀".repeat(147 - " LATE_ERROR ".len())
    );
    assert_eq!(salvaged, expected);
}

#[test]
fn transform_scrubs_medium_output_and_skips_trivial_wins() {
    let noisy = format!(
        "{}\n{}",
        ["\x1b[32m✓\x1b[0m ok"; 50].join("\n"),
        "tail ".repeat(300)
    );
    let spill_never = |_: &str| -> Option<PathBuf> { panic!("no elision needed") };
    assert_eq!(
        transform(
            &noisy,
            TransformOptions {
                limits: Limits::DEFAULT,
                scrub: true,
                filters: true,
                command: None,
            },
            spill_never,
        ),
        Some(format!(
            "✓ ok\n... [chisle: line repeated 50×] ...\n{}",
            "tail ".repeat(300).trim_end()
        ))
    );
    assert_eq!(
        transform(
            &"z".repeat(2000),
            TransformOptions {
                limits: Limits::DEFAULT,
                scrub: true,
                filters: true,
                command: None,
            },
            spill_never,
        ),
        None
    );
    assert_eq!(
        transform(
            &noisy,
            TransformOptions {
                limits: Limits::DEFAULT,
                scrub: false,
                filters: true,
                command: None,
            },
            spill_never,
        ),
        None
    );
}

#[test]
fn transform_runs_command_filters_below_scrub_min_and_respects_kill_switch() {
    let raw = [
        "On branch main",
        "Changes not staged for commit:",
        "  (use \"git add <file>...\" to update what will be committed)",
        "\tmodified:   src/a.js",
    ]
    .join("\n");
    let spill_never = |_: &str| -> Option<PathBuf> { panic!("no elision needed") };
    assert_eq!(
        transform(
            &raw,
            TransformOptions {
                limits: Limits::DEFAULT,
                scrub: true,
                filters: true,
                command: Some("git status"),
            },
            spill_never,
        ),
        Some("* main\n M src/a.js".to_string())
    );
    assert_eq!(
        transform(
            &raw,
            TransformOptions {
                limits: Limits::DEFAULT,
                scrub: true,
                filters: false,
                command: Some("git status"),
            },
            spill_never,
        ),
        None
    );
    assert_eq!(
        transform(
            &raw,
            TransformOptions {
                limits: Limits::DEFAULT,
                scrub: true,
                filters: true,
                command: Some("git status | cat"),
            },
            spill_never,
        ),
        None
    );
}

#[test]
fn transform_elides_oversized_output_and_spills_raw_original() {
    let raw = format!("\x1b[32m{}\x1b[0m  ", big_output(500));
    let out = transform(
        &raw,
        TransformOptions {
            limits: Limits::DEFAULT,
            scrub: true,
            filters: true,
            command: None,
        },
        |spilled| {
            assert_eq!(spilled, raw);
            Some(PathBuf::from("/s/out.txt"))
        },
    )
    .expect("elides");
    assert!(out.contains(
        "... [chisle: elided 400 lines, kept first 60, last 40. Full output: /s/out.txt (grep it, do not re-run)] ..."
    ));
    assert!(!out.contains("\x1b["));
}

#[test]
fn duplicate_marker_matches_upstream_text() {
    let long = "é".repeat(400);
    let text = format!("{long}\nb\nc\nd\ne\nf");
    let preview = format!("{}…\nb\nc\nd\ne", "é".repeat(299));
    assert_eq!(
        duplicate_marker("Bash", &text, None),
        format!(
            "[chisle: output byte-identical to an earlier Bash result — 410 chars / 6 lines, unchanged. First lines:]\n{preview}"
        )
    );
    assert_eq!(
        duplicate_marker("Bash", &"q".repeat(1234), Some(Path::new("/s/p.txt"))),
        format!(
            "[chisle: output byte-identical to an earlier Bash result — 1,234 chars / 1 lines, unchanged. \
             Full output: /s/p.txt (grep it, do not re-run). First lines:]\n{}…",
            "q".repeat(299)
        )
    );
}
