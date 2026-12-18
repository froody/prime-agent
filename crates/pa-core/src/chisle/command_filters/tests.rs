use super::{filter_command, filter_command_for_user, kinds_for, Kind};

#[test]
fn classifier_handles_pipes_wrappers_compounds_and_escapes() {
    assert_eq!(
        kinds_for("git status"),
        Some([Kind::GitStatus].into_iter().collect())
    );
    assert_eq!(
        kinds_for("git -C /repo status"),
        Some([Kind::GitStatus].into_iter().collect())
    );
    assert_eq!(
        kinds_for("git -c color.ui=always diff"),
        Some([Kind::GitDiff].into_iter().collect())
    );
    assert_eq!(
        kinds_for("git status | head -20"),
        Some([Kind::GitStatus].into_iter().collect())
    );
    assert_eq!(
        kinds_for("cd repo && git status"),
        Some([Kind::GitStatus].into_iter().collect())
    );
    assert_eq!(
        kinds_for("CI=1 npx jest"),
        Some([Kind::Test].into_iter().collect())
    );
    assert_eq!(
        kinds_for("uv run pytest -v"),
        Some([Kind::Test].into_iter().collect())
    );
    assert_eq!(
        kinds_for("python3 -m pytest"),
        Some([Kind::Test].into_iter().collect())
    );
    assert_eq!(
        kinds_for("pnpm run test:unit"),
        Some([Kind::Test].into_iter().collect())
    );
    assert_eq!(
        kinds_for("cargo test"),
        Some([Kind::Test, Kind::Progress].into_iter().collect())
    );
    assert_eq!(
        kinds_for("git log -5"),
        Some([Kind::GitLog, Kind::GitDiff].into_iter().collect())
    );
    assert_eq!(
        kinds_for("git show HEAD"),
        Some([Kind::GitLog, Kind::GitDiff].into_iter().collect())
    );
    assert_eq!(
        kinds_for("git log --oneline"),
        Some([Kind::GitDiff].into_iter().collect())
    );
    assert_eq!(
        kinds_for("git log --graph"),
        Some([Kind::GitDiff].into_iter().collect())
    );

    // Escapes and unrecognised commands.
    assert_eq!(kinds_for("git status | cat"), None);
    assert_eq!(kinds_for("git status -s"), None);
    assert_eq!(kinds_for("git status --porcelain"), None);
    assert_eq!(kinds_for("git branch -vv"), None);
    assert_eq!(kinds_for("rtk git status"), None);
    assert_eq!(kinds_for("ls"), None);
    assert_eq!(kinds_for("git status && cat foo"), None);
    assert_eq!(kinds_for("git status && ls -l"), None);
    assert_eq!(kinds_for("echo hello"), None);
    assert_eq!(kinds_for(""), None);

    // Silent assignments run in linear time even on pathological input.
    let long_assign = "a=".repeat(5_000);
    assert_eq!(
        kinds_for(&format!("git status && {long_assign}!")),
        Some([Kind::GitStatus].into_iter().collect())
    );
    assert_eq!(kinds_for(&format!("git status && {long_assign} x")), None);
}

#[test]
fn git_status_converts_long_output_to_short_porcelain_shape() {
    let raw = [
        "On branch main",
        "Your branch is ahead of 'origin/main' by 2 commits.",
        "  (use \"git push\" to publish your local commits)",
        "",
        "Changes to be committed:",
        "  (use \"git restore --staged <file>...\" to unstage)",
        "\tmodified:   src/a.js",
        "\tnew file:   src/b.js",
        "\tmodified:   src/both.js",
        "",
        "Changes not staged for commit:",
        "  (use \"git add <file>...\" to update what will be committed)",
        "  (use \"git restore <file>...\" to discard changes in working directory)",
        "\tmodified:   src/c.js",
        "\tmodified:   src/both.js",
        "",
        "Untracked files:",
        "  (use \"git add <file>...\" to include in what will be committed)",
        "\tnotes.txt",
        "",
    ]
    .join("\n");
    let out = filter_command("git status", &raw).unwrap();
    assert_eq!(
        out,
        [
            "* main...origin/main [ahead 2]",
            "M  src/a.js",
            "A  src/b.js",
            "MM src/both.js",
            " M src/c.js",
            "?? notes.txt",
        ]
        .join("\n")
    );
    assert_eq!(filter_command("git status -s", &raw), None);
}

#[test]
fn git_status_preserves_unmerged_conflict_codes() {
    let raw = [
        "On branch feat",
        "You have unmerged paths.",
        "  (fix conflicts and run \"git commit\")",
        "",
        "Unmerged paths:",
        "  (use \"git add <file>...\" to mark resolution)",
        "\tboth modified:   a.js",
        "\tdeleted by them: b.js",
    ]
    .join("\n");
    let out = filter_command("git status", &raw).unwrap();
    assert!(out.contains("UU a.js"));
    assert!(out.contains("UD b.js"));
    assert!(out.contains("You have unmerged paths."));
}

#[test]
fn git_log_folds_repeated_author_caps_body_and_keeps_trailers() {
    let commit = |hash: &str, subj: &str, body: &[&str]| {
        let mut lines = vec![
            format!("commit {hash}"),
            "Author: Ada <ada@example.com>".to_string(),
            "Date:   Tue Nov 17 10:00:00 2026 +0000".to_string(),
            String::new(),
            format!("    {subj}"),
        ];
        if !body.is_empty() {
            lines.push(String::new());
            for b in body {
                lines.push(format!("    {b}"));
            }
        }
        lines.push(String::new());
        lines.join("\n")
    };
    let raw = format!(
        "{}\n{}",
        commit(
            &"a".repeat(40),
            "first",
            &["line 1", "line 2", "line 3", "line 4", "line 5"],
        ),
        commit(&"b".repeat(40), "second", &[]),
    );
    let out = filter_command("git log -2", &raw).unwrap();
    assert!(out.starts_with("(all by Ada)\n"));
    assert!(out.contains("aaaaaaaaaa first (2026-11-17)"));
    assert!(out.contains("  line 3\n  [+2 lines]"));
    assert!(!out.contains("line 4"));
    assert!(out.contains("bbbbbbbbbb second (2026-11-17)"));

    let with_trailers = format!(
        "{}\n{}",
        commit(
            &"c".repeat(40),
            "feat: x",
            &[
                "p1",
                "p2",
                "p3",
                "p4",
                "",
                "Fixes: #123",
                "Signed-off-by: Ada <a@b>"
            ],
        ),
        commit(&"d".repeat(40), "other", &[]),
    );
    let out_t = filter_command("git log -2", &with_trailers).unwrap();
    assert!(out_t.contains("  [+1 lines]\n  Fixes: #123\n  Signed-off-by: Ada <a@b>"));

    // Single commit (git show) keeps the full body and author.
    let single = commit(&"a".repeat(40), "only", &["1", "2", "3", "4", "5"]);
    let out_single = filter_command("git show HEAD", &single).unwrap();
    assert!(out_single.contains("aaaaaaaaaa only (2026-11-17 Ada)"));
    assert!(out_single.contains("  5"));
    assert!(!out_single.contains("[+"));
}

#[test]
fn git_log_patch_preserves_blank_context_lines() {
    let raw = [
        format!("commit {}", "a".repeat(40)),
        "Author: Ada <a@b>".to_string(),
        "Date:   Tue Nov 17 10:00:00 2026 +0000".to_string(),
        String::new(),
        "    one".to_string(),
        String::new(),
        "diff --git a/x.js b/x.js".to_string(),
        "index 111..222 100644".to_string(),
        "--- a/x.js".to_string(),
        "+++ b/x.js".to_string(),
        "@@ -1,3 +1,3 @@".to_string(),
        " a".to_string(),
        " ".to_string(),
        "-b".to_string(),
        "+c".to_string(),
        String::new(),
        format!("commit {}", "b".repeat(40)),
        "Author: Ada <a@b>".to_string(),
        "Date:   Tue Nov 17 10:00:00 2026 +0000".to_string(),
        String::new(),
        "    two".to_string(),
    ]
    .join("\n");
    let out = filter_command("git log -p -2", &raw).unwrap();
    assert!(out.contains(" a\n \n-b\n+c"));
}

#[test]
fn git_diff_and_stat_strip_boilerplate_and_histograms() {
    let diff = [
        "diff --git a/src/a.js b/src/a.js",
        "index 1234567..89abcdef 100644",
        "--- a/src/a.js",
        "+++ b/src/a.js",
        "@@ -1,3 +1,3 @@",
        "-old",
        "+new",
        "diff --git a/old.js b/new.js",
        "similarity index 98%",
        "rename from old.js",
        "rename to new.js",
        "diff --git a/added.js b/added.js",
        "new file mode 100644",
        "index 0000000..1111111",
        "--- /dev/null",
        "+++ b/added.js",
        "@@ -0,0 +1 @@",
        "+hi",
    ]
    .join("\n");
    let out = filter_command("git diff", &diff).unwrap();
    assert_eq!(
        out,
        [
            "src/a.js",
            "@@ -1,3 +1,3 @@",
            "-old",
            "+new",
            "old.js -> new.js",
            "added.js (new)",
            "@@ -0,0 +1 @@",
            "+hi",
        ]
        .join("\n")
    );

    let stat = [
        " src/a.js | 12 +++++++-----",
        " img.png  | Bin 0 -> 1024 bytes",
        " 2 files changed, 7 insertions(+), 5 deletions(-)",
    ]
    .join("\n");
    assert_eq!(
        filter_command("git diff --stat", &stat).unwrap(),
        "src/a.js | 12\nimg.png | Bin 0 -> 1024 bytes\n2 files +7 -5"
    );
}

#[test]
fn git_branch_folds_remotes_and_leaves_verbose_alone() {
    let all = [
        "* main",
        "  feat",
        "  remotes/origin/HEAD -> origin/main",
        "  remotes/origin/main",
        "  remotes/origin/feat",
        "  remotes/upstream/main",
    ]
    .join("\n");
    assert_eq!(
        filter_command("git branch -a", &all).unwrap(),
        "* main\n  feat\norigin/: HEAD -> main, main, feat\nupstream/: main"
    );

    let remotes_only = [
        "  origin/HEAD -> origin/main",
        "  origin/main",
        "  origin/dev",
    ]
    .join("\n");
    assert_eq!(
        filter_command("git branch -r", &remotes_only).unwrap(),
        "origin/: HEAD -> main, main, dev"
    );
    assert_eq!(filter_command("git branch -vv", &all), None);
}

#[test]
fn ls_l_compacts_modes_owner_header_and_respects_ls_lt() {
    let raw = [
        "total 32",
        "drwxr-xr-x 2 alice staff 4096 Nov 17 10:00 .",
        "drwxr-xr-x 8 alice staff 4096 Nov 17 10:00 ..",
        "-rw-r--r-- 1 alice staff  120 Nov 17 10:00 a.js",
        "-rwsr-xr-x 1 root  wheel  500 Nov 17 10:00 suid",
        "drwxrwxrwt 1 alice staff 4096 Nov 17 10:00 tmp",
        "lrwxr-xr-x 1 alice staff    4 Nov 17 10:00 link -> a.js",
    ]
    .join("\n");
    let out = filter_command_for_user("ls -la", &raw, Some("alice")).unwrap();
    assert_eq!(
        out,
        [
            "(owner alice:staff unless shown)",
            "755 ./",
            "644 120 a.js",
            "4755 500 root:wheel suid",
            "1777 tmp/",
            "755 4 link -> a.js",
        ]
        .join("\n")
    );

    let single_owner = ["total 8", "-rw-r--r-- 1 alice staff 120 Nov 17 10:00 a.js"].join("\n");
    assert_eq!(
        filter_command_for_user("ls -l", &single_owner, Some("alice")).unwrap(),
        "644 120 a.js"
    );
    assert_eq!(
        filter_command_for_user("ls -l", &single_owner, Some("bob")).unwrap(),
        "(owner alice:staff)\n644 120 a.js"
    );

    let dated = filter_command_for_user("ls -lt", &raw, Some("alice")).unwrap();
    assert!(dated.contains("Nov 17 10:00 a.js"));
}

#[test]
fn wc_strips_padding_and_factors_shared_directory() {
    let raw = [
        "  12  40  300 hooks/a.js",
        "  20  80  500 hooks/b.js",
        "  32 120  800 total",
    ]
    .join("\n");
    assert_eq!(
        filter_command("wc hooks/*.js", &raw).unwrap(),
        "hooks/\n12 40 300 a.js\n20 80 500 b.js\n32 120 800 total"
    );

    let mixed = ["  12 hooks/a.js", "  20 hooks/sub/b.js"].join("\n");
    assert_eq!(
        filter_command("wc -l hooks/a.js hooks/sub/b.js", &mixed).unwrap(),
        "12 hooks/a.js\n20 hooks/sub/b.js"
    );
}

#[test]
fn grep_and_rg_group_by_file_preserving_context_and_separators() {
    let raw = [
        "src/a.js:10:const x = 1;",
        "src/a.js-11-const y = 2;",
        "src/a.js:12:const z = 3;",
        "--",
        "src/b.js:5:return x;",
    ]
    .join("\n");
    assert_eq!(
        filter_command("grep -rn -C1 foo src/", &raw).unwrap(),
        "src/a.js\n10:const x = 1;\n11-const y = 2;\n12:const z = 3;\n--\nsrc/b.js\n5:return x;"
    );
    assert_eq!(
        filter_command("rg foo src/", &raw).unwrap(),
        "src/a.js\n10:const x = 1;\n11-const y = 2;\n12:const z = 3;\n--\nsrc/b.js\n5:return x;"
    );
    assert_eq!(filter_command("grep foo src/a.js", &raw), None);
}

#[test]
fn test_runners_drop_passes_and_keep_failures_and_summaries() {
    let pytest = [
        "tests/a.py ..... [ 50%]",
        "tests/b.py::test_ok PASSED [ 75%]",
        "tests/b.py::test_bad FAILED [100%]",
        "AssertionError: 1 != 2",
        "1 failed, 6 passed in 0.42s",
    ]
    .join("\n");
    assert_eq!(
        filter_command("pytest -v", &pytest).unwrap(),
        "tests/b.py::test_bad FAILED [100%]\nAssertionError: 1 != 2\n1 failed, 6 passed in 0.42s"
    );

    let go = [
        "=== RUN   TestOk",
        "    helper_log: noisy passing detail",
        "--- PASS: TestOk (0.01s)",
        "=== RUN   TestBad",
        "    bad_test.go:12: expected 1, got 2",
        "--- FAIL: TestBad (0.01s)",
        "FAIL\tpkg/foo\t0.02s",
    ]
    .join("\n");
    assert_eq!(
        filter_command("go test -v ./...", &go).unwrap(),
        "=== RUN   TestBad\n    bad_test.go:12: expected 1, got 2\n--- FAIL: TestBad (0.01s)\nFAIL\tpkg/foo\t0.02s"
    );

    let tap = [
        "TAP version 13",
        "ok 1 - passes",
        "  ---",
        "  duration_ms: 1.2",
        "  ...",
        "not ok 2 - breaks",
        "  ---",
        "  failureType: 'testCodeFailure'",
        "  ...",
        "1..2",
    ]
    .join("\n");
    assert_eq!(
        filter_command("node --test", &tap).unwrap(),
        "TAP version 13\nnot ok 2 - breaks\n  ---\n  failureType: 'testCodeFailure'\n  ...\n1..2"
    );

    let cargo = [
        "   Compiling foo v0.1.0",
        "    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.50s",
        "     Running unittests src/lib.rs (target/debug/deps/foo-1234)",
        "running 3 tests",
        "test a ... ok",
        "test b ... ok",
        "test c ... FAILED",
        "",
        "failures:",
        "",
        "---- c stdout ----",
        "panicked at src/lib.rs:5",
        "",
        "failures:",
        "    c",
        "",
        "test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s",
    ]
    .join("\n");
    let out = filter_command("cargo test", &cargo).unwrap();
    assert!(out.contains("test c ... FAILED"));
    assert!(out.contains("panicked at src/lib.rs:5"));
    assert!(out.contains("test result: FAILED. 2 passed; 1 failed (0.01s)"));
    assert!(!out.contains("Compiling"));
    assert!(!out.contains("test a ... ok"));
    assert!(!out.contains("0 ignored"));
}

#[test]
fn progress_rules_drop_noise_but_keep_warnings_and_errors() {
    let raw = [
        "Enumerating objects: 10, done.",
        "Counting objects: 100% (10/10), done.",
        "Compressing objects: 100% (5/5), done.",
        "remote: error: hook declined",
        "To github.com:org/repo.git",
        " ! [remote rejected] main -> main",
    ]
    .join("\n");
    let out = filter_command("git push", &raw).unwrap();
    assert!(!out.contains("Enumerating"));
    assert!(out.contains("remote: error: hook declined"));
    assert!(out.contains("! [remote rejected]"));

    let cargo_warn = [
        "   Compiling foo v0.1.0",
        "   Compiling warning-helper v0.1.0",
        "warning: unused variable `x`",
        "    Finished `dev` profile in 1.2s",
    ]
    .join("\n");
    let out_warn = filter_command("cargo build", &cargo_warn).unwrap();
    assert!(!out_warn.contains("Compiling foo"));
    assert!(out_warn.contains("Compiling warning-helper"));
    assert!(out_warn.contains("warning: unused variable `x`"));
}
