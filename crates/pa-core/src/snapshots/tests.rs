use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use tempfile::TempDir;

use super::{
    format_checkpoint_list, format_diff_summary, format_undo_outcome, parse_diff_args,
    parse_undo_args, DiffScope, FileChangeStatus, SnapshotError, SnapshotStore,
    SnapshotTurnController, UndoCommand, UndoMode, UndoOutcome, DEFAULT_DIFF_MAX_BYTES,
};

fn git(dir: &Path, args: &[&str]) -> String {
    let output = Command::new(crate::session::manager::git_binary())
        .current_dir(dir)
        .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
        .args(args)
        .output()
        .expect("git command should run");
    assert!(
        output.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

fn init_repo() -> (TempDir, PathBuf, PathBuf, PathBuf) {
    let tmp = TempDir::new().expect("tempdir");
    let agent_dir = tmp.path().join("agent");
    let session_dir = tmp.path().join("sessions").join("sess-1");
    let repo_dir = tmp.path().join("repo");
    fs::create_dir_all(&agent_dir).unwrap();
    fs::create_dir_all(&session_dir).unwrap();
    fs::create_dir_all(&repo_dir).unwrap();
    git(&repo_dir, &["init", "-q"]);
    (tmp, agent_dir, session_dir, repo_dir)
}

#[test]
fn private_store_borrows_objects_and_never_mutates_workspace_git() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    fs::write(repo_dir.join("tracked.txt"), "v1\n").unwrap();
    git(&repo_dir, &["add", "tracked.txt"]);
    git(&repo_dir, &["commit", "-q", "-m", "initial"]);

    // Stage one edit and leave another unstaged in the workspace repo.
    fs::write(repo_dir.join("staged.txt"), "staged\n").unwrap();
    git(&repo_dir, &["add", "staged.txt"]);
    fs::write(repo_dir.join("tracked.txt"), "v2\n").unwrap();

    let head_before = git(&repo_dir, &["rev-parse", "HEAD"]);
    let status_before = git(&repo_dir, &["status", "--porcelain"]);
    let branches_before = git(&repo_dir, &["branch", "--list"]);

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);
    let start = store.checkpoint("turn 1").expect("checkpoint commit");
    fs::write(repo_dir.join("tracked.txt"), "v3\n").unwrap();
    store.finish(&start).expect("finish").expect("end commit");

    // Private store lives under <agent_dir>/snapshots/ and borrows workspace objects.
    assert!(store.git_dir().starts_with(agent_dir.join("snapshots")));
    let alternates_path = store.git_dir().join("objects/info/alternates");
    let alternates = fs::read_to_string(&alternates_path).expect("alternates file");
    let expected_objects = fs::canonicalize(repo_dir.join(".git/objects")).unwrap();
    assert_eq!(alternates.trim(), expected_objects.to_string_lossy());

    // Workspace .git state is completely untouched.
    assert_eq!(git(&repo_dir, &["rev-parse", "HEAD"]), head_before);
    assert_eq!(git(&repo_dir, &["status", "--porcelain"]), status_before);
    assert_eq!(git(&repo_dir, &["branch", "--list"]), branches_before);
}

#[test]
fn clean_undo_reverts_modified_added_and_deleted_files() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    fs::write(repo_dir.join("keep.txt"), "unchanged\n").unwrap();
    fs::write(repo_dir.join("edit.txt"), "before\n").unwrap();
    fs::write(repo_dir.join("delete_me.txt"), "goodbye\n").unwrap();

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);
    let start = store.checkpoint("refactor files").expect("checkpoint");

    fs::write(repo_dir.join("edit.txt"), "after\n").unwrap();
    fs::create_dir_all(repo_dir.join("nested")).unwrap();
    fs::write(repo_dir.join("nested/added.txt"), "brand new\n").unwrap();
    fs::remove_file(repo_dir.join("delete_me.txt")).unwrap();
    store.finish(&start).expect("finish").expect("end");

    let outcome = store.undo(UndoMode::Safe).expect("undo");
    match &outcome {
        UndoOutcome::Restored {
            label,
            changes,
            kept_human_edits,
            forced,
        } => {
            assert_eq!(label, "refactor files");
            assert!(!forced);
            assert!(kept_human_edits.is_empty());
            assert_eq!(changes.len(), 3);
        }
        other => panic!("expected Restored, got {other:?}"),
    }

    assert_eq!(
        fs::read_to_string(repo_dir.join("keep.txt")).unwrap(),
        "unchanged\n"
    );
    assert_eq!(
        fs::read_to_string(repo_dir.join("edit.txt")).unwrap(),
        "before\n"
    );
    assert_eq!(
        fs::read_to_string(repo_dir.join("delete_me.txt")).unwrap(),
        "goodbye\n"
    );
    assert!(!repo_dir.join("nested/added.txt").exists());
    assert!(
        !repo_dir.join("nested").exists(),
        "empty parent dir should be pruned"
    );
    assert!(store.entries().is_empty());

    assert_eq!(
        store.undo(UndoMode::Safe).unwrap(),
        UndoOutcome::NothingToUndo
    );
    assert!(format_undo_outcome(&outcome).contains("Restored 3 files"));
}

#[test]
fn undo_preserves_concurrent_human_edits_via_three_way_merge() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    let mut initial = String::new();
    for n in 1..=12 {
        use std::fmt::Write as _;
        writeln!(initial, "line {n}").unwrap();
    }
    fs::write(repo_dir.join("app.txt"), &initial).unwrap();

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);
    let start = store.checkpoint("edit top").expect("checkpoint");

    // Agent edits only line 1.
    let after_agent = initial.replacen("line 1\n", "AGENT LINE 1\n", 1);
    fs::write(repo_dir.join("app.txt"), &after_agent).unwrap();
    store.finish(&start).expect("finish").expect("end");

    // Human edits line 12 concurrently after the turn ends.
    let after_human = after_agent.replacen("line 12\n", "HUMAN LINE 12\n", 1);
    fs::write(repo_dir.join("app.txt"), &after_human).unwrap();

    let outcome = store.undo(UndoMode::Safe).expect("3-way merge undo");
    match &outcome {
        UndoOutcome::Restored {
            kept_human_edits,
            forced,
            ..
        } => {
            assert!(!forced);
            assert_eq!(kept_human_edits, &vec!["app.txt".to_string()]);
        }
        other => panic!("expected Restored, got {other:?}"),
    }

    let final_text = fs::read_to_string(repo_dir.join("app.txt")).unwrap();
    assert!(
        final_text.starts_with("line 1\n"),
        "agent line should revert: {final_text}"
    );
    assert!(
        final_text.ends_with("HUMAN LINE 12\n"),
        "human line must survive: {final_text}"
    );
    assert!(format_undo_outcome(&outcome).contains("Preserved your non-overlapping edits"));
}

#[test]
fn undo_fails_closed_on_overlapping_conflict_and_force_overwrites() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    fs::write(repo_dir.join("app.txt"), "line 1\nline 2\nline 3\n").unwrap();

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);
    let start = store.checkpoint("touch line 2").expect("checkpoint");

    fs::write(repo_dir.join("app.txt"), "line 1\nagent edit\nline 3\n").unwrap();
    store.finish(&start).expect("finish").expect("end");

    // Human modifies the exact same line.
    fs::write(repo_dir.join("app.txt"), "line 1\nhuman edit\nline 3\n").unwrap();

    let err = store
        .undo(UndoMode::Safe)
        .expect_err("conflict must fail closed");
    match err {
        SnapshotError::Conflict { ref paths } => {
            assert_eq!(paths, &vec!["app.txt".to_string()]);
        }
        other => panic!("expected Conflict, got {other:?}"),
    }
    assert!(err.to_string().contains("/undo --force"));
    // Human file and checkpoint must remain completely intact.
    assert_eq!(
        fs::read_to_string(repo_dir.join("app.txt")).unwrap(),
        "line 1\nhuman edit\nline 3\n"
    );
    assert_eq!(store.entries().len(), 1);

    // Explicit --force overwrites the conflicting file and records pre-force commit.
    let forced = store.undo(UndoMode::Force).expect("force undo");
    assert!(matches!(forced, UndoOutcome::Restored { forced: true, .. }));
    assert_eq!(
        fs::read_to_string(repo_dir.join("app.txt")).unwrap(),
        "line 1\nline 2\nline 3\n"
    );
    let (_, overwritten) = store.last_overwritten().expect("overwritten record");
    assert_eq!(overwritten, vec!["app.txt".to_string()]);
}

#[test]
fn skips_gitignored_heavy_dirs_and_files_over_one_mib() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    fs::write(repo_dir.join(".gitignore"), "ignored.log\n").unwrap();
    fs::write(repo_dir.join("small.txt"), "v1\n").unwrap();
    fs::write(repo_dir.join("ignored.log"), "log1\n").unwrap();
    fs::create_dir_all(repo_dir.join("node_modules/pkg")).unwrap();
    fs::write(repo_dir.join("node_modules/pkg/index.js"), "nm1\n").unwrap();
    fs::create_dir_all(repo_dir.join("target/debug")).unwrap();
    fs::write(repo_dir.join("target/debug/out"), "bin1\n").unwrap();
    let big_bytes = vec![b'A'; 1_200_000];
    fs::write(repo_dir.join("big.bin"), &big_bytes).unwrap();

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);
    let start = store.checkpoint("skip checks").expect("checkpoint");

    // Mutate every file.
    fs::write(repo_dir.join("small.txt"), "v2\n").unwrap();
    fs::write(repo_dir.join("ignored.log"), "log2\n").unwrap();
    fs::write(repo_dir.join("node_modules/pkg/index.js"), "nm2\n").unwrap();
    fs::write(repo_dir.join("target/debug/out"), "bin2\n").unwrap();
    fs::write(repo_dir.join("big.bin"), vec![b'B'; 1_200_000]).unwrap();
    store.finish(&start).expect("finish").expect("end");

    let diff = store
        .diff(DiffScope::LastTurn, None, DEFAULT_DIFF_MAX_BYTES)
        .expect("diff")
        .expect("summary");
    let diff_paths: Vec<&str> = diff.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(diff_paths, vec!["small.txt"]);

    // Large file was permanently recorded in the private exclude list.
    let exclude = fs::read_to_string(store.git_dir().join("info/exclude")).unwrap();
    assert!(exclude.contains("/big.bin"));

    // Undo reverts only small.txt and leaves ignored/heavy/large files alone.
    store.undo(UndoMode::Safe).expect("undo");
    assert_eq!(
        fs::read_to_string(repo_dir.join("small.txt")).unwrap(),
        "v1\n"
    );
    assert_eq!(
        fs::read_to_string(repo_dir.join("ignored.log")).unwrap(),
        "log2\n"
    );
    assert_eq!(
        fs::read_to_string(repo_dir.join("node_modules/pkg/index.js")).unwrap(),
        "nm2\n"
    );
    assert_eq!(
        fs::read_to_string(repo_dir.join("target/debug/out")).unwrap(),
        "bin2\n"
    );
    assert_eq!(fs::read(repo_dir.join("big.bin")).unwrap()[0], b'B');
}

#[cfg(unix)]
#[test]
fn rejects_escaping_symlink_and_symlink_parent_fail_closed() {
    use std::os::unix::fs::symlink;

    // Case 1: escaping symlink file.
    let (tmp, agent_dir, session_dir, repo_dir) = init_repo();
    let outside_dir = tmp.path().join("outside");
    fs::create_dir_all(&outside_dir).unwrap();
    let outside_secret = outside_dir.join("secret.txt");
    fs::write(&outside_secret, "do not touch\n").unwrap();

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);
    let start = store.checkpoint("create evil link").expect("checkpoint");
    symlink(&outside_secret, repo_dir.join("evil_link")).unwrap();
    store.finish(&start).expect("finish").expect("end");

    let err = store
        .undo(UndoMode::Safe)
        .expect_err("escaping symlink must fail closed");
    assert!(
        matches!(err, SnapshotError::UnsafePath { ref path, .. } if path == "evil_link"),
        "unexpected error: {err:?}"
    );
    assert_eq!(
        fs::read_to_string(&outside_secret).unwrap(),
        "do not touch\n"
    );
    assert_eq!(store.entries().len(), 1);

    // Case 2: symlink parent directory replacing a real directory before undo.
    let (tmp2, agent_dir2, session_dir2, repo_dir2) = init_repo();
    let outside_dir2 = tmp2.path().join("outside2");
    fs::create_dir_all(&outside_dir2).unwrap();
    fs::write(outside_dir2.join("victim.txt"), "safe\n").unwrap();

    fs::create_dir_all(repo_dir2.join("sub")).unwrap();
    fs::write(repo_dir2.join("sub/victim.txt"), "original\n").unwrap();

    let store2 = SnapshotStore::new(&agent_dir2, Some(&session_dir2), &repo_dir2);
    let start2 = store2.checkpoint("modify sub").expect("checkpoint");
    fs::write(repo_dir2.join("sub/victim.txt"), "edited\n").unwrap();
    store2.finish(&start2).expect("finish").expect("end");

    // Replace real `sub/` with a symlink pointing outside `repo_dir2`.
    fs::remove_dir_all(repo_dir2.join("sub")).unwrap();
    symlink(&outside_dir2, repo_dir2.join("sub")).unwrap();

    let err2 = store2
        .undo(UndoMode::Force)
        .expect_err("symlink parent dir must fail closed even on force");
    assert!(matches!(err2, SnapshotError::UnsafePath { .. }), "{err2:?}");
    assert_eq!(
        fs::read_to_string(outside_dir2.join("victim.txt")).unwrap(),
        "safe\n"
    );
    assert_eq!(store2.entries().len(), 1);
}

#[test]
fn rejects_nested_git_repo_fail_closed() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    let nested = repo_dir.join("subrepo");
    fs::create_dir_all(&nested).unwrap();
    git(&nested, &["init", "-q"]);
    fs::write(nested.join("inner.txt"), "v1\n").unwrap();
    git(&nested, &["add", "inner.txt"]);
    git(&nested, &["commit", "-q", "-m", "inner v1"]);

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);
    let start = store.checkpoint("update subrepo").expect("checkpoint");

    // Advance the nested repo's HEAD so the gitlink OID changes.
    fs::write(nested.join("inner.txt"), "v2\n").unwrap();
    git(&nested, &["add", "inner.txt"]);
    git(&nested, &["commit", "-q", "-m", "inner v2"]);
    store.finish(&start).expect("finish").expect("end");

    let err = store
        .undo(UndoMode::Safe)
        .expect_err("nested .git repo must fail closed");
    assert!(
        matches!(err, SnapshotError::NestedGitRepo { ref path } if path == "subrepo"),
        "unexpected error: {err:?}"
    );
    assert_eq!(
        fs::read_to_string(nested.join("inner.txt")).unwrap(),
        "v2\n"
    );
    assert_eq!(store.entries().len(), 1);
}

#[test]
fn diff_reports_last_turn_session_scope_and_path_filter() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    fs::write(repo_dir.join("a.txt"), "a1\n").unwrap();
    fs::write(repo_dir.join("b.txt"), "b1\n").unwrap();

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);

    let start1 = store.checkpoint("turn one").expect("checkpoint 1");
    fs::write(repo_dir.join("a.txt"), "a1\na2\n").unwrap();
    store.finish(&start1).expect("finish 1").expect("end 1");

    let start2 = store.checkpoint("turn two").expect("checkpoint 2");
    fs::write(repo_dir.join("b.txt"), "b2\n").unwrap();
    fs::write(repo_dir.join("c.txt"), "c1\nc2\n").unwrap();
    store.finish(&start2).expect("finish 2").expect("end 2");

    // Last turn diff: b.txt (M) + c.txt (A), NOT a.txt.
    let last = store
        .diff(DiffScope::LastTurn, None, DEFAULT_DIFF_MAX_BYTES)
        .expect("diff last")
        .expect("summary");
    assert_eq!(last.files.len(), 2);
    assert_eq!(last.files[0].path, "b.txt");
    assert_eq!(last.files[0].status, FileChangeStatus::Modified);
    assert_eq!((last.files[0].added, last.files[0].deleted), (1, 1));
    assert_eq!(last.files[1].path, "c.txt");
    assert_eq!(last.files[1].status, FileChangeStatus::Added);
    assert_eq!((last.files[1].added, last.files[1].deleted), (2, 0));
    assert!(last.patch.contains("+b2"));
    assert!(last.patch.contains("+c1"));

    let rendered = format_diff_summary(&last);
    assert!(rendered.contains("2 files changed since last turn"));
    assert!(rendered.contains("(/diff all: whole session)"));
    assert!(rendered.contains("─── b.txt ───"));

    // All-session diff includes a.txt, b.txt, and c.txt.
    let all = store
        .diff(DiffScope::All, None, DEFAULT_DIFF_MAX_BYTES)
        .expect("diff all")
        .expect("summary");
    let all_paths: Vec<&str> = all.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(all_paths, vec!["a.txt", "b.txt", "c.txt"]);

    // Path filter narrows to a.txt only.
    let filtered = store
        .diff(DiffScope::All, Some("a.txt"), DEFAULT_DIFF_MAX_BYTES)
        .expect("diff filtered")
        .expect("summary");
    let filtered_paths: Vec<&str> = filtered.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(filtered_paths, vec!["a.txt"]);
}

#[test]
fn ignores_repo_external_diff_driver_and_disables_shared_root_dirs() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    fs::write(repo_dir.join("file.txt"), "one\n").unwrap();
    // Configure an external diff command that would fail if ever invoked.
    git(
        &repo_dir,
        &["config", "diff.external", "/nonexistent-diff-driver"],
    );

    let store = SnapshotStore::new(&agent_dir, Some(&session_dir), &repo_dir);
    let start = store.checkpoint("driver test").expect("checkpoint");
    fs::write(repo_dir.join("file.txt"), "two\n").unwrap();
    store.finish(&start).expect("finish").expect("end");

    let diff = store
        .diff(DiffScope::LastTurn, None, DEFAULT_DIFF_MAX_BYTES)
        .expect("diff must not invoke diff.external")
        .expect("summary");
    assert_eq!(diff.files.len(), 1);
    assert!(diff.patch.contains("-one"));
    assert!(diff.patch.contains("+two"));

    // Root and shared temp dir are disabled automatically.
    let root_store = SnapshotStore::new(&agent_dir, None, Path::new("/"));
    assert!(root_store.disabled_reason().is_some());
    let tmp_store = SnapshotStore::new(&agent_dir, None, &std::env::temp_dir());
    assert!(tmp_store.disabled_reason().is_some());
}

#[tokio::test]
async fn turn_controller_tools_gate_completes_start_before_tool_and_records_end() {
    let (_tmp, agent_dir, session_dir, repo_dir) = init_repo();
    fs::write(repo_dir.join("code.rs"), "fn main() {}\n").unwrap();

    let store = Arc::new(SnapshotStore::new(
        &agent_dir,
        Some(&session_dir),
        &repo_dir,
    ));
    let controller = SnapshotTurnController::new(Arc::clone(&store));

    controller.set_pending_label("update main");
    controller.start_turn_background();
    // Gate resolves once turn-start checkpoint has completed.
    controller.wait_for_tools_gate().await;
    assert_eq!(store.entries().len(), 1);
    assert!(store.entries()[0].end.is_none());

    // Simulate a tool edit after the gate opened.
    fs::write(
        repo_dir.join("code.rs"),
        "fn main() { println!(\"hi\"); }\n",
    )
    .unwrap();

    controller.finish_turn_background();
    let entries = controller.list_entries().await;
    assert_eq!(entries.len(), 1);
    assert!(entries[0].end.is_some());
    assert!(format_checkpoint_list(&entries).contains("1 checkpoint recorded"));

    let outcome = controller.undo(UndoMode::Safe).await.expect("async undo");
    assert!(matches!(outcome, UndoOutcome::Restored { .. }));
    assert_eq!(
        fs::read_to_string(repo_dir.join("code.rs")).unwrap(),
        "fn main() {}\n"
    );
}

#[test]
fn slash_command_arg_parsers_handle_options() {
    assert_eq!(parse_undo_args(""), Ok(UndoCommand::Undo(UndoMode::Safe)));
    assert_eq!(
        parse_undo_args("--force"),
        Ok(UndoCommand::Undo(UndoMode::Force))
    );
    assert_eq!(
        parse_undo_args("-f"),
        Ok(UndoCommand::Undo(UndoMode::Force))
    );
    assert_eq!(parse_undo_args("list"), Ok(UndoCommand::List));
    assert!(parse_undo_args("--bogus").is_err());

    assert_eq!(parse_diff_args(""), (DiffScope::LastTurn, None));
    assert_eq!(parse_diff_args("all"), (DiffScope::All, None));
    assert_eq!(
        parse_diff_args("all src/main.rs"),
        (DiffScope::All, Some("src/main.rs".to_string()))
    );
    assert_eq!(
        parse_diff_args("src/lib.rs"),
        (DiffScope::LastTurn, Some("src/lib.rs".to_string()))
    );
}
