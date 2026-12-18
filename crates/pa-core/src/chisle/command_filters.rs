//! Command-aware output filters (upstream `hooks/chisle-command-filters.js`,
//! MIT, Jay Pokale).
//!
//! Design credit (no code copied): RTK (<https://github.com/rtk-ai/rtk>). The
//! short `git status`, one-line `git log` headers with capped bodies, folded
//! remote branches, and compact `ls`/`wc`/test output follow RTK's output
//! shapes; no RTK source is included.
//!
//! Safety rules:
//! - Only recognised commands are touched; anything else returns `None`.
//! - Any segment piped into anything other than `head`/`tail` disables
//!   filtering for the whole call (`| cat` always shows raw output).
//! - Every printing segment in a compound call must share a filter kind for
//!   that filter to run; silent segments (`cd`, `export`, `true`, `:`,
//!   bare env assignments) are ignored.
//! - Output already produced by `rtk` (`rtk git status`) is left alone.
//! - Failures, errors, warnings, and summaries are never dropped; results are
//!   returned only when strictly shorter than the trimmed input.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("chisle command-filter regex compiles")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Kind {
    GitStatus,
    GitLog,
    GitDiff,
    GitBranch,
    Ls,
    Wc,
    Grep,
    Test,
    Progress,
}

struct Classified {
    kinds: BTreeSet<Kind>,
    flags: HashSet<String>,
}

static ANSI: LazyLock<Regex> =
    LazyLock::new(|| re(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"));
static STRIP_QUOTES: LazyLock<Regex> = LazyLock::new(|| re(r#"'[^']*'|"(?:\\.|[^"\\])*""#));
static LINE_CONT: LazyLock<Regex> = LazyLock::new(|| re(r"\\\r?\n"));
static SEG_SPLIT: LazyLock<Regex> = LazyLock::new(|| re(r"&&|\|\||;|\n"));
static ENV_ASSIGN: LazyLock<Regex> =
    LazyLock::new(|| re(r#"^(?:[A-Za-z_]\w*=(?:'[^']*'|"(?:\\.|[^"\\])*"|[^\s'"\\])*\s+)+"#));
static RUNNER_PAIRS: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"^(?:(?:pnpm|yarn) (?:exec|dlx)|(?:uv|poetry|pipenv|rye|hatch|pdm) run|bundle exec|python[\d.]* -m|py -m)\s+",
    )
});
static REDIRECT: LazyLock<Regex> = LazyLock::new(|| re(r"^[<>&]|^\d>"));
static LONG_FLAG: LazyLock<Regex> = LazyLock::new(|| re(r"^--\w"));
static SHORT_FLAGS: LazyLock<Regex> = LazyLock::new(|| re(r"^-[A-Za-z]+$"));
static GIT_FMT: LazyLock<Regex> = LazyLock::new(|| re(r"--(?:format|pretty|oneline)\b|--graph\b"));
static NODE_TEST: LazyLock<Regex> = LazyLock::new(|| re(r"\s--test\b"));
static PKG_RUN_TEST: LazyLock<Regex> = LazyLock::new(|| re(r"\s(?:run|run-script)\s+test"));
static MAKE_TEST: LazyLock<Regex> = LazyLock::new(|| re(r"\b(?:test|check)\b"));
static PIP_PROG: LazyLock<Regex> = LazyLock::new(|| re(r"^pip\d*(?:\.\d+)?$"));
static SILENT: LazyLock<Regex> = LazyLock::new(|| {
    re(r"^(?:cd(?:\s|$)|export\s+[A-Za-z_]|(?:true|:)$|(?:[A-Za-z_]\w*=\S*(?:\s+|$))+$)")
});
static BLANK_RUN: LazyLock<Regex> = LazyLock::new(|| re(r"\n{3,}"));
static PIPELINE_SAFE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(?:error|fail|warn|denied|fatal|panic|exception|traceback)"));

const RUNNERS: &[&str] = &[
    "sudo", "time", "command", "exec", "nice", "env", "npx", "bunx", "pnpx",
];
const TEST_PROGRAMS: &[&str] = &[
    "pytest", "py.test", "jest", "vitest", "mocha", "ava", "tap", "rspec", "phpunit",
];
const PKG_MANAGERS: &[&str] = &["npm", "pnpm", "yarn", "bun"];

static DROP_RULES: LazyLock<Vec<(Kind, Regex)>> = LazyLock::new(|| {
    vec![
        (
            Kind::GitStatus,
            re(r#"^\s*\((?:use "git |commit or discard )[^)]*\)\s*$"#),
        ),
        (
            Kind::Progress,
            re(
                r"^(?:remote: )?(?:Enumerating|Counting|Compressing|Writing|Receiving|Unpacking) objects:|^(?:remote: )?Resolving deltas:|^(?:remote: )?Total \d+ \(delta|^Delta compression using|^(?:Updating|Checking out) files:",
            ),
        ),
        // npm / pnpm
        (
            Kind::Progress,
            re(
                r"^\d+ packages? (?:is|are) looking for funding$|^\s*run `npm fund` for details$|^Progress: resolved \d+|^\+{5,}$",
            ),
        ),
        // pip
        (
            Kind::Progress,
            re(
                r"^Requirement already satisfied: |^\s*(?:Collecting|Downloading|Using cached|Obtaining) \S|^\s*━+",
            ),
        ),
        // cargo / go
        (
            Kind::Progress,
            re(
                r"^\s+(?:Compiling|Checking|Downloaded|Downloading|Fresh|Locking|Adding|Blocking) \S|^\s+Updating crates\.io index$|^go: (?:downloading|finding|extracting) ",
            ),
        ),
        // docker pull / buildkit
        (
            Kind::Progress,
            re(
                r"^[0-9a-f]{12}: (?:Pulling fs layer|Waiting|Verifying Checksum|Download complete|Pull complete|Already exists|Downloading|Extracting)|^#\d+ (?:sha256:[0-9a-f]+ [\d.]+[kMG]?B /|transferring |extracting sha256:)",
            ),
        ),
        // passing tests: pytest dots/-v, jest/vitest/mocha/node spec ticks, cargo, go
        (
            Kind::Test,
            re(
                r"^\S+\.py\s+[.sx]+\s*\[\s*\d+%\]$|^\S+::\S.*\sPASSED(?:\s+\[\s*\d+%\])?$|^\s*[✓✔√]\s|^\s*PASS\s+\S|^\s*▶\s|^test \S+ \.\.\. ok$|^\s*--- PASS: |^\s*# Subtest: ",
            ),
        ),
        // cargo test scaffolding
        (
            Kind::Test,
            re(
                r"^\s+Finished `|^\s+Running \S.* \(target[/\\]|^\s+Doc-tests \S+$|^running \d+ tests?$|^test result: ok\. 0 passed; 0 failed;|^note: run with `RUST_BACKTRACE=1`",
            ),
        ),
    ]
});

fn segments_of(command: &str) -> Vec<String> {
    let unquoted = STRIP_QUOTES.replace_all(command, "\"\"");
    let joined = LINE_CONT.replace_all(&unquoted, " ");
    let joined_str: &str = &joined;
    let mut parts = Vec::new();
    let mut last = 0;
    for found in SEG_SPLIT.find_iter(joined_str).flatten() {
        parts.push(joined[last..found.start()].to_string());
        last = found.end();
    }
    parts.push(joined[last..].to_string());
    parts
}

fn classify(segment: &str) -> Option<Classified> {
    let parts: Vec<&str> = segment.split('|').map(str::trim).collect();
    if parts[1..]
        .iter()
        .map(|part| part.split_whitespace().next().unwrap_or(""))
        .any(|prog| prog != "head" && prog != "tail")
    {
        return None;
    }

    let mut s = ENV_ASSIGN.replace(parts[0], "").into_owned();
    loop {
        let word = s.split_whitespace().next().unwrap_or("");
        if RUNNERS.contains(&word) {
            let rest = s[word.len()..].trim();
            s = ENV_ASSIGN.replace(rest, "").into_owned();
            continue;
        }
        if let Ok(Some(pair)) = RUNNER_PAIRS.find(&s) {
            s = s[pair.end()..].to_string();
            continue;
        }
        break;
    }

    let words: Vec<&str> = s
        .split_whitespace()
        .filter(|word| !REDIRECT.is_match(word).unwrap_or(false))
        .collect();
    let raw_prog = words.first().copied().unwrap_or("");
    let prog = raw_prog.rsplit(['/', '\\']).next().unwrap_or(raw_prog);
    let prog = prog
        .strip_suffix(".exe")
        .or_else(|| prog.strip_suffix(".EXE"))
        .or_else(|| prog.strip_suffix(".cmd"))
        .or_else(|| prog.strip_suffix(".CMD"))
        .unwrap_or(prog);
    if prog == "rtk" {
        return None;
    }

    let mut sub = "";
    let mut i = 1;
    while i < words.len() {
        if matches!(words[i], "-C" | "-c") {
            i += 2;
            continue;
        }
        if !words[i].starts_with('-') {
            sub = words[i];
            break;
        }
        i += 1;
    }

    let mut flags = HashSet::new();
    for word in &words[1..] {
        if LONG_FLAG.is_match(word).unwrap_or(false) {
            let flag = word.split_once('=').map_or(*word, |(head, _)| head);
            flags.insert(flag.to_string());
        } else if SHORT_FLAGS.is_match(word).unwrap_or(false) {
            for ch in word[1..].chars() {
                flags.insert(ch.to_string());
            }
        }
    }

    let mut kinds = BTreeSet::new();
    if prog == "git" {
        let fmt = GIT_FMT.is_match(&s).unwrap_or(false);
        if sub == "status"
            && !flags.contains("s")
            && !flags.contains("--short")
            && !flags.contains("--porcelain")
        {
            kinds.insert(Kind::GitStatus);
        }
        if matches!(sub, "push" | "pull" | "fetch" | "clone") {
            kinds.insert(Kind::Progress);
        }
        if matches!(sub, "log" | "show") && !fmt {
            kinds.insert(Kind::GitLog);
        }
        if matches!(sub, "diff" | "show" | "log") {
            kinds.insert(Kind::GitDiff);
        }
        if sub == "branch" && !flags.contains("v") && !flags.contains("--verbose") {
            kinds.insert(Kind::GitBranch);
        }
    }
    if prog == "ls" && flags.contains("l") {
        kinds.insert(Kind::Ls);
    }
    if prog == "wc" {
        kinds.insert(Kind::Wc);
    }
    if matches!(prog, "grep" | "egrep" | "rg")
        && (flags.contains("n") || flags.contains("--line-number") || prog == "rg")
        && (flags.contains("r")
            || flags.contains("R")
            || flags.contains("H")
            || flags.contains("--recursive")
            || prog == "rg")
    {
        kinds.insert(Kind::Grep);
    }
    if TEST_PROGRAMS.contains(&prog)
        || (prog == "node" && NODE_TEST.is_match(&s).unwrap_or(false))
        || (matches!(prog, "go" | "deno" | "bun" | "dotnet") && sub == "test")
        || (prog == "cargo" && matches!(sub, "test" | "nextest"))
        || (PKG_MANAGERS.contains(&prog)
            && (matches!(sub, "test" | "t")
                || (matches!(sub, "run" | "run-script")
                    && PKG_RUN_TEST.is_match(&s).unwrap_or(false))))
        || (prog == "make" && MAKE_TEST.is_match(sub).unwrap_or(false))
    {
        kinds.insert(Kind::Test);
    }
    if (PKG_MANAGERS.contains(&prog)
        && matches!(sub, "install" | "i" | "ci" | "add" | "update" | "upgrade"))
        || PIP_PROG.is_match(prog).unwrap_or(false)
        || (prog == "uv" && matches!(sub, "pip" | "sync" | "add"))
        || (prog == "poetry" && matches!(sub, "install" | "add" | "update"))
        || (prog == "cargo"
            && matches!(
                sub,
                "build"
                    | "check"
                    | "run"
                    | "test"
                    | "nextest"
                    | "clippy"
                    | "install"
                    | "update"
                    | "fetch"
                    | "doc"
            ))
        || (prog == "go"
            && matches!(
                sub,
                "build" | "test" | "get" | "mod" | "run" | "install" | "vet"
            ))
        || (prog == "docker" && matches!(sub, "build" | "pull" | "compose" | "buildx"))
        || prog == "docker-compose"
        || (matches!(prog, "bundle" | "composer") && matches!(sub, "install" | "update"))
    {
        kinds.insert(Kind::Progress);
    }

    (!kinds.is_empty()).then_some(Classified { kinds, flags })
}

/// Filter kinds shared by every printing segment in `command`, or `None`.
pub(crate) fn kinds_for(command: &str) -> Option<BTreeSet<Kind>> {
    if command.trim().is_empty() {
        return None;
    }
    let mut kinds: Option<BTreeSet<Kind>> = None;
    for seg in segments_of(command) {
        let s = seg.trim();
        if s.is_empty() || SILENT.is_match(s).unwrap_or(false) {
            continue;
        }
        let classified = classify(s)?;
        kinds = Some(match kinds {
            Some(existing) => existing.intersection(&classified.kinds).copied().collect(),
            None => classified.kinds,
        });
    }
    kinds.filter(|set| !set.is_empty())
}

static GO_RUN_HEAD: LazyLock<Regex> = LazyLock::new(|| re(r"^=== RUN\s"));
static GO_KEEP_MARKER: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*--- (?:FAIL|SKIP): (\S+)"));
static GO_EVENT: LazyLock<Regex> = LazyLock::new(|| re(r"^=== (RUN|PAUSE|CONT|NAME)\s+(\S+)"));
static GO_END_MARKER: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*--- (?:PASS|FAIL|SKIP): "));

fn go_verbose(lines: Vec<String>) -> Vec<String> {
    if !lines
        .iter()
        .any(|l| GO_RUN_HEAD.is_match(l).unwrap_or(false))
    {
        return lines;
    }
    let keep: HashSet<String> = lines
        .iter()
        .filter_map(|l| {
            GO_KEEP_MARKER
                .captures(l)
                .ok()
                .flatten()
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string())
        })
        .collect();
    let mut out = Vec::with_capacity(lines.len());
    let mut cur: Option<String> = None;
    for line in lines {
        if let Ok(Some(caps)) = GO_EVENT.captures(&line) {
            let kind = caps.get(1).map_or("", |m| m.as_str());
            let name = caps.get(2).map_or("", |m| m.as_str());
            cur = Some(name.to_string());
            if keep.contains(name) && kind != "PAUSE" {
                out.push(line);
            }
            continue;
        }
        if GO_END_MARKER.is_match(&line).unwrap_or(false) {
            cur = None;
        } else if cur.as_deref().is_some_and(|name| !keep.contains(name)) {
            continue;
        }
        out.push(line);
    }
    out
}

static TAP_OK: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*ok \d+ - "));
static TAP_YAML_START: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*---$"));
static TAP_YAML_END: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*\.\.\.$"));

fn drop_tap_passes(lines: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        if TAP_OK.is_match(&lines[i]).unwrap_or(false) {
            if lines
                .get(i + 1)
                .is_some_and(|next| TAP_YAML_START.is_match(next).unwrap_or(false))
            {
                let mut j = i + 2;
                while j < lines.len() && !TAP_YAML_END.is_match(&lines[j]).unwrap_or(false) {
                    j += 1;
                }
                i = j + 1;
            } else {
                i += 1;
            }
            continue;
        }
        out.push(lines[i].clone());
        i += 1;
    }
    out
}

static CARGO_FAIL_ITEM: LazyLock<Regex> = LazyLock::new(|| re(r"^    \S+$"));
static CARGO_RESULT: LazyLock<Regex> =
    LazyLock::new(|| re(r"^(test result: \w+\. .*?); finished in (\S+)$"));

fn compact_cargo(lines: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let line = &lines[i];
        if line == "failures:"
            && lines
                .get(i + 1)
                .is_some_and(|next| CARGO_FAIL_ITEM.is_match(next).unwrap_or(false))
        {
            while lines
                .get(i + 1)
                .is_some_and(|next| CARGO_FAIL_ITEM.is_match(next).unwrap_or(false))
            {
                i += 1;
            }
            i += 1;
            continue;
        }
        if let Ok(Some(caps)) = CARGO_RESULT.captures(line) {
            let head = caps.get(1).map_or("", |m| m.as_str());
            let duration = caps.get(2).map_or("", |m| m.as_str());
            let trimmed_head = head
                .split("; ")
                .enumerate()
                .filter(|(idx, part)| {
                    *idx == 0
                        || !part.strip_prefix("0 ").is_some_and(|rest| {
                            !rest.is_empty()
                                && rest.bytes().all(|b| b.is_ascii_lowercase() || b == b' ')
                        })
                })
                .map(|(_, part)| part)
                .collect::<Vec<_>>()
                .join("; ");
            out.push(format!("{trimmed_head} ({duration})"));
        } else {
            out.push(line.clone());
        }
        i += 1;
    }
    out
}

static STATUS_ENTRY: LazyLock<Regex> = LazyLock::new(|| re(r"^([a-z ]+):\s+(.*)$"));
static STATUS_FOOTER: LazyLock<Regex> = LazyLock::new(|| {
    re(r"^no changes added to commit|^nothing added to commit but untracked files present")
});
static BRANCH_UP_TO_DATE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?m)^On branch (\S+)\nYour branch is up to date with '([^']+)'\.$"));
static BRANCH_AHEAD_BEHIND: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"(?m)^On branch (\S+)\nYour branch is (ahead of|behind) '([^']+)' by (\d+) commits?(?:, and can be fast-forwarded)?\.$",
    )
});
static BRANCH_DIVERGED: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"(?m)^On branch (\S+)\nYour branch and '([^']+)' have diverged,\nand have (\d+) and (\d+) different commits each, respectively\.$",
    )
});
static BRANCH_PLAIN: LazyLock<Regex> = LazyLock::new(|| re(r"(?m)^On branch (\S+)$"));

#[derive(Clone, Copy)]
enum StatusSection {
    Staged,
    Unstaged,
    Unmerged,
    Untracked,
    Ignored,
}

fn short_status(lines: Vec<String>) -> Vec<String> {
    fn upsert(
        index: &mut HashMap<String, usize>,
        lines: &mut Vec<String>,
        key: String,
        value: String,
    ) {
        if let Some(&idx) = index.get(&key) {
            lines[idx] = value;
        } else {
            let idx = lines.len();
            index.insert(key, idx);
            lines.push(value);
        }
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut file_index: HashMap<String, usize> = HashMap::new();
    let mut file_lines: Vec<String> = Vec::new();
    let mut sec: Option<StatusSection> = None;
    let mut insert_at: Option<usize> = None;

    for line in lines {
        let next_sec = match line.as_str() {
            "Changes to be committed:" => Some(StatusSection::Staged),
            "Changes not staged for commit:" => Some(StatusSection::Unstaged),
            "Unmerged paths:" => Some(StatusSection::Unmerged),
            "Untracked files:" => Some(StatusSection::Untracked),
            "Ignored files:" => Some(StatusSection::Ignored),
            _ => None,
        };
        if let Some(section) = next_sec {
            sec = Some(section);
            if insert_at.is_none() {
                insert_at = Some(out.len());
            }
            continue;
        }
        if line.trim().is_empty() {
            sec = None;
            continue;
        }
        if let (Some(section), Some(entry)) = (sec, line.strip_prefix('\t')) {
            match section {
                StatusSection::Untracked => {
                    upsert(
                        &mut file_index,
                        &mut file_lines,
                        format!("??{entry}"),
                        format!("?? {entry}"),
                    );
                    continue;
                }
                StatusSection::Ignored => {
                    upsert(
                        &mut file_index,
                        &mut file_lines,
                        format!("!!{entry}"),
                        format!("!! {entry}"),
                    );
                    continue;
                }
                StatusSection::Unmerged => {
                    if let Ok(Some(caps)) = STATUS_ENTRY.captures(entry) {
                        let label = caps.get(1).map_or("", |m| m.as_str());
                        let path = caps.get(2).map_or("", |m| m.as_str());
                        let code = match label {
                            "both modified" => Some("UU"),
                            "added by us" => Some("AU"),
                            "added by them" => Some("UA"),
                            "deleted by us" => Some("DU"),
                            "deleted by them" => Some("UD"),
                            "both added" => Some("AA"),
                            "both deleted" => Some("DD"),
                            _ => None,
                        };
                        if let Some(code) = code {
                            upsert(
                                &mut file_index,
                                &mut file_lines,
                                path.to_string(),
                                format!("{code} {path}"),
                            );
                            continue;
                        }
                    }
                }
                StatusSection::Staged | StatusSection::Unstaged => {
                    if let Ok(Some(caps)) = STATUS_ENTRY.captures(entry) {
                        let label = caps.get(1).map_or("", |m| m.as_str());
                        let path = caps.get(2).map_or("", |m| m.as_str());
                        let code = match label {
                            "modified" => Some('M'),
                            "new file" => Some('A'),
                            "deleted" => Some('D'),
                            "renamed" => Some('R'),
                            "copied" => Some('C'),
                            "typechange" => Some('T'),
                            _ => None,
                        };
                        if let Some(code) = code {
                            let prev_x = file_index
                                .get(path)
                                .and_then(|&idx| file_lines[idx].chars().next());
                            let (x, y) = match section {
                                StatusSection::Staged => (code, ' '),
                                StatusSection::Unstaged => (prev_x.unwrap_or(' '), code),
                                StatusSection::Unmerged
                                | StatusSection::Untracked
                                | StatusSection::Ignored => unreachable!(),
                            };
                            upsert(
                                &mut file_index,
                                &mut file_lines,
                                path.to_string(),
                                format!("{x}{y} {path}"),
                            );
                            continue;
                        }
                    }
                }
            }
        }
        if STATUS_FOOTER.is_match(&line).unwrap_or(false) {
            continue;
        }
        out.push(line);
    }

    if let Some(at) = insert_at {
        out.splice(at..at, file_lines);
    }

    let text = out.join("\n");
    let text = BRANCH_UP_TO_DATE.replace_all(&text, "* $1...$2");
    let text = BRANCH_AHEAD_BEHIND.replace_all(&text, |caps: &fancy_regex::Captures<'_, str>| {
        let branch = caps.get(1).map_or("", |m| m.as_str());
        let dir = caps.get(2).map_or("", |m| m.as_str());
        let up = caps.get(3).map_or("", |m| m.as_str());
        let count = caps.get(4).map_or("", |m| m.as_str());
        let label = if dir == "behind" { "behind" } else { "ahead" };
        format!("* {branch}...{up} [{label} {count}]")
    });
    let text = BRANCH_DIVERGED.replace_all(&text, "* $1...$2 [ahead $3, behind $4]");
    let text = BRANCH_PLAIN.replace_all(&text, "* $1");
    text.split('\n').map(str::to_string).collect()
}

static DIFF_HEAD: LazyLock<Regex> = LazyLock::new(|| re(r"^diff --git a/(.*) b/(.*)$"));
static DIFF_SKIP: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"^index [0-9a-f]+\.\.[0-9a-f]+|^similarity index |^dissimilarity index |^(?:rename|copy) to ",
    )
});
static DIFF_NEW_FILE: LazyLock<Regex> = LazyLock::new(|| re(r"^new file mode (\d+)"));
static DIFF_DEL_FILE: LazyLock<Regex> = LazyLock::new(|| re(r"^deleted file mode (\d+)"));
static DIFF_OLD_MODE: LazyLock<Regex> = LazyLock::new(|| re(r"^old mode (\d+)"));
static DIFF_NEW_MODE: LazyLock<Regex> = LazyLock::new(|| re(r"^new mode (\d+)"));
static DIFF_RENAME_FROM: LazyLock<Regex> = LazyLock::new(|| re(r"^(?:rename|copy) from (.*)"));
static DIFF_MINUS: LazyLock<Regex> = LazyLock::new(|| re(r"^--- (?:a/(.*)|/dev/null)$"));
static DIFF_PLUS: LazyLock<Regex> = LazyLock::new(|| re(r"^\+\+\+ (?:b/(.*)|/dev/null)$"));

fn compact_diff(lines: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let Some(head_caps) = DIFF_HEAD.captures(&lines[i]).ok().flatten() else {
            out.push(lines[i].clone());
            i += 1;
            continue;
        };
        let mut path = head_caps.get(2).map_or("", |m| m.as_str()).to_string();
        let mut notes: Vec<String> = Vec::new();
        let mut j = i + 1;
        while j < lines.len() {
            let h = &lines[j];
            if DIFF_SKIP.is_match(h).unwrap_or(false) || DIFF_MINUS.is_match(h).unwrap_or(false) {
                j += 1;
                continue;
            }
            if DIFF_NEW_FILE.is_match(h).unwrap_or(false) {
                notes.push("new".to_string());
                j += 1;
                continue;
            }
            if DIFF_DEL_FILE.is_match(h).unwrap_or(false) {
                notes.push("deleted".to_string());
                j += 1;
                continue;
            }
            if let Ok(Some(c)) = DIFF_OLD_MODE.captures(h) {
                notes.push(format!("mode {}", c.get(1).map_or("", |m| m.as_str())));
                j += 1;
                continue;
            }
            if let Ok(Some(c)) = DIFF_NEW_MODE.captures(h) {
                notes.push(format!("-> {}", c.get(1).map_or("", |m| m.as_str())));
                j += 1;
                continue;
            }
            if let Ok(Some(c)) = DIFF_RENAME_FROM.captures(h) {
                let from = c.get(1).map_or("", |m| m.as_str());
                path = format!("{from} -> {path}");
                j += 1;
                continue;
            }
            if let Ok(Some(c)) = DIFF_PLUS.captures(h) {
                if !path.contains(" -> ") {
                    if let Some(plus_path) = c.get(1) {
                        path = plus_path.as_str().to_string();
                    }
                }
                j += 1;
                continue;
            }
            break;
        }
        if notes.is_empty() {
            out.push(path);
        } else {
            out.push(format!("{path} ({})", notes.join(" ")));
        }
        i = j;
    }
    out
}

static STAT_SUMMARY: LazyLock<Regex> = LazyLock::new(|| {
    re(r"^ (\d+) files? changed(?:, (\d+) insertions?\(\+\))?(?:, (\d+) deletions?\(-\))?$")
});
static STAT_LINE: LazyLock<Regex> =
    LazyLock::new(|| re(r"^ (\S.*?)\s+\|\s+(?:(\d+)(?: ?[+-]*)?|(Bin .*))$"));

fn compact_stat(lines: &[String]) -> Vec<String> {
    let mut out = lines.to_owned();
    for (i, line) in lines.iter().enumerate() {
        let Some(caps) = STAT_SUMMARY.captures(line).ok().flatten() else {
            continue;
        };
        let files = caps.get(1).map_or("", |m| m.as_str());
        let plural = if files == "1" { "" } else { "s" };
        let ins = caps
            .get(2)
            .map_or(String::new(), |m| format!(" +{}", m.as_str()));
        let del = caps
            .get(3)
            .map_or(String::new(), |m| format!(" -{}", m.as_str()));
        out[i] = format!("{files} file{plural}{ins}{del}");
        let mut j = i;
        while j > 0 {
            j -= 1;
            let Some(m) = STAT_LINE.captures(&lines[j]).ok().flatten() else {
                break;
            };
            let path = m.get(1).map_or("", |c| c.as_str());
            let count = m.get(2).or_else(|| m.get(3)).map_or("", |c| c.as_str());
            out[j] = format!("{path} | {count}");
        }
    }
    out
}

const BODY_CAP: usize = 3;
static COMMIT_HEAD: LazyLock<Regex> = LazyLock::new(|| re(r"^commit ([0-9a-f]{40})(.*)$"));
static AUTHOR_LINE: LazyLock<Regex> = LazyLock::new(|| re(r"^Author:\s+(.*?)(?:\s*<[^>]*>)?$"));
static LOG_HEADER: LazyLock<Regex> = LazyLock::new(|| re(r"^(Merge|Author|Date):\s+(.*)$"));
static GIT_DATE: LazyLock<Regex> =
    LazyLock::new(|| re(r"^\w{3} (\w{3}) (\d{1,2}) [\d:]+ (\d{4}) [+-]\d{4}$"));
static TRAILER: LazyLock<Regex> =
    LazyLock::new(|| re(r"^(?:[A-Za-z][\w-]*|BREAKING CHANGE)(?:: | #)\S"));
static EMAIL_SUFFIX: LazyLock<Regex> = LazyLock::new(|| re(r"\s*<[^>]*>$"));

fn compact_git_log(lines: &[String]) -> Vec<String> {
    let commits = lines
        .iter()
        .filter(|l| COMMIT_HEAD.is_match(l).unwrap_or(false))
        .count();
    let many = commits > 1;
    let authors: HashSet<String> = lines
        .iter()
        .filter_map(|l| {
            AUTHOR_LINE
                .captures(l)
                .ok()
                .flatten()
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string())
        })
        .collect();
    let one_author = (many && authors.len() == 1)
        .then(|| authors.iter().next().cloned())
        .flatten();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    if let Some(author) = &one_author {
        out.push(format!("(all by {author})"));
    }

    let mut i = 0;
    while i < lines.len() {
        let Some(head_caps) = COMMIT_HEAD.captures(&lines[i]).ok().flatten() else {
            out.push(lines[i].clone());
            i += 1;
            continue;
        };
        let hash = head_caps.get(1).map_or("", |m| m.as_str());
        let deco = head_caps.get(2).map_or("", |m| m.as_str());
        let mut meta = String::new();
        let mut merge = String::new();
        let mut j = i + 1;
        while j < lines.len() {
            let Some(h) = LOG_HEADER.captures(&lines[j]).ok().flatten() else {
                break;
            };
            let key = h.get(1).map_or("", |m| m.as_str());
            let val = h.get(2).map_or("", |m| m.as_str());
            match key {
                "Merge" => merge = format!(" merge {val}"),
                "Author" => {
                    if one_author.is_none() {
                        let name = EMAIL_SUFFIX.replace(val, "");
                        meta.push(' ');
                        meta.push_str(&name);
                    }
                }
                "Date" => {
                    let formatted = GIT_DATE
                        .captures(val)
                        .ok()
                        .flatten()
                        .and_then(|d| {
                            let mon = match d.get(1)?.as_str() {
                                "Jan" => "01",
                                "Feb" => "02",
                                "Mar" => "03",
                                "Apr" => "04",
                                "May" => "05",
                                "Jun" => "06",
                                "Jul" => "07",
                                "Aug" => "08",
                                "Sep" => "09",
                                "Oct" => "10",
                                "Nov" => "11",
                                "Dec" => "12",
                                _ => return None,
                            };
                            let day = d.get(2)?.as_str();
                            let year = d.get(3)?.as_str();
                            Some(format!("{year}-{mon}-{day:0>2}"))
                        })
                        .unwrap_or_else(|| val.to_string());
                    meta = format!(" {formatted}{meta}");
                }
                _ => {}
            }
            j += 1;
        }
        if lines.get(j).is_some_and(String::is_empty) {
            j += 1;
        }

        let mut body: Vec<&str> = Vec::new();
        let mut para = 0usize;
        while j < lines.len() && (lines[j].starts_with("    ") || lines[j].trim().is_empty()) {
            if !lines[j].trim().is_empty() {
                body.push(&lines[j][4..]);
            } else if j + 1 < lines.len() && !lines[j + 1].starts_with("    ") {
                j += 1;
                break;
            } else {
                para = body.len();
            }
            j += 1;
        }
        let trailers = if para > 0
            && !body[para..].is_empty()
            && body[para..]
                .iter()
                .all(|line| TRAILER.is_match(line).unwrap_or(false))
        {
            body.split_off(para)
        } else {
            Vec::new()
        };
        let subject = if body.is_empty() { "" } else { body.remove(0) };
        let short_hash = &hash[..10];
        let trimmed_meta = meta.trim();
        out.push(format!(
            "{short_hash}{deco}{merge} {subject} ({trimmed_meta})"
        ));
        let keep_len = if many {
            body.len().min(BODY_CAP)
        } else {
            body.len()
        };
        for line in &body[..keep_len] {
            out.push(format!("  {line}"));
        }
        if keep_len < body.len() {
            out.push(format!("  [+{} lines]", body.len() - keep_len));
        }
        for line in trailers {
            out.push(format!("  {line}"));
        }
        while j < lines.len() && !COMMIT_HEAD.is_match(&lines[j]).unwrap_or(false) {
            // Only truly empty lines: a blank context line in a patch is " ".
            if many && lines[j].is_empty() {
                j += 1;
                continue;
            }
            out.push(lines[j].clone());
            j += 1;
        }
        i = j;
    }
    out
}

static BRANCH_REMOTE_ONLY: LazyLock<Regex> =
    LazyLock::new(|| re(r"^  ([^/\s]+)/(\S+(?: -> \S+)?)$"));
static BRANCH_REMOTE_ALL: LazyLock<Regex> =
    LazyLock::new(|| re(r"^  remotes/([^/\s]+)/(\S+(?: -> \S+)?)$"));

enum BranchRow {
    Line(String),
    Remote(String),
}

fn compact_branches(lines: Vec<String>, all_remote: bool) -> Vec<String> {
    let pattern = if all_remote {
        &*BRANCH_REMOTE_ONLY
    } else {
        &*BRANCH_REMOTE_ALL
    };
    let mut rows: Vec<BranchRow> = Vec::with_capacity(lines.len());
    let mut remotes: HashMap<String, Vec<String>> = HashMap::new();
    for line in lines {
        let Some(caps) = pattern.captures(&line).ok().flatten() else {
            rows.push(BranchRow::Line(line));
            continue;
        };
        let remote = caps.get(1).map_or("", |m| m.as_str()).to_string();
        let branch = caps
            .get(2)
            .map_or("", |m| m.as_str())
            .replace(&format!(" -> {remote}/"), " -> ");
        if !remotes.contains_key(&remote) {
            rows.push(BranchRow::Remote(remote.clone()));
        }
        remotes.entry(remote).or_default().push(branch);
    }
    rows.into_iter()
        .map(|row| match row {
            BranchRow::Line(line) => line,
            BranchRow::Remote(remote) => {
                let joined = remotes
                    .get(&remote)
                    .map_or_else(String::new, |v| v.join(", "));
                format!("{remote}/: {joined}")
            }
        })
        .collect()
}

static LS_LINE: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"^([-dlcbps])([rwxsStT-]{9})([.+@]?)\s+\d+\s+(\S+)\s+(\S+)\s+(\d+|\d+,\s*\d+|[\d.]+[KMGTP]?)\s+(\w{3}\s+\d{1,2}\s+(?:\d{1,2}:\d{2}|\d{4})|\d{4}-\d{2}-\d{2}(?: [\d:.]+(?: [+-]\d{4})?)?)\s(.+)$",
    )
});
static LS_TOTAL: LazyLock<Regex> = LazyLock::new(|| re(r"^total \d"));

struct LsEntry {
    kind: char,
    perm: String,
    acl: String,
    owner: String,
    size: String,
    date: String,
    name: String,
}

fn compact_ls(lines: Vec<String>, keep_date: bool, current_user: Option<&str>) -> Vec<String> {
    let parsed: Vec<Option<LsEntry>> = lines
        .iter()
        .map(|line| {
            let c = LS_LINE.captures(line).ok().flatten()?;
            Some(LsEntry {
                kind: c.get(1)?.as_str().chars().next()?,
                perm: c.get(2)?.as_str().to_string(),
                acl: c.get(3)?.as_str().to_string(),
                owner: format!("{}:{}", c.get(4)?.as_str(), c.get(5)?.as_str()),
                size: c.get(6)?.as_str().to_string(),
                date: c.get(7)?.as_str().to_string(),
                name: c.get(8)?.as_str().to_string(),
            })
        })
        .collect();

    let mut owner_counts: Vec<(String, usize)> = Vec::new();
    for entry in parsed.iter().flatten() {
        if let Some((_, count)) = owner_counts.iter_mut().find(|(o, _)| o == &entry.owner) {
            *count += 1;
        } else {
            owner_counts.push((entry.owner.clone(), 1));
        }
    }
    let main_owner = owner_counts
        .iter()
        .enumerate()
        .max_by(|(ia, (_, ca)), (ib, (_, cb))| ca.cmp(cb).then_with(|| ib.cmp(ia)))
        .map(|(_, (owner, _))| owner.clone());

    let mut out = Vec::with_capacity(lines.len() + 1);
    if let Some(main) = &main_owner {
        let main_user = main.split(':').next().unwrap_or("");
        if owner_counts.len() > 1 || current_user != Some(main_user) {
            let suffix = if owner_counts.len() > 1 {
                " unless shown"
            } else {
                ""
            };
            out.push(format!("(owner {main}{suffix})"));
        }
    }

    for (line, entry) in lines.into_iter().zip(parsed) {
        let Some(entry) = entry else {
            if !LS_TOTAL.is_match(&line).unwrap_or(false) {
                out.push(line);
            }
            continue;
        };
        if entry.name == ".." {
            continue;
        }
        let own = if main_owner.as_deref() == Some(entry.owner.as_str()) {
            String::new()
        } else {
            format!(" {}", entry.owner)
        };
        let date = if keep_date {
            let normalized = entry.date.split_whitespace().collect::<Vec<_>>().join(" ");
            format!(" {normalized}")
        } else {
            String::new()
        };
        let name = if entry.kind == 'd' {
            format!("{}/", entry.name)
        } else {
            entry.name
        };
        let size = if entry.kind == 'd' {
            String::new()
        } else {
            format!(" {}", entry.size)
        };
        let kind_prefix = if matches!(entry.kind, '-' | 'd' | 'l') {
            String::new()
        } else {
            entry.kind.to_string()
        };
        let acl = if entry.acl == "." {
            ""
        } else {
            entry.acl.as_str()
        };
        let bytes = entry.perm.as_bytes();
        let mut special = 0u8;
        let mut digits = String::with_capacity(4);
        for k in 0..3 {
            let base = k * 3;
            let r = u8::from(bytes[base] == b'r') * 4;
            let w = u8::from(bytes[base + 1] == b'w') * 2;
            let x_byte = bytes[base + 2];
            let x = u8::from(matches!(x_byte, b'x' | b's' | b't'));
            if matches!(x_byte, b's' | b'S' | b't' | b'T') {
                special += [4, 2, 1][k];
            }
            digits.push(char::from(b'0' + r + w + x));
        }
        let mode = if special > 0 {
            format!("{special}{digits}")
        } else {
            digits
        };
        out.push(format!("{kind_prefix}{mode}{acl}{size}{own}{date} {name}"));
    }
    out
}

fn compact_wc(lines: &[String]) -> Vec<String> {
    let mut rows: Vec<Vec<String>> = lines
        .iter()
        .map(|line| line.split_whitespace().map(str::to_string).collect())
        .collect();
    let paths: Vec<&str> = rows
        .iter()
        .filter_map(|row| {
            let last = row.last()?.as_str();
            (row.len() > 1 && last != "total").then_some(last)
        })
        .collect();
    let dir = if paths.len() > 1 {
        paths[0]
            .rfind('/')
            .map_or("", |idx| &paths[0][..=idx])
            .to_string()
    } else {
        String::new()
    };
    let shared = !dir.is_empty()
        && paths
            .iter()
            .all(|path| path.starts_with(&dir) && !path[dir.len()..].contains('/'));
    let mut out = Vec::with_capacity(rows.len() + usize::from(shared));
    if shared {
        out.push(dir.clone());
    }
    for row in &mut rows {
        if shared && row.len() > 1 {
            if let Some(last) = row.last_mut() {
                if last != "total" {
                    *last = last[dir.len()..].to_string();
                }
            }
        }
        out.push(row.join(" "));
    }
    out
}

static GREP_MATCH: LazyLock<Regex> = LazyLock::new(|| re(r"^(.+?):(\d+):(.*)$"));
static GREP_CTX: LazyLock<Regex> = LazyLock::new(|| re(r"^-(\d+)-(.*)$"));

fn group_grep(lines: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    let mut cur: Option<String> = None;
    for line in lines {
        if let Ok(Some(caps)) = GREP_MATCH.captures(&line) {
            let path = caps.get(1).map_or("", |m| m.as_str());
            let num = caps.get(2).map_or("", |m| m.as_str());
            let rest = caps.get(3).map_or("", |m| m.as_str());
            if cur.as_deref() != Some(path) {
                cur = Some(path.to_string());
                out.push(path.to_string());
            }
            out.push(format!("{num}:{rest}"));
            continue;
        }
        if let Some(caps) = cur
            .as_deref()
            .and_then(|path| line.strip_prefix(path))
            .and_then(|tail| GREP_CTX.captures(tail).ok().flatten())
        {
            let num = caps.get(1).map_or("", |m| m.as_str());
            let rest = caps.get(2).map_or("", |m| m.as_str());
            out.push(format!("{num}-{rest}"));
            continue;
        }
        if line != "--" {
            cur = None;
        }
        out.push(line);
    }
    out
}

/// Apply recognised command-aware filters to `text`; returns `None` when
/// `command` is unrecognised, unsafe to filter, or the output does not shrink.
pub(crate) fn filter_command(command: &str, text: &str) -> Option<String> {
    let current_user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .ok();
    filter_command_for_user(command, text, current_user.as_deref())
}

fn filter_command_for_user(
    command: &str,
    text: &str,
    current_user: Option<&str>,
) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    let kinds = kinds_for(command)?;
    let segs: Vec<Classified> = segments_of(command)
        .into_iter()
        .filter_map(|seg| {
            let trimmed = seg.trim();
            (!trimmed.is_empty()).then(|| classify(trimmed)).flatten()
        })
        .collect();
    let has = |flag: &str| segs.iter().any(|c| c.flags.contains(flag));

    // Progress bars redraw with \r; keep only the last visible frame.
    let stripped = ANSI.replace_all(text, "");
    let mut lines: Vec<String> = stripped
        .split('\n')
        .map(|line| {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.contains('\r') {
                line.split('\r')
                    .rfind(|frame| !frame.is_empty())
                    .unwrap_or("")
                    .to_string()
            } else {
                line.to_string()
            }
        })
        .collect();

    if kinds.contains(&Kind::Test) {
        lines = go_verbose(drop_tap_passes(&lines));
    }
    lines.retain(|line| {
        !DROP_RULES.iter().any(|(kind, pattern)| {
            kinds.contains(kind)
                && pattern.is_match(line).unwrap_or(false)
                && !(*kind != Kind::Test && PIPELINE_SAFE.is_match(line).unwrap_or(false))
        })
    });
    if kinds.contains(&Kind::Test) {
        lines = compact_cargo(&lines);
    }
    if kinds.contains(&Kind::GitStatus) {
        lines = short_status(lines);
    }
    if kinds.contains(&Kind::GitDiff) {
        lines = compact_stat(&compact_diff(&lines));
    }
    if kinds.contains(&Kind::GitLog) {
        lines = compact_git_log(&lines);
    }
    if kinds.contains(&Kind::GitBranch) {
        lines = compact_branches(lines, has("r") || has("--remotes"));
    }
    if kinds.contains(&Kind::Ls) {
        lines = compact_ls(lines, has("t"), current_user);
    }
    if kinds.contains(&Kind::Wc) && kinds.len() == 1 {
        lines = compact_wc(&lines);
    }
    if kinds.contains(&Kind::Grep) && kinds.len() == 1 {
        lines = group_grep(lines);
    }

    let joined = lines.join("\n");
    let collapsed = BLANK_RUN.replace_all(&joined, "\n\n");
    let out = collapsed.trim_matches('\n');
    let original_trimmed = text.trim_matches('\n');
    (out.chars().count() < original_trimmed.chars().count()).then(|| out.to_string())
}

#[cfg(test)]
mod tests;
