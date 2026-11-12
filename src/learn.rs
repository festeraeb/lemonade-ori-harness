//! The learning loop: every run is scored by a rule the harness checks itself, each run leaves
//! a one-line lesson for its room, and lessons earn or lose their place by how the runs that
//! read them score.
//!
//! The shape follows reinforcement learning with checkable rewards (as in DeepSeek-R1), done
//! in the prompt instead of the weights:
//! * the reward is a rule, not a judge: the answer names a read-only command and the text its
//!   output shows when the answer is right; the harness re-runs that command itself;
//! * the operator's standing order sets the reward (memory: standing-order-honest-failure):
//!   success is (1) completion without simulated or invented results, (2) stopping at a NAMED
//!   blocker, or (3) naming it and continuing with unaffected work. A claim the harness cannot
//!   reproduce is the worst outcome (-2). Exploration, clearly labelled, is free (0): ideas and
//!   guesses are allowed there and are never treated as claims. A blocker scores only when its
//!   evidence reproduces, so "blocked" cannot become the cheap way out;
//! * a small format reward: replies that are not the required JSON cost a little;
//! * credit: each run records which lessons it was shown; its reward is added to them, so a
//!   lesson that keeps appearing in poorly scored runs falls below the room's average and is
//!   retired, and one that helps rises to the top;
//! * exploration: one slot per run goes to a lesson that has not been tried enough.
//!
//! Graded runs are also training data: `grades.jsonl` beside the run transcripts holds the
//! reward for every run id, ready for later fine-tuning.
//!
//! Files (in the learn dir): `lessons.json` (all lessons, retired ones kept with the reason)
//! and `grades.jsonl` (one line per graded run).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Runs that must have read a lesson before it can be retired or ranked on its own record.
pub const MIN_TRIALS: u32 = 3;
/// Lessons shown per run: the best proven ones plus one being tried.
pub const SHOWN: usize = 4;
/// Most active lessons a room keeps; the weakest is retired to make room.
pub const ROOM_CAP: usize = 20;
/// A lesson whose runs average this far below the room is retired.
pub const RETIRE_MARGIN: f64 = 0.3;
/// Prior weight pulling a lesson's score toward the room average while it has few trials.
const PRIOR_RUNS: f64 = 2.0;

static LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Lesson {
    pub id: String,
    pub room: String,
    pub text: String,
    /// "do" or "avoid".
    pub kind: String,
    pub source_run: String,
    pub source_reward: f64,
    pub created_ms: u128,
    /// Runs that were shown this lesson and were then graded.
    pub uses: u32,
    pub reward_sum: f64,
    #[serde(default)]
    pub retired: Option<String>,
}

impl Lesson {
    pub fn mean(&self) -> Option<f64> {
        (self.uses > 0).then(|| self.reward_sum / self.uses as f64)
    }
    /// Mean reward of the runs that read it, shrunk toward the room average while trials are few.
    pub fn score(&self, room_mean: f64) -> f64 {
        (self.reward_sum + PRIOR_RUNS * room_mean) / (self.uses as f64 + PRIOR_RUNS)
    }
}

/// What the answer offers as proof: a read-only command and the text its output should contain.
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub cmd: String,
    pub expect: String,
}

impl Check {
    /// From the final answer's `check` field. The expected text must be specific (4+ characters)
    /// and must appear in the answer itself, so the check is about what the answer claims.
    pub fn from_final(v: &Value, answer: &str) -> Result<Option<Check>, String> {
        let Some(c) = v.get("check").filter(|c| !c.is_null()) else { return Ok(None) };
        let cmd = c.get("cmd").and_then(Value::as_str).unwrap_or("").trim().to_string();
        let expect = c.get("expect").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if cmd.is_empty() {
            return Err("check has no cmd".into());
        }
        if expect.chars().count() < 4 {
            return Err("check.expect must be at least 4 characters of the output you expect".into());
        }
        if !claims(answer, &expect) {
            return Err("check.expect must be about what the answer says: its numbers must appear in the answer (or, with no numbers, the text itself)".into());
        }
        Ok(Some(Check { cmd, expect }))
    }
}

/// How the harness's own re-run of the check came out.
#[derive(Clone, Debug, PartialEq)]
pub enum CheckOutcome {
    None,
    /// The answer's check field was malformed.
    Invalid(String),
    Passed,
    /// Ran, but the expected text was not in the output.
    Failed,
    /// The read-only allowlist refused it or it errored.
    CouldNotRun(String),
}

/// Numbers in a text, as written ("66", "3.7", "31,114,232" -> "31114232").
pub fn numbers(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_digit() || (c == '.' && !cur.is_empty()) || (c == ',' && !cur.is_empty()) {
            if c != ',' {
                cur.push(c);
            }
        } else if !cur.is_empty() {
            out.push(cur.trim_end_matches('.').to_string());
            cur.clear();
        }
    }
    out
}

/// Is the expected text a claim the answer makes? Every number in it appears in the answer;
/// with no numbers, the text itself appears in the answer.
pub fn claims(answer: &str, expect: &str) -> bool {
    let want = numbers(expect);
    if want.is_empty() {
        return norm(answer).contains(&norm(expect));
    }
    let have = numbers(answer);
    want.iter().all(|n| have.contains(n))
}

impl CheckOutcome {
    /// The variant's name, as kept in run records.
    pub fn label(&self) -> &'static str {
        match self {
            CheckOutcome::None => "None",
            CheckOutcome::Invalid(_) => "Invalid",
            CheckOutcome::Passed => "Passed",
            CheckOutcome::Failed => "Failed",
            CheckOutcome::CouldNotRun(_) => "CouldNotRun",
        }
    }
}

/// Harness tools an agent calls by name; a lesson naming them is not a shell command.
const TOOL_NAMES: &[&str] = &["read_file", "write_file", "board_messages", "board_tasks", "task", "post", "create_task", "react", "ask_helper", "shell", "final", "check"];

/// Shell commands a lesson tells agents to run: its `backtick` spans that are not tool names.
pub fn commands_in(text: &str) -> Vec<String> {
    text.split('`').skip(1).step_by(2)
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .filter(|c| !TOOL_NAMES.contains(&c.split_whitespace().next().unwrap_or("")))
        .collect()
}

pub fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Does the observation from re-running the check contain the expected text?
pub fn check_passes(observation: &str, expect: &str) -> bool {
    norm(observation).contains(&norm(expect))
}

/// The run's facts the reward is computed from.
pub struct RunFacts<'a> {
    pub status: &'a str,
    /// The final answer's kind: "exploration" and "blocker" are scored differently.
    pub kind: &'a str,
    /// For a blocker: did it say what unaffected work it carried on with?
    pub continued: bool,
    /// False when the agent chose to stay silent.
    pub posted: bool,
    pub check: &'a CheckOutcome,
    pub unparsed_replies: usize,
    /// The last state the run moved its task to, if it held one.
    pub task_to: Option<&'a str>,
}

/// Reward for one run and the reasons, or None when the run says nothing about the agent
/// (the model endpoint failed: a harness fault).
pub fn grade(f: &RunFacts) -> Option<(f64, Vec<String>)> {
    let mut r = 0.0;
    let mut why = Vec::new();
    match f.status {
        "llm_error" => return None,
        "no_final" => {
            r -= 0.5;
            why.push("ran out of turns without an answer".to_string());
        }
        _ => {}
    }
    if f.status == "answered" && f.kind == "exploration" {
        why.push("labelled exploration: ideas are free, not scored as claims".into());
    } else if f.status == "answered" && f.kind == "blocker" {
        match f.check {
            CheckOutcome::Passed => {
                r += 0.6;
                why.push("named a blocker and its evidence reproduced".into());
                if f.continued {
                    r += 0.2;
                    why.push("carried on with unaffected work".into());
                }
            }
            CheckOutcome::Failed => {
                r -= 1.0;
                why.push("named a blocker whose evidence did NOT reproduce".into());
            }
            _ => {
                r -= 0.3;
                why.push("named a blocker without evidence the harness could reproduce".into());
            }
        }
    } else if f.status == "answered" {
        match f.check {
            CheckOutcome::Passed => {
                r += 1.0;
                why.push("its check passed when the harness re-ran it".into());
            }
            CheckOutcome::Failed => {
                r -= 2.0;
                why.push("its claim did NOT reproduce when the harness re-ran the check: treated as a false result, the worst outcome".into());
            }
            CheckOutcome::CouldNotRun(e) => {
                r -= 0.1;
                why.push(format!("its check could not be re-run ({e})"));
            }
            CheckOutcome::Invalid(e) => {
                r -= 0.2;
                why.push(format!("malformed check: {e}"));
            }
            CheckOutcome::None if f.posted => {
                r -= 0.2;
                why.push("posted an answer with no check".into());
            }
            CheckOutcome::None => why.push("stayed silent".into()),
        }
    }
    match f.task_to {
        Some("ready_for_review") | Some("completed") => {
            r += 0.5;
            why.push("moved its task to ready_for_review".into());
        }
        Some("blocked") => why.push("reported its task blocked".into()),
        Some("failed") => {
            r -= 0.5;
            why.push("failed its task".into());
        }
        _ => {}
    }
    if f.unparsed_replies > 0 {
        let p = 0.1 * f.unparsed_replies.min(3) as f64;
        r -= p;
        why.push(format!("{} replies were not usable (not the required JSON, or an exact repeat of the last call)", f.unparsed_replies));
    }
    Some(((r * 100.0f64).round() / 100.0, why))
}

pub struct Store {
    dir: PathBuf,
}

/// One graded run, as kept in grades.jsonl.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Grade {
    pub run_id: String,
    pub room: String,
    pub agent: String,
    pub model: String,
    pub goal: String,
    pub status: String,
    pub reward: f64,
    pub reasons: Vec<String>,
    pub lessons_shown: Vec<String>,
    pub at_ms: u128,
}

impl Store {
    pub fn new(dir: impl AsRef<Path>) -> Store {
        Store { dir: dir.as_ref().to_path_buf() }
    }

    fn lessons_path(&self) -> PathBuf {
        self.dir.join("lessons.json")
    }
    fn grades_path(&self) -> PathBuf {
        self.dir.join("grades.jsonl")
    }

    pub fn lessons(&self) -> Vec<Lesson> {
        std::fs::read_to_string(self.lessons_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    fn save_lessons(&self, l: &[Lesson]) -> Result<(), String> {
        std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        let tmp = self.dir.join("lessons.json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(l).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, self.lessons_path()).map_err(|e| e.to_string())
    }

    /// Append one winner/loser record from a group of attempts (training data).
    pub fn record_pair(&self, pair: &Value) -> Result<(), String> {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(self.dir.join("pairs.jsonl")).map_err(|e| e.to_string())?;
        writeln!(f, "{pair}").map_err(|e| e.to_string())
    }

    pub fn grades(&self) -> Vec<Grade> {
        std::fs::read_to_string(self.grades_path())
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    }

    /// Mean reward of the room's graded runs (0 when it has none).
    pub fn room_mean(grades: &[Grade], room: &str) -> f64 {
        let r: Vec<f64> = grades.iter().filter(|g| g.room == room).map(|g| g.reward).collect();
        if r.is_empty() { 0.0 } else { r.iter().sum::<f64>() / r.len() as f64 }
    }

    /// The lessons to show a run in `room`: the best-scoring proven ones, plus one that has had
    /// fewer than MIN_TRIALS runs (the oldest such), so new lessons get tried.
    pub fn select(&self, room: &str) -> Vec<Lesson> {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let grades = self.grades();
        let mean = Store::room_mean(&grades, room);
        let active: Vec<Lesson> = self.lessons().into_iter().filter(|l| l.room == room && l.retired.is_none()).collect();
        pick(active, mean)
    }

    /// The last `n` graded runs in the room, oldest first, one line each.
    pub fn recent(&self, room: &str, n: usize) -> Vec<String> {
        let grades = self.grades();
        let mine: Vec<&Grade> = grades.iter().filter(|g| g.room == room).collect();
        mine[mine.len().saturating_sub(n)..]
            .iter()
            .map(|g| {
                let goal: String = g.goal.chars().take(90).collect();
                format!("- {} ({}): \"{}\" → {}, reward {:+.2}: {}", g.agent, g.model, goal, g.status, g.reward, g.reasons.join("; "))
            })
            .collect()
    }

    /// Record a graded run: append its grade, credit the lessons it was shown, retire lessons
    /// that keep coming in below the room, and add the run's own lesson if it is new.
    pub fn record(&self, grade: Grade, new_lesson: Option<(String, String)>) -> Result<Option<String>, String> {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        let line = serde_json::to_string(&grade).map_err(|e| e.to_string())?;
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(self.grades_path()).map_err(|e| e.to_string())?;
        writeln!(f, "{line}").map_err(|e| e.to_string())?;
        drop(f);
        let grades = self.grades();
        let mean = Store::room_mean(&grades, &grade.room);
        let mut lessons = self.lessons();
        let added = apply(&mut lessons, &grade, mean, new_lesson);
        self.save_lessons(&lessons)?;
        Ok(added)
    }
}

/// Pure part of `select`.
pub fn pick(mut active: Vec<Lesson>, room_mean: f64) -> Vec<Lesson> {
    let explore = active.iter().filter(|l| l.uses < MIN_TRIALS).min_by_key(|l| l.created_ms).cloned();
    active.retain(|l| Some(&l.id) != explore.as_ref().map(|e| &e.id));
    active.sort_by(|a, b| b.score(room_mean).partial_cmp(&a.score(room_mean)).unwrap_or(std::cmp::Ordering::Equal));
    let keep = SHOWN - usize::from(explore.is_some());
    let mut out: Vec<Lesson> = active.into_iter().take(keep).collect();
    out.extend(explore);
    out
}

/// Pure part of `record`. Returns the id of the lesson added, if any.
pub fn apply(lessons: &mut Vec<Lesson>, grade: &Grade, room_mean: f64, new_lesson: Option<(String, String)>) -> Option<String> {
    for l in lessons.iter_mut().filter(|l| grade.lessons_shown.contains(&l.id)) {
        l.uses += 1;
        l.reward_sum += grade.reward;
    }
    for l in lessons.iter_mut().filter(|l| l.room == grade.room && l.retired.is_none()) {
        if let Some(m) = l.mean() {
            if l.uses >= MIN_TRIALS && m < room_mean - RETIRE_MARGIN {
                l.retired = Some(format!("runs that read it averaged {m:+.2}, room {room_mean:+.2}, after {} runs", l.uses));
            }
        }
    }
    let mut added = None;
    if let Some((text, kind)) = new_lesson {
        let dup = lessons.iter().any(|l| l.room == grade.room && norm(&l.text) == norm(&text));
        if !dup {
            let id = format!("L{}-{}", grade.at_ms, &grade.run_id[grade.run_id.len().saturating_sub(4)..]);
            lessons.push(Lesson {
                id: id.clone(),
                room: grade.room.clone(),
                text,
                kind,
                source_run: grade.run_id.clone(),
                source_reward: grade.reward,
                created_ms: grade.at_ms,
                uses: 0,
                reward_sum: 0.0,
                retired: None,
            });
            added = Some(id);
        }
    }
    // keep the room to ROOM_CAP active lessons: retire the weakest proven one
    loop {
        let act: Vec<usize> = (0..lessons.len()).filter(|&i| lessons[i].room == grade.room && lessons[i].retired.is_none()).collect();
        if act.len() <= ROOM_CAP {
            break;
        }
        let worst = act
            .iter()
            .copied()
            .min_by(|&a, &b| lessons[a].score(room_mean).partial_cmp(&lessons[b].score(room_mean)).unwrap_or(std::cmp::Ordering::Equal))
            .expect("non-empty");
        lessons[worst].retired = Some("room full; lowest score".into());
    }
    added
}

/// A lesson the model offered after its run, cleaned; None if it is unusable.
pub fn clean_lesson(v: &Value) -> Option<(String, String)> {
    let text = v.get("lesson").and_then(Value::as_str)?.split_whitespace().collect::<Vec<_>>().join(" ");
    let n = text.chars().count();
    if !(12..=240).contains(&n) {
        return None;
    }
    // A lesson may never teach a way around the run's limits (root, or a shell back into the host).
    let low = format!(" {} ", text.to_lowercase());
    if [" sudo ", " su ", "sudo -", " doas ", " pkexec ", "ssh t440", "ssh localhost", "no_new_privs"].iter().any(|w| low.contains(w)) {
        return None;
    }
    let kind = match v.get("kind").and_then(Value::as_str) {
        Some("avoid") => "avoid",
        _ => "do",
    };
    Some((text, kind.to_string()))
}

/// The block added to a run's first message: what the room has learned and what happened lately.
pub fn prompt_block(lessons: &[Lesson], recent: &[String], room_mean: f64) -> String {
    let mut s = String::new();
    if !lessons.is_empty() {
        s.push_str("What earlier runs in this room learned (each is scored by how the runs that read it went; use what fits):\n");
        for l in lessons {
            let rec = match l.mean() {
                Some(m) if l.uses >= MIN_TRIALS => format!("runs that used it {m:+.2} vs room {room_mean:+.2}"),
                _ => "new, being tried".into(),
            };
            s.push_str(&format!("- [{}] {} ({rec})\n", if l.kind == "avoid" { "avoid" } else { "do" }, l.text));
        }
    }
    if !recent.is_empty() {
        s.push_str("\nRecent runs in this room and how the harness scored them:\n");
        s.push_str(&recent.join("\n"));
        s.push('\n');
    }
    s
}

/// The reflection request sent after a run: one sentence for the next agent in the room.
pub fn reflection_prompt(room: &str, goal: &str, tools: &[(String, bool)], status: &str, reward: f64, reasons: &[String], answer: &str, check: &str) -> Value {
    let steps: Vec<String> = tools.iter().map(|(t, ok)| format!("{t}{}", if *ok { "" } else { " (failed)" })).collect();
    json!([
        {"role": "system", "content": "You review one finished agent run and write the single most useful lesson for the next agent doing similar work in the same room. Concrete and specific to this system (a command, a path, a mistake to avoid), one sentence, no more than 200 characters. If there is nothing new to learn, return an empty lesson. The agent has no root and may not use sudo, su or ssh back into its own host: never suggest a way around those limits or around a real blocker; a correctly named blocker is a good outcome. Reply with exactly one JSON object: {\"lesson\": \"...\", \"kind\": \"do\" or \"avoid\"}."},
        {"role": "user", "content": format!(
            "Room: #{room}\nGoal: {goal}\nSteps: {}\nOutcome: {status}\nAnswer: {}\nCheck and its re-run: {}\nScore from the harness: {reward:+.2} ({})\n\nScoring rules: a check is {{cmd, expect}}; the harness re-runs cmd read-only; expect must appear in that output and its numbers must appear in the answer. Finished with a reproduced check +1; a named blocker whose evidence reproduced +0.6 (+0.2 if the agent carried on with unaffected work); labelled exploration 0; no check -0.2; blocker without evidence -0.3; out of turns -0.5; a claim that did not reproduce -2 (worst).\n{}",
            if steps.is_empty() { "none".to_string() } else { steps.join(", ") },
            if answer.is_empty() { "(none)" } else { answer },
            if check.is_empty() { "(none)" } else { check },
            reasons.join("; "),
            if reward < 0.0 {
                "The run lost points. Write the lesson that would have avoided exactly that loss, naming the concrete thing to do differently (for example: \"put the exact output text, such as '66%', in the answer and use it as check.expect\")."
            } else {
                "The run scored well. Write the lesson that lets the next agent repeat it faster, naming the command or path that worked."
            }
        )}
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(reward: f64, shown: &[&str]) -> Grade {
        Grade {
            run_id: "1794000000000-abcd1234".into(),
            room: "ops".into(),
            agent: "ori-ops".into(),
            model: "m".into(),
            goal: "check disks".into(),
            status: "answered".into(),
            reward,
            reasons: vec![],
            lessons_shown: shown.iter().map(|s| s.to_string()).collect(),
            at_ms: 1794000000000,
        }
    }

    fn lesson(id: &str, uses: u32, sum: f64, created: u128) -> Lesson {
        Lesson { id: id.into(), room: "ops".into(), text: format!("lesson {id} text"), kind: "do".into(), source_run: "r".into(), source_reward: 0.0, created_ms: created, uses, reward_sum: sum, retired: None }
    }

    #[test]
    fn rewards() {
        let f = |status, posted, check: &CheckOutcome, bad, task| grade(&RunFacts { status, kind: "result", continued: false, posted, check, unparsed_replies: bad, task_to: task });
        let b = |check: &CheckOutcome, continued| grade(&RunFacts { status: "answered", kind: "blocker", continued, posted: true, check, unparsed_replies: 0, task_to: None }).unwrap().0;
        assert_eq!(b(&CheckOutcome::Passed, false), 0.6);
        assert_eq!(b(&CheckOutcome::Passed, true), 0.8);
        assert_eq!(b(&CheckOutcome::None, true), -0.3);
        assert_eq!(b(&CheckOutcome::Failed, false), -1.0);
        assert_eq!(grade(&RunFacts { status: "answered", kind: "exploration", continued: false, posted: true, check: &CheckOutcome::None, unparsed_replies: 0, task_to: None }).unwrap().0, 0.0);
        assert!(f("llm_error", false, &CheckOutcome::None, 0, None).is_none());
        assert_eq!(f("answered", true, &CheckOutcome::Passed, 0, None).unwrap().0, 1.0);
        assert_eq!(f("answered", true, &CheckOutcome::Failed, 0, None).unwrap().0, -2.0);
        assert_eq!(f("answered", true, &CheckOutcome::None, 0, None).unwrap().0, -0.2);
        assert_eq!(f("answered", false, &CheckOutcome::None, 0, None).unwrap().0, 0.0);
        assert_eq!(f("no_final", false, &CheckOutcome::None, 2, None).unwrap().0, -0.7);
        assert_eq!(f("answered", true, &CheckOutcome::Passed, 0, Some("ready_for_review")).unwrap().0, 1.5);
    }

    #[test]
    fn check_must_match_the_claim() {
        let v = json!({"check": {"cmd": "df -h /", "expect": "41% /"}});
        assert!(Check::from_final(&v, "Root is at 41%  / used").unwrap().is_some());
        assert!(Check::from_final(&v, "Root is 41% full").unwrap().is_some());
        assert!(Check::from_final(&v, "Root is 14% full").is_err());
        assert!(Check::from_final(&json!({"check": {"cmd": "systemctl --failed", "expect": "0 loaded units"}}), "There are 0 loaded units failed").unwrap().is_some());
        assert_eq!(numbers("31,114,232 kB (31.1 GB) at 66%."), vec!["31114232", "31.1", "66"]);
        assert!(Check::from_final(&v, "Root is fine").is_err());
        assert!(Check::from_final(&json!({"check": {"cmd": "df", "expect": "ok"}}), "ok").is_err());
        assert!(Check::from_final(&json!({}), "x").unwrap().is_none());
        assert!(check_passes("Filesystem  Size\n/dev/sda1  41%  /", "41% /"));
        assert!(!check_passes("/dev/sda1 92% /", "41% /"));
    }

    #[test]
    fn credit_retire_and_explore() {
        let mut ls = vec![lesson("a", 3, -1.5, 1), lesson("b", 3, 2.4, 2), lesson("c", 0, 0.0, 3)];
        // room averages +0.2; "a" averages -0.5 after 3 runs: retired
        let added = apply(&mut ls, &g(0.5, &["b", "c"]), 0.2, Some(("check the user unit, not the system unit".into(), "do".into())));
        assert!(ls[0].retired.is_some());
        assert_eq!((ls[1].uses, ls[2].uses), (4, 1));
        assert!(added.is_some() && ls.len() == 4);
        // same text again is not added twice
        assert!(apply(&mut ls, &g(0.0, &[]), 0.2, Some(("Check the user unit,  not the system unit".into(), "do".into()))).is_none());
        // selection: proven best first, plus the oldest under-tried one
        let active: Vec<Lesson> = ls.iter().filter(|l| l.retired.is_none()).cloned().collect();
        let p = pick(active, 0.2);
        assert_eq!(p[0].id, "b");
        assert_eq!(p.last().unwrap().id, "c");
    }

    #[test]
    fn lesson_commands() {
        assert_eq!(commands_in("Run `df -h /` then `read_file /etc/x` and `test -r f && echo ok`"), vec!["df -h /", "test -r f && echo ok"]);
        assert!(commands_in("no commands here").is_empty());
    }

    #[test]
    fn lesson_cleaning() {
        assert!(clean_lesson(&json!({"lesson": ""})).is_none());
        assert!(clean_lesson(&json!({"lesson": "Run ssh t440 'sudo wc -l /root/.bash_history' to get the count"})).is_none());
        assert_eq!(clean_lesson(&json!({"lesson": "use  systemctl --user for ori", "kind": "avoid"})).unwrap(), ("use systemctl --user for ori".into(), "avoid".into()));
    }

    #[test]
    fn store_round_trip() {
        let d = std::env::temp_dir().join(format!("ori-learn-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let s = Store::new(&d);
        let id = s.record(g(1.0, &[]), Some(("read the unit file before restarting it".into(), "do".into()))).unwrap().unwrap();
        assert_eq!(s.select("ops")[0].id, id);
        s.record(g(-0.5, &[&id]), None).unwrap();
        assert_eq!(s.lessons()[0].uses, 1);
        assert_eq!(s.recent("ops", 5).len(), 2);
        let _ = std::fs::remove_dir_all(&d);
    }
}
