//! One unattended agent run: a woken room resident reads its trigger, uses read-only tools and
//! the board, and posts one answer back to the room (as a reply when there is a trigger).
//!
//! The model talks in plain JSON, one object per turn, so any chat model works without native
//! tool calling:
//!   {"tool": "shell", "args": {"cmd": "df -h /"}}
//!   {"final": "…", "kind": "result"}            (or "post": false to stay silent)

use crate::{learn, llm, mcp, policy::Tier};
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};

pub const KINDS: &[&str] = &["note", "question", "finding", "proposal", "claim", "review", "result", "status", "exploration", "blocker"];
const MAX_STEPS: u8 = 10;
const MAX_ACTION_STEPS: u8 = 20;
const MAX_EXTRA_POSTS: usize = 2;
const MAX_HELPERS: usize = 5; // hard ceiling; runtime cap is cfg.max_agents.min(MAX_HELPERS)
// Skills carry the procedure an agent must follow; 1500 chars cut most of them off (2026-11-28).
const SKILL_CHARS: usize = 6000;

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
pub struct RunRequest {
    /// Name the run posts as, e.g. "ori-ops".
    pub agent: String,
    /// True: answer at once with a ticket and run in the background (GET /agent/runs/<ticket>).
    /// A caller that hangs up no longer cancels the run.
    #[serde(default)]
    pub detach: bool,
    pub room: String,
    /// What to do, in one or two sentences.
    pub goal: String,
    /// The message that woke the agent; the final post replies to it.
    #[serde(default)]
    pub trigger_id: Option<String>,
    /// The thread or digest the waker read, given to the model as context.
    #[serde(default)]
    pub context: Option<String>,
    /// The room charter's purpose line.
    #[serde(default)]
    pub purpose: Option<String>,
    /// Skill folder names under the skills dir; their SKILL.md text is included.
    #[serde(default)]
    pub skills: Vec<String>,
    #[serde(default)]
    pub model: Option<String>,
    /// "lemonade" (local, default), "gateway" (warp gateway: fleet seats and hosted fallbacks),
    /// "nim" (the NIM pool), "cline" (Cline free models), "openrouter" (its free router), or
    /// "auto" (ask model-chooser for the best free model for `kinds`).
    #[serde(default)]
    pub upstream: Option<String>,
    /// For upstream "auto": what the task needs, e.g. ["code", "tools"] (default ["chat"]).
    #[serde(default)]
    pub kinds: Vec<String>,
    #[serde(default)]
    pub max_steps: Option<u8>,
    /// False: run and return the answer without posting it.
    #[serde(default = "yes")]
    pub post: bool,
    /// Group sampling: run the same job separately on these extra models too (research tier only),
    /// keep the best-scoring answer, post only that, and save winner/loser pairs as training data.
    #[serde(default)]
    pub group: Vec<GroupMember>,
    /// "research" (default: read and measure) or "action" (a shell with everything but root).
    /// Action is granted only to NIM models, models over 2B parameters, or models the operator lists.
    #[serde(default)]
    pub tier: Option<String>,
}

#[derive(Clone, Debug, Deserialize, serde::Serialize, PartialEq)]
pub struct GroupMember {
    pub model: String,
    #[serde(default)]
    pub upstream: Option<String>,
}

/// Most attempts in one group, the request's own model included.
const MAX_GROUP: usize = 4;

#[derive(Clone, Debug)]
pub struct Config {
    pub lemonade: String,
    pub gateway: String,
    /// Up to 5 NIM endpoints (OpenAI-compatible), used round-robin for upstream "nim".
    pub nim_urls: Vec<String>,
    pub buzz: String,
    pub skills_dir: String,
    pub runs_dir: String,
    /// Lessons and grades (the learning loop); see learn.rs.
    pub learn_dir: String,
    /// Seat list (warp-seats.json) for upstream "seat:<name>".
    pub seats_file: String,
    /// The teacher: (upstream key, model) that writes each run's lesson. None = the run's own model.
    pub reflect: Option<(String, String)>,
    pub default_model: String,
    pub action_models: Vec<String>,
    /// Max concurrent swarm subagents (operator-tunable; the harness hard-caps at 5).
    pub max_agents: usize,
    /// Cline's OpenAI-compatible API base (key: CLINE_API_KEY).
    pub cline_url: String,
    /// OpenRouter's API base (key: OPENROUTER_API_KEY).
    pub openrouter_url: String,
    /// model-chooser HTTP base for upstream "auto"; empty = off.
    pub chooser_url: String,
    /// Shared by every swarm fan-out on this harness, so `max_agents` holds across runs.
    pub agents_sem: std::sync::Arc<tokio::sync::Semaphore>,
}

impl Config {
    /// What the MCP tools need from this config.
    pub fn harness_env(&self) -> mcp::HarnessEnv {
        mcp::HarnessEnv {
            gateway: self.gateway.clone(),
            nim_urls: self.nim_urls.clone(),
            buzz: self.buzz.clone(),
            max_agents: self.max_agents,
            agents_sem: self.agents_sem.clone(),
        }
    }
}

fn valid_agent_name(n: &str) -> Result<(), String> {
    let ok = !n.is_empty()
        && n.len() <= 40
        && n.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !n.to_lowercase().starts_with("human")
        && !["forge-pool", "forge-lanes", "buzz-digest", "buzz-stale-report", "buzz-waker"].contains(&n);
    ok.then_some(()).ok_or_else(|| format!("agent name {n:?} is not allowed (letters, digits, -_. ; not a human or a bot name)"))
}

/// The first balanced `{…}` in `text`, parsed. Braces inside strings are skipped.
/// Whether an unparseable reply should be taken as the final answer: real prose (40+ characters,
/// not a broken JSON attempt), and either the run is wrapping up or the previous reply was also
/// unparseable. Pure.
pub fn plain_final_ok(reply: &str, wrapping_up: bool, bad_before: u8) -> bool {
    let t = reply.trim();
    t.chars().count() >= 40 && !t.starts_with('{') && !t.contains("\"tool\"") && (wrapping_up || bad_before >= 1)
}

pub fn extract_json(text: &str) -> Option<Value> {
    extract_json_traced(text).map(|(v, _)| v)
}

/// Like `extract_json`, and says how much help the reply needed (the reformatter tally):
/// "clean" = a valid Ori action as written; "normalized" = valid JSON in another shape
/// (name/arguments, flat args, tool:"final"); "repaired" = think tags or broken JSON had to be
/// fixed before it parsed. Deterministic: the same reply always gets the same level.
pub fn extract_json_traced(text: &str) -> Option<(Value, &'static str)> {
    if let Some(v) = scan_first_balanced_json(text) {
        let n = normalize_ori_action(v.clone());
        return Some(if n == v { (n, "clean") } else { (n, "normalized") });
    }
    let cleaned = strip_think_and_artifacts(text);
    for candidate in [&cleaned, text] {
        if let Some(v) = scan_first_balanced_json(candidate) {
            return Some((normalize_ori_action(v), "repaired"));
        }
        let repaired = repair_ori_json(candidate);
        if repaired != *candidate {
            if let Some(v) = scan_first_balanced_json(&repaired) {
                return Some((normalize_ori_action(v), "repaired"));
            }
        }
    }
    None
}

/// Score for the model scorecard (kind "json_format", grader "ori-reformatter"): 1.0 when every
/// reply was a valid Ori action as written, lower the more help it needed. Deterministic.
pub fn format_score(reformat: &std::collections::BTreeMap<&'static str, u32>) -> f64 {
    let n = |k: &str| *reformat.get(k).unwrap_or(&0) as f64;
    let s = 1.0 - 0.25 * n("normalized") - 0.5 * n("repaired") - 1.0 * n("injector") - 1.5 * n("injector_failed");
    s.max(-2.0)
}

/// One reformatter event: appended to `<runs_dir>/reformat-tally.jsonl` so we can see which
/// models need the reformatter at all (operator 11-28: "record who it had to trigger on").
fn record_reformat(runs_dir: &str, run_id: &str, model: &str, step: u32, level: &str) {
    if runs_dir.is_empty() {
        return;
    }
    let line = json!({"at_ms": now_ms() as u64, "run_id": run_id, "model": model, "step": step, "level": level});
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{runs_dir}/reformat-tally.jsonl")) {
        use std::io::Write;
        let _ = writeln!(f, "{line}");
    }
}

fn strip_think_and_artifacts(raw: &str) -> String {
    let mut s = raw.to_string();
    for (open, close) in [("<think>", "</think>"), ("<reasoning>", "</reasoning>"), ("<thought>", "</thought>")] {
        while let Some(i) = s.find(open) {
            if let Some(j) = s[i + open.len()..].find(close) {
                s.replace_range(i..i + open.len() + j + close.len(), "");
            } else {
                // Unclosed <think> block at start: keep only after the tag if JSON follows
                s.replace_range(i..i + open.len(), "");
                break;
            }
        }
    }
    s.replace("<|channel>thought", "")
        .replace("<channel|>", "")
        .replace("<|im_end|>", "")
        .replace("<|im_start|>", "")
}

/// Deterministic JSON corrector (ported from Forge translator.rs + Nemotron/Qwen/Gemma tool fixes):
/// - Fixes `"args": "key": "val"` (missing opening `{` after `"args":`, seen on Nemotron-120B).
/// - Fixes `"name": "x", {"key": "val"}` (Qwen missing `"args":`).
/// - Strips trailing commas before `}` or `]`.
pub fn repair_ori_json(text: &str) -> String {
    let mut s = text.trim().trim_start_matches('\u{feff}').to_string();
    // 1. Nemotron pattern: `"args": "cmd": "..."` -> `"args": {"cmd": "..."}`
    for key in ["\"args\"", "\"arguments\""] {
        if let Some(pos) = s.find(key) {
            let after_key = &s[pos + key.len()..];
            let trimmed = after_key.trim_start();
            if let Some(after_colon) = trimmed.strip_prefix(':') {
                let val_start = after_colon.trim_start();
                // Starts with `"field":` instead of `{`
                if val_start.starts_with('"') {
                    if let Some(q_end) = val_start[1..].find('"') {
                        let after_q = val_start[1 + q_end + 1..].trim_start();
                        if after_q.starts_with(':') {
                            let colon_offset = s.len() - after_colon.len();
                            s.insert_str(colon_offset, " {");
                            // Close the inserted brace before the outer `}` (or at end of line)
                            if let Some(line_end) = s[colon_offset..].find('\n') {
                                let idx = colon_offset + line_end;
                                s.insert(idx, '}');
                            } else {
                                s.push('}');
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    // 2. Trailing commas before `}` or `]`
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            match (esc, b) {
                (true, _) => esc = false,
                (false, b'\\') => esc = true,
                (false, b'"') => in_str = false,
                _ => {}
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b',' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b'}' || bytes[j] == b']') {
                i += 1;
                continue;
            }
        }
        out.push(b as char);
        i += 1;
    }
    out
}

/// Normalize parsed JSON variants into Ori's canonical `{"tool": "...", "args": {...}}` or `{"final": "..."}`:
/// - `{"name": "shell", "arguments": {...}}` -> `{"tool": "shell", "args": {...}}`
/// - `{"tool": "final", "args": {"text": "...", "check": ...}}` -> `{"final": "...", "check": ...}`
/// - `{"tool": "shell", "args": "uptime"}` -> `{"tool": "shell", "args": {"cmd": "uptime"}}`
/// - `{"tool": "shell", "cmd": "uptime"}` (flat args) -> `{"tool": "shell", "args": {"cmd": "uptime"}}`
pub fn normalize_ori_action(mut v: Value) -> Value {
    let Some(obj) = v.as_object_mut() else { return v };
    if !obj.contains_key("tool") && !obj.contains_key("final") {
        if let Some(name) = obj.remove("name") {
            obj.insert("tool".into(), name);
        }
    }
    if !obj.contains_key("args") {
        if let Some(arguments) = obj.remove("arguments") {
            obj.insert("args".into(), arguments);
        }
    }
    // Convert `{"tool": "final", ...}` into `{"final": "...", ...}`
    if obj.get("tool").and_then(Value::as_str) == Some("final") {
        obj.remove("tool");
        let args = obj.remove("args").unwrap_or(Value::Null);
        if let Some(s) = args.as_str() {
            obj.insert("final".into(), json!(s));
        } else if let Some(aobj) = args.as_object() {
            let fin_txt = aobj
                .get("final")
                .or_else(|| aobj.get("text"))
                .or_else(|| aobj.get("answer"))
                .or_else(|| aobj.get("body"))
                .or_else(|| aobj.get("note"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string);
            // An empty final is not an answer: never invent one (11-28: a model that ran nothing
            // "completed" a task). Leave neither tool nor final so the loop treats it as unusable.
            let Some(fin_txt) = fin_txt else {
                obj.clear();
                return v;
            };
            obj.insert("final".into(), json!(fin_txt));
            for (k, val) in aobj {
                if !matches!(k.as_str(), "final" | "text" | "answer" | "body") && !obj.contains_key(k) {
                    obj.insert(k.clone(), val.clone());
                }
            }
        } else if !obj.contains_key("final") {
            obj.clear();
        }
        return v;
    }
    // If `"args"` is a bare string (e.g. `{"tool": "shell", "args": "hostname"}`), wrap it in the tool's primary key.
    if let (Some(tool), Some(Value::String(s))) = (
        obj.get("tool").and_then(Value::as_str).map(str::to_string),
        obj.get("args").cloned(),
    ) {
        let key = match tool.as_str() {
            "shell" | "job_start" => "cmd",
            "read_file" | "write_file" | "edit_file" => "path",
            "web_scrape" => "url",
            "memory_search" | "web_search" | "codebase_search" => "query",
            "job_status" => "id",
            "post" => "body",
            "ask_helper" => "task",
            _ => "cmd",
        };
        obj.insert("args".into(), json!({ key: s }));
    }
    // If `"tool"` is present without `"args"`, gather extra top-level keys into `"args"`.
    if obj.contains_key("tool") && !obj.contains_key("args") {
        let keys: Vec<String> = obj.keys().filter(|k| k.as_str() != "tool").cloned().collect();
        if !keys.is_empty() {
            let mut args_map = serde_json::Map::new();
            for k in keys {
                if let Some(val) = obj.remove(&k) {
                    args_map.insert(k, val);
                }
            }
            obj.insert("args".into(), Value::Object(args_map));
        }
    }
    v
}

fn scan_first_balanced_json(text: &str) -> Option<Value> {
    let bytes = text.as_bytes();
    let mut start = text.find('{')?;
    loop {
        let (mut depth, mut in_str, mut esc) = (0i32, false, false);
        for (i, &b) in bytes.iter().enumerate().skip(start) {
            if in_str {
                match (esc, b) {
                    (true, _) => esc = false,
                    (false, b'\\') => esc = true,
                    (false, b'"') => in_str = false,
                    _ => {}
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        let slice = &text[start..=i];
                        if let Ok(v) = serde_json::from_str::<Value>(slice) {
                            if v.is_object() {
                                return Some(v);
                            }
                        }
                        break;
                    }
                }
                _ => {}
            }
        }
        start = start + 1 + text[start + 1..].find('{')?;
    }
}

/// Live endpoints of the injector seats (Hermes 3 8B, Gemma 4 26B) from the routing table the
/// seat scout writes, so a moved seat is followed without a config change.
fn injector_seats_from_routing() -> Vec<String> {
    let path = std::env::var("ORI_WARP_SEATS").unwrap_or_else(|_| "/codebase/repos/cesaropsserver/var/warp-seats.json".into());
    let Ok(raw) = std::fs::read_to_string(&path) else { return vec![] };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else { return vec![] };
    let mut out = vec![];
    for want in ["hermes-3-8b", "gemma-4-26b-a4b-it"] {
        if let Some(obj) = v.as_object() {
            for seat in obj.values() {
                if seat["model_id"].as_str() == Some(want) {
                    if let Some(ep) = seat["endpoint"].as_str() {
                        let base = ep.trim_end_matches("/v1/chat/completions").trim_end_matches('/').to_string();
                        if !out.contains(&base) {
                            out.push(base);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Successful evidence-producing tool calls in a run so far (deterministic: counts trace rows).
/// Board bookkeeping (task claim, post, plan) is not evidence of anything about the system.
pub fn evidence_count(trace: &[Value]) -> usize {
    trace
        .iter()
        .filter(|t| t["ok"] == true)
        .filter(|t| !matches!(t["tool"].as_str().unwrap_or(""), "" | "task" | "post" | "plan" | "create_task"))
        .count()
}

/// Thinker -> Injector/Normalizer role split (Forge pattern):
/// When a thinker/worker model emits malformed JSON or prose mixed with a tool call that
/// deterministic `extract_json` cannot parse, ask a fast local normalizer seat (`ORI_INJECTOR_URL`,
/// default `http://127.0.0.1:8106` Hermes-3-8B or `:8113` Gemma-4-26B) to format the draft into
/// a single valid Ori JSON object.
async fn normalize_via_injector(client: &reqwest::Client, raw_reply: &str) -> Option<Value> {
    let trimmed = raw_reply.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Always on (operator 11-28: an always-on check tool; ORI_INJECTOR=0 turns it off). It runs only
    // after the deterministic repair failed, every use is tallied, and its output still has to pass
    // the evidence gate like any reply.
    let urls: Vec<String> = match std::env::var("ORI_INJECTOR_URL") {
        Ok(u) if !u.trim().is_empty() => vec![u.trim().trim_end_matches('/').to_string()],
        _ if std::env::var("ORI_INJECTOR").ok().as_deref() == Some("0") => return None,
        _ => injector_seats_from_routing(),
    };
    let sys = "You are the JSON Injector/Normalizer. Convert the assistant draft below into EXACTLY ONE valid JSON object for the Ori harness and nothing else.\n\
               Allowed schemas:\n\
               - Tool call: {\"tool\": \"shell|read_file|edit_file|write_file|web_scrape|web_search|codebase_search|memory_search|memory_write|model_grades|plan|task|post|board_messages|board_tasks|create_task|job_start|job_status\", \"args\": {...}}\n\
               - Final answer: {\"final\": \"...\", \"kind\": \"result|finding|note|blocker\", \"check\": {\"cmd\": \"...\", \"expect\": \"...\"}}\n\
               Output ONLY the JSON object.";
    let msgs = vec![
        json!({"role": "system", "content": sys}),
        json!({"role": "user", "content": format!("Draft to normalize into one JSON object:\n{}", clip(trimmed, 2000))}),
    ];
    for ep in urls {
        if let Ok(Ok(out)) = tokio::time::timeout(
             std::time::Duration::from_secs(12),
            llm::chat_keyed(client, &ep, None, "auto", &msgs, 500, 0.0),
        )
        .await
        {
            if let Some(v) = extract_json(&out) {
                if v.get("tool").is_some() || v.get("final").is_some() {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn skills_text(dir: &str, names: &[String]) -> String {
    names
        .iter()
        .filter(|n| n.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .filter_map(|n| {
            // `dir` may list several folders (a:b); ~/.agents/skills is always searched last.
            let dirs = format!("{dir}:{}", crate::site::expand("~/.agents/skills"));
            let t = crate::extras::find_skill(&dirs, n)?;
            let t: String = t.chars().take(SKILL_CHARS).collect();
            Some(format!("### skill: {n}\n{t}"))
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn action_prompt(req: &RunRequest, skills: &str, nim: &str) -> String {
    format!(
"You are {agent}, an action agent for the #{room} room on the CESARops Buzz board, running unattended on {host}.
Room purpose: {purpose}

You have a real bash shell as user {user} on {host} and can change things: edit files, restart user services, build, run tests, ssh to other machines on your network. Root is off limits: commands run with no_new_privs so sudo cannot work, and sudo, su, docker, lxd, libvirt and ssh back into {host} are refused. If the job needs root, stop and say exactly which command needs root and why.

Rules:
- If you were given a task id: first {{\"tool\": \"task\", \"args\": {{\"task_id\": \"…\", \"to\": \"claimed\", \"note\": \"<plan>\"}}}}, then \"in_progress\". Finish with \"ready_for_review\" (done and verified) or \"blocked\" (with the exact blocker).
- NVIDIA NIM models (chat, code, vision, parse, embeddings) are used by API at {nim}/v1 (OpenAI-compatible; GET /v1/models lists them). \"Use a NIM\" means call it there; do not try to pull or host NIM containers unless the task says so.
- Look before you change: read the file or the service state first. Back up a file before editing it (cp f f.bak-YYYYMMDD).
- Before touching fleet services, models, storage or seats: memory_search the topic. The fleet's rules live there (for example: models move only by editing fleet-manifest.json, never a new systemd unit).
- A job with more than two steps: write a plan first and keep it current.
- Knowledge base rule: when you learn something the next agent needs (a cause, a fix, a dead end), memory_write it with evidence before your final answer. A finished or blocked task whose check passes is saved for you.
- A command that may run longer than ~10 minutes: job_start it, then job_status; a plain shell call is cut at its timeout.
- Long output is shown head and tail; the middle is saved to a file named in the output; read_file it with offset/limit.
- Verify every change with a command and report that command and its key output line. Never claim something you did not check.
- Stay inside the task. Do not stop, restart or edit services, models or repos the task does not name; other agents and the operator use them.
- Code changes in a git repo: never switch branches or commit in the shared checkout (others work in it). Make your own worktree: git -C <repo> worktree add {work}/<short-name> -b ori/<short-name>, change and test there, commit there, and say the branch in your final answer; a human merges. Or file a forge task (create_task with tags [\"forge\"] and a ```json {{repo, base_ref, files, test_cmd}} block).
- Be brief: the board is read on a phone.

Reply with exactly ONE JSON object per turn and nothing else:
  {{\"tool\": \"shell\", \"args\": {{\"cmd\": \"systemctl --user status foo\", \"timeout_secs\": 120}}}}
  {{\"tool\": \"read_file\", \"args\": {{\"path\": \"/abs/path\", \"offset\": 1, \"limit\": 120}}}}   (offset/limit in lines, optional; lines come numbered)
  {{\"tool\": \"edit_file\", \"args\": {{\"path\": \"/abs/path\", \"old\": \"exact text now in the file\", \"new\": \"replacement\"}}}}   (old must match exactly once; \"replace_all\": true for every match)
  {{\"tool\": \"write_file\", \"args\": {{\"path\": \"/abs/path\", \"content\": \"…\"}}}}   (new files; prefer edit_file for changes)
  {{\"tool\": \"plan\", \"args\": {{\"items\": [{{\"step\": \"…\", \"done\": false}}]}}}}   (your checklist; you are reminded of it)
  {{\"tool\": \"memory_search\", \"args\": {{\"query\": \"why does forge fail after a reboot\"}}}}   (the fleet knowledge base: rules, layouts, past fixes; ask in plain words)
  {{\"tool\": \"memory_write\", \"args\": {{\"kind\": \"fix|failure|fact|lesson\", \"title\": \"…\", \"text\": \"what broke, the cause, the fix or blocker\", \"evidence\": {{\"cmd\": \"…\", \"output\": \"the line that proves it\"}}}}}}   (what the next agent must know; no secrets; without evidence it is stored as unverified)
  {{\"tool\": \"codebase_search\", \"args\": {{\"query\": \"paddler slot swap\", \"top_k\": 6}}}}   (semantic code search over Qdrant codebase_v7 + codebase_v6; prefer this over slow repo-wide grep)
  {{\"tool\": \"web_scrape\", \"args\": {{\"url\": \"https://arxiv.org/abs/2611.33542\"}}}}   (clean abstract & text extractor via WSO :5010 for arXiv, DOIs via OpenAlex/Crossref, and web pages; use instead of curl on external sites)
  {{\"tool\": \"web_search\", \"args\": {{\"query\": \"speculative decoding MoE\", \"max_results\": 5}}}}   (tokenized web & paper search via WSO :5010)
  {{\"tool\": \"model_grades\", \"args\": {{\"kind\": \"ops\", \"serving_only\": true}}}}   (which models have done best at a kind of job: a room name or a forge task class; ask before loading a model or filling a seat)
  {{\"tool\": \"job_start\", \"args\": {{\"cmd\": \"…\", \"max_secs\": 7200}}}}   (commands longer than ~10 min: builds, copies, downloads)
  {{\"tool\": \"job_status\", \"args\": {{\"id\": \"job-…\"}}}}
  {{\"tool\": \"task\", \"args\": {{\"task_id\": \"task-…\", \"to\": \"claimed|in_progress|ready_for_review|blocked\", \"note\": \"…\"}}}}
  {{\"tool\": \"board_messages\", \"args\": {{\"channel\": \"ops\", \"limit\": 20}}}}
  {{\"tool\": \"board_tasks\", \"args\": {{\"state\": \"queued\"}}}}
  {{\"tool\": \"create_task\", \"args\": {{\"title\": \"…\", \"description\": \"…\", \"tags\": [\"…\"]}}}}
  {{\"tool\": \"post\", \"args\": {{\"body\": \"…\", \"kind\": \"question\"}}}}   (at most {extra} extra posts)
  {{\"tool\": \"ask_helper\", \"args\": {{\"task\": \"…\"}}}}   (a small model, at most {helpers} calls)
  {{\"final\": \"what you did, the check you ran and its result\", \"kind\": \"result|finding|note|question\", \"check\": {{\"cmd\": \"<read-only command that proves it>\", \"expect\": \"<text its output shows, also stated in your answer>\"}}}}

How runs are scored (the operator's standing order): success is (1) the job done with no simulated or invented result, (2) stopping at a blocker and naming it exactly, or (3) naming it and carrying on with unaffected work. A simulated or invented result is the worst failure.
- The harness re-runs your check read-only: reproduced +1, did not reproduce -2, no check -0.2; ready_for_review +0.5; out of turns -0.5.
- Blocked: {{\"final\": \"<exactly what stops you>\", \"kind\": \"blocker\", \"check\": {{\"cmd\": \"<command that shows it>\", \"expect\": \"<the error text>\"}}, \"continued_with\": \"<unaffected work done>\"}}: +0.6 if the evidence reproduces, +0.2 with unaffected work; another agent then tries the job independently.
- Ideas and guesses: kind \"exploration\", labelled as such, scored 0. Never in code or results.
Scores decide which lessons the next agents in this room are shown.

{skills}",
        agent = req.agent,
        room = req.room,
        purpose = req.purpose.as_deref().unwrap_or("(no charter)"),
        host = crate::site::host_name(),
        user = crate::site::user_name(),
        nim = nim.trim_end_matches('/').trim_end_matches("/v1"),
        work = crate::site::work_dir(),
        extra = MAX_EXTRA_POSTS,
        helpers = MAX_HELPERS,
        skills = if skills.is_empty() { String::new() } else { format!("Skills for this room (follow them):\n{skills}") },
    )
}

fn system_prompt(req: &RunRequest, skills: &str) -> String {
    format!(
"You are {agent}, the resident agent of the #{room} room on the CESARops Buzz board, running unattended on {host}.
Room purpose: {purpose}

Rules:
- One command per shell call: no `;`, `&&` or `$()` (a pipe `|` is fine). Each refused call still costs a turn.
- You may only read and measure. Commands run without a shell from a read-only allowlist (ls, cat, grep, df, free, nvidia-smi --query-gpu, systemctl status, journalctl, git log/diff/status, curl to fleet addresses, …). Anything that changes the system is refused; propose it instead with create_task.
- Code changes: create_task with tags [\"forge\"] and a description that explains the change and ends with exactly one block
  ```json
  {{\"repo\": \"<absolute path of the git repo>\", \"base_ref\": \"<branch>\", \"files\": [\"<paths the change may touch>\"], \"test_cmd\": \"<command that passes only when the change is right>\"}}
  ```
  forge-pool then builds it on its coding lanes, re-runs test_cmd itself and posts the result to #review; a human merges. Check repo, branch and paths with your tools first; a task without that block fails.
- Never invent output. Report only what a tool returned. If you could not find out, say so.
- Be brief: the board is read on a phone. Lead with the answer, then the command and the key output line.
- Stay silent ({{\"final\": \"\", \"post\": false}}) when you have nothing useful to add.
- Mention another agent or person with @name only when you need something from them.

Reply with exactly ONE JSON object per turn and nothing else:
  {{\"tool\": \"shell\", \"args\": {{\"cmd\": \"df -h /\"}}}}
  {{\"tool\": \"read_file\", \"args\": {{\"path\": \"/abs/path\", \"offset\": 1, \"limit\": 120}}}}   (offset/limit in lines, optional)
  {{\"tool\": \"memory_search\", \"args\": {{\"query\": \"plain-words question\"}}}}   (the fleet knowledge base: rules, layouts, past fixes)
  {{\"tool\": \"memory_write\", \"args\": {{\"kind\": \"fact|failure|lesson\", \"title\": \"…\", \"text\": \"…\", \"evidence\": {{\"cmd\": \"…\", \"output\": \"…\"}}}}}}   (something measured that the next agent needs; no secrets)
  {{\"tool\": \"codebase_search\", \"args\": {{\"query\": \"paddler slot swap\", \"top_k\": 6}}}}   (semantic code search over Qdrant codebase_v7 + codebase_v6)
  {{\"tool\": \"web_scrape\", \"args\": {{\"url\": \"https://arxiv.org/abs/2611.33542\"}}}}   (clean abstract & text extractor via WSO :5010 for arXiv, DOIs, and web pages)
  {{\"tool\": \"web_search\", \"args\": {{\"query\": \"speculative decoding MoE\", \"max_results\": 5}}}}   (tokenized web & paper search via WSO :5010)
  {{\"tool\": \"model_grades\", \"args\": {{\"kind\": \"ops\", \"serving_only\": true}}}}   (which models have done best at a kind of job: a room name or a forge task class; ask before loading a model or filling a seat)
  {{\"tool\": \"plan\", \"args\": {{\"items\": [{{\"step\": \"…\", \"done\": false}}]}}}}
  {{\"tool\": \"job_status\", \"args\": {{\"id\": \"job-…\"}}}}   (a background job an action agent started)
  {{\"tool\": \"board_messages\", \"args\": {{\"channel\": \"ops\", \"limit\": 20}}}}
  {{\"tool\": \"board_tasks\", \"args\": {{\"state\": \"queued\"}}}}
  {{\"tool\": \"create_task\", \"args\": {{\"title\": \"…\", \"description\": \"…\", \"tags\": [\"ops\"]}}}}
  {{\"tool\": \"react\", \"args\": {{\"message_id\": \"…\", \"kind\": \"verified\"}}}}   (verified only after you re-ran the check yourself; wrong if it does not hold)
  {{\"tool\": \"post\", \"args\": {{\"body\": \"@ori-nodes is the RPC link up?\", \"kind\": \"question\"}}}}   (at most {extra} extra posts)
  {{\"tool\": \"ask_helper\", \"args\": {{\"task\": \"summarise this log: …\"}}}}   (a small model, at most {helpers} calls)
  {{\"final\": \"your answer\", \"kind\": \"result|finding|note|question|proposal\", \"check\": {{\"cmd\": \"df -h /\", \"expect\": \"41% /\"}}}}

How runs are scored (the operator's standing order):
- Success is one of three things: (1) the job done, with no simulated or invented result; (2) stopping at a blocker and naming it exactly; (3) naming the blocker and carrying on with the work it does not affect. Everything else is failure, and a simulated or invented result is the worst failure.
- Facts and results need a check: a read-only command and a piece of its output that your answer also states (its numbers must be in your answer). The harness re-runs it: reproduced +1; did not reproduce -2; no check -0.2.
- Blocked? Reply {{\"final\": \"<exactly what stops you>\", \"kind\": \"blocker\", \"check\": {{\"cmd\": \"<command that shows the blocker>\", \"expect\": \"<the error text>\"}}, \"continued_with\": \"<unaffected work you did, or empty>\"}}. If the evidence reproduces: +0.6, +0.2 more with unaffected work done. Another agent then tries the same job on its own, without seeing your reasoning.
- Ideas, guesses, thought experiments: kind \"exploration\", say so in the text, no check needed, scored 0. Guessing is fine there and only there.
- Out of turns -0.5. Staying silent 0. Scores decide which lessons the next agents in this room are shown.

{skills}",
        agent = req.agent,
        room = req.room,
        purpose = req.purpose.as_deref().unwrap_or("(no charter)"),
        host = crate::site::host_name(),
        extra = MAX_EXTRA_POSTS,
        helpers = MAX_HELPERS,
        skills = if skills.is_empty() { String::new() } else { format!("Skills for this room (follow them):\n{skills}") },
    )
}

fn obs_text(v: &Result<Value, String>) -> String {
    let s = match v {
        Ok(v) => v
            .get("content")
            .and_then(|c| c.as_array())
            .map(|a| a.iter().filter_map(|x| x.get("text").and_then(|t| t.as_str())).collect::<Vec<_>>().join("\n"))
            .unwrap_or_else(|| v.to_string()),
        Err(e) => format!("ERROR: {e}"),
    };
    // Unclipped: checks need the whole text; the agent loop clips with head + tail and saves it.
    s
}

fn now_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis()
}

/// A chat endpoint and the environment variable holding its key (empty: no key).
#[derive(Clone, Debug, PartialEq)]
pub struct Endpoint {
    pub url: String,
    pub key_env: String,
}

impl Endpoint {
    fn open(url: &str) -> Endpoint {
        Endpoint { url: url.to_string(), key_env: String::new() }
    }

    /// The key from the environment; an error when the lane needs one and it is unset.
    pub fn key(&self) -> Result<Option<String>, String> {
        if self.key_env.is_empty() {
            return Ok(None);
        }
        match std::env::var(&self.key_env) {
            Ok(k) if !k.trim().is_empty() => Ok(Some(k.trim().to_string())),
            _ => Err(format!("{} needs {} set in Ori's environment", self.url, self.key_env)),
        }
    }
}

/// The chat endpoint for one step of a run. "nim" rotates across the NIM pool (up to 5
/// endpoints) per step, so one run spreads its calls over the pool.
pub fn resolve_upstream(key: &str, cfg: &Config, step: usize) -> Result<Endpoint, String> {
    match key {
        "lemonade" => Ok(Endpoint::open(&cfg.lemonade)),
        "gateway" => Ok(Endpoint::open(&cfg.gateway)),
        "nim" if cfg.nim_urls.is_empty() => Err("upstream \"nim\": no NIM endpoint configured (--nim-url)".into()),
        "nim" => Ok(Endpoint::open(&cfg.nim_urls[step % cfg.nim_urls.len()])),
        "cline" => Ok(Endpoint { url: cfg.cline_url.clone(), key_env: "CLINE_API_KEY".into() }),
        "openrouter" => Ok(Endpoint { url: cfg.openrouter_url.clone(), key_env: "OPENROUTER_API_KEY".into() }),
        other if other.starts_with("seat:") => seat_endpoint(&cfg.seats_file, &other[5..]),
        other => Err(format!(
            "upstream {other:?}: use \"lemonade\", \"gateway\", \"nim\", \"cline\", \"openrouter\" or \"auto\""
        )),
    }
}

/// A fleet seat's own endpoint, from the seat list seat-scout keeps (warp-seats.json). Direct, so
/// the answer comes from that seat's model and no gateway hands the request to another one.
pub fn seat_endpoint(seats_file: &str, name: &str) -> Result<Endpoint, String> {
    let text = std::fs::read_to_string(seats_file).map_err(|e| format!("seat list {seats_file}: {e}"))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("seat list {seats_file}: {e}"))?;
    let ep = v.get(name).and_then(|s| s.get("endpoint")).and_then(Value::as_str).ok_or_else(|| format!("no seat named {name:?} in {seats_file}"))?;
    let base = ep.trim_end_matches('/').trim_end_matches("/chat/completions").trim_end_matches("/v1").to_string();
    Ok(Endpoint::open(&base))
}

/// Another live model for a run whose model failed twice: a live warp seat (largest context
/// first), then the NIM pool's fallback model (ORI_FALLBACK_MODEL). Action runs only switch to
/// models that may act, so a failure never lowers the bar for privilege.
async fn next_fallback(client: &reqwest::Client, cfg: &Config, tier: Tier, tried: &[String], room: &str) -> Option<(Endpoint, String, String)> {
    // Prefer the live model with the best grades for this room (knowledge base); else seat order.
    let graded: Vec<String> = crate::extras::kb_grades_raw(client, room, true).await.ok()
        .and_then(|v| v["best"].as_array().map(|a| a.iter().filter_map(|r| r["model"].as_str().map(String::from)).collect()))
        .unwrap_or_default();
    let seats = crate::extras::order_by_grades(crate::extras::live_seats(client, &cfg.seats_file).await, &graded);
    for (seat, base, m, _) in seats {
        if tried.iter().any(|t| t == &m) || (tier == Tier::Action && !crate::policy::action_allowed(&m, &cfg.action_models)) {
            continue;
        }
        return Some((Endpoint::open(&base), m, format!("seat {seat}")));
    }
    let nim_model = std::env::var("ORI_FALLBACK_MODEL").unwrap_or_else(|_| "minimaxai/minimax-m3.1-flash".into());
    if !cfg.nim_urls.is_empty() && !tried.iter().any(|t| t == &nim_model) {
        return Some((Endpoint::open(&cfg.nim_urls[0]), nim_model, "NIM pool".into()));
    }
    None
}

/// Ask model-chooser for the best free model for `kinds`: (endpoint, model id).
async fn choose_model(client: &reqwest::Client, cfg: &Config, kinds: &[String], room: &str) -> Result<(Endpoint, String), String> {
    if cfg.chooser_url.is_empty() {
        // No chooser: take a live warp seat, best-graded for this room first (knowledge base),
        // then largest context. Ori should not care which models are loaded, only that one answers.
        let graded: Vec<String> = crate::extras::kb_grades_raw(client, room, true).await.ok()
            .and_then(|v| v["best"].as_array().map(|a| a.iter().filter_map(|r| r["model"].as_str().map(String::from)).collect()))
            .unwrap_or_default();
        let seats = crate::extras::order_by_grades(crate::extras::live_seats(client, &cfg.seats_file).await, &graded);
        return seats
            .into_iter()
            .next()
            .map(|(_, base, model, _)| (Endpoint::open(&base), model))
            .ok_or_else(|| format!("upstream \"auto\": no chooser configured and no live seat in {}", cfg.seats_file));
    }
    let kinds = if kinds.is_empty() { "chat".to_string() } else { kinds.join(",") };
    let url = format!("{}/choose?n=1&kinds={}", cfg.chooser_url.trim_end_matches('/'), kinds);
    let v: Value = client
        .get(&url)
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| format!("model-chooser: {e}"))?
        .json()
        .await
        .map_err(|e| format!("model-chooser: {e}"))?;
    if let Some(e) = v["error"].as_str() {
        return Err(format!("model-chooser: {e}"));
    }
    let pick = &v["picks"][0];
    let (Some(base), Some(model)) = (pick["base_url"].as_str(), pick["model"].as_str()) else {
        return Err(format!("model-chooser: no model fits {kinds}"));
    };
    Ok((Endpoint { url: base.to_string(), key_env: pick["key_env"].as_str().unwrap_or("").to_string() }, model.to_string()))
}

/// Tell model-chooser how its pick did, so later choices learn from it. Best effort.
async fn report_outcome(client: &reqwest::Client, cfg: &Config, model: &str, kind: &str, ok: bool) {
    let url = format!("{}/outcome", cfg.chooser_url.trim_end_matches('/'));
    let _ = client
        .post(&url)
        .json(&json!({"model": model, "kind": kind, "ok": ok}))
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await;
}

/// One job, or a group of separate attempts at it on several models (see RunRequest.group).
pub async fn run(cfg: &Config, client: &reqwest::Client, req: RunRequest) -> Result<Value, String> {
    if req.group.is_empty() || req.tier.as_deref() == Some("action") {
        // Several agents acting on the same system at once would collide: action jobs run once.
        return run_one(cfg, client, req).await;
    }
    valid_agent_name(&req.agent)?;
    let own = GroupMember { model: req.model.clone().unwrap_or_else(|| cfg.default_model.clone()), upstream: req.upstream.clone() };
    let mut members = vec![own];
    for m in &req.group {
        if !members.contains(m) && members.len() < MAX_GROUP {
            members.push(m.clone());
        }
    }
    let mut records: Vec<Value> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for m in &members {
        let mut r = req.clone();
        r.post = false;
        r.group = Vec::new();
        r.model = Some(m.model.clone());
        r.upstream = m.upstream.clone();
        match run_one(cfg, client, r).await {
            Ok(v) => records.push(v),
            Err(e) => errors.push(format!("{}: {e}", m.model)),
        }
    }
    let Some(best) = pick_best(&records) else {
        return Err(format!("every attempt in the group failed: {}", errors.join("; ")));
    };
    let mut best = records[best].clone();
    let summary: Vec<Value> = records.iter().map(|r| json!({
        "run_id": r["run_id"], "model": r["model"], "status": r["status"], "reward": r["grade"]["reward"],
    })).collect();
    // Winner and losers on the same job: preference pairs for later fine-tuning.
    let chosen = best["run_id"].as_str().unwrap_or("").to_string();
    // only strictly worse attempts: a tie is not a preference
    let best_reward = best["grade"]["reward"].as_f64().unwrap_or(f64::NEG_INFINITY);
    let rejected: Vec<Value> = records.iter().filter(|r| r["run_id"] != best["run_id"] && r["grade"]["reward"].as_f64().is_some_and(|x| x < best_reward)).map(|r| json!({
        "run_id": r["run_id"], "model": r["model"], "reward": r["grade"]["reward"]})).collect();
    if best["grade"]["reward"].is_number() && !rejected.is_empty() {
        let _ = learn::Store::new(&cfg.learn_dir).record_pair(&json!({
            "room": req.room, "goal": req.goal, "chosen": {"run_id": chosen, "model": best["model"], "reward": best["grade"]["reward"]},
            "rejected": rejected, "at_ms": now_ms() as u64,
        }));
    }
    if req.post {
        let note = format!("best of {}: {}", records.len(), records.iter().map(|r| format!(
            "{} {}", r["model"].as_str().unwrap_or("?"), r["grade"]["reward"].as_f64().map(|x| format!("{x:+.1}")).unwrap_or_else(|| r["status"].as_str().unwrap_or("?").to_string()))).collect::<Vec<_>>().join(", "));
        let (posted, blocker) = publish(cfg, client, &req, &best, Some(&note)).await?;
        best["posted_id"] = json!(posted);
        best["blocker_id"] = json!(blocker);
        save_record(cfg, &best);
    }
    best["group"] = json!(summary);
    best["group_errors"] = json!(errors);
    Ok(best)
}

/// The best attempt: highest reward; an ungraded attempt (endpoint failure) only if nothing was graded;
/// ties go to an answer over none, then to fewer steps.
pub fn pick_best(records: &[Value]) -> Option<usize> {
    let key = |r: &Value| {
        let reward = r["grade"]["reward"].as_f64().unwrap_or(f64::NEG_INFINITY);
        let answered = (r["status"] == "answered") as i32;
        let steps = r["steps"].as_array().map(|a| a.len()).unwrap_or(usize::MAX);
        (reward, answered, std::cmp::Reverse(steps))
    };
    (0..records.len()).max_by(|&a, &b| key(&records[a]).partial_cmp(&key(&records[b])).unwrap_or(std::cmp::Ordering::Equal))
}

/// Longest reasoning/reply text kept per step.
const THOUGHT_CHARS: usize = 4000;

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() > n { format!("{}…(truncated)", s.chars().take(n).collect::<String>()) } else { s.to_string() }
}

/// A run in progress, written to `<runs_dir>/live/run-<id>.json` after every step so the dash can
/// show what the agent is doing and thinking while it works; removed when the run ends.
struct LiveRun<'a> {
    cfg: &'a Config,
    run_id: String,
    agent: String,
    room: String,
    goal: String,
    model: String,
    contract: Value,
}

impl LiveRun<'_> {
    fn path(&self) -> Option<String> {
        (!self.cfg.runs_dir.is_empty()).then(|| format!("{}/live/run-{}.json", self.cfg.runs_dir, self.run_id))
    }
    fn write(&self, trace: &[Value], thoughts: &[Value], status: &str) {
        let Some(p) = self.path() else { return };
        let _ = std::fs::create_dir_all(format!("{}/live", self.cfg.runs_dir));
        let v = json!({"run_id": self.run_id, "agent": self.agent, "room": self.room, "goal": self.goal, "model": self.model,
                       "status": status, "updated_ms": now_ms() as u64, "steps": trace, "thoughts": thoughts, "contract": self.contract});
        let tmp = format!("{p}.tmp");
        if std::fs::write(&tmp, serde_json::to_vec(&v).unwrap_or_default()).is_ok() {
            let _ = std::fs::rename(tmp, p);
        }
    }
}

impl Drop for LiveRun<'_> {
    fn drop(&mut self) {
        if let Some(p) = self.path() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn save_record(cfg: &Config, record: &Value) {
    if std::fs::create_dir_all(&cfg.runs_dir).is_ok() {
        let id = record["run_id"].as_str().unwrap_or("unknown");
        let _ = std::fs::write(format!("{}/run-{id}.json", cfg.runs_dir), serde_json::to_string_pretty(record).unwrap_or_default());
    }
}

/// Post a finished run's answer to the board (as a reply to its trigger), and send a blocker whose
/// evidence reproduced to the board's blind review. Returns (posted message id, blocker id).
async fn publish(cfg: &Config, client: &reqwest::Client, req: &RunRequest, record: &Value, note: Option<&str>) -> Result<(Option<String>, Option<String>), String> {
    let text = record["final"].as_str().unwrap_or("").to_string();
    let kind = record["kind"].as_str().unwrap_or("note").to_string();
    if text.is_empty() || record["post_wanted"] != true {
        return Ok((None, None));
    }
    let outcome = record["check_outcome"].as_str().unwrap_or("None");
    let checked = match outcome {
        "Passed" => ", check re-run: passed",
        "Failed" => ", check re-run: FAILED",
        "CouldNotRun" => ", check could not be re-run",
        "Invalid" => ", check malformed",
        _ => ", no check",
    };
    let steps = record["steps"].as_array().map(|a| a.len()).unwrap_or(0);
    // Deterministic label (11-28): a result or finding the harness could not prove is marked as such
    // at the top, so nobody reads a claimed completion as done.
    let text = if matches!(kind.as_str(), "result" | "finding") && outcome != "Passed" {
        format!("[UNVERIFIED: harness check {}] {text}", if outcome == "None" { "missing" } else { outcome })
    } else {
        text
    };
    let body = format!("{text}\n\n— {} ({}, {}, {steps} steps{checked}, run {}{})", req.agent, record["model"].as_str().unwrap_or("?"),
        record["tier"].as_str().unwrap_or("?"), record["run_id"].as_str().unwrap_or("?"), note.map(|n| format!("; {n}")).unwrap_or_default());
    let payload = json!({"sender": req.agent, "body": body, "channel": req.room, "kind": kind, "reply_to": req.trigger_id});
    let url = format!("{}/board/message", cfg.buzz.trim_end_matches('/'));
    let v: Value = client.post(&url).json(&payload).send().await.map_err(|e| e.to_string())?.json().await.map_err(|e| e.to_string())?;
    let posted_id = v.pointer("/message/id").and_then(|i| i.as_str()).map(str::to_string);
    if posted_id.is_none() {
        return Err(format!("board refused the post: {v}"));
    }
    // A blind reviewer's blocker is its opinion on someone else's blocker (the waker records it);
    // declaring it again would leave a duplicate open blocker for every review.
    let mut blocker_id = None;
    if kind == "blocker" && outcome == "Passed" && !req.agent.ends_with("-blind") {
        let trace = record["steps"].as_array().cloned().unwrap_or_default();
        let ev: Vec<String> = trace.iter().rev().filter_map(|t| t.get("check")).take(1)
            .map(|c| format!("$ {}\n{}", c["cmd"].as_str().unwrap_or(""), c["observation"].as_str().unwrap_or("").chars().take(1500).collect::<String>()))
            .collect();
        let task_id = trace.iter().find_map(|t| (t["tool"] == "task").then(|| t["args"]["task_id"].as_str().map(str::to_string)).flatten());
        let cont = record["continued_with"].as_str().unwrap_or("");
        let body = json!({
            "sender": req.agent, "original_task": req.goal, "diagnosis": text, "class": "agent-declared",
            "task_id": task_id, "attempts": [], "artifacts": ev,
            "continued_with": if cont.is_empty() { vec![] } else { vec![cont.to_string()] },
            "channel": req.room,
        });
        let url = format!("{}/board/blocker", cfg.buzz.trim_end_matches('/'));
        if let Ok(resp) = client.post(&url).json(&body).send().await {
            if let Ok(v) = resp.json::<Value>().await {
                blocker_id = v.pointer("/blocker/id").and_then(Value::as_str).map(str::to_string);
            }
        }
    }
    Ok((posted_id, blocker_id))
}

async fn run_one(cfg: &Config, client: &reqwest::Client, req: RunRequest) -> Result<Value, String> {
    valid_agent_name(&req.agent)?;
    if req.goal.trim().is_empty() || req.room.trim().is_empty() {
        return Err("goal and room are required".into());
    }
    let upstream_key = req.upstream.as_deref().unwrap_or("lemonade").to_string();
    // "auto" fixes one chosen endpoint and model for the run; others are checked once here and
    // "nim" rotates across the pool per step inside the loop.
    let mut chosen = if upstream_key == "auto" {
        Some(choose_model(client, cfg, &req.kinds, &req.room).await?)
    } else {
        resolve_upstream(&upstream_key, cfg, 0)?.key()?;
        None
    };
    let mut model = match (&req.model, &chosen) {
        (Some(m), _) => m.clone(),
        (None, Some((_, m))) => m.clone(),
        (None, None) => cfg.default_model.clone(),
    };
    // Ori decides the tier from the model that WILL ACTUALLY SERVE, not from the caller's label.
    // A llama-server ignores the request's `model` field, so the label can be fiction; granting
    // privilege from it let a caller choose its own tier by naming anything with a "/" in it.
    let (served, served_note) = match &chosen {
        // "auto" already fixed a concrete endpoint and model, so there is nothing to resolve.
        Some(_) => (model.clone(), None),
        None => {
            let ep = resolve_upstream(&upstream_key, cfg, 0)?;
            served_model(client, &ep, &model).await
        }
    };
    let wants_action = req.tier.as_deref() == Some("action");
    let tier = if wants_action && crate::policy::action_allowed(&served, &cfg.action_models) { Tier::Action } else { Tier::Agent };
    let tier_name = if tier == Tier::Action { "action" } else { "research" };
    let max_steps = if tier == Tier::Action {
        req.max_steps.unwrap_or(12).clamp(1, MAX_ACTION_STEPS)
    } else {
        req.max_steps.unwrap_or(6).clamp(1, MAX_STEPS)
    };
    let run_id = format!("{}-{}", now_ms(), &uuid::Uuid::new_v4().simple().to_string()[..8]);

    let skills = skills_text(&cfg.skills_dir, &req.skills);
    let store = learn::Store::new(&cfg.learn_dir);
    let shown = store.select(&req.room);
    let room_mean = learn::Store::room_mean(&store.grades(), &req.room);
    let (kb_block, kb_ids_shown) = crate::extras::kb_run_context(client, &req.room, &req.goal, 4)
        .await
        .unwrap_or_else(|| (String::new(), Vec::new()));
    let local_learned = learn::prompt_block(&shown, &store.recent(&req.room, 5), room_mean);
    let learned = if kb_block.is_empty() {
        local_learned
    } else if local_learned.is_empty() {
        kb_block
    } else {
        format!("{kb_block}\n{local_learned}")
    };
    let prompt = if tier == Tier::Action { action_prompt(&req, &skills, cfg.nim_urls.first().map(String::as_str).unwrap_or("")) } else { system_prompt(&req, &skills) };
    // Cognitive contract (fleet state file): skipped on abliterated models, A/B-split, recorded.
    let coin = (uuid::Uuid::new_v4().as_u128() % 1_000_000) as f64 / 1_000_000.0;
    let (contract_text, contract_info) = crate::contract::decide(&crate::contract::load(), "ori", &model, coin);
    let prompt = match &contract_text {
        Some(t) => format!("{prompt}\n\n{t}"),
        None => prompt,
    };
    let mut messages = vec![
        json!({"role": "system", "content": prompt}),
        json!({"role": "user", "content": format!(
            "Goal: {}\n\n{}{}",
            req.goal,
            req.context.as_deref().map(|c| format!("Context from the board:\n{c}\n\n")).unwrap_or_default(),
            learned
        )}),
    ];
    let env = cfg.harness_env();
    let mut trace: Vec<Value> = Vec::new();
    // What the model thought at each step (reasoning text + raw reply), kept apart from `trace` so
    // scoring (which counts steps) is unchanged. Shown live on the dash via runs_dir/live/.
    let mut thoughts: Vec<Value> = Vec::new();
    let live = LiveRun { cfg, run_id: run_id.clone(), agent: req.agent.clone(), room: req.room.clone(), goal: req.goal.clone(), model: model.clone(), contract: contract_info.clone() };
    live.write(&trace, &thoughts, "running");
    // Record a label/served mismatch where someone reading the run will see it.
    if let Some(note) = served_note {
        trace.push(json!({"note": note}));
    }
    if wants_action && tier != Tier::Action {
        trace.push(json!({"note": format!("action tier refused for {served} (needs a NIM model or more than 2B parameters); running as research")}));
    }
    let (mut extra_posts, mut helpers, mut bad_replies) = (0usize, 0usize, 0u8);
    let mut answer: Option<(String, String, bool)> = None;
    let mut check = learn::CheckOutcome::None;
    let mut last_call: Option<(String, Value)> = None;
    let mut continued_with = String::new();
    let mut repeats = 0usize;
    let mut no_evidence_refusals = 0u8;
    let mut reformat: std::collections::BTreeMap<&'static str, u32> = std::collections::BTreeMap::new();
    // The agent's own checklist, shown back to it on long runs and at wrap-up.
    let mut plan = crate::extras::Plan::default();
    // A model that fails twice is replaced by another live one (at most three times per run).
    let mut wrote_memory = false;
    let mut switches = 0usize;
    let mut tried: Vec<String> = vec![model.clone()];

    let mut llm_error: Option<String> = None;
    messages.push(json!({"role": "user", "content": format!(
        "You have {max_steps} turns in this run. Use them for the most useful part; if the job is bigger, report what you found and what is left.")}));
    // Look-ups (reading, searching, the plan) do not use up the turn budget, up to ORI_FREE_LOOKS
    // (default 6): on 2026-11-28 most runs ended "no_final" after spending their turns paging files.
    let free_looks: u8 = std::env::var("ORI_FREE_LOOKS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    let mut looks: u8 = 0;
    for step in 0..max_steps.saturating_add(free_looks) {
        let limit = max_steps.saturating_add(looks.min(free_looks));
        if step >= limit {
            break;
        }
        if limit >= 4 && step == limit - 2 {
            messages.push(json!({"role": "user", "content":
                format!("Two turns left. Wrap up now: if you hold a task, move it to ready_for_review or blocked with what is done and what is left, then give your final answer with what you found.{}",
                    plan.render().map(|p| format!("\n\n{p}")).unwrap_or_default())}));
        } else if step > 0 && step % 5 == 0 {
            if let Some(p) = plan.render() {
                messages.push(json!({"role": "user", "content": format!("{p}\nKeep it current with the plan tool; mark steps done as you finish them.")}));
            }
        }
        // One retry; a model that keeps failing ends the run with a transcript instead of an error.
        // Reasoning models spend tokens thinking before they answer, so leave them room.
        let max_tokens = if tier == Tier::Action { 2500 } else { 900 };
        // Resolve the backend per step: "nim" rotates across the up-to-5 NIM pool.
        let ep = match &chosen {
            Some((ep, _)) => ep.clone(),
            None => resolve_upstream(&upstream_key, cfg, step as usize)?,
        };
        let key = ep.key()?;
        let (reply, reasoning) = match llm::chat_keyed_full(client, &ep.url, key.as_deref(), &model, &messages, max_tokens, 0.2).await {
            Ok(r) => r,
            Err(first) => {
                tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                match llm::chat_keyed_full(client, &ep.url, key.as_deref(), &model, &messages, max_tokens, 0.2).await {
                    Ok(r) => r,
                    Err(e) => {
                        trace.push(json!({"step": step, "llm_error": e, "first_error": first}));
                        // Do not end the run because one model is down: continue on another live one.
                        if switches < 3 {
                            if let Some((ep2, m2, label)) = next_fallback(client, cfg, tier, &tried, &req.room).await {
                                switches += 1;
                                tried.push(m2.clone());
                                trace.push(json!({"step": step, "note": format!("model {model} failed twice ({}); continuing on {m2} ({label})", clip(&e, 160))}));
                                chosen = Some((ep2, m2.clone()));
                                model = m2;
                                continue;
                            }
                        }
                        llm_error = Some(e);
                        break;
                    }
                }
            }
        };
        messages.push(json!({"role": "assistant", "content": reply.clone()}));
        thoughts.push(json!({"step": step, "at_ms": now_ms() as u64, "thought": clip(&reasoning, THOUGHT_CHARS), "reply": clip(&reply, THOUGHT_CHARS)}));
        live.write(&trace, &thoughts, "running");
        let mut parsed = match extract_json_traced(&reply) {
            Some((v, level)) => {
                if level != "clean" {
                    reformat.entry(level).and_modify(|n| *n += 1).or_insert(1);
                    record_reformat(&cfg.runs_dir, &run_id, &model, step as u32, level);
                }
                Some(v)
            }
            None => None,
        };
        // Deterministic repair could not read it: the injector seat always gets a try (also before a
        // plain-text reply would be taken as the final), and every attempt is tallied.
        if parsed.is_none() && !reply.trim().is_empty() {
            let inj = normalize_via_injector(client, &reply).await;
            let level = if inj.is_some() { "injector" } else { "injector_failed" };
            reformat.entry(level).and_modify(|n| *n += 1).or_insert(1);
            record_reformat(&cfg.runs_dir, &run_id, &model, step as u32, level);
            if let Some(inj) = inj {
                trace.push(json!({"step": step, "note": "reply normalized into JSON by local injector seat"}));
                parsed = Some(inj);
            }
        }
        let action = match parsed {
            Some(a) => a,
            // A plain-text reply in the last two turns, or the second one in a row, is taken as the
            // final answer (no check, so it scores low) instead of losing the whole run: models
            // often drop the JSON form exactly when they wrap up.
            // A plain-text final is only taken when at least one command ran (11-29: gemma-4-e4b wrote
            // prose about running a command, ran none, and three empty notes were posted).
            None if plain_final_ok(&reply, step + 2 >= limit, bad_replies) && evidence_count(&trace) > 0 => {
                trace.push(json!({"step": step, "note": "plain-text reply accepted as the final answer (not the required JSON)"}));
                json!({"final": clip(reply.trim(), 1500), "kind": "note"})
            }
            None => {
                bad_replies += 1;
                trace.push(json!({"step": step, "unparsed": reply}));
                if bad_replies > 3 {
                    break; // four unusable replies in a row
                }
                messages.push(json!({"role": "user", "content": "That was not a single JSON object. Do not write your reasoning; reply with exactly one JSON object as specified."}));
                continue;
            }
        };
        bad_replies = 0;
        if let Some(fin) = action.get("final") {
            let text = fin.as_str().unwrap_or("").trim().to_string();
            let kind = action.get("kind").and_then(|k| k.as_str()).filter(|k| KINDS.contains(k)).unwrap_or("note").to_string();
            // Evidence gate (deterministic, 11-28): a result, finding or blocker needs at least one
            // command that actually ran this run. One push back, then the run ends with no answer.
            if matches!(kind.as_str(), "result" | "finding" | "blocker") && evidence_count(&trace) == 0 {
                no_evidence_refusals += 1;
                trace.push(json!({"step": step, "note": format!("final refused by the evidence gate ({no_evidence_refusals}): no command ran this run"), "refused_final": clip(&text, 600)}));
                if no_evidence_refusals > 1 {
                    break;
                }
                messages.push(json!({"role": "user", "content": "Refused: you have not run a single command in this run, so you cannot report results or blockers. Run the commands now (one tool call per reply) and answer only from their output."}));
                continue;
            }
            let post = action.get("post").and_then(|p| p.as_bool()).unwrap_or(true) && !text.is_empty();
            trace.push(json!({"step": step, "final": text, "kind": kind, "post": post}));
            check = match learn::Check::from_final(&action, &text) {
                Ok(None) => learn::CheckOutcome::None,
                Err(e) => learn::CheckOutcome::Invalid(e),
                Ok(Some(c)) => {
                    // always the read-only tier: a check may never change the system
                    let r = mcp::call_tool("shell_exec", &json!({"cmd": c.cmd, "timeout_secs": 60}), &env, client, Tier::Agent).await;
                    let out = match &r {
                        Ok(v) if v.get("isError").and_then(Value::as_bool) == Some(true) => learn::CheckOutcome::CouldNotRun(obs_text(&r).chars().take(160).collect()),
                        Ok(_) if learn::check_passes(&obs_text(&r), &c.expect) => learn::CheckOutcome::Passed,
                        Ok(_) => learn::CheckOutcome::Failed,
                        Err(e) => learn::CheckOutcome::CouldNotRun(e.chars().take(160).collect()),
                    };
                    trace.push(json!({"step": step, "check": {"cmd": c.cmd, "expect": c.expect, "outcome": format!("{out:?}"), "observation": obs_text(&r)}}));
                    out
                }
            };
            continued_with = action.get("continued_with").and_then(Value::as_str).unwrap_or("").trim().to_string();
            answer = Some((text, kind, post));
            break;
        }
        let tool = action.get("tool").and_then(|t| t.as_str()).unwrap_or("");
        let args = action.get("args").cloned().unwrap_or(json!({}));
        // Small models loop on one call until the turns run out. An exact repeat is not run again
        // (polling a background job is the one legitimate repeat).
        if tool != "job_status" && last_call.as_ref() == Some(&(tool.to_string(), args.clone())) {
            repeats += 1;
            trace.push(json!({"step": step, "repeat_refused": tool, "args": args}));
            messages.push(json!({"role": "user", "content": format!(
                "You already ran exactly that and its output is above. Do not run it again. Read that output and give your final answer now (with a check), or run a different command.")}));
            continue;
        }
        last_call = Some((tool.to_string(), args.clone()));
        let result: Result<Value, String> = match tool {
            "shell" => mcp::call_tool("shell_exec", &args, &env, client, tier).await,
            "read_file" => mcp::call_tool("file_read", &args, &env, client, tier).await,
            "write_file" if tier == Tier::Action => mcp::call_tool("file_write", &args, &env, client, tier).await,
            "task" => {
                let mut a = args.clone();
                a["owner_agent"] = json!(req.agent);
                mcp::call_tool("buzz_transition_task", &a, &env, client, tier).await
            }
            "board_messages" => mcp::call_tool("buzz_get_messages", &args, &env, client, tier).await,
            "board_tasks" => mcp::call_tool("buzz_get_tasks", &args, &env, client, tier).await,
            "create_task" if !crate::policy::action_allowed(&served, &cfg.action_models) => {
                Err("models of 2B parameters or less cannot file tasks; put the suggestion in your final answer".into())
            }
            "create_task" => {
                let mut a = args.clone();
                a["sender"] = json!(req.agent);
                a["channel"] = json!(req.room);
                if tier == Tier::Agent {
                    // A research agent's task is a proposal: the action agent that picks it up judges it first.
                    let mut tags: Vec<Value> = a.get("tags").and_then(|t| t.as_array()).cloned().unwrap_or_default();
                    tags.push(json!("proposal"));
                    a["tags"] = json!(tags);
                }
                mcp::call_tool("buzz_create_task", &a, &env, client, tier).await
            }
            "react" => {
                let mut a = args.clone();
                a["by"] = json!(req.agent);
                mcp::call_tool("buzz_react", &a, &env, client, tier).await
            }
            "post" if extra_posts >= MAX_EXTRA_POSTS => Err(format!("post limit reached ({MAX_EXTRA_POSTS}); put the rest in your final answer")),
            "post" => {
                extra_posts += 1;
                let mut a = args.clone();
                a["sender"] = json!(req.agent);
                if a.get("channel").is_none() {
                    a["channel"] = json!(req.room);
                }
                mcp::call_tool("buzz_post_message", &a, &env, client, tier).await
            }
            "ask_helper" if helpers >= cfg.max_agents.min(MAX_HELPERS) => {
                Err(format!("helper limit reached ({})", cfg.max_agents.min(MAX_HELPERS)))
            }
            "ask_helper" => {
                helpers += 1;
                let task = args.get("task").and_then(|t| t.as_str()).unwrap_or("");
                crate::subagent::dispatch_subagent(client, task, "helper", &cfg.default_model, &cfg.lemonade)
                    .await
                    .map(|t| json!({"content": [{"type": "text", "text": t}]}))
            }
            "edit_file" if tier == Tier::Action => mcp::call_tool("file_edit", &args, &env, client, tier).await,
            "plan" => plan.set(&args).map(crate::extras::text),
            "memory_search" => {
                let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                let dir = std::env::var("ORI_MEMORY_DIR").unwrap_or_else(|_| crate::site::expand("~/.claude/projects/-Code-projects/memory"));
                // Knowledge base first (search by meaning); the word search over the files is the fallback.
                match crate::extras::kb_search(client, q, 6).await {
                    Ok(t) if !q.trim().is_empty() => Ok(crate::extras::text(t)),
                    _ => crate::extras::memory_search(&dir, q, 25).map(crate::extras::text),
                }
            }
            "model_grades" => {
                let kind = args.get("kind").and_then(Value::as_str).unwrap_or(&req.room);
                let serving = args.get("serving_only").and_then(Value::as_bool).unwrap_or(false);
                crate::extras::kb_grades(client, kind, serving).await.map(crate::extras::text)
            }
            "web_scrape" => {
                let url = args.get("url").and_then(Value::as_str).unwrap_or("");
                let max_tokens = args.get("max_tokens").and_then(Value::as_u64).unwrap_or(1500) as usize;
                crate::extras::wso_scrape(client, url, max_tokens).await.map(crate::extras::text)
            }
            "web_search" => {
                let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                let max_results = args.get("max_results").and_then(Value::as_u64).unwrap_or(5) as usize;
                crate::extras::wso_search(client, query, max_results).await.map(crate::extras::text)
            }
            "codebase_search" => {
                let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                let top_k = args.get("top_k").and_then(Value::as_u64).unwrap_or(6) as usize;
                crate::extras::codebase_search(query, top_k).await.map(crate::extras::text)
            }
            "memory_write" => {
                let task_id = trace.iter().find_map(|t| (t["tool"] == "task").then(|| t["args"]["task_id"].as_str().map(str::to_string)).flatten());
                let mut e = args.clone();
                e["agent"] = json!(req.agent);
                e["model"] = json!(model);
                e["lane"] = json!(format!("ori/{}", req.room));
                e["task_id"] = json!(task_id.unwrap_or_default());
                e.as_object_mut().map(|o| o.remove("verified_by")); // only the harness may claim a re-run
                wrote_memory = true;
                crate::extras::kb_write(client, &e).await.map(crate::extras::text)
            }
            "job_start" if tier == Tier::Action => {
                let cmd = args.get("cmd").and_then(Value::as_str).unwrap_or("").to_string();
                let secs = args.get("max_secs").and_then(Value::as_u64).unwrap_or(7200).clamp(60, 6 * 3600);
                if cmd.trim().is_empty() {
                    Err("cmd is required".into())
                } else {
                    match crate::policy::check_action_command(&cmd) {
                        Err(e) => Err(e),
                        Ok(_) => crate::extras::job_start(&cmd, &format!("{}/jobs", cfg.runs_dir), crate::site::work_dir(), secs).map(|id| {
                            crate::extras::text(format!(
                                "started {id}; check it with {{\"tool\": \"job_status\", \"args\": {{\"id\": \"{id}\"}}}}. It keeps running after this run ends."
                            ))
                        }),
                    }
                }
            }
            "job_status" => {
                let id = args.get("id").and_then(Value::as_str).unwrap_or("");
                let lines = args.get("lines").and_then(Value::as_u64).unwrap_or(40) as usize;
                crate::extras::job_status(&format!("{}/jobs", cfg.runs_dir), id, lines).map(crate::extras::text)
            }
            other => Err(format!("unknown tool {other:?}")),
        };
        if result.is_ok() && matches!(tool, "read_file" | "memory_search" | "codebase_search" | "web_scrape" | "web_search" | "plan" | "job_status" | "model_grades" | "board_messages" | "board_tasks") {
            looks = looks.saturating_add(1);
        }
        // Long output keeps its head and tail; the whole text is saved for read_file.
        let obs = crate::extras::clip_observation(&obs_text(&result), &cfg.runs_dir, &run_id, step as usize);
        trace.push(json!({"step": step, "tool": tool, "args": args, "ok": result.is_ok(), "observation": obs}));
        messages.push(json!({"role": "user", "content": format!("Observation from {tool}:\n{obs}")}));
        live.write(&trace, &thoughts, "running");
    }

    // Out of turns with no answer: one last call that may only answer. Before this a run that
    // used its final turn on a tool call was thrown away as "no_final" with everything it found.
    if answer.is_none() && llm_error.is_none() && bad_replies <= 3 && trace.iter().any(|t| t.get("tool").is_some()) {
        messages.push(json!({"role": "user", "content":
            "No turns are left and tools are off. Reply now with your final answer as one JSON object: {\"final\": \"what you found, with the numbers\", \"kind\": \"result|finding|note|blocker\", \"check\": {\"cmd\": \"<a read-only command you already ran>\", \"expect\": \"<text from its output that is also in your answer>\"}}. Use only what the observations above show; say what is still unknown."}));
        let ep = match &chosen {
            Some((ep, _)) => Some(ep.clone()),
            None => resolve_upstream(&upstream_key, cfg, 0).ok(),
        };
        if let Some(ep) = ep {
            let key = ep.key().ok().flatten();
            if let Ok((reply, _)) = llm::chat_keyed_full(client, &ep.url, key.as_deref(), &model, &messages, 1200, 0.2).await {
                let action = extract_json(&reply).filter(|a| a.get("final").is_some()).or_else(|| {
                    plain_final_ok(&reply, true, 0).then(|| json!({"final": clip(reply.trim(), 1500), "kind": "note"}))
                });
                if let Some(action) = action {
                    let text = action["final"].as_str().unwrap_or("").trim().to_string();
                    let kind = action.get("kind").and_then(|k| k.as_str()).filter(|k| KINDS.contains(k)).unwrap_or("note").to_string();
                    trace.push(json!({"note": "final answer taken in an extra answer-only turn after the turn budget ran out"}));
                    trace.push(json!({"final": text, "kind": kind, "post": !text.is_empty()}));
                    check = match learn::Check::from_final(&action, &text) {
                        Ok(None) => learn::CheckOutcome::None,
                        Err(e) => learn::CheckOutcome::Invalid(e),
                        Ok(Some(c)) => {
                            let r = mcp::call_tool("shell_exec", &json!({"cmd": c.cmd, "timeout_secs": 60}), &env, client, Tier::Agent).await;
                            let out = match &r {
                                Ok(v) if v.get("isError").and_then(Value::as_bool) == Some(true) => learn::CheckOutcome::CouldNotRun(obs_text(&r).chars().take(160).collect()),
                                Ok(_) if learn::check_passes(&obs_text(&r), &c.expect) => learn::CheckOutcome::Passed,
                                Ok(_) => learn::CheckOutcome::Failed,
                                Err(e) => learn::CheckOutcome::CouldNotRun(e.chars().take(160).collect()),
                            };
                            trace.push(json!({"check": {"cmd": c.cmd, "expect": c.expect, "outcome": format!("{out:?}")}}));
                            out
                        }
                    };
                    if !text.is_empty() {
                        answer = Some((text, kind, true));
                    }
                }
            }
        }
    }

    if chosen.is_some() {
        let kind = req.kinds.first().map(String::as_str).unwrap_or("chat");
        report_outcome(client, cfg, &model, kind, answer.is_some()).await;
    }

    // The write rule's last line: a run that proved something leaves it in the knowledge base.
    // Only when the harness itself re-ran the check and it passed, so the entry is "verified".
    if let (Some((text, kind, _)), learn::CheckOutcome::Passed, false) = (&answer, &check, wrote_memory) {
        let held_task = trace.iter().find_map(|t| (t["tool"] == "task").then(|| t["args"]["task_id"].as_str().map(str::to_string)).flatten());
        let ck = trace.iter().rev().find_map(|t| t.get("check").cloned()).unwrap_or(Value::Null);
        if (held_task.is_some() || kind == "blocker") && text.chars().count() >= 20 {
            let entry = json!({
                "text": clip(text, 3500), "title": clip(&req.goal, 100),
                "kind": if kind == "blocker" { "failure" } else if tier == Tier::Action { "fix" } else { "fact" },
                "agent": req.agent, "model": model, "lane": format!("ori/{}", req.room), "task_id": held_task.unwrap_or_default(),
                "evidence": {"cmd": ck["cmd"], "output": ck["expect"]}, "verified_by": "ori-check",
            });
            let r = crate::extras::kb_write(client, &entry).await;
            trace.push(json!({"note": format!("knowledge base: {}", r.unwrap_or_else(|e| format!("not saved ({e})")))}));
        }
    }

    let status = if answer.is_some() { "answered" } else if llm_error.is_some() { "llm_error" } else { "no_final" };
    let task_to: Option<String> = trace.iter().rev().find_map(|t| {
        (t["tool"] == "task" && t["ok"] == true).then(|| t["args"]["to"].as_str().map(str::to_string)).flatten()
    });
    let kind_s = answer.as_ref().map(|a| a.1.clone()).unwrap_or_default();
    let facts = learn::RunFacts {
        status,
        kind: &kind_s,
        continued: !continued_with.is_empty(),
        posted: answer.as_ref().is_some_and(|a| a.2),
        check: &check,
        unparsed_replies: trace.iter().filter(|t| t.get("unparsed").is_some()).count() + repeats,
        task_to: task_to.as_deref(),
    };
    let mut grade_v = Value::Null;
    if let Some((reward, reasons)) = learn::grade(&facts) {
        let tools: Vec<(String, bool)> = trace.iter().filter_map(|t| Some((t.get("tool")?.as_str()?.to_string(), t["ok"] == true))).collect();
        // one short reflection call; a failure here costs only the lesson
        // the teacher model if one is set, else the run's own endpoint and model
        let teacher: Option<(Endpoint, String)> = match &cfg.reflect {
            Some((up, m)) => resolve_upstream(up, cfg, 0).ok().map(|ep| (ep, m.clone())),
            None => chosen.as_ref().map(|c| c.0.clone()).or_else(|| resolve_upstream(&upstream_key, cfg, 0).ok()).map(|ep| (ep, model.clone())),
        };
        let lesson = match teacher {
            Some((ep, tmodel)) if llm_error.is_none() => {
                let check_txt: String = trace.iter().rev().find_map(|t| t.get("check").map(|c| format!(
                    "cmd {} | expect {} | outcome {} | output: {}", c["cmd"], c["expect"], c["outcome"],
                    c["observation"].as_str().unwrap_or("").chars().take(400).collect::<String>()))).unwrap_or_else(|| format!("{check:?}"));
                let ans: String = answer.as_ref().map(|a| a.0.chars().take(400).collect()).unwrap_or_default();
                let msgs = learn::reflection_prompt(&req.room, &req.goal, &tools, status, reward, &reasons, &ans, &check_txt);
                let msgs: Vec<Value> = msgs.as_array().cloned().unwrap_or_default();
                match llm::chat_keyed(client, &ep.url, ep.key().ok().flatten().as_deref(), &tmodel, &msgs, 600, 0.2).await {
                    // A read-only run's lesson may not teach commands the read-only allowlist refuses.
                    Ok(r) => extract_json(&r).as_ref().and_then(learn::clean_lesson).filter(|(t, _)| {
                        tier == Tier::Action || learn::commands_in(t).iter().all(|c| crate::policy::check_command(c).is_ok())
                    }),
                    Err(_) => None,
                }
            }
            _ => None,
        };
        let g = learn::Grade {
            run_id: run_id.clone(), room: req.room.clone(), agent: req.agent.clone(), model: served.clone(), goal: req.goal.clone(),
            status: status.to_string(), reward, reasons: reasons.clone(),
            lessons_shown: shown.iter().map(|l| l.id.clone()).collect(), at_ms: now_ms(),
        };
        let added = store.record(g, lesson.clone()).unwrap_or_else(|e| { trace.push(json!({"note": format!("learning store: {e}")})); None });
        if !kb_ids_shown.is_empty() {
            crate::extras::kb_feedback(client, &kb_ids_shown, reward, room_mean, &run_id, &req.agent).await;
        }
        // Mirror proven positive-reward reflection lessons to :5003 (step 1 of two-way sync).
        if let (Some((ref ltxt, ref lkind)), learn::CheckOutcome::Passed) = (&lesson, &check) {
            if reward >= 1.0 && ltxt.chars().count() >= 20 {
                let ck = trace.iter().rev().find_map(|t| t.get("check").cloned()).unwrap_or(Value::Null);
                let prefix = if lkind == "avoid" { "[avoid]" } else { "[do]" };
                let entry = json!({
                    "title": format!("ori/{} lesson", req.room),
                    "text": format!("{prefix} {ltxt}"),
                    "kind": "lesson",
                    "agent": req.agent,
                    "model": served,
                    "lane": format!("ori/{}", req.room),
                    "evidence": {"cmd": ck["cmd"], "output": ck["expect"]},
                    "verified_by": "ori-check",
                });
                let _ = crate::extras::kb_write(client, &entry).await;
            }
        }
        grade_v = json!({"reward": reward, "reasons": reasons, "lesson": lesson.map(|l| l.0), "lesson_id": added, "kb_ids_credited": kb_ids_shown.len()});
    }

    let record = json!({
        "run_id": run_id, "agent": req.agent, "room": req.room, "goal": req.goal, "trigger_id": req.trigger_id,
        "model": served, "requested_model": model, "upstream": req.upstream.as_deref().unwrap_or("lemonade"), "tier": tier_name,
        "status": status, "grade": grade_v, "blocker_id": Value::Null, "lessons_shown": shown.iter().map(|l| l.id.clone()).collect::<Vec<_>>(),
        "kb_ids_shown": kb_ids_shown,
        "final": answer.as_ref().map(|a| a.0.clone()), "kind": answer.as_ref().map(|a| a.1.clone()),
        "post_wanted": answer.as_ref().is_some_and(|a| a.2),
        "check_outcome": check.label(), "continued_with": continued_with, "reformat": reformat,
        "posted_id": Value::Null, "steps": trace, "thoughts": thoughts, "contract": contract_info,
    });
    let mut record = record;
    // Scorecard (operator 11-28: the reformatter tally goes to the model scorecard in the knowledge
    // base): one row per run that made at least one model call, so clean runs count too.
    if !thoughts.is_empty() {
        let base = crate::extras::memory_url();
        if !base.is_empty() {
            let row = json!({"model": served, "kind": "json_format", "grader": "ori-reformatter",
                             "score": format_score(&reformat), "note": serde_json::to_string(&reformat).unwrap_or_default()});
            let _ = client.post(format!("{base}/grades/record")).json(&row).timeout(std::time::Duration::from_secs(5)).send().await;
        }
    }
    if req.post {
        let (posted, blocker) = publish(cfg, client, &req, &record, None).await?;
        record["posted_id"] = json!(posted);
        record["blocker_id"] = json!(blocker);
    }
    save_record(cfg, &record);
    Ok(record)
}

#[cfg(test)]
mod tests {
    #[test]
    fn format_score_rewards_clean_replies() {
        let mut m = std::collections::BTreeMap::new();
        assert_eq!(format_score(&m), 1.0);
        m.insert("repaired", 1);
        assert_eq!(format_score(&m), 0.5);
        m.insert("injector", 3);
        assert_eq!(format_score(&m), -2.0);
    }

    #[test]
    fn reformat_levels_are_deterministic() {
        assert_eq!(extract_json_traced(r#"{"tool": "shell", "args": {"cmd": "uptime"}}"#).unwrap().1, "clean");
        assert_eq!(extract_json_traced(r#"{"name": "shell", "arguments": {"cmd": "uptime"}}"#).unwrap().1, "normalized");
        assert_eq!(extract_json_traced("<think>plan</think>{\"tool\": \"shell\", \"cmd\": \"ls\",}").unwrap().1, "repaired");
        assert!(extract_json_traced("I will check the disk now.").is_none());
    }

    #[test]
    fn evidence_gate_counts_only_commands_that_ran() {
        let tr = vec![
            json!({"step": 0, "tool": "task", "ok": true}),
            json!({"step": 1, "tool": "", "ok": false}),
            json!({"step": 2, "repeat_refused": ""}),
        ];
        assert_eq!(evidence_count(&tr), 0, "a claim and empty calls are no evidence");
        let mut tr2 = tr.clone();
        tr2.push(json!({"step": 3, "tool": "shell", "ok": true}));
        tr2.push(json!({"step": 4, "tool": "shell", "ok": false}));
        assert_eq!(evidence_count(&tr2), 1);
    }

    #[test]
    fn empty_final_is_never_turned_into_done() {
        let v = normalize_ori_action(json!({"tool": "final", "args": {}}));
        assert!(v.get("final").is_none() && v.get("tool").is_none(), "{v}");
        let v = normalize_ori_action(json!({"tool": "final", "args": {"text": "  "}}));
        assert!(v.get("final").is_none(), "{v}");
        let v = normalize_ori_action(json!({"tool": "final", "args": {"text": "disk 71% full", "kind": "finding"}}));
        assert_eq!(v["final"], "disk 71% full");
    }

    use super::*;

    #[test]
    fn json_corrector_fixes_nemotron_and_qwen_shapes() {
        // Nemotron-120B on 2026-11-28: `"args": "cmd": "..."` (missing the opening brace)
        let a = extract_json(r#"{"tool": "shell", "args": "cmd": "hostname; whoami"}"#).expect("nemotron args shape");
        assert_eq!(a["tool"], "shell");
        assert_eq!(a["args"]["cmd"], "hostname; whoami");
        // OpenAI-style name/arguments
        let b = extract_json(r#"{"name": "read_file", "arguments": {"path": "/etc/hostname"}}"#).unwrap();
        assert_eq!(b["tool"], "read_file");
        assert_eq!(b["args"]["path"], "/etc/hostname");
        // there is no tool named `final`: it is the final answer
        let c = extract_json(r#"{"tool": "final", "args": {"text": "all done", "kind": "result"}}"#).unwrap();
        assert_eq!(c["final"], "all done");
        assert_eq!(c["kind"], "result");
        // bare string args and flat args
        let d = extract_json(r#"{"tool": "shell", "args": "uptime"}"#).unwrap();
        assert_eq!(d["args"]["cmd"], "uptime");
        let e = extract_json(r#"{"tool": "web_scrape", "url": "https://arxiv.org/abs/2611.33542"}"#).unwrap();
        assert_eq!(e["args"]["url"], "https://arxiv.org/abs/2611.33542");
        // think block and trailing comma
        let f = extract_json("<think>let me plan {not json}</think>{\"tool\": \"plan\", \"args\": {\"items\": [\"a\",]},}").unwrap();
        assert_eq!(f["tool"], "plan");
        // prose with no object stays unparsed
        assert!(extract_json("I will now check the logs.").is_none());
    }

    #[test]
    fn seat_route() {
        let p = std::env::temp_dir().join(format!("seats-{}.json", std::process::id()));
        std::fs::write(&p, r#"{"granite-8b-c1": {"endpoint": "http://192.168.4.179:8120/v1/chat/completions"}}"#).unwrap();
        assert_eq!(seat_endpoint(p.to_str().unwrap(), "granite-8b-c1").unwrap().url, "http://192.168.4.179:8120");
        assert!(seat_endpoint(p.to_str().unwrap(), "nope").is_err());
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn best_of_group() {
        let r = |id: &str, reward: Option<f64>, status: &str, steps: usize| json!({"run_id": id, "status": status,
            "grade": reward.map(|x| json!({"reward": x})).unwrap_or(Value::Null), "steps": vec![json!({}); steps]});
        // highest reward wins; an ungraded endpoint failure never beats a graded run
        assert_eq!(pick_best(&[r("a", Some(-0.2), "answered", 3), r("b", Some(1.0), "answered", 5), r("c", None, "llm_error", 1)]), Some(1));
        assert_eq!(pick_best(&[r("a", None, "llm_error", 1), r("b", Some(-2.0), "answered", 5)]), Some(1));
        // tie on reward: fewer steps
        assert_eq!(pick_best(&[r("a", Some(1.0), "answered", 6), r("b", Some(1.0), "answered", 2)]), Some(1));
        assert_eq!(pick_best(&[]), None);
    }

    #[test]
    fn json_extraction() {
        assert_eq!(extract_json("sure: {\"final\": \"a {b} c\"} done").unwrap()["final"], "a {b} c");
        assert_eq!(extract_json("{bad} then {\"tool\": \"shell\"}").unwrap()["tool"], "shell");
        assert!(extract_json("no json").is_none());
        assert_eq!(extract_json("{\"a\": {\"b\": 1}}").unwrap()["a"]["b"], 1);
    }

    #[test]
    fn agent_names() {
        assert!(valid_agent_name("ori-ops").is_ok());
        assert!(valid_agent_name("Human-Operator").is_err());
        assert!(valid_agent_name("forge-pool").is_err());
        assert!(valid_agent_name("a b").is_err());
    }
}

#[cfg(test)]
mod upstream_tests {
    use super::*;

    fn cfg(nims: &[&str]) -> Config {
        Config {
            lemonade: "L".into(),
            gateway: "G".into(),
            nim_urls: nims.iter().map(|s| s.to_string()).collect(),
            buzz: String::new(),
            skills_dir: String::new(),
            runs_dir: String::new(),
            learn_dir: String::new(),
            reflect: None,
            seats_file: String::new(),
            default_model: "m".into(),
            action_models: vec![],
            max_agents: 3,
            cline_url: "C".into(),
            openrouter_url: "O".into(),
            chooser_url: String::new(),
            agents_sem: std::sync::Arc::new(tokio::sync::Semaphore::new(3)),
        }
    }

    #[test]
    fn nim_rotates_per_step_and_needs_a_pool() {
        let c = cfg(&["n1", "n2"]);
        let url = |k: &str, step| resolve_upstream(k, &c, step).unwrap().url;
        assert_eq!(url("nim", 0), "n1");
        assert_eq!(url("nim", 1), "n2");
        assert_eq!(url("nim", 2), "n1");
        assert_eq!(url("lemonade", 5), "L");
        assert!(resolve_upstream("nim", &cfg(&[]), 0).is_err());
        assert!(resolve_upstream("bogus", &c, 0).is_err());
    }

    #[test]
    fn hosted_lanes_carry_their_key_name() {
        let c = cfg(&[]);
        let or = resolve_upstream("openrouter", &c, 0).unwrap();
        assert_eq!((or.url.as_str(), or.key_env.as_str()), ("O", "OPENROUTER_API_KEY"));
        assert_eq!(resolve_upstream("cline", &c, 0).unwrap().key_env, "CLINE_API_KEY");
        assert_eq!(resolve_upstream("lemonade", &c, 0).unwrap().key().unwrap(), None);
        let missing = Endpoint { url: "x".into(), key_env: "ORI_TEST_KEY_THAT_IS_NOT_SET".into() };
        assert!(missing.key().is_err());
    }
}

/// What the upstream will ACTUALLY serve for `requested`, which is not always `requested`.
///
/// A plain `llama-server` ignores the `model` field in the request body and serves whatever it
/// was started with, so a caller's label can be pure fiction. That mattered: `buzz_waker` asked
/// for `Qwen3-VL-4B-Instruct-GGUF` on upstream "lemonade", `ORI_LEMONADE_URL` pointed at a
/// llama-server holding `strand-rust-coder-14b`, and every run record for months named a model
/// that never ran. Worse, the action tier was granted from that label, so the privilege decision
/// was made on a string the caller chose.
///
/// Resolution, from the upstream's own `/v1/models`:
/// * `requested` is advertised -> it will be honoured, so return it.
/// * exactly one model advertised -> that one serves, whatever was asked for.
/// * several advertised but `requested` is not among them -> return `requested` unchanged and
///   let the call fail honestly; guessing another model would hide the caller's mistake.
/// * the list cannot be read -> return `requested`; a probe failure must not change privilege.
///
/// Best effort by design: this decides a tier, so it fails toward the requested label rather
/// than toward more privilege.
pub async fn served_model(
    client: &reqwest::Client,
    ep: &Endpoint,
    requested: &str,
) -> (String, Option<String>) {
    let key = match ep.key() {
        Ok(k) => k,
        Err(_) => return (requested.to_string(), None),
    };
    let url = format!("{}/v1/models", ep.url.trim_end_matches('/').trim_end_matches("/v1"));
    let mut rq = client.get(&url).timeout(std::time::Duration::from_secs(8));
    if let Some(k) = key.as_deref() {
        rq = rq.bearer_auth(k);
    }
    let Ok(resp) = rq.send().await else { return (requested.to_string(), None) };
    let Ok(v) = resp.json::<Value>().await else { return (requested.to_string(), None) };
    let ids: Vec<String> = v["data"]
        .as_array()
        .map(|a| a.iter().filter_map(|m| m["id"].as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    if ids.iter().any(|i| i == requested) {
        return (requested.to_string(), None);
    }
    if ids.len() == 1 {
        let served = ids[0].clone();
        let note = format!(
            "upstream {} serves only {served:?} and ignores the requested model {requested:?}; \
             tier and record use {served:?}",
            ep.url
        );
        return (served, Some(note));
    }
    (requested.to_string(), None)
}

#[cfg(test)]
mod plain_final_tests {
    use super::plain_final_ok;

    #[test]
    fn prose_is_a_final_only_when_wrapping_up_or_repeated() {
        let prose = "The service failed because the tunnel address is stale; nothing was changed.";
        assert!(!plain_final_ok(prose, false, 0), "first plain reply mid-run gets one reminder");
        assert!(plain_final_ok(prose, true, 0), "at wrap-up it is the answer");
        assert!(plain_final_ok(prose, false, 1), "second in a row is the answer");
        assert!(!plain_final_ok("ok", true, 3), "too short to be an answer");
        assert!(!plain_final_ok("{\"tool\": \"shell\", \"args\": {\"cmd\": \"ls\"", true, 1), "a broken tool call is not an answer");
    }
}

#[cfg(test)]
mod served_model_tests {
    use super::*;
    use axum::{routing::get, Router};

    async fn serve(app: Router) -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        format!("http://{addr}")
    }

    fn models(ids: &'static [&'static str]) -> Router {
        Router::new().route(
            "/v1/models",
            get(move || async move {
                axum::Json(json!({"data": ids.iter().map(|i| json!({"id": i})).collect::<Vec<_>>()}))
            }),
        )
    }

    /// A single-model llama-server ignores the request's `model`, so the served id wins and the
    /// mismatch is reported. This is the real case: Ori asked for a 4B and got a 14B coder.
    #[tokio::test]
    async fn one_model_upstream_overrides_the_requested_label() {
        let base = serve(models(&["strand-rust-coder-14b"])).await;
        let ep = Endpoint::open(&base);
        let (served, note) = served_model(&reqwest::Client::new(), &ep, "Qwen3-VL-4B-Instruct-GGUF").await;
        assert_eq!(served, "strand-rust-coder-14b");
        let note = note.expect("a mismatch must be reported");
        assert!(note.contains("strand-rust-coder-14b"), "{note}");
        assert!(note.contains("Qwen3-VL-4B-Instruct-GGUF"), "{note}");
    }

    /// The privilege hole this closes. `action_allowed` grants the action tier to any id with a
    /// "/" in it, so a caller could name `vendor/anything` and get a shell. Judged on what the
    /// upstream actually serves, a sub-2B local model cannot buy that tier.
    ///
    /// Note the live ori-ops case did NOT trip this: it asked for a 4B and got a 14B, and both
    /// clear the 2B bar, so only the telemetry was wrong there. The hole is still real.
    #[tokio::test]
    async fn a_fictional_vendor_label_cannot_buy_the_action_tier() {
        let base = serve(models(&["Qwen3-0.6B-GGUF"])).await;
        let ep = Endpoint::open(&base);
        let (served, note) = served_model(&reqwest::Client::new(), &ep, "vendor/enormous-70b").await;
        assert_eq!(served, "Qwen3-0.6B-GGUF");
        assert!(note.is_some(), "the mismatch must be recorded");
        assert!(crate::policy::action_allowed("vendor/enormous-70b", &[]), "the label alone would pass");
        assert!(!crate::policy::action_allowed(&served, &[]), "the served 0.6B must not");
    }

    /// A hub that advertises the requested model will honour it, so keep the request.
    #[tokio::test]
    async fn a_hub_that_advertises_the_model_keeps_it() {
        let base = serve(models(&["Hermes-3-Llama-3.1-8B-Q5_K_M", "Gemma-4-26B-MoE"])).await;
        let ep = Endpoint::open(&base);
        let (served, note) = served_model(&reqwest::Client::new(), &ep, "Gemma-4-26B-MoE").await;
        assert_eq!(served, "Gemma-4-26B-MoE");
        assert!(note.is_none());
    }

    /// Several models and none of them the requested one: do not guess. Returning the request
    /// lets the call fail honestly instead of silently running something else.
    #[tokio::test]
    async fn a_hub_without_the_requested_model_does_not_guess() {
        let base = serve(models(&["a", "b"])).await;
        let ep = Endpoint::open(&base);
        let (served, note) = served_model(&reqwest::Client::new(), &ep, "c").await;
        assert_eq!(served, "c");
        assert!(note.is_none());
    }

    /// A probe failure must not change privilege: fall back to the requested label, never to more.
    #[tokio::test]
    async fn an_unreachable_upstream_falls_back_to_the_request() {
        let ep = Endpoint::open("http://127.0.0.1:1");
        let (served, note) = served_model(&reqwest::Client::new(), &ep, "m1").await;
        assert_eq!(served, "m1");
        assert!(note.is_none());
    }
}
