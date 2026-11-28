//! Agent aids modelled on what makes a coding-agent harness work (2026-11-28):
//! - long tool output keeps its head AND tail (errors sit at the end) and is saved whole, so the
//!   agent can page it with read_file offset/limit instead of losing it;
//! - a plan the agent keeps and is reminded of, so long jobs do not drift;
//! - search of the fleet memory notes (rules, layouts, past fixes) before acting;
//! - background jobs for commands longer than one shell call;
//! - live warp seats as fallback/auto models, so a run does not care which models are loaded.

use serde_json::{json, Value};
use std::time::Duration;

pub const OBS_HEAD: usize = 1800;
pub const OBS_TAIL: usize = 1200;
const MAX_RUNNING_JOBS: usize = 3;

pub fn text(s: impl Into<String>) -> Value {
    json!({"content": [{"type": "text", "text": s.into()}]})
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

/// Clip a tool observation to head + tail. When cut, the full text is written under
/// `<save_dir>/outputs/` and the clipped text names the file so the agent can read the rest.
pub fn clip_observation(full: &str, save_dir: &str, run_id: &str, step: usize) -> String {
    let n = full.chars().count();
    if n <= OBS_HEAD + OBS_TAIL {
        return full.to_string();
    }
    let head: String = full.chars().take(OBS_HEAD).collect();
    let tail: String = full.chars().skip(n - OBS_TAIL).collect();
    let cut = n - OBS_HEAD - OBS_TAIL;
    let saved = (!save_dir.is_empty())
        .then(|| {
            let dir = format!("{}/outputs", save_dir.trim_end_matches('/'));
            std::fs::create_dir_all(&dir).ok()?;
            let p = format!("{dir}/{run_id}-step{step}.txt");
            std::fs::write(&p, full).ok().map(|_| p)
        })
        .flatten();
    match saved {
        Some(p) => format!(
            "{head}\n…({cut} characters cut here; the full output is saved: {{\"tool\": \"read_file\", \"args\": {{\"path\": \"{p}\", \"offset\": 1, \"limit\": 80}}}})…\n{tail}"
        ),
        None => format!("{head}\n…({cut} characters cut here)…\n{tail}"),
    }
}

/// The agent's own checklist for the run.
#[derive(Default, Debug)]
pub struct Plan {
    items: Vec<(String, bool)>,
}

impl Plan {
    /// `{"items": [{"step": "…", "done": false}, "plain string", …]}` replaces the plan.
    pub fn set(&mut self, args: &Value) -> Result<String, String> {
        let arr = args.get("items").and_then(Value::as_array).ok_or("plan needs {\"items\": [{\"step\": \"…\", \"done\": false}, …]}")?;
        let mut items = Vec::new();
        for it in arr.iter().take(12) {
            let (s, done) = match it {
                Value::String(s) => (s.clone(), false),
                v => (v.get("step").and_then(Value::as_str).unwrap_or("").to_string(), v.get("done").and_then(Value::as_bool).unwrap_or(false)),
            };
            let s: String = s.trim().chars().take(160).collect();
            if !s.is_empty() {
                items.push((s, done));
            }
        }
        if items.is_empty() {
            return Err("the plan has no steps".into());
        }
        self.items = items;
        Ok(format!("Plan saved.\n{}", self.render().unwrap_or_default()))
    }

    pub fn render(&self) -> Option<String> {
        if self.items.is_empty() {
            return None;
        }
        let lines: Vec<String> = self.items.iter().map(|(s, d)| format!("[{}] {s}", if *d { "x" } else { " " })).collect();
        Some(format!("Your plan:\n{}", lines.join("\n")))
    }
}

/// Lines of the fleet memory notes (`dir/*.md`) ranked by how many words of `query` they (or
/// their file name) contain, case-insensitive; lines matching fewer than half the words are left
/// out. Returned as `file:line: text`. An empty query returns the head of MEMORY.md.
pub fn memory_search(dir: &str, query: &str, max: usize) -> Result<String, String> {
    let dir = dir.trim_end_matches('/');
    let words: Vec<String> = query.split_whitespace().map(|w| w.to_lowercase()).filter(|w| w.len() > 1).collect();
    if words.is_empty() {
        let idx = std::fs::read_to_string(format!("{dir}/MEMORY.md")).map_err(|e| format!("memory index {dir}/MEMORY.md: {e}"))?;
        return Ok(idx.lines().take(60).collect::<Vec<_>>().join("\n"));
    }
    let need = words.len().div_ceil(2).max(1);
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("memory dir {dir}: {e}"))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("md"))
        .collect();
    files.sort();
    let mut hits: Vec<(usize, String)> = Vec::new();
    for p in &files {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
        let Ok(t) = std::fs::read_to_string(p) else { continue };
        let name_l = name.to_lowercase();
        for (i, line) in t.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let l = line.to_lowercase();
            let score = words.iter().filter(|w| l.contains(w.as_str()) || name_l.contains(w.as_str())).count();
            if score >= need {
                hits.push((score, format!("{name}:{}: {}", i + 1, line.trim().chars().take(220).collect::<String>())));
            }
        }
    }
    if hits.is_empty() {
        return Ok(format!("no line in {dir} contains at least {need} of {words:?}; try other words"));
    }
    hits.sort_by(|a, b| b.0.cmp(&a.0)); // stable: file order within a score
    let out: Vec<String> = hits.into_iter().take(max).map(|(_, h)| h).collect();
    Ok(format!("{}\n(read a whole note: read_file {dir}/<file>)", out.join("\n")))
}

/// Base URL of the fleet knowledge base (nautivecs memory); empty ORI_MEMORY_URL turns it off.
pub fn memory_url() -> String {
    std::env::var("ORI_MEMORY_URL").unwrap_or_else(|_| "http://127.0.0.1:5003".into()).trim_end_matches('/').to_string()
}

/// Search the knowledge base by meaning. Err when the service is off or unreachable, so the
/// caller can fall back to the word search over the note files.
pub async fn kb_search(client: &reqwest::Client, query: &str, top_k: usize) -> Result<String, String> {
    let base = memory_url();
    if base.is_empty() {
        return Err("knowledge base off".into());
    }
    let v: Value = client.post(format!("{base}/memory/search")).timeout(Duration::from_secs(20))
        .json(&json!({"query": query, "top_k": top_k})).send().await.map_err(|e| e.to_string())?
        .json().await.map_err(|e| e.to_string())?;
    let rs = v["results"].as_array().cloned().unwrap_or_default();
    if rs.is_empty() {
        return Err(v["error"].as_str().unwrap_or("no results").to_string());
    }
    let lines: Vec<String> = rs.iter().map(|r| {
        let who = r["agent"].as_str().filter(|a| !a.is_empty()).map(|a| format!(" by {a}")).unwrap_or_default();
        format!("[{} {} {}{who}, {}] {}", r["score"], r["kind"].as_str().unwrap_or("?"), r["status"].as_str().unwrap_or("?"),
            r["source"].as_str().unwrap_or("?"), r["content"].as_str().unwrap_or("").chars().take(500).collect::<String>())
    }).collect();
    Ok(format!("{}\n(trust: verified > evidenced > unverified; \"note\" = a curated fleet note. Read a whole note: read_file <notes dir>/<file>)", lines.join("\n---\n")))
}

/// Goal-conditioned recall from `:5003` (`fleet_memory`) at the start of an Ori run, with one
/// exploration slot (`explore: true`). Returns `(prompt_block, shown_entry_uuids)`.
pub async fn kb_run_context(client: &reqwest::Client, room: &str, goal: &str, top_k: usize) -> Option<(String, Vec<String>)> {
    let base = memory_url();
    if base.is_empty() || goal.trim().is_empty() {
        return None;
    }
    let query = format!("{room}: {}", goal.chars().take(280).collect::<String>());
    let v: Value = client
        .post(format!("{base}/memory/search"))
        .timeout(Duration::from_secs(6))
        .json(&json!({"query": query, "top_k": top_k, "explore": true}))
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()?;
    let rs = v["results"].as_array()?;
    if rs.is_empty() {
        return None;
    }
    let mut ids = Vec::new();
    let mut lines = Vec::new();
    for r in rs.iter().take(top_k) {
        if let Some(id) = r["id"].as_str().filter(|s| !s.is_empty()) {
            ids.push(id.to_string());
        }
        let kind = r["kind"].as_str().unwrap_or("note");
        let status = r["status"].as_str().unwrap_or("note");
        let exp = if r["exploring"] == true { ", exploring" } else { "" };
        let snippet: String = r["content"].as_str().unwrap_or("").chars().take(320).collect();
        lines.push(format!("- [{kind}/{status}{exp}] {}", snippet.replace('\n', " ")));
    }
    let block = format!(
        "Relevant fleet knowledge base entries (`fleet_memory` :5003):\n{}\n",
        lines.join("\n")
    );
    Some((block, ids))
}

/// Report a graded run's reward back to `:5003/memory/feedback` for every entry shown at run start.
pub async fn kb_feedback(
    client: &reqwest::Client,
    ids: &[String],
    reward: f64,
    prior_mean: f64,
    run_id: &str,
    agent: &str,
) {
    let base = memory_url();
    if base.is_empty() || ids.is_empty() || run_id.trim().is_empty() {
        return;
    }
    let _ = client
        .post(format!("{base}/memory/feedback"))
        .timeout(Duration::from_secs(6))
        .json(&json!({
            "ids": ids,
            "reward": reward,
            "prior_mean": prior_mean,
            "run_id": run_id,
            "agent": agent,
        }))
        .send()
        .await;
}

/// Write one knowledge-base entry. The service applies the write rule; its answer (or refusal
/// reason) is returned as text for the agent.
pub async fn kb_write(client: &reqwest::Client, entry: &Value) -> Result<String, String> {
    let base = memory_url();
    if base.is_empty() {
        return Err("knowledge base off".into());
    }
    let v: Value = client.post(format!("{base}/memory/write")).timeout(Duration::from_secs(30))
        .json(entry).send().await.map_err(|e| format!("knowledge base unreachable: {e}"))?
        .json().await.map_err(|e| e.to_string())?;
    if v["status"] == "ok" {
        let notes = v["notes"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("; ")).unwrap_or_default();
        Ok(format!("saved ({}, trust {}, seen {}){}", v["action"].as_str().unwrap_or("?"), v["trust"].as_str().unwrap_or("?"), v["seen"],
            if notes.is_empty() { String::new() } else { format!(". {notes}") }))
    } else {
        Err(v["error"].as_str().unwrap_or("refused").to_string())
    }
}

/// Model grades for a kind of job (an Ori room or a forge task class), best first, as text.
pub async fn kb_grades(client: &reqwest::Client, kind: &str, serving_only: bool) -> Result<String, String> {
    let v = kb_grades_raw(client, kind, serving_only).await?;
    let rows = v["best"].as_array().cloned().unwrap_or_default();
    if rows.is_empty() {
        return Ok(format!("no grades yet for kind {kind:?}; GET {}/grades/kinds lists the kinds that have grades", memory_url()));
    }
    let lines: Vec<String> = rows.iter().map(|r| format!("{} ({}): mean {} over {} runs{}", r["model"].as_str().unwrap_or("?"), r["source"].as_str().unwrap_or("?"),
        r["mean"], r["runs"], if r["serving_now"] == true { ", serving now" } else { "" })).collect();
    Ok(format!("Best models for {kind:?}, best first (sources use different scales; compare within a source):\n{}", lines.join("\n")))
}

pub async fn kb_grades_raw(client: &reqwest::Client, kind: &str, serving_only: bool) -> Result<Value, String> {
    let base = memory_url();
    if base.is_empty() {
        return Err("knowledge base off".into());
    }
    client.get(format!("{base}/grades/best")).query(&[("kind", kind), ("n", "8"), ("serving", if serving_only { "1" } else { "0" })])
        .timeout(Duration::from_secs(10)).send().await.map_err(|e| e.to_string())?
        .json().await.map_err(|e| e.to_string())
}

/// Order live seats so the best-graded model for `kind` comes first; ungraded seats keep their
/// order after the graded ones. Pure.
pub fn order_by_grades(mut seats: Vec<Seat>, graded_best_first: &[String]) -> Vec<Seat> {
    let pos = |m: &str| graded_best_first.iter().position(|g| g.eq_ignore_ascii_case(m)).unwrap_or(usize::MAX);
    seats.sort_by_key(|s| pos(&s.2)); // stable
    seats
}

fn job_paths(jobs_dir: &str, id: &str) -> (String, String) {
    (format!("{jobs_dir}/{id}.json"), format!("{jobs_dir}/{id}.log"))
}

fn valid_job_id(id: &str) -> bool {
    id.starts_with("job-") && id.len() < 40 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

/// Start `cmd` (already policy-checked by the caller) in the background under the action
/// sandbox; output goes to `<jobs_dir>/<id>.log`. Returns the job id.
pub fn job_start(cmd: &str, jobs_dir: &str, cwd: &str, max_secs: u64) -> Result<String, String> {
    std::fs::create_dir_all(jobs_dir).map_err(|e| format!("jobs dir {jobs_dir}: {e}"))?;
    let running = std::fs::read_dir(jobs_dir)
        .map(|d| {
            d.filter_map(|e| e.ok())
                .filter_map(|e| std::fs::read_to_string(e.path()).ok())
                .filter_map(|t| serde_json::from_str::<Value>(&t).ok())
                .filter(|v| v["state"] == "running")
                .count()
        })
        .unwrap_or(0);
    if running >= MAX_RUNNING_JOBS {
        return Err(format!("{running} background jobs already running (limit {MAX_RUNNING_JOBS}); check them with job_status first"));
    }
    let id = format!("job-{}-{}", now_ms(), &uuid::Uuid::new_v4().simple().to_string()[..6]);
    let (status_p, log_p) = job_paths(jobs_dir, &id);
    let started = now_ms();
    let st = json!({"id": id, "cmd": cmd, "state": "running", "started_ms": started, "max_secs": max_secs});
    std::fs::write(&status_p, st.to_string()).map_err(|e| format!("job status: {e}"))?;
    let wrapped = format!("( {cmd} ) > {log_p} 2>&1");
    let (cmd_s, cwd_s, id_s) = (cmd.to_string(), cwd.to_string(), id.clone());
    std::thread::spawn(move || {
        let r = crate::policy::run_action(&wrapped, &cwd_s, Duration::from_secs(max_secs));
        let (state, code, err) = match r {
            Ok((_, code)) => ("finished", code, String::new()),
            Err(e) => ("failed", -1, e),
        };
        let fin = json!({"id": id_s, "cmd": cmd_s, "state": state, "exit_code": code, "error": err,
                         "started_ms": started, "finished_ms": now_ms(), "max_secs": max_secs});
        let _ = std::fs::write(&status_p, fin.to_string());
    });
    Ok(id)
}

/// State, exit code and the last lines of a background job's output.
pub fn job_status(jobs_dir: &str, id: &str, lines: usize) -> Result<String, String> {
    if !valid_job_id(id) {
        return Err(format!("{id:?} is not a job id (job-…)"));
    }
    let (status_p, log_p) = job_paths(jobs_dir, id);
    let st: Value = std::fs::read_to_string(&status_p)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("no job {id}"))?;
    let log = std::fs::read_to_string(&log_p).unwrap_or_default();
    let all: Vec<&str> = log.lines().collect();
    let tail = all[all.len().saturating_sub(lines.clamp(1, 200))..].join("\n");
    let secs = (st["finished_ms"].as_u64().unwrap_or_else(now_ms) - st["started_ms"].as_u64().unwrap_or(0)) / 1000;
    Ok(format!(
        "job {id}: {} after {secs} s{}\ncmd: {}\nlog {log_p} ({} lines), last lines:\n{tail}",
        st["state"].as_str().unwrap_or("?"),
        st["exit_code"].as_i64().map(|c| format!(", exit code {c}")).unwrap_or_default(),
        st["cmd"].as_str().unwrap_or(""),
        all.len()
    ))
}

/// At startup: jobs a previous Ori process was watching can no longer report; mark them.
pub fn sweep_jobs(jobs_dir: &str) -> usize {
    let mut n = 0;
    for e in std::fs::read_dir(jobs_dir).into_iter().flatten().filter_map(|e| e.ok()) {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("json") {
            continue;
        }
        let Some(mut v) = std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else { continue };
        if v["state"] == "running" {
            v["state"] = json!("unknown: Ori restarted while it ran; read the log");
            let _ = std::fs::write(&p, v.to_string());
            n += 1;
        }
    }
    n
}

/// A live warp seat: (seat name, OpenAI base URL, model id, context window).
pub type Seat = (String, String, String, u64);

/// Seats from the warp seat list whose health URL answers 2xx within 3 s, largest model first
/// (size read from the model name), then largest context.
pub async fn live_seats(client: &reqwest::Client, seats_file: &str) -> Vec<Seat> {
    let Some(v) = std::fs::read_to_string(seats_file).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else {
        return Vec::new();
    };
    let Some(map) = v.as_object() else { return Vec::new() };
    let mut out = Vec::new();
    for (name, s) in map {
        let (Some(ep), Some(health), Some(model)) = (s["endpoint"].as_str(), s["health"].as_str(), s["model_id"].as_str()) else { continue };
        let ok = client.get(health).timeout(Duration::from_secs(3)).send().await.map(|r| r.status().is_success()).unwrap_or(false);
        if ok {
            let base = ep.trim_end_matches('/').trim_end_matches("/chat/completions").trim_end_matches("/v1").to_string();
            out.push((name.clone(), base, model.to_string(), s["context_window"].as_u64().unwrap_or(0)));
        }
    }
    order_by_size(out)
}

/// Largest model first (parameter count in the name, e.g. "35b"), then largest context. Without
/// grades this is the best guess at "most capable": on 2026-11-28 context-first picked a small
/// model that returned nothing and then a 0.6B. Pure.
pub fn order_by_size(mut seats: Vec<Seat>) -> Vec<Seat> {
    let size = |m: &str| crate::policy::params_b(m).unwrap_or(0.0);
    seats.sort_by(|a, b| size(&b.2).partial_cmp(&size(&a.2)).unwrap_or(std::cmp::Ordering::Equal).then(b.3.cmp(&a.3)));
    seats
}

/// Skill text: `dirs` is a ':'-separated list searched in order; the first SKILL.md found wins.
pub fn find_skill(dirs: &str, name: &str) -> Option<String> {
    dirs.split(':').filter(|d| !d.is_empty()).find_map(|d| std::fs::read_to_string(format!("{}/{name}/SKILL.md", d.trim_end_matches('/'))).ok())
}

/// Base URL of the CESARops WSO (Web Search Oracle + arXiv/DOI/HTML scraper) service.
pub fn wso_url() -> String {
    std::env::var("ORI_WSO_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:5010".into())
        .trim_end_matches('/')
        .to_string()
}

/// Scrape a URL (arXiv abs/pdf, DOI via OpenAlex/Crossref, or general HTML) via WSO `:5010/scrape`.
pub async fn wso_scrape(client: &reqwest::Client, url: &str, max_tokens: usize) -> Result<String, String> {
    let u = url.trim();
    if u.is_empty() {
        return Err("url is required".into());
    }
    let base = wso_url();
    let v: Value = client
        .post(format!("{base}/scrape"))
        .timeout(Duration::from_secs(25))
        .json(&json!({"url": u, "max_tokens": max_tokens.clamp(200, 6000)}))
        .send()
        .await
        .map_err(|e| format!("WSO scrape unreachable at {base}: {e}"))?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    if v["status"] == "ok" {
        Ok(format!(
            "[WSO scrape: {} (~{} tokens)]\n{}",
            v["url"].as_str().unwrap_or(u),
            v["tokens_est"].as_u64().unwrap_or(0),
            v["content"].as_str().unwrap_or("")
        ))
    } else {
        Err(v["error"].as_str().unwrap_or("scrape failed").to_string())
    }
}

/// Search the web and academic papers (SearXNG / DuckDuckGo / OpenAlex / arXiv) via WSO `:5010/search`.
pub async fn wso_search(client: &reqwest::Client, query: &str, max_results: usize) -> Result<String, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("query is required".into());
    }
    let base = wso_url();
    let v: Value = client
        .post(format!("{base}/search"))
        .timeout(Duration::from_secs(30))
        .json(&json!({"query": q, "max_results": max_results.clamp(1, 10), "max_tokens": 2000}))
        .send()
        .await
        .map_err(|e| format!("WSO search unreachable at {base}: {e}"))?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    let rs = v["results"].as_array().cloned().unwrap_or_default();
    if rs.is_empty() {
        return Err(v["error"].as_str().unwrap_or("no search results").to_string());
    }
    let lines: Vec<String> = rs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let title = r["title"].as_str().unwrap_or("(untitled)");
            let url = r["url"].as_str().unwrap_or("");
            let body = r["content"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| r["snippet"].as_str())
                .unwrap_or("");
            format!(
                "{}. {} ({})\n   {}",
                i + 1,
                title,
                url,
                body.chars().take(600).collect::<String>()
            )
        })
        .collect();
    Ok(format!("WSO results for {q:?}:\n{}", lines.join("\n\n")))
}

/// Semantic codebase search over Qdrant (`codebase_v7` + `codebase_v6`) via local embedder `:5210`.
pub async fn codebase_search(query: &str, top_k: usize) -> Result<String, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("query is required".into());
    }
    let script = "/codebase/repos/cesaropsserver/scripts/search_codebase.py";
    let top_s = top_k.clamp(1, 15).to_string();
    let out = tokio::process::Command::new("python3")
        .args([script, q, "--top", &top_s, "--json"])
        .output()
        .await
        .map_err(|e| format!("search_codebase.py: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let hits: Vec<Value> = serde_json::from_str(stdout.trim())
        .map_err(|_| format!("search_codebase failed: {}", String::from_utf8_lossy(&out.stderr)))?;
    if hits.is_empty() {
        return Ok(format!("No codebase hits for {q:?}"));
    }
    let lines: Vec<String> = hits
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let fp = h["file_path"].as_str().unwrap_or("?");
            let sl = h["start_line"].as_u64().unwrap_or(0);
            let el = h["end_line"].as_u64().unwrap_or(0);
            let sc = h["score"].as_f64().unwrap_or(0.0);
            let col = h["collection"].as_str().unwrap_or("codebase");
            let txt: String = h["text"].as_str().unwrap_or("").chars().take(360).collect();
            format!("{}. [{}] {} (L{}-L{}, score {:.3})\n   {}", i + 1, col, fp, sl, el, sc, txt.replace('\n', "\n   "))
        })
        .collect();
    Ok(format!("Codebase search hits for {q:?}:\n{}", lines.join("\n\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_output_is_untouched_and_long_keeps_head_and_tail() {
        assert_eq!(clip_observation("abc", "", "r", 0), "abc");
        let dir = std::env::temp_dir().join(format!("ori-extras-{}", std::process::id()));
        let long = format!("HEAD{}TAIL-ERROR", "x".repeat(10_000));
        let c = clip_observation(&long, dir.to_str().unwrap(), "run1", 3);
        assert!(c.starts_with("HEAD") && c.ends_with("TAIL-ERROR"), "head and tail kept");
        assert!(c.contains("run1-step3.txt"), "names the saved file: {c}");
        let saved = std::fs::read_to_string(dir.join("outputs/run1-step3.txt")).unwrap();
        assert_eq!(saved, long, "full output saved");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn biggest_model_first_without_grades() {
        let seat = |m: &str, ctx: u64| ("s".to_string(), "http://x".to_string(), m.to_string(), ctx);
        let out = order_by_size(vec![seat("inkling-2-mini", 65536), seat("Qwen3-0.6B-GGUF", 40960), seat("qwen3.6-35b-a3b", 0), seat("strand-rust-coder-14b", 24576)]);
        assert_eq!(out.iter().map(|s| s.2.as_str()).collect::<Vec<_>>(), vec!["qwen3.6-35b-a3b", "strand-rust-coder-14b", "Qwen3-0.6B-GGUF", "inkling-2-mini"]);
    }

    #[test]
    fn graded_seats_come_first() {
        let seat = |m: &str| ("s".to_string(), "http://x".to_string(), m.to_string(), 0u64);
        let out = order_by_grades(vec![seat("big"), seat("ungraded"), seat("Best")], &["best".into(), "big".into()]);
        assert_eq!(out.iter().map(|s| s.2.as_str()).collect::<Vec<_>>(), vec!["Best", "big", "ungraded"]);
    }

    #[test]
    fn plan_set_and_render() {
        let mut p = Plan::default();
        assert!(p.render().is_none());
        assert!(p.set(&json!({"items": []})).is_err());
        p.set(&json!({"items": [{"step": "look", "done": true}, "fix"]})).unwrap();
        assert_eq!(p.render().unwrap(), "Your plan:\n[x] look\n[ ] fix");
    }

    #[test]
    fn memory_search_ranks_by_matching_words() {
        let dir = std::env::temp_dir().join(format!("ori-mem-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("MEMORY.md"), "# index\n- a").unwrap();
        std::fs::write(dir.join("t440-notes.md"), "line one\nGPU0 is x4 on the PCH\nother").unwrap();
        let d = dir.to_str().unwrap();
        let r = memory_search(d, "gpu0 pch", 10).unwrap();
        assert!(r.contains("t440-notes.md:2:"), "{r}");
        assert!(memory_search(d, "nvlink sxm", 10).unwrap().starts_with("no line"));
        let ranked = memory_search(d, "gpu0 pch zzz", 10).unwrap();
        assert!(ranked.contains("t440-notes.md:2:"), "2 of 3 words is enough: {ranked}");
        assert!(memory_search(d, "t440 other", 10).unwrap().contains(":3:"), "file name words count");
        assert!(memory_search(d, "", 10).unwrap().starts_with("# index"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_job_runs_and_reports() {
        let dir = std::env::temp_dir().join(format!("ori-jobs-{}", std::process::id()));
        let d = dir.to_str().unwrap();
        let id = job_start("echo start; sleep 1; echo done-marker", d, "/tmp", 30).unwrap();
        let first = job_status(d, &id, 10).unwrap();
        assert!(first.contains("running"), "{first}");
        std::thread::sleep(Duration::from_millis(2500));
        let s = job_status(d, &id, 10).unwrap();
        assert!(s.contains("finished") && s.contains("exit code 0") && s.contains("done-marker"), "{s}");
        assert!(job_status(d, "../etc/passwd", 5).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn skill_search_order() {
        let a = std::env::temp_dir().join(format!("ori-sk-a-{}", std::process::id()));
        let b = std::env::temp_dir().join(format!("ori-sk-b-{}", std::process::id()));
        std::fs::create_dir_all(b.join("only-b")).unwrap();
        std::fs::write(b.join("only-b/SKILL.md"), "B").unwrap();
        let dirs = format!("{}:{}", a.display(), b.display());
        assert_eq!(find_skill(&dirs, "only-b").as_deref(), Some("B"));
        assert!(find_skill(&dirs, "missing").is_none());
        let _ = std::fs::remove_dir_all(&b);
    }
}
