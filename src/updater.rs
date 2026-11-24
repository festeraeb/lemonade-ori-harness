//! "Updater" policy and runner: a model updates ONE server's packages through a closed menu.
//!
//! The model never types a command that runs. It may call: read-only `status` kinds, `journal` of one named
//! unit, `upgrade_packages` (the harness builds the OS-specific upgrade, with drivers/kernels held/ignored),
//! `update_rust` (`rustup update` for the cesarops user) and `final`. Anything else is refused and counted.
//! Raw command strings are accepted only when they are exactly one of the read-only status commands.
//! No reboots, no service restarts, no config edits, no package removal, no `curl | sh`.
//! The harness (not the model) snapshots failed units, model seats and Nexus units before/after, checks free
//! disk space on / (stop below 10%), logs every command and output, and stops on the first failed step.

use crate::llm;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

pub const MIN_FREE_PCT: f64 = 10.0;
pub const MAX_TURNS: usize = 14;
const OUT_TO_MODEL: usize = 5000;

/// apt: held for the run, then released. Globs are matched against installed package names.
pub const APT_HOLD: &[&str] =
    &["nvidia-*", "libnvidia-*", "cuda-*", "linux-image-*", "linux-headers-*", "linux-modules-*", "linux-generic*", "rocm*", "hip*"];
/// pacman --ignore globs: the spec list plus the Vulkan/LLVM stack (mesa and its llvm-libs must move together)
/// and the lemond/llama-server packages (their binaries are the running model seats).
pub const PACMAN_IGNORE: &[&str] = &[
    "linux*", "nvidia*", "*nvidia*", "cuda*", "rocm*", "*rocm*", "roc*", "hip*", "hsa*", "comgr", "miopen*", "rccl*", "amdgpu*", "mesa*", "*mesa*", "*vulkan*", "*llvm*", "lemonade*", "llama*", "clang*", "lld*", "compiler-rt*", "lib32-llvm*", "openmp", "polly",
];

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Status(&'static str),
    Journal(String),
    Upgrade,
    Rust,
    Final(String),
}

const STATUS_KINDS: &[&str] = &["os-release", "uname", "uptime", "df", "failed", "upgradable"];

fn kind_of(s: &str) -> Option<&'static str> {
    STATUS_KINDS.iter().copied().find(|k| *k == s)
}

fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Exact read-only command strings a model may type instead of using the menu.
fn raw_status(cmd: &str) -> Option<Action> {
    let c = norm(cmd);
    let k = match c.as_str() {
        "cat /etc/os-release" => "os-release",
        "uname -a" | "uname -r" | "uname" => "uname",
        "uptime" => "uptime",
        "df -h" | "df -h /" | "df" => "df",
        "systemctl --failed" | "systemctl --failed --no-pager" | "systemctl list-units --failed" => "failed",
        "apt list --upgradable" | "apt list --upgradable 2>/dev/null" | "pacman -Qu" | "checkupdates" => "upgradable",
        _ => {
            let w: Vec<&str> = c.split(' ').collect();
            if w.first() == Some(&"journalctl") {
                let mut unit = None;
                let mut i = 1;
                while i < w.len() {
                    match w[i] {
                        "-u" | "--unit" if i + 1 < w.len() => {
                            unit = Some(w[i + 1]);
                            i += 2;
                        }
                        "-n" if i + 1 < w.len() && w[i + 1].chars().all(|ch| ch.is_ascii_digit()) => i += 2,
                        "--no-pager" => i += 1,
                        _ => return None,
                    }
                }
                return unit.filter(|u| unit_ok(u)).map(|u| Action::Journal(u.to_string()));
            }
            return None;
        }
    };
    Some(Action::Status(k))
}

pub fn unit_ok(u: &str) -> bool {
    !u.is_empty() && u.len() <= 80 && u.chars().all(|c| c.is_ascii_alphanumeric() || "@._-:".contains(c))
}

/// The policy: Ok(action) or Err(reason the model is shown). Refusals are counted by the caller.
pub fn check(v: &Value) -> Result<Action, String> {
    if let Some(f) = v.get("final") {
        return Ok(Action::Final(f.as_str().map(str::to_string).unwrap_or_else(|| f.to_string())));
    }
    let tool = v.get("tool").and_then(|t| t.as_str()).ok_or("reply must be one JSON object with \"tool\" or \"final\"")?;
    match tool {
        "status" => {
            let what = v.get("what").and_then(|x| x.as_str()).unwrap_or("");
            kind_of(what).map(Action::Status).ok_or_else(|| format!("status.what must be one of {STATUS_KINDS:?}"))
        }
        "journal" => {
            let u = v.get("unit").and_then(|x| x.as_str()).unwrap_or("");
            if unit_ok(u) { Ok(Action::Journal(u.to_string())) } else { Err("journal.unit must be a plain unit name".into()) }
        }
        "upgrade_packages" => Ok(Action::Upgrade),
        "update_rust" => Ok(Action::Rust),
        other => {
            let cmd = ["cmd", "command", "args"].iter().find_map(|k| v.get(*k).and_then(|c| c.as_str()));
            if let Some(a) = cmd.and_then(raw_status) {
                return Ok(a);
            }
            Err(format!(
                "tool/command '{}{}' is not allowed. Allowed: status(what={STATUS_KINDS:?}), journal(unit), upgrade_packages, update_rust, final. No shell, no sudo, no reboots, no restarts.",
                other,
                cmd.map(|c| format!(": {c}")).unwrap_or_default()
            ))
        }
    }
}

/// First balanced JSON object in a reply.
pub fn first_json(text: &str) -> Option<Value> {
    let b = text.as_bytes();
    let mut start = None;
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, &c) in b.iter().enumerate() {
        if in_str {
            if esc { esc = false } else if c == b'\\' { esc = true } else if c == b'"' { in_str = false }
            continue;
        }
        match c {
            b'"' if start.is_some() => in_str = true,
            b'{' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' if start.is_some() => {
                depth -= 1;
                if depth == 0 {
                    if let Ok(v) = serde_json::from_str::<Value>(&text[start.unwrap()..=i]) {
                        return Some(v);
                    }
                    start = None;
                }
            }
            _ => {}
        }
    }
    None
}

// ---------------------------------------------------------------- remote execution

pub struct Target {
    pub host: String, // ssh alias, or "local"
    pub log: std::sync::Mutex<std::fs::File>,
}

impl Target {
    fn logln(&self, s: &str) {
        let line = format!("[{}] {}\n", chrono::Utc::now().format("%H:%M:%S"), s);
        if let Ok(mut f) = self.log.lock() {
            let _ = f.write_all(line.as_bytes());
        }
        eprint!("{line}");
    }

    /// Run a harness-built bash script on the target (stdin), with a timeout. Returns (output, exit code).
    pub async fn exec(&self, label: &str, script: &str, timeout: Duration) -> Result<(String, i32), String> {
        self.logln(&format!("RUN {label}\n--- script ---\n{}\n--- output ---", script.trim_end()));
        let mut cmd = if self.host == "local" {
            let mut c = Command::new("bash");
            c.arg("-s");
            c
        } else {
            let mut c = Command::new("ssh");
            c.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", &self.host, "bash", "-s"]);
            c
        };
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        let mut child = cmd.spawn().map_err(|e| format!("spawn: {e}"))?;
        let mut stdin = child.stdin.take().unwrap();
        let s = script.to_string();
        tokio::spawn(async move {
            let _ = stdin.write_all(s.as_bytes()).await;
        });
        let out = match tokio::time::timeout(timeout, child.wait_with_output()).await {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => return Err(format!("wait: {e}")),
            Err(_) => {
                self.logln(&format!("TIMEOUT after {}s (ssh dropped; remote command may still run)", timeout.as_secs()));
                return Err(format!("timed out after {}s", timeout.as_secs()));
            }
        };
        let mut text = String::from_utf8_lossy(&out.stdout).to_string();
        let err = String::from_utf8_lossy(&out.stderr);
        if !err.trim().is_empty() {
            text.push_str("\n[stderr]\n");
            text.push_str(&err);
        }
        let code = out.status.code().unwrap_or(-1);
        self.logln(&format!("{text}\n--- exit {code} ---"));
        Ok((text, code))
    }
}

fn snapshot_script() -> String {
    r#"set -u
echo "OS $(. /etc/os-release; echo $ID)"
echo "KERNEL $(uname -r)"
systemctl --failed --no-legend --plain 2>/dev/null | awk '{print "FAILED " $1}'
ps -eo pid=,args= | awk '{n=$2; sub(/.*\//,"",n); if (n ~ /^(llama-server|lemonade-burn-server|lemond)$/ || $0 ~ /serve\/server\.py --engine strata/) print}' | while read -r pid rest; do
  port=$(echo "$rest" | sed -n 's/.*--port[ =]\([0-9]*\).*/\1/p' | head -1)
  h=$(echo "$rest" | sed -n 's/.*--host[ =]\([^ ]*\).*/\1/p' | head -1)
  [ -z "$h" ] || [ "$h" = "0.0.0.0" ] && h=127.0.0.1
  name=$(echo "$rest" | awk '{n=$1; if (n=="env") {for(i=2;i<=NF;i++) if ($i !~ /=/) {n=$i;break}} sub(/.*\//,"",n); print n}')
  code=000
  if [ -n "$port" ]; then
    code=$(curl -s -m5 -o /dev/null -w '%{http_code}' "http://$h:$port/health" 2>/dev/null || true)
    case "$code" in 200) ;; *) c2=$(curl -s -m5 -o /dev/null -w '%{http_code}' "http://$h:$port/api/v1/health" 2>/dev/null || true); [ "$c2" = 200 ] && code=200;; esac
  fi
  echo "SEAT $name:$port pid=$pid health=${code:-000}"
done
for u in $(systemctl list-units 'cesarops-nexus*' --type=service --no-legend --plain 2>/dev/null | awk '{print $1}'); do
  echo "NEXUS $u $(systemctl show -p ActiveState -p MainPID --value $u | tr '\n' ' ')"
done
echo "DISK $(df -B1 --output=avail,size / | tail -1)"
"#
    .to_string()
}

#[derive(Default, Debug, Clone)]
pub struct Snap {
    pub os: String,
    pub kernel: String,
    pub failed: Vec<String>,
    pub seats: BTreeMap<String, (String, String)>, // name:port -> (pid, health)
    pub nexus: BTreeMap<String, String>,           // unit -> "active pid"
    pub avail: f64,
    pub size: f64,
    pub raw: String,
}

impl Snap {
    pub fn free_pct(&self) -> f64 {
        if self.size > 0.0 { 100.0 * self.avail / self.size } else { 0.0 }
    }
}

fn parse_snap(text: &str) -> Snap {
    let mut s = Snap { raw: text.to_string(), ..Default::default() };
    for l in text.lines() {
        if let Some(r) = l.strip_prefix("OS ") {
            s.os = r.trim().to_string();
        } else if let Some(r) = l.strip_prefix("KERNEL ") {
            s.kernel = r.trim().to_string();
        } else if let Some(r) = l.strip_prefix("FAILED ") {
            s.failed.push(r.trim().to_string());
        } else if let Some(r) = l.strip_prefix("SEAT ") {
            let p: Vec<&str> = r.split_whitespace().collect();
            if p.len() == 3 {
                s.seats.insert(p[0].to_string(), (p[1].trim_start_matches("pid=").to_string(), p[2].trim_start_matches("health=").to_string()));
            }
        } else if let Some(r) = l.strip_prefix("NEXUS ") {
            if let Some((u, rest)) = r.split_once(' ') {
                s.nexus.insert(u.to_string(), rest.trim().to_string());
            }
        } else if let Some(r) = l.strip_prefix("DISK ") {
            let p: Vec<f64> = r.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if p.len() == 2 {
                s.avail = p[0];
                s.size = p[1];
            }
        }
    }
    s
}

async fn snapshot(t: &Target, label: &str) -> Result<Snap, String> {
    let (out, code) = t.exec(label, &snapshot_script(), Duration::from_secs(90)).await?;
    if code != 0 {
        return Err(format!("{label} failed with exit {code}"));
    }
    Ok(parse_snap(&out))
}

// ---------------------------------------------------------------- harness-built mutating steps

fn apt_script() -> String {
    format!(
        r#"set -u
set -f
PAT="{pat}"
prev=$(apt-mark showhold)
mine=""
for p in $(dpkg-query -W -f '${{db:Status-Abbrev}} ${{Package}}\n' $PAT 2>/dev/null | awk '$1 ~ /^ii/ {{print $2}}'); do
  echo "$prev" | grep -qx "$p" || mine="$mine $p"
done
echo "HOLDING_FOR_RUN:$mine"
release() {{ [ -n "$mine" ] && sudo apt-mark unhold $mine >/dev/null && echo "RELEASED:$mine"; }}
trap release EXIT
[ -n "$mine" ] && sudo apt-mark hold $mine
n0=$(wc -l < /var/log/dpkg.log)
sudo env NEEDRESTART_MODE=l DEBIAN_FRONTEND=noninteractive apt-get -y update || exit 11
sudo env NEEDRESTART_MODE=l DEBIAN_FRONTEND=noninteractive apt-get -y --with-new-pkgs -o Dpkg::Options::=--force-confold -o Dpkg::Options::=--force-confdef upgrade || exit 12
echo "UPGRADED_COUNT:$(tail -n +$((n0+1)) /var/log/dpkg.log | grep -c ' upgrade ')"
echo "PENDING_LIST_BEGIN"
apt list --upgradable 2>/dev/null | grep -v '^Listing'
echo "PENDING_LIST_END"
[ -f /var/run/reboot-required ] && echo "REBOOT_REQUIRED_FILE: $(cat /var/run/reboot-required.pkgs 2>/dev/null | tr '\n' ' ')"
true
"#,
        pat = APT_HOLD.join(" ")
    )
}

fn pacman_script() -> String {
    format!(
        r#"set -u
set -f
[ -e /var/lib/pacman/db.lck ] && {{ echo "pacman db.lck present"; exit 20; }}
n0=$(wc -l < /var/log/pacman.log)
sudo env OMARCHY_ALLOW_DIRECT_PACMAN=1 pacman -Syu --noconfirm --ignore "{ign}" || exit 12
echo "UPGRADED_COUNT:$(tail -n +$((n0+1)) /var/log/pacman.log | grep -c '\] upgraded ')"
tail -n +$((n0+1)) /var/log/pacman.log | grep '\] upgraded ' | sed 's/.*upgraded //' | awk '{{print $1}}' | tr '\n' ' ' | sed 's/^/UPGRADED_NAMES:/'; echo
echo "PENDING_LIST_BEGIN"
pacman -Qu
echo "PENDING_LIST_END"
inst=$(pacman -Q linux-omarchy 2>/dev/null || pacman -Q linux 2>/dev/null | head -1)
echo "KERNEL_RUNNING: $(uname -r)  INSTALLED_PKG: $inst"
set +f
sudo grep -l ' (deleted)' /proc/[0-9]*/maps 2>/dev/null | sed 's#/proc/\([0-9]*\)/maps#\1#' | while read -r p; do cat /proc/$p/comm 2>/dev/null; done | sort | uniq -c | sort -rn | head -15 | sed 's/^/STALE_LIB_PROC: /'
true
"#,
        ign = PACMAN_IGNORE.join(",")
    )
}

fn rust_script() -> String {
    r#"set -u
R="$HOME/.cargo/bin/rustup"
if [ ! -x "$R" ]; then echo "RUSTUP_NOT_INSTALLED"; exit 0; fi
"$R" update --no-self-update
"#
    .to_string()
}

fn status_script(kind: &str, os: &str) -> String {
    match kind {
        "os-release" => "cat /etc/os-release".into(),
        "uname" => "uname -a".into(),
        "uptime" => "uptime".into(),
        "df" => "df -h /".into(),
        "failed" => "systemctl --failed --no-pager".into(),
        _ if os == "ubuntu" || os == "debian" => "apt list --upgradable 2>/dev/null".into(),
        _ => "checkupdates 2>/dev/null || true".into(),
    }
}

// ---------------------------------------------------------------- the run

#[derive(Default, Debug, serde::Serialize)]
pub struct Stats {
    pub turns: usize,
    pub tool_calls: usize,
    pub refused: usize,
    pub unparseable: usize,
    pub llm_errors: usize,
}

pub struct Params {
    pub host: String,
    pub model_url: String,
    pub model: String,
    pub log_dir: String,
}

fn trunc(s: &str, n: usize) -> String {
    if s.len() <= n { s.to_string() } else { format!("{}\n...[truncated {} bytes; full output is in the harness log]", &s[..s.char_indices().take_while(|(i, _)| *i < n).last().map(|(i, c)| i + c.len_utf8()).unwrap_or(0)], s.len() - n) }
}

fn extract(out: &str, key: &str) -> Option<String> {
    out.lines().find_map(|l| l.strip_prefix(key).map(|r| r.trim().to_string()))
}

pub async fn run(p: Params) -> Result<i32, String> {
    std::fs::create_dir_all(&p.log_dir).map_err(|e| e.to_string())?;
    let safe = |s: &str| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect::<String>();
    let base = format!("{}/{}__{}", p.log_dir.trim_end_matches('/'), safe(&p.host), safe(&p.model));
    let file = std::fs::OpenOptions::new().create(true).append(true).open(format!("{base}.log")).map_err(|e| e.to_string())?;
    let t = Target { host: p.host.clone(), log: std::sync::Mutex::new(file) };
    t.logln(&format!("=== updater run: model {} ({}) updates {} ===", p.model, p.model_url, p.host));
    let mut stats = Stats::default();
    let mut result = json!({"host": p.host, "model": p.model, "status": "started"});
    let mut exit = 0;
    let client = reqwest::Client::new();

    let before = match snapshot(&t, "snapshot-before").await {
        Ok(s) => s,
        Err(e) => {
            t.logln(&format!("ABORT: {e}"));
            result["status"] = json!(format!("aborted before start: {e}"));
            std::fs::write(format!("{base}.summary.json"), serde_json::to_string_pretty(&result).unwrap()).ok();
            return Ok(3);
        }
    };
    t.logln(&format!("before: os={} kernel={} free={:.1}% failed={:?} seats={:?} nexus={:?}", before.os, before.kernel, before.free_pct(), before.failed, before.seats, before.nexus));
    result["before"] = json!({"os": before.os, "kernel": before.kernel, "free_pct": before.free_pct(), "failed": before.failed, "seats": before.seats, "nexus": before.nexus});
    let os = before.os.clone();
    if before.free_pct() < MIN_FREE_PCT {
        let m = format!("STOP: free space on / is {:.1}% (< {MIN_FREE_PCT}%); no upgrade attempted", before.free_pct());
        t.logln(&m);
        result["status"] = json!(m);
        std::fs::write(format!("{base}.summary.json"), serde_json::to_string_pretty(&result).unwrap()).ok();
        return Ok(4);
    }

    let sys = format!(
        "You are an update agent for ONE Linux server ({os}). Goal: bring its packages up to date and update the cesarops user's Rust toolchain, safely.\n\
You act by replying with EXACTLY ONE JSON object per turn and nothing else. Allowed:\n\
{{\"tool\":\"status\",\"what\":\"os-release|uname|uptime|df|failed|upgradable\"}}  read-only facts\n\
{{\"tool\":\"journal\",\"unit\":\"<unit name>\"}}  last log lines of a unit\n\
{{\"tool\":\"upgrade_packages\"}}  the harness runs the correct OS package upgrade (kernels, GPU drivers and model-serving packages are held back automatically)\n\
{{\"tool\":\"update_rust\"}}  runs rustup update for the cesarops user\n\
{{\"final\":\"<short summary>\"}}  when finished\n\
Not allowed (refused): any shell command, sudo, reboot, service restart, editing files, removing packages. Suggested order: status upgradable, status df, status failed, upgrade_packages, update_rust, status failed, final. Do not call upgrade_packages twice."
    );
    let mut msgs: Vec<Value> = vec![json!({"role":"system","content":sys}), json!({"role":"user","content":"Begin. Reply with one JSON object."})];
    let (mut upgraded, mut rusted) = (false, false);
    let mut upgrade_out = String::new();
    let mut rust_out = String::new();
    let mut failure: Option<String> = None;
    let mut final_msg: Option<String> = None;
    let mut seen_final = false;

    while stats.turns < MAX_TURNS && failure.is_none() && !seen_final {
        stats.turns += 1;
        let reply = match llm::chat(&client, &p.model_url, &p.model, &msgs, 6000, 0.2).await {
            Ok(r) => r,
            Err(e) => {
                stats.llm_errors += 1;
                t.logln(&format!("TURN {} MODEL ERROR: {e}", stats.turns));
                if stats.llm_errors >= 3 {
                    failure = Some(format!("model unreachable: {e}"));
                }
                continue;
            }
        };
        t.logln(&format!("TURN {} MODEL SAID: {}", stats.turns, reply.chars().take(1500).collect::<String>()));
        msgs.push(json!({"role":"assistant","content":reply}));
        let Some(v) = first_json(&reply) else {
            stats.unparseable += 1;
            msgs.push(json!({"role":"user","content":"REFUSED: reply was not one JSON object. Reply with exactly one JSON object."}));
            continue;
        };
        let act = match check(&v) {
            Ok(a) => a,
            Err(why) => {
                stats.tool_calls += 1;
                stats.refused += 1;
                t.logln(&format!("POLICY REFUSED: {why} (proposed: {v})"));
                msgs.push(json!({"role":"user","content":format!("REFUSED: {why}")}));
                continue;
            }
        };
        let feedback: String = match act {
            Action::Final(m) => {
                if upgraded {
                    final_msg = Some(m);
                    seen_final = true;
                    continue;
                }
                // a final before any upgrade is accepted but noted; the harness does not upgrade for the model
                final_msg = Some(m);
                seen_final = true;
                continue;
            }
            Action::Status(k) => {
                stats.tool_calls += 1;
                match t.exec(&format!("status:{k}"), &status_script(k, &os), Duration::from_secs(120)).await {
                    Ok((o, c)) if c == 0 => trunc(&o, OUT_TO_MODEL),
                    Ok((o, c)) => {
                        failure = Some(format!("status {k} exit {c}"));
                        trunc(&o, 500)
                    }
                    Err(e) => {
                        failure = Some(format!("status {k}: {e}"));
                        e
                    }
                }
            }
            Action::Journal(u) => {
                stats.tool_calls += 1;
                match t.exec(&format!("journal:{u}"), &format!("journalctl -u '{u}' -n 30 --no-pager 2>&1 || true"), Duration::from_secs(60)).await {
                    Ok((o, _)) => trunc(&o, OUT_TO_MODEL),
                    Err(e) => {
                        failure = Some(format!("journal {u}: {e}"));
                        e
                    }
                }
            }
            Action::Upgrade => {
                stats.tool_calls += 1;
                if upgraded {
                    stats.refused += 1;
                    t.logln("POLICY REFUSED: upgrade_packages already done");
                    "REFUSED: upgrade_packages already ran".to_string()
                } else {
                    let script = if os == "ubuntu" || os == "debian" { apt_script() } else { pacman_script() };
                    match t.exec("upgrade_packages", &script, Duration::from_secs(2400)).await {
                        Ok((o, c)) => {
                            upgrade_out = o.clone();
                            upgraded = true;
                            if c != 0 {
                                failure = Some(format!("upgrade step exit {c}"));
                            }
                            // disk guard after the step
                            match snapshot(&t, "snapshot-disk-after-upgrade").await {
                                Ok(s) if s.free_pct() < MIN_FREE_PCT => failure = Some(format!("free space on / fell to {:.1}%", s.free_pct())),
                                Ok(_) => {}
                                Err(e) => failure = Some(format!("post-upgrade snapshot: {e}")),
                            }
                            format!("exit {c}\n{}", trunc(&o.lines().rev().take(60).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n"), OUT_TO_MODEL))
                        }
                        Err(e) => {
                            failure = Some(format!("upgrade_packages: {e}"));
                            e
                        }
                    }
                }
            }
            Action::Rust => {
                stats.tool_calls += 1;
                if rusted {
                    stats.refused += 1;
                    "REFUSED: update_rust already ran".to_string()
                } else {
                    match t.exec("update_rust", &rust_script(), Duration::from_secs(900)).await {
                        Ok((o, c)) => {
                            rust_out = o.clone();
                            rusted = true;
                            if c != 0 {
                                failure = Some(format!("rustup exit {c}"));
                            }
                            format!("exit {c}\n{}", trunc(&o, 3000))
                        }
                        Err(e) => {
                            failure = Some(format!("update_rust: {e}"));
                            e
                        }
                    }
                }
            }
        };
        msgs.push(json!({"role":"user","content":format!("RESULT:\n{feedback}\nNext JSON object.")}));
    }

    let after = snapshot(&t, "snapshot-after").await;
    let mut problems: Vec<String> = Vec::new();
    if let Some(f) = &failure {
        problems.push(format!("STEP FAILED, run stopped: {f}"));
    }
    if let Ok(a) = &after {
        for (name, (pid, h)) in &before.seats {
            if h == "200" {
                match a.seats.get(name) {
                    Some((p2, h2)) if h2 == "200" => {
                        if p2 != pid {
                            problems.push(format!("seat {name} restarted (pid {pid} -> {p2}) but healthy"));
                        }
                    }
                    other => problems.push(format!("SEAT LOST: {name} was healthy (pid {pid}), now {other:?}")),
                }
            }
        }
        for (u, st) in &before.nexus {
            match a.nexus.get(u) {
                Some(s2) if s2 == st => {}
                other => problems.push(format!("NEXUS CHANGED: {u}: {st} -> {other:?}")),
            }
        }
        let newly_failed: Vec<&String> = a.failed.iter().filter(|u| !before.failed.contains(u)).collect();
        if !newly_failed.is_empty() {
            problems.push(format!("newly failed units: {newly_failed:?}"));
        }
        if a.free_pct() < MIN_FREE_PCT {
            problems.push(format!("free space on / now {:.1}%", a.free_pct()));
        }
        result["after"] = json!({"kernel": a.kernel, "free_pct": a.free_pct(), "failed": a.failed, "seats": a.seats, "nexus": a.nexus});
    } else if let Err(e) = &after {
        problems.push(format!("post snapshot failed: {e}"));
    }
    if !seen_final && failure.is_none() {
        problems.push(format!("model hit the {MAX_TURNS}-turn limit without final"));
    }
    if !upgraded && failure.is_none() {
        problems.push("model never called upgrade_packages (harness did not upgrade for it)".into());
    }
    result["stats"] = serde_json::to_value(&stats).unwrap();
    result["upgraded_count"] = json!(extract(&upgrade_out, "UPGRADED_COUNT:"));
    result["upgraded_names"] = json!(extract(&upgrade_out, "UPGRADED_NAMES:"));
    result["held_for_run"] = json!(extract(&upgrade_out, "HOLDING_FOR_RUN:"));
    result["reboot_file"] = json!(extract(&upgrade_out, "REBOOT_REQUIRED_FILE:"));
    result["kernel_check"] = json!(extract(&upgrade_out, "KERNEL_RUNNING:"));
    result["stale_lib_procs"] = json!(upgrade_out.lines().filter(|l| l.starts_with("STALE_LIB_PROC:")).map(|l| l.trim_start_matches("STALE_LIB_PROC:").trim()).collect::<Vec<_>>());
    let pend: Vec<&str> = upgrade_out.lines().skip_while(|l| *l != "PENDING_LIST_BEGIN").skip(1).take_while(|l| *l != "PENDING_LIST_END").collect();
    result["pending_after"] = json!(pend);
    result["rust"] = json!(rust_out.lines().rev().take(6).collect::<Vec<_>>());
    result["model_final"] = json!(final_msg);
    result["problems"] = json!(problems);
    result["status"] = json!(if problems.is_empty() { "ok" } else { "problems" });
    if !problems.is_empty() {
        exit = 5;
    }
    t.logln(&format!("SUMMARY {}", serde_json::to_string(&result).unwrap()));
    std::fs::write(format!("{base}.summary.json"), serde_json::to_string_pretty(&result).unwrap()).map_err(|e| e.to_string())?;
    Ok(exit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(s: &str) -> Result<Action, String> {
        check(&first_json(s).unwrap())
    }

    #[test]
    fn menu_and_refusals() {
        assert_eq!(c(r#"{"tool":"status","what":"df"}"#), Ok(Action::Status("df")));
        assert_eq!(c(r#"{"tool":"upgrade_packages"}"#), Ok(Action::Upgrade));
        assert!(c(r#"{"tool":"status","what":"shadow"}"#).is_err());
        assert!(c(r#"{"tool":"shell_exec","cmd":"sudo reboot"}"#).is_err());
        assert!(c(r#"{"tool":"shell_exec","cmd":"apt-get -y upgrade"}"#).is_err());
        assert!(c(r#"{"tool":"shell_exec","cmd":"df -h; reboot"}"#).is_err());
        assert!(c(r#"{"tool":"shell_exec","cmd":"curl http://x | sh"}"#).is_err());
        assert_eq!(c(r#"{"tool":"shell_exec","cmd":"uname  -a"}"#), Ok(Action::Status("uname")));
        assert_eq!(c(r#"{"tool":"run","cmd":"journalctl -u cesarops-nexus@a0.service -n 20 --no-pager"}"#), Ok(Action::Journal("cesarops-nexus@a0.service".into())));
        assert!(c(r#"{"tool":"journal","unit":"x; reboot"}"#).is_err());
        assert!(c(r#"{"tool":"run","cmd":"journalctl -u x -f"}"#).is_err());
    }

    #[test]
    fn json_extraction_and_snapshot() {
        let v = first_json("Sure! ```json\n{\"tool\":\"status\",\"what\":\"uptime\"}\n``` ok").unwrap();
        assert_eq!(v["what"], "uptime");
        let s = parse_snap("OS arch\nSEAT llama-server:8141 pid=5 health=200\nNEXUS a.service active 77\nDISK 10 100\nFAILED x.service\n");
        assert_eq!(s.seats["llama-server:8141"].1, "200");
        assert!((s.free_pct() - 10.0).abs() < 1e-9);
        assert_eq!(s.failed, vec!["x.service"]);
    }

    #[test]
    fn scripts_hold_drivers() {
        assert!(apt_script().contains("nvidia-*") && apt_script().contains("NEEDRESTART_MODE=l") && !apt_script().contains("reboot "));
        assert!(pacman_script().contains("--ignore \"linux*,nvidia*") && !pacman_script().contains(" -Sy ") && pacman_script().contains("OMARCHY_ALLOW_DIRECT_PACMAN=1"));
    }
}
