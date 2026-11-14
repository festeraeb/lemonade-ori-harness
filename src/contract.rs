//! Cognitive contract for Ori runs (operator 2026-11-14): the two-sided L-con contract, read from
//! the fleet state file (`ORI_CONTRACT_FILE`, default cesaropsserver/var/cognitive-contract.json).
//! Never applied to abliterated / Heretic / uncensored models; applied to `ab_fraction` of runs at
//! random so its effect on Ori's grades is measured. Every run records what was decided.

use serde_json::{json, Value};

pub const DEFAULT_FILE: &str = "/codebase/repos/cesaropsserver/var/cognitive-contract.json";

/// Case-insensitive glob with `*` only (the format L-con uses).
pub fn glob(pat: &str, s: &str) -> bool {
    let (p, s) = (pat.to_lowercase(), s.to_lowercase());
    let parts: Vec<&str> = p.split('*').collect();
    if parts.len() == 1 {
        return p == s;
    }
    let mut rest = s.as_str();
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 {
            if !rest.starts_with(part) {
                return false;
            }
            rest = &rest[part.len()..];
        } else if i == parts.len() - 1 {
            return rest.ends_with(part);
        } else {
            match rest.find(part) {
                Some(at) => rest = &rest[at + part.len()..],
                None => return false,
            }
        }
    }
    true
}

/// Decide for one run. Returns (text to append to the system prompt, record of the decision).
/// Model-dependent (operator 2026-11-14: "if it works for the model we use it, if it doesn't we
/// don't"): a matching profile (exact name first, else the longest glob) decides first:
/// `contract: false` = never for this model; `contract: true` = apply even if the name matches a
/// skip pattern (evidence beats the blanket abliterated rule). No profile: skip_models, defaults.
pub fn decide(cfg_json: &Value, consumer: &str, model: &str, coin: f64) -> (Option<String>, Value) {
    let no = |reason: &str| (None, json!({"applied": false, "reason": reason}));
    if cfg_json.is_null() {
        return no("no contract file");
    }
    if cfg_json["enabled"] != true {
        return no("disabled");
    }
    let profiles = cfg_json["profiles"].as_array().cloned().unwrap_or_default();
    let mut chosen: Option<(&Value, usize)> = None;
    for p in &profiles {
        for m in p["match"].as_array().into_iter().flatten().filter_map(|v| v.as_str()) {
            let score = if m.eq_ignore_ascii_case(model) { usize::MAX } else if glob(m, model) { m.len() } else { continue };
            if chosen.map_or(true, |(_, s)| score > s) {
                chosen = Some((p, score));
            }
        }
    }
    let profile_id = chosen.and_then(|(p, _)| p["id"].as_str().map(String::from));
    if let Some((p, _)) = chosen {
        if p["contract"] == false {
            return (None, json!({"applied": false, "reason": "profile: this model does better without the contract", "profile": profile_id}));
        }
    }
    let forced_on = chosen.is_some_and(|(p, _)| p["contract"] == true);
    if !forced_on {
        if let Some(pat) = cfg_json["skip_models"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).find(|p| glob(p, model)) {
            return no(&format!("model matches skip pattern {pat} (abliterated models run without the contract unless a profile says otherwise)"));
        }
    }
    let c = &cfg_json["consumers"][consumer];
    let variant = chosen.and_then(|(p, _)| p["variant"].as_str()).unwrap_or(c["variant"].as_str().unwrap_or("autonomous")).to_string();
    let frac = chosen.and_then(|(p, _)| p["ab_fraction"].as_f64()).unwrap_or(c["ab_fraction"].as_f64().unwrap_or(1.0));
    if coin >= frac {
        return (None, json!({"applied": false, "reason": format!("A/B control arm (ab_fraction {frac})"), "variant": variant, "profile": profile_id}));
    }
    let Some(base) = cfg_json["variants"][&variant].as_str() else { return no("variant text missing") };
    let steer_ids: Vec<String> = match chosen {
        Some((p, _)) if p["steers"].is_array() => p["steers"].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => cfg_json["default_steers"][&variant].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(String::from)).collect(),
    };
    let notes: Vec<&str> = steer_ids.iter().filter_map(|id| cfg_json["steers"][id].as_str()).collect();
    let text = if notes.is_empty() { base.to_string() } else { format!("{base}\nModel notes: {}", notes.join(" ")) };
    (Some(text), json!({"applied": true, "variant": variant, "steers": steer_ids, "profile": profile_id}))
}

pub fn load() -> Value {
    let path = std::env::var("ORI_CONTRACT_FILE").unwrap_or_else(|_| DEFAULT_FILE.to_string());
    std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Value {
        json!({
            "enabled": true,
            "skip_models": ["*abliterated*", "*heretic*"],
            "variants": {"autonomous": "BASE"},
            "steers": {"a": "Steer A.", "b": "Steer B."},
            "default_steers": {"autonomous": ["a", "b"]},
            "profiles": [{"id": "hermes", "match": ["*hermes*"], "steers": ["b"]}],
            "consumers": {"ori": {"variant": "autonomous", "ab_fraction": 0.5}}
        })
    }

    #[test]
    fn skips_abliterated_and_respects_ab() {
        let (t, r) = decide(&cfg(), "ori", "huihui-ai_QwQ-32B-abliterated-IQ2_XXS", 0.1);
        assert!(t.is_none());
        assert!(r["reason"].as_str().unwrap().contains("abliterated"));
        let (t, r) = decide(&cfg(), "ori", "strand-rust-coder-14b", 0.9);
        assert!(t.is_none());
        assert!(r["reason"].as_str().unwrap().contains("control"));
    }

    #[test]
    fn profile_beats_defaults() {
        let (t, r) = decide(&cfg(), "ori", "hermes-3-8b", 0.1);
        assert_eq!(t.unwrap(), "BASE\nModel notes: Steer B.");
        assert_eq!(r["profile"], "hermes");
        let (t, _) = decide(&cfg(), "ori", "strand-rust-coder-14b", 0.1);
        assert_eq!(t.unwrap(), "BASE\nModel notes: Steer A. Steer B.");
    }

    #[test]
    fn profile_can_turn_it_off_or_force_it_on() {
        let mut c = cfg();
        c["profiles"] = json!([
            {"id": "qwen4b", "match": ["qwen3-4b*"], "contract": false},
            {"id": "phi4-abl", "match": ["phi-4-abliterated"], "contract": true, "steers": ["a"], "ab_fraction": 1.0}
        ]);
        let (t, r) = decide(&c, "ori", "qwen3-4b-2507", 0.1);
        assert!(t.is_none() && r["profile"] == "qwen4b");
        let (t, r) = decide(&c, "ori", "phi-4-abliterated", 0.9);
        assert_eq!(t.as_deref(), Some("BASE\nModel notes: Steer A."));
        assert_eq!(r["profile"], "phi4-abl");
    }

    #[test]
    fn globs() {
        assert!(glob("*Heretic*", "p-e-w_Llama-heretic-Q4"));
        assert!(glob("hermes*", "Hermes-3"));
        assert!(!glob("*gpt*", "gemma"));
    }
}
