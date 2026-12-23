//! Hand-rolled argument parsing, as `crates/bench/src/main.rs` does: the
//! workspace carries no CLI parser and this binary does not need one.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::knobs;
use crate::workload::{Arm, OpenParams, PromptSource, Residency, Slots};

pub struct Args {
    rest: Vec<String>,
}

impl Args {
    pub fn new(rest: Vec<String>) -> Self {
        Self { rest }
    }

    /// The value after `flag`, removed from the list. Last occurrence wins.
    pub fn take(&mut self, flag: &str) -> Result<Option<String>, String> {
        let mut found = None;
        while let Some(i) = self.rest.iter().position(|a| a == flag) {
            if i + 1 >= self.rest.len() {
                return Err(format!("{flag} needs a value"));
            }
            found = Some(self.rest.remove(i + 1));
            self.rest.remove(i);
        }
        Ok(found)
    }

    /// Every value after every `flag`, in order.
    pub fn take_all(&mut self, flag: &str) -> Result<Vec<String>, String> {
        let mut out = Vec::new();
        while let Some(i) = self.rest.iter().position(|a| a == flag) {
            if i + 1 >= self.rest.len() {
                return Err(format!("{flag} needs a value"));
            }
            out.push(self.rest.remove(i + 1));
            self.rest.remove(i);
        }
        Ok(out)
    }

    /// A leading positional argument (`tslab workflow NAME ...`), if the
    /// first word is not a flag. Take it before any flag.
    pub fn positional(&mut self) -> Option<String> {
        (!self.rest.is_empty() && !self.rest[0].starts_with("--")).then(|| self.rest.remove(0))
    }

    pub fn flag(&mut self, flag: &str) -> bool {
        let before = self.rest.len();
        self.rest.retain(|a| a != flag);
        self.rest.len() != before
    }

    pub fn required(&mut self, flag: &str) -> Result<String, String> {
        self.take(flag)?
            .ok_or_else(|| format!("{flag} is required"))
    }

    /// Refuse anything left over: a mistyped flag must not be ignored.
    pub fn finish(self) -> Result<(), String> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(format!("unrecognized arguments: {}", self.rest.join(" ")))
        }
    }

    pub fn parsed<T: std::str::FromStr>(&mut self, flag: &str, default: T) -> Result<T, String> {
        match self.take(flag)? {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("{flag}: cannot parse {v:?}")),
        }
    }
}

/// `protocol:ID`, `messages:PATH`, `text:PATH` or `corpus:N`.
pub fn parse_prompt(s: &str) -> Result<PromptSource, String> {
    match s.split_once(':') {
        Some(("protocol", id)) => Ok(PromptSource::Protocol(id.to_string())),
        Some(("messages", p)) => Ok(PromptSource::MessagesFile(PathBuf::from(p))),
        Some(("text", p)) => Ok(PromptSource::TextFile(PathBuf::from(p))),
        Some(("corpus", n)) => Ok(PromptSource::Corpus(
            n.parse().map_err(|_| format!("corpus length {n:?}"))?,
        )),
        Some(("chat", p)) => Ok(PromptSource::Chat(PathBuf::from(p))),
        _ => Err(format!(
            "prompt {s:?}: use protocol:<case>, messages:<path>, text:<path>, corpus:<tokens> \
             or chat:<path>"
        )),
    }
}

pub fn parse_slots(s: &str) -> Result<Slots, String> {
    if s == "auto" {
        return Ok(Slots::Auto);
    }
    let n: u32 = s.parse().map_err(|_| format!("slots {s:?}"))?;
    if !crate::knobs::ALLOWED_SLOTS.contains(&n) {
        return Err(format!(
            "slots {n}: allowed {:?}",
            crate::knobs::ALLOWED_SLOTS
        ));
    }
    Ok(Slots::Fixed(n as usize))
}

pub fn parse_residency(s: &str) -> Result<Residency, String> {
    match s {
        "auto" => Ok(Residency::Auto),
        "streamed" => Ok(Residency::Streamed),
        "mapped" => Ok(Residency::Mapped),
        "resident" => Ok(Residency::Resident),
        _ => Err(format!(
            "residency {s:?}: auto, streamed, mapped or resident"
        )),
    }
}

/// `KEY=VALUE`, where KEY is a full `TURBOSPARK_*` name or a knob's short
/// name from the registry.
pub fn parse_env(s: &str) -> Result<(String, String), String> {
    let (k, v) = s
        .split_once('=')
        .ok_or_else(|| format!("{s:?}: expected KEY=VALUE"))?;
    let key = if k.starts_with("TURBOSPARK_") {
        k.to_string()
    } else if let Some(knob) = knobs::by_name(k) {
        knob.env.to_string()
    } else {
        return Err(format!(
            "{k:?} is neither a TURBOSPARK_* variable nor a known knob name"
        ));
    };
    Ok((key, v.to_string()))
}

/// `NAME[@SLOTS/RESIDENCY][~DRAFTER:BLOCK[a]][:KEY=VALUE,KEY=VALUE]`. Open parameters default
/// to the command's; the common env goes to every arm.
pub fn parse_arm(
    s: &str,
    open: OpenParams,
    common: &BTreeMap<String, String>,
) -> Result<Arm, String> {
    // `~DRAFTER:BLOCK[a]` runs the arm through the speculative loop and
    // `~hog:THREADS` runs it under controlled contention. Each sits before
    // any `:KEY=V` list and has its own ':', so split the modifiers off
    // first and carry their env tail back to the main part.
    let mut segments = s.split('~');
    let mut main = segments.next().unwrap_or("").to_string();
    let mut speculation = None;
    let mut contention = None;
    let mut ballast_gib = None;
    let mut cold = false;
    let add_env = |main: &mut String, env: &str| {
        main.push(if main.contains(':') { ',' } else { ':' });
        main.push_str(env);
    };
    for seg in segments {
        // `~cold` takes no value, so its env tail follows one ':' (or two,
        // as if after an empty value).
        if let Some(tail) = seg.strip_prefix("cold") {
            if tail.is_empty() || tail.starts_with(':') {
                cold = true;
                let env = tail.trim_start_matches(':');
                if !env.is_empty() {
                    add_env(&mut main, env);
                }
                continue;
            }
        }
        let mut it = seg.splitn(3, ':');
        let kind = it.next().unwrap_or("");
        let value = it.next().ok_or_else(|| {
            format!(
                "arm {s:?}: a ~ modifier is ~DRAFTER:BLOCK, ~hog:THREADS, ~ballast:GIB or ~cold"
            )
        })?;
        if kind == "ballast" {
            let gib: u32 = value
                .parse()
                .ok()
                .filter(|&n| (1..=crate::workload::MAX_BALLAST_GIB).contains(&n))
                .ok_or_else(|| {
                    format!(
                        "arm {s:?}: ballast {value:?} must be 1..={} GiB",
                        crate::workload::MAX_BALLAST_GIB
                    )
                })?;
            ballast_gib = Some(gib);
        } else if kind == "hog" {
            let threads: usize = value
                .parse()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("arm {s:?}: hog threads {value:?} must be positive"))?;
            contention = Some(crate::workload::Contention {
                hog_threads: threads,
            });
        } else {
            speculation = Some(parse_speculation(&format!("{kind}:{value}"))?);
        }
        if let Some(env) = it.next() {
            add_env(&mut main, env);
        }
    }
    let s = main.as_str();
    let (head, rest) = s.split_once(':').unwrap_or((s, ""));
    // `NAME@SLOTS/RESIDENCY` overrides the shared open parameters for this
    // arm, so one interleaved session can compare slot counts and residency.
    let (name, open) = match head.split_once('@') {
        None => (head, open),
        Some((name, o)) => {
            let (slots, residency) = o
                .split_once('/')
                .ok_or_else(|| format!("arm {head:?}: open parameters are SLOTS/RESIDENCY"))?;
            (
                name,
                OpenParams {
                    slots: parse_slots(slots)?,
                    residency: parse_residency(residency)?,
                },
            )
        }
    };
    crate::paths::validate_name(name)?;
    let mut env = common.clone();
    // A segment without '=' continues the previous value, so a value that
    // itself holds commas (`adaptive_depth=3,1,1,2`) stays one variable.
    let mut pairs: Vec<String> = Vec::new();
    for seg in rest.split(',').filter(|seg| !seg.is_empty()) {
        match pairs.last_mut() {
            Some(last) if !seg.contains('=') => {
                last.push(',');
                last.push_str(seg);
            }
            _ => pairs.push(seg.to_string()),
        }
    }
    for kv in &pairs {
        let (k, v) = parse_env(kv)?;
        env.insert(k, v);
    }
    Ok(Arm {
        name: name.to_string(),
        env,
        open,
        speculation,
        expect_engaged: Vec::new(),
        contention,
        ballast_gib,
        cold,
    })
}

/// `mtp:2`, `dflash:7`, `auto:4`, with a trailing `a` for adaptive depth
/// (`mtp:4a`).
pub fn parse_speculation(s: &str) -> Result<crate::workload::Speculation, String> {
    use crate::workload::{Drafter, Speculation};
    let (d, b) = s
        .split_once(':')
        .ok_or_else(|| format!("speculation {s:?}: DRAFTER:BLOCK, e.g. mtp:2"))?;
    let drafter = match d {
        "auto" => Drafter::Auto,
        "mtp" => Drafter::Mtp,
        "dflash" => Drafter::Dflash,
        _ => return Err(format!("drafter {d:?}: auto, mtp or dflash")),
    };
    let (b, adaptive) = match b.strip_suffix('a') {
        Some(b) => (b, true),
        None => (b, false),
    };
    let block: usize = b.parse().map_err(|_| format!("block {b:?}"))?;
    if block == 0 {
        return Err("block must be at least 1".into());
    }
    Ok(Speculation {
        drafter,
        block,
        adaptive,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_and_finish() {
        let mut a = Args::new(
            ["--model", "m", "--env", "A=1", "--env", "B=2", "--x"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        );
        assert_eq!(a.take("--model").unwrap().as_deref(), Some("m"));
        assert_eq!(a.take_all("--env").unwrap(), vec!["A=1", "B=2"]);
        assert!(a.finish().is_err(), "leftover --x must be refused");
    }

    #[test]
    fn arms_accept_short_knob_names() {
        let arm = parse_arm(
            "off:prefill_steel=0",
            OpenParams::default(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(arm.env["TURBOSPARK_PREFILL_STEEL"], "0");
        assert!(parse_arm("x:PATH=/bin", OpenParams::default(), &BTreeMap::new()).is_err());
        assert!(parse_arm("bad name", OpenParams::default(), &BTreeMap::new()).is_err());
    }

    #[test]
    fn arms_can_override_open_parameters() {
        let arm = parse_arm("s32@32/streamed", OpenParams::default(), &BTreeMap::new()).unwrap();
        assert_eq!(arm.name, "s32");
        assert_eq!(arm.open.slots, Slots::Fixed(32));
        assert_eq!(arm.open.residency, Residency::Streamed);
        let arm = parse_arm(
            "m@auto/mapped:prefill_steel=0",
            OpenParams::default(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(arm.open.residency, Residency::Mapped);
        assert_eq!(arm.env["TURBOSPARK_PREFILL_STEEL"], "0");
        assert!(parse_arm("x@32", OpenParams::default(), &BTreeMap::new()).is_err());
    }

    #[test]
    fn arms_can_speculate() {
        let a = parse_arm("mtp2~mtp:2", OpenParams::default(), &BTreeMap::new()).unwrap();
        assert_eq!(a.name, "mtp2");
        assert_eq!(a.speculation.as_ref().unwrap().block, 2);
        let a = parse_arm(
            "d7@16/streamed~dflash:7a:prefill_steel=0",
            OpenParams::default(),
            &BTreeMap::new(),
        )
        .unwrap();
        let sp = a.speculation.unwrap();
        assert!(sp.adaptive && sp.block == 7);
        assert_eq!(a.open.slots, Slots::Fixed(16));
        assert_eq!(a.env["TURBOSPARK_PREFILL_STEEL"], "0");
        assert!(parse_arm("x~mtp:0", OpenParams::default(), &BTreeMap::new()).is_err());
        let a = parse_arm(
            "t~mtp:4a:adaptive_depth=3,1,1,2,prefill_steel=0",
            OpenParams::default(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(a.env["TURBOSPARK_ADAPTIVE_DEPTH"], "3,1,1,2");
        assert_eq!(a.env["TURBOSPARK_PREFILL_STEEL"], "0");
        assert!(parse_arm("x~eagle:2", OpenParams::default(), &BTreeMap::new()).is_err());
    }

    #[test]
    fn arms_can_run_under_a_hog() {
        let a = parse_arm("hog8~hog:8", OpenParams::default(), &BTreeMap::new()).unwrap();
        assert_eq!(a.contention.unwrap().hog_threads, 8);
        assert!(a.speculation.is_none());
        let a = parse_arm(
            "split~hog:4:ane_prefill=split",
            OpenParams::default(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(a.contention.unwrap().hog_threads, 4);
        assert_eq!(a.env["TURBOSPARK_ANE_PREFILL"], "split");
        let a = parse_arm(
            "both:prefill_steel=0~mtp:2~hog:2",
            OpenParams::default(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(a.speculation.as_ref().unwrap().block, 2);
        assert_eq!(a.contention.unwrap().hog_threads, 2);
        assert_eq!(a.env["TURBOSPARK_PREFILL_STEEL"], "0");
        assert!(parse_arm("x~hog:0", OpenParams::default(), &BTreeMap::new()).is_err());
        assert!(parse_arm("x~hog", OpenParams::default(), &BTreeMap::new()).is_err());
        let plain = parse_arm("base", OpenParams::default(), &BTreeMap::new()).unwrap();
        assert!(plain.contention.is_none());
    }

    #[test]
    fn a_cold_arm_takes_an_env_tail() {
        for (spec, env) in [
            ("x~cold", None),
            ("x~cold:prefill_steel=0", Some("0")),
            ("x~cold::prefill_steel=0", Some("0")),
            ("x~mtp:2~cold:prefill_steel=0", Some("0")),
            ("x~cold:prefill_steel=0~mtp:2", Some("0")),
        ] {
            let a = parse_arm(spec, OpenParams::default(), &BTreeMap::new())
                .unwrap_or_else(|e| panic!("{spec}: {e}"));
            assert!(a.cold, "{spec}");
            assert_eq!(a.name, "x", "{spec}");
            assert_eq!(a.speculation.is_some(), spec.contains("mtp"), "{spec}");
            assert_eq!(
                a.env.get("TURBOSPARK_PREFILL_STEEL").map(String::as_str),
                env,
                "{spec}"
            );
        }
        assert!(parse_arm("x~cold:nope", OpenParams::default(), &BTreeMap::new()).is_err());
        assert!(parse_arm("x~colder:2", OpenParams::default(), &BTreeMap::new()).is_err());
    }

    #[test]
    fn slots_and_prompts() {
        assert_eq!(parse_slots("auto").unwrap(), Slots::Auto);
        assert_eq!(parse_slots("32").unwrap(), Slots::Fixed(32));
        assert!(parse_slots("33").is_err());
        assert_eq!(
            parse_prompt("protocol:long-synthesis").unwrap(),
            PromptSource::Protocol("long-synthesis".into())
        );
        assert!(parse_prompt("long-synthesis").is_err());
        assert_eq!(
            parse_prompt("chat:c.json").unwrap(),
            PromptSource::Chat("c.json".into())
        );
    }
}
