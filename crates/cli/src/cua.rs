//! `turbospark cua`: one computer-use step from a SkyCUA install. Prints the
//! action as JSON and carries nothing out.

use std::path::PathBuf;
use std::process::ExitCode;

/// How `turbospark` names this to `turbospark-check`.
pub(crate) const VERB: &str = "cua";

const USAGE: &str = "\
usage: turbospark cua --model DIR|ALIAS --task TEXT --image FILE [OPTIONS]

Looks at a screenshot and prints the next step of the task as JSON: a click, a
drag, text to type and so on. It never carries the step out. Points run from 0
to 1 across the screenshot.

Required:
    --model DIR|ALIAS     a SkyCUA install (turbospark pull skycua-27b)
    --task TEXT           what to do
    --image FILE          the screen now, PNG or JPEG

Options:
    --domain NAME         desktop (default), browser, mobile, or grounding,
                          which finds what the task names
    --mode NAME           skycua_fast (default) decides in one pass;
                          skycua_dual asks the reasoning route when unsure;
                          native_think and native_no_think use only that route
    --max-context N|auto  context window (default 16384)
    --load-guard TIER     as for turbospark run
    -h, --help            show this help

Exit status: 0 with an action, 1 when the model gave none that is usable (the
JSON says why) or the run failed, 2 for a bad command line.
";

/// Room for the longest first step: the tools, a full-size screenshot and the
/// reasoning route's whole budget. `auto` would size the cache for a
/// conversation this command never has.
const CONTEXT: &str = "16384";

#[derive(Debug, PartialEq)]
struct Args {
    model: String,
    task: String,
    image: PathBuf,
    domain: String,
    mode: String,
    /// Flags `turbospark-check` already knows.
    session: Vec<String>,
}

fn parse(args: &[String]) -> Result<Option<Args>, String> {
    let (mut model, mut task, mut image) = (None, None, None);
    let (mut domain, mut mode) = ("desktop".to_string(), "skycua_fast".to_string());
    let (mut context, mut guard) = (CONTEXT.to_string(), None);
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(None);
        }
        let (flag, joined) = match arg.split_once('=') {
            Some((flag, value)) if arg.starts_with("--") => (flag, Some(value.to_string())),
            _ => (arg.as_str(), None),
        };
        let known = [
            "--model",
            "--task",
            "--image",
            "--domain",
            "--mode",
            "--max-context",
            "--load-guard",
        ];
        if !known.contains(&flag) {
            return Err(format!("unknown option {arg}"));
        }
        let value = joined.or_else(|| it.next().cloned());
        let value = value.ok_or_else(|| format!("{flag} needs a value"))?;
        match flag {
            "--model" => model = Some(value),
            "--task" => task = Some(value),
            "--image" => image = Some(PathBuf::from(value)),
            "--domain" => domain = value,
            "--mode" => mode = value,
            "--max-context" => context = value,
            _ => guard = Some(value),
        }
    }
    let mut session = vec!["--max-context".to_string(), context];
    if let Some(guard) = guard {
        session.extend(["--load-guard".to_string(), guard]);
    }
    Ok(Some(Args {
        model: model.ok_or("--model is required")?,
        task: task.ok_or("--task is required")?,
        image: image.ok_or("--image is required")?,
        domain,
        mode,
        session,
    }))
}

pub(crate) fn main(args: &[String]) -> ExitCode {
    let args = match parse(args) {
        Ok(Some(args)) => args,
        Ok(None) => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(why) => {
            eprintln!("{why}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    run(&args)
}

#[cfg(not(target_os = "macos"))]
fn run(_: &Args) -> ExitCode {
    eprintln!("turbospark cua needs macOS and a Metal device");
    ExitCode::from(1)
}

#[cfg(target_os = "macos")]
fn run(args: &Args) -> ExitCode {
    // Everything that can be wrong with the request is checked before the
    // model is opened.
    let (request, session) = match request(args) {
        Ok(parsed) => parsed,
        Err(why) => {
            eprintln!("{why}");
            return ExitCode::from(2);
        }
    };
    match act(&request, &session) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(why) => {
            eprintln!("{why}");
            ExitCode::from(1)
        }
    }
}

#[cfg(target_os = "macos")]
fn request(
    args: &Args,
) -> Result<
    (
        runtime::skycua::types::ActRequest,
        invocation::InvocationRequest,
    ),
    String,
> {
    use runtime::skycua::actions::Domain;
    use runtime::skycua::types::{ActRequest, Frame, Mode};
    let domain = Domain::parse(&args.domain)
        .ok_or_else(|| format!("--domain {} is not a known domain", args.domain))?;
    let mode = Mode::parse(&args.mode)
        .ok_or_else(|| format!("--mode {} is not a known mode", args.mode))?;
    let bytes = std::fs::read(&args.image).map_err(|e| format!("{}: {e}", args.image.display()))?;
    let frame = Frame::encoded(bytes).map_err(|e| format!("{}: {e}", args.image.display()))?;
    let mut request = ActRequest::new(args.task.clone(), domain, frame);
    request.mode = mode;

    // The prompt is never run: it only makes a complete command line.
    let mut line = vec!["--model".to_string(), args.model.clone()];
    line.extend(["--prompt", "-", "--speculative", "off"].map(str::to_string));
    line.extend(args.session.iter().cloned());
    match invocation::parse(&line) {
        invocation::ParseOutcome::Success(session) => Ok((request, session)),
        other => Err(invocation::stream_routing(&other)
            .diagnostic
            .unwrap_or_else(|| "invalid options".to_string())),
    }
}

/// Prints the result, and returns whether it holds an action.
#[cfg(target_os = "macos")]
fn act(
    request: &runtime::skycua::types::ActRequest,
    session: &invocation::InvocationRequest,
) -> Result<bool, String> {
    use runtime::skycua::{types::Status, CuaPolicy};
    let dir = catalog::resolve_model_arg(&session.model);
    let mut open = crate::generate::open_session(session)?;
    let mut policy = CuaPolicy::open(&mut open.runner, &open.tokenizer, &dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    let result = policy
        .act(
            &mut open.runner,
            &open.tokenizer,
            open.max_context,
            request,
            &|| false,
        )
        .map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
    println!("{json}");
    Ok(result.status == Status::Ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(line: &str) -> Result<Option<Args>, String> {
        let args: Vec<String> = line.split_whitespace().map(str::to_string).collect();
        parse(&args)
    }

    #[test]
    fn a_short_line_gets_the_fast_desktop_route() {
        let args = parsed("--model m --task go --image=s.png")
            .unwrap()
            .unwrap();
        assert_eq!((&*args.domain, &*args.mode), ("desktop", "skycua_fast"));
        assert_eq!(args.session, ["--max-context", CONTEXT]);
        let line = "--model m --task go --image s.png --max-context auto --load-guard strict";
        let args = parsed(line).unwrap().unwrap();
        let want = ["--max-context", "auto", "--load-guard", "strict"];
        assert_eq!(args.session, want);
    }

    #[test]
    fn a_line_it_cannot_run_says_which_part() {
        for (line, why) in [
            ("--task go --image s.png", "--model is required"),
            ("--model m --image s.png", "--task is required"),
            ("--model m --task go", "--image is required"),
            ("--model m --task", "--task needs a value"),
            ("--model m --execute yes", "unknown option --execute"),
            ("m --task go", "unknown option m"),
        ] {
            assert_eq!(parsed(line).unwrap_err(), why, "{line}");
        }
        assert_eq!(parsed("--task go --help"), Ok(None));
    }
}
