use std::process::Command;

fn turbospark() -> Command {
    Command::new(env!("CARGO_BIN_EXE_turbospark"))
}

#[test]
fn turbospark_help_prints_usage() {
    let output = turbospark().arg("--help").output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    for command in [
        "run MODEL [PROMPT]",
        "pull NAME...",
        "ls",
        "rm NAME...",
        "serve",
        "start | stop | restart",
        "status | ps",
        "launch AGENT",
        "doctor",
    ] {
        assert!(
            stdout.contains(command),
            "help lacks {command:?}:\n{stdout}"
        );
    }
    // Piped, so plain: color is for terminals only.
    assert!(!stdout.contains('\u{1b}'), "escape codes in piped help");
}

#[test]
fn turbospark_version_prints_version() {
    let output = turbospark().arg("--version").output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.starts_with("turbospark "));
}

#[test]
fn turbospark_run_help() {
    let output = turbospark().args(["run", "--help"]).output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("turbospark run <MODEL>"), "{stdout}");
    assert!(
        stdout.contains("--raw"),
        "run --help must explain --raw: {stdout}"
    );
}

#[test]
fn turbospark_status_when_stopped() {
    let home = isolated_home();
    let output = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .arg("status")
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("turbospark server") && stdout.contains("stopped"),
        "{stdout}"
    );

    let json = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .args(["status", "--json"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&home);
    let value: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(value["running"], false);
}

#[test]
fn turbospark_unknown_command_exits_two() {
    let output = turbospark().arg("nonexistent_subcmd").output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unknown command: nonexistent_subcmd"));

    let typo = turbospark().arg("pul").output().unwrap();
    assert_eq!(typo.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&typo.stderr).contains("turbospark pull"));
}

/// A hermetic store root: no daemon can be running there, and no model
/// resolves, whatever the invoking machine has under its real HOME.
fn isolated_home() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-agent-cli-{}-{}",
        std::process::id(),
        std::thread::current()
            .name()
            .unwrap_or("t")
            .replace("::", "-")
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fake_install(home: &std::path::Path, name: &str) -> std::path::PathBuf {
    let dir = home.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("manifest.json"), "{}").unwrap();
    dir
}

#[test]
fn turbospark_start_agent_dry_run_and_instructions() {
    let home = isolated_home();
    let output = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .args(["start", "claude", "--dry-run"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&home);
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("ANTHROPIC_BASE_URL"));
    assert!(stdout.contains("\"ANTHROPIC_BASE_URL\":\"http://127.0.0.1:8080\""));
    assert!(!stdout.contains("\"ANTHROPIC_BASE_URL\":\"http://127.0.0.1:8080/v1\""));
    assert!(stdout.contains("\"CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY\":\"true\""));
    assert!(stdout.contains("\"CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT\":\"1\""));
    assert!(stdout.contains("claude --settings"));
    // No model was named and no server is running, so no slot is set.
    assert!(!stdout.contains("ANTHROPIC_MODEL"));
}

#[test]
fn turbospark_start_agent_dry_run_with_model_prints_concrete_plan() {
    let home = isolated_home();
    let install = fake_install(&home, "gemma4.gturbo");
    let output = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .args([
            "start",
            "claude",
            "--model",
            install.to_str().unwrap(),
            "--dry-run",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Every tier slot carries the advertised alias of the named install.
    assert!(stdout.contains("\"ANTHROPIC_MODEL\":\"claude-turbospark-gemma4.gturbo\""));
    assert!(stdout.contains("\"ANTHROPIC_SMALL_FAST_MODEL\":\"claude-turbospark-gemma4.gturbo\""));

    let codex = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .args([
            "start",
            "codex",
            "--model",
            install.to_str().unwrap(),
            "--dry-run",
        ])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&home);
    assert!(codex.status.success());
    let stdout_codex = String::from_utf8_lossy(&codex.stdout);
    assert!(
        stdout_codex.contains(r#"model_provider="turbospark""#),
        "{stdout_codex}"
    );
    assert!(stdout_codex.contains(r#"wire_api="responses""#));
    assert!(stdout_codex.contains("-m x.gturbo") || stdout_codex.contains("-m gemma4.gturbo"));
}

/// Dry-run stdout lands in transcripts and CI logs, so a real key must not
/// appear there on any agent's branch. One agent per `print_plan` arm.
#[test]
fn turbospark_start_agent_dry_run_masks_an_exported_key() {
    const SECRET: &str = "sentinel-secret-value";
    let home = isolated_home();
    let plan = |agent: &str, key: Option<&str>| {
        // A user's own Anthropic credential would divert the claude arm away
        // from the line under test.
        let mut cmd = turbospark();
        cmd.env("TURBOSPARK_HOME", &home)
            .env_remove("ANTHROPIC_API_KEY")
            .env_remove("ANTHROPIC_AUTH_TOKEN")
            .env_remove("TURBOSPARK_API_KEY")
            .args(["start", agent, "--dry-run"]);
        if let Some(key) = key {
            cmd.env("TURBOSPARK_API_KEY", key);
        }
        cmd.output().unwrap()
    };
    let cases = [
        ("claude", "ANTHROPIC_API_KEY"),
        ("codex", "TURBOSPARK_API_KEY"),
        ("opencode", "OPENAI_API_KEY"),
    ];
    for (agent, var) in cases {
        let masked = plan(agent, Some(SECRET));
        assert!(masked.status.success(), "{agent}");
        let stdout = String::from_utf8_lossy(&masked.stdout);
        assert!(
            !stdout.contains(SECRET),
            "{agent} leaked the key:\n{stdout}"
        );
        assert!(
            stdout.contains(&format!("{var}=<set from env>")),
            "{agent}:\n{stdout}"
        );
        assert!(
            !String::from_utf8_lossy(&masked.stderr).contains(SECRET),
            "{agent} leaked the key on stderr"
        );

        // The placeholder is not a secret and tells the user what the agent
        // will really receive, so it stays visible.
        let placeholder = plan(agent, None);
        assert!(placeholder.status.success(), "{agent}");
        let stdout = String::from_utf8_lossy(&placeholder.stdout);
        assert!(
            stdout.contains(&format!("{var}=local")),
            "{agent}:\n{stdout}"
        );
    }
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn turbospark_model_then_agent_launches_the_same_way() {
    let home = isolated_home();
    let install = fake_install(&home, "x.gturbo");
    let model = install.to_str().unwrap().to_string();
    let direct = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .args(["start", "codex", "--model", &model, "--dry-run"])
        .output()
        .unwrap();
    let sugar = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .args([&model, "codex", "--dry-run"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&home);
    assert!(direct.status.success());
    assert!(sugar.status.success());
    let stdout = String::from_utf8_lossy(&sugar.stdout);
    assert!(stdout.contains("-m x.gturbo"), "{stdout}");
    // The two spellings produce the same plan.
    assert_eq!(
        String::from_utf8_lossy(&direct.stdout).replace(&model, "M"),
        stdout.replace(&model, "M")
    );
}

#[test]
fn turbospark_start_agent_without_model_or_server_refuses() {
    let home = isolated_home();
    let output = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .env("PATH", agent_on_path(&home, "dsh", "exit 0"))
        .args(["start", "dsh"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&home);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("no turbospark server is running"),
        "{stderr}"
    );
    assert!(stderr.contains("--model"));
}

/// A listener this launcher did not start can answer /health on the port
/// (another user's process on a shared machine). Handing the agent's
/// prompts and code context to it is refused, not done "as-is".
#[test]
fn turbospark_start_agent_refuses_an_unverified_listener_on_the_port() {
    use std::io::{Read, Write};
    let home = isolated_home();
    let model = home.join("fake-install");
    std::fs::create_dir_all(&model).unwrap();
    // Only a stub `dsh` is on PATH, so a real one (or a PATH
    // turbospark-server) stays out of the run; the squatter is the only thing
    // that can make this succeed.
    let agent_path = agent_on_path(&home, "dsh", "exit 0");

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let served = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let served_in = served.clone();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            served_in.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
        }
    });

    let output = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .env("PATH", &agent_path)
        .env_remove("TURBOSPARK_API_KEY")
        .args([
            "start",
            "dsh",
            "--model",
            model.to_str().unwrap(),
            "--port",
            &port.to_string(),
        ])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&home);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The squatter really was probed, so a pass is not a missed listener.
    assert!(
        served.load(std::sync::atomic::Ordering::SeqCst) > 0,
        "{stderr}"
    );
    assert_eq!(output.status.code(), Some(1), "{stdout}\n{stderr}");
    assert!(
        !stdout.contains("Connecting dsh"),
        "launched against the squatter:\n{stdout}"
    );
    assert!(stderr.contains(&format!("port {port}")), "{stderr}");
}

#[test]
fn turbospark_start_agent_with_unknown_model_refuses() {
    let home = isolated_home();
    let output = turbospark()
        .env("TURBOSPARK_HOME", &home)
        .args(["start", "claude", "--model", "no-such-install", "--dry-run"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&home);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("no such install: no-such-install"),
        "{stderr}"
    );
}

/// `turbospark` with an isolated store and the given args, plain output.
fn isolated(home: &std::path::Path, args: &[&str]) -> std::process::Output {
    turbospark()
        .env("TURBOSPARK_HOME", home)
        .env("TURBOSPARK_TEST_CHIP", "Apple M4 Max")
        .env_remove("CLICOLOR_FORCE")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn ls_on_an_empty_store_says_so_and_json_is_an_empty_array() {
    let home = isolated_home();
    let text = isolated(&home, &["ls"]);
    let json = isolated(&home, &["ls", "--json"]);
    let _ = std::fs::remove_dir_all(&home);
    assert!(text.status.success());
    assert!(String::from_utf8_lossy(&text.stdout).contains("No models installed yet"));
    let value: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(value, serde_json::json!([]));
}

#[test]
fn search_and_show_take_tags_and_speak_user_words() {
    let home = isolated_home();
    let search = isolated(&home, &["search", "qwen3.6"]);
    let show = isolated(&home, &["show", "qwen3.6:35b", "--json"]);
    let miss = isolated(&home, &["show", "qwen3.6:99b"]);
    let _ = std::fs::remove_dir_all(&home);

    let stdout = String::from_utf8_lossy(&search.stdout);
    assert!(
        stdout.contains("qwen36") && stdout.contains("tested"),
        "{stdout}"
    );
    assert!(
        !stdout.contains("frozen gate"),
        "maintainer wording leaked: {stdout}"
    );

    let value: serde_json::Value = serde_json::from_slice(&show.stdout).unwrap();
    assert_eq!(value["alias"], "qwen36");
    assert!(value["tags"]
        .as_array()
        .unwrap()
        .contains(&"qwen3.6:35b".into()));
    assert_eq!(value["installed"], serde_json::Value::Null);

    assert_eq!(miss.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&miss.stderr).contains("qwen36"));
}

/// `text` without its `ESC [ ... m` sequences.
fn without_color(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some((plain, styled)) = rest.split_once("\u{1b}[") {
        out.push_str(plain);
        rest = styled.split_once('m').expect("a complete sequence").1;
    }
    out + rest
}

/// Color must not move a column: the labels are padded by what is seen, not
/// by the escape bytes around them.
#[cfg(unix)]
#[test]
fn show_and_status_line_up_the_same_with_color_and_without() {
    let home = isolated_home();
    // A server that is "running" as far as the pid and meta files say. Port
    // 1 answers nothing, so it stays in the starting state.
    let _daemon = FakeDaemon::record(&home, 1, "qwen36".as_ref());

    for args in [&["show", "qwen36"][..], &["status"]] {
        let view = |color: bool| {
            let mut command = turbospark();
            command
                .env("TURBOSPARK_HOME", &home)
                .env_remove("CLICOLOR_FORCE")
                .env_remove("NO_COLOR")
                .args(args);
            match color {
                true => command.env("CLICOLOR_FORCE", "1"),
                false => command.env("NO_COLOR", "1"),
            };
            let output = command.output().unwrap();
            assert!(output.status.success(), "{args:?}");
            String::from_utf8(output.stdout).unwrap()
        };
        let (plain, colored) = (view(false), view(true));
        assert!(colored.contains('\u{1b}'), "{args:?} printed no color");
        assert!(plain.contains("qwen36"), "{plain}");
        assert_eq!(without_color(&colored), plain, "{args:?}");
    }
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn pull_refuses_an_unknown_name_before_any_download() {
    let home = isolated_home();
    let output = isolated(&home, &["pull", "qwen36", "definitely-not-a-model"]);
    let installed = home.join("models").exists();
    let _ = std::fs::remove_dir_all(&home);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("definitely-not-a-model"));
    assert!(
        !installed,
        "a valid first name must not download before the typo is caught"
    );
}

#[test]
fn run_names_close_models_for_an_unknown_one() {
    let home = isolated_home();
    let output = isolated(&home, &["run", "qwen3.66", "hi"]);
    let _ = std::fs::remove_dir_all(&home);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("no model named \"qwen3.66\""), "{stderr}");
}

#[test]
fn completions_render_for_zsh() {
    let output = turbospark().args(["completions", "zsh"]).output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("#compdef turbospark"));
    assert!(stdout.contains("doctor"));
}

#[test]
fn run_hides_the_resolved_request_and_direct_check_still_prints_it() {
    // A path model is passed through untouched, so this reaches
    // turbospark-check without an install; generation then fails (exit 1)
    // after the point where the printout would have been.
    let missing = std::env::temp_dir().join("turbospark-front-door-no-such.gturbo");
    let missing = missing.to_str().unwrap();

    let front = turbospark()
        .args(["run", missing, "hi", "--max-new", "1"])
        .output()
        .unwrap();
    let front_out = String::from_utf8_lossy(&front.stdout);
    assert!(
        !front_out.contains("resolved invocation:"),
        "turbospark run printed the request dump:\n{front_out}"
    );

    let direct = Command::new(env!("CARGO_BIN_EXE_turbospark-check"))
        .args(["--model", missing, "--prompt", "hi", "--max-new", "1"])
        .env_remove("TURBOSPARK_HIDE_RESOLVED_REQUEST")
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&direct.stdout).contains("resolved invocation:"));
}

fn script(path: &std::path::Path, body: &str) {
    std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

/// A directory holding only a stub agent, to use as PATH.
fn agent_on_path(home: &std::path::Path, agent: &str, body: &str) -> std::path::PathBuf {
    let dir = home.join("agents");
    std::fs::create_dir_all(&dir).unwrap();
    script(&dir.join(agent), body);
    dir
}

/// The front door runs the `turbospark-server` beside it, so a link to it in
/// its own directory takes a stub server there.
#[cfg(unix)]
fn beside_stub_server(home: &std::path::Path, body: &str) -> Command {
    let dir = home.join("bin");
    std::fs::create_dir_all(&dir).unwrap();
    let exe = dir.join("turbospark");
    let built = env!("CARGO_BIN_EXE_turbospark");
    // Not over an earlier link: a copy onto it would empty the built binary.
    if !exe.exists() && std::fs::hard_link(built, &exe).is_err() {
        std::fs::copy(built, &exe).unwrap();
    }
    script(&dir.join("turbospark-server"), body);
    let mut command = Command::new(exe);
    command.env("TURBOSPARK_HOME", home);
    command.env_remove("TURBOSPARK_API_KEY");
    command
}

/// Runs `command`, and ends it when it is still waiting after 25 seconds.
#[cfg(unix)]
fn run_bounded(command: &mut Command) -> (Option<i32>, String) {
    use std::io::Read;
    use std::process::Stdio;
    let mut child = command
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stderr.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = pipe.read_to_string(&mut text);
        text
    });
    let started = std::time::Instant::now();
    let code = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status.code();
        }
        if started.elapsed() > std::time::Duration::from_secs(25) {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    (code, reader.join().unwrap())
}

/// Answers every request with 200 for the life of the test.
#[cfg(unix)]
fn healthy_listener() -> u16 {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
        }
    });
    port
}

#[cfg(unix)]
fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

/// `/bin/sleep` under the server's name, which is how the CLI tells its server
/// from a process that got a recycled pid. macOS kills a copy of a system
/// binary that keeps Apple's signature, so it is signed again, ad hoc.
#[cfg(unix)]
fn sleeping_server(home: &std::path::Path) -> std::path::PathBuf {
    let dir = home.join("sleeping");
    std::fs::create_dir_all(&dir).unwrap();
    let program = dir.join("turbospark-server");
    if !program.exists() {
        std::fs::copy("/bin/sleep", &program).unwrap();
        if cfg!(target_os = "macos") {
            let signed = Command::new("/usr/bin/codesign")
                .args(["--force", "--sign", "-"])
                .arg(&program)
                .output()
                .unwrap();
            assert!(signed.status.success(), "{signed:?}");
        }
    }
    assert!(Command::new(&program).arg("0").status().unwrap().success());
    program
}

/// A process recorded as the background server. Reaped as soon as it ends, as
/// a real daemon's parent would, and `exited` says whether it did.
#[cfg(unix)]
struct FakeDaemon {
    pid: i32,
    exited: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(unix)]
impl FakeDaemon {
    fn record(home: &std::path::Path, port: u16, model: &std::path::Path) -> Self {
        let args = serde_json::json!(["--model", model]);
        Self::record_as(home, &sleeping_server(home), port, args)
    }

    fn record_as(
        home: &std::path::Path,
        program: &std::path::Path,
        port: u16,
        args: serde_json::Value,
    ) -> Self {
        let mut child = Command::new(program).arg("120").spawn().unwrap();
        let pid = child.id() as i32;
        let exited = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done = exited.clone();
        std::thread::spawn(move || {
            let _ = child.wait();
            done.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        let run = home.join("run");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(run.join("server.pid"), format!("{pid}\n")).unwrap();
        let meta = serde_json::json!({ "pid": pid, "port": port, "args": args });
        std::fs::write(run.join("server.meta"), meta.to_string()).unwrap();
        Self { pid, exited }
    }

    fn exited(&self) -> bool {
        self.exited.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[cfg(unix)]
impl Drop for FakeDaemon {
    fn drop(&mut self) {
        if !self.exited() {
            let _ = Command::new("/bin/kill").arg(self.pid.to_string()).status();
        }
    }
}

/// The launcher is the parent of the server it starts, so a server that dies
/// while opening stays a zombie, which `kill(pid, 0)` calls alive.
#[cfg(unix)]
#[test]
fn launch_reports_a_server_that_exits_while_opening() {
    let home = isolated_home();
    let model = fake_install(&home, "broken.gturbo");
    let (code, stderr) = run_bounded(
        beside_stub_server(&home, "/bin/sleep 1\necho the-install-is-broken\nexit 1")
            .env("PATH", agent_on_path(&home, "dsh", "exit 0"))
            .args(["launch", "dsh", "--port", &free_port().to_string()])
            .args(["--model", model.to_str().unwrap()]),
    );
    let _ = std::fs::remove_dir_all(&home);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("exited during startup"), "{stderr}");
    assert!(stderr.contains("the-install-is-broken"), "{stderr}");
}

#[cfg(unix)]
#[test]
fn launching_on_another_model_keeps_the_daemons_port() {
    let home = isolated_home();
    let (old, new) = (
        fake_install(&home, "a.gturbo"),
        fake_install(&home, "b.gturbo"),
    );
    let port = free_port();
    let daemon = FakeDaemon::record(&home, port, &old);
    let (_, stderr) = run_bounded(
        beside_stub_server(
            &home,
            "echo \"$@\" > \"$TURBOSPARK_HOME/server-args\"\nexit 1",
        )
        .env("PATH", agent_on_path(&home, "dsh", "exit 0"))
        .args(["launch", "dsh", "--model", new.to_str().unwrap()]),
    );
    let args = std::fs::read_to_string(home.join("server-args")).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&home);
    assert!(daemon.exited(), "the old server still runs: {stderr}");
    assert!(args.contains("b.gturbo"), "{args}{stderr}");
    assert!(args.contains(&format!("--port {port}")), "{args}{stderr}");
}

/// Moving to a port that something else holds is refused while the old server
/// still runs, not after it was stopped.
#[cfg(unix)]
#[test]
fn a_taken_port_is_refused_before_the_old_server_is_stopped() {
    let home = isolated_home();
    let (old, new) = (
        fake_install(&home, "a.gturbo"),
        fake_install(&home, "b.gturbo"),
    );
    let daemon = FakeDaemon::record(&home, free_port(), &old);
    let (code, stderr) = run_bounded(
        beside_stub_server(&home, "exit 1")
            .env("PATH", agent_on_path(&home, "dsh", "exit 0"))
            .args(["launch", "dsh", "--port", &healthy_listener().to_string()])
            .args(["--model", new.to_str().unwrap()]),
    );
    let recorded = home.join("run").join("server.pid").exists();
    let _ = std::fs::remove_dir_all(&home);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("unverified listener"), "{stderr}");
    assert!(!daemon.exited() && recorded, "the old server was stopped");
}

#[cfg(unix)]
#[test]
fn launch_passes_the_agents_exit_status_through() {
    let home = isolated_home();
    let model = fake_install(&home, "a.gturbo");
    let _daemon = FakeDaemon::record(&home, healthy_listener(), &model);
    let codes = [("exit 0", 0), ("exit 3", 3), ("kill -INT $$", 130)].map(|(body, want)| {
        let ran = run_bounded(
            turbospark()
                .env("TURBOSPARK_HOME", &home)
                .env("PATH", agent_on_path(&home, "dsh", body))
                .args(["launch", "dsh", "--model", model.to_str().unwrap()]),
        );
        (want, ran)
    });
    let _ = std::fs::remove_dir_all(&home);
    for (want, (code, stderr)) in codes {
        assert_eq!(code, Some(want), "{stderr}");
    }
}

#[cfg(unix)]
#[test]
fn a_missing_agent_fails_before_a_server_is_started() {
    let home = isolated_home();
    let model = fake_install(&home, "a.gturbo");
    let (code, stderr) = run_bounded(
        beside_stub_server(&home, "echo ran > \"$TURBOSPARK_HOME/server-ran\"\nexit 1")
            .env("PATH", home.join("nothing-here"))
            .args(["launch", "dsh", "--port", &free_port().to_string()])
            .args(["--model", model.to_str().unwrap()]),
    );
    let started = home.join("server-ran").exists();
    let _ = std::fs::remove_dir_all(&home);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("not found in PATH"), "{stderr}");
    assert!(
        !started,
        "a server was started for an agent that is missing"
    );
}

#[test]
fn launch_help_prints_the_launchers_own_help() {
    for flag in ["--help", "-h"] {
        let output = turbospark().args(["launch", flag]).output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "{stderr}");
        assert!(stdout.contains("Usage: turbospark launch"), "{stdout}");
        assert!(stdout.contains("launch codex --model"), "{stdout}");
    }
    let unknown = turbospark()
        .args(["launch", "--port", "9"])
        .output()
        .unwrap();
    assert_eq!(unknown.status.code(), Some(2));
}

/// A stub server that notes its arguments, directory and key, and then runs
/// under the server's name.
#[cfg(unix)]
fn recording_server(home: &std::path::Path) -> String {
    format!(
        "echo \"$@ in $(pwd -P) key=$TURBOSPARK_API_KEY\" >> \"$TURBOSPARK_HOME/starts\"\n\
         exec '{}' 120",
        sleeping_server(home).display()
    )
}

#[cfg(unix)]
fn starts(home: &std::path::Path) -> Vec<String> {
    let text = std::fs::read_to_string(home.join("starts")).unwrap_or_default();
    text.lines().map(str::to_string).collect()
}

#[cfg(unix)]
#[test]
fn a_bare_restart_starts_the_server_with_its_old_arguments() {
    let home = isolated_home().canonicalize().unwrap();
    let port = free_port().to_string();
    let stub = recording_server(&home);
    let run = |args: &[&str], dir: &std::path::Path| {
        run_bounded(beside_stub_server(&home, &stub).args(args).current_dir(dir))
    };
    let elsewhere = home.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    let started = run(&["start", "--model", "./m.gturbo", "--port", &port], &home);
    let restarted = run(&["restart"], &elsewhere);
    // New options replace the old ones.
    let changed = run(&["restart", "--model", "other"], &elsewhere);
    let stopped = run(&["stop"], &home);
    // Stopped: there is no server and no record of one to go by.
    let nothing = run(&["restart"], &home);
    let ran = starts(&home);
    let _ = std::fs::remove_dir_all(&home);
    for (code, stderr) in [started, restarted, changed, stopped] {
        assert_eq!(code, Some(0), "{stderr}");
    }
    let first = format!(
        "--model ./m.gturbo --port {port} in {} key=",
        home.display()
    );
    let second = format!("--model other in {} key=", elsewhere.display());
    assert_eq!(ran, [first.clone(), first, second]);
    assert_eq!(nothing.0, Some(1), "{}", nothing.1);
    assert!(nothing.1.contains("nothing to restart"), "{}", nothing.1);
}

/// The key is not recorded, so a bare restart cannot bring it back, and must
/// not bring the server back without it.
#[cfg(unix)]
#[test]
fn a_restart_does_not_drop_the_api_key() {
    let home = isolated_home().canonicalize().unwrap();
    let port = free_port().to_string();
    let stub = recording_server(&home);
    let command = |args: &[&str]| {
        let mut c = beside_stub_server(&home, &stub);
        c.args(args).current_dir(&home);
        c
    };
    let started = run_bounded(&mut command(&[
        "start",
        "--model",
        "m",
        "--port",
        &port,
        "--api-key",
        "k1",
    ]));
    let pid = std::fs::read_to_string(home.join("run/server.pid"));
    let refused = run_bounded(&mut command(&["restart"]));
    let still = std::fs::read_to_string(home.join("run/server.pid"));
    let count = starts(&home).len();
    let given = run_bounded(&mut command(&["restart", "--api-key", "k2"]));
    let exported = run_bounded(command(&["restart"]).env("TURBOSPARK_API_KEY", "k3"));
    let meta = std::fs::read_to_string(home.join("run/server.meta")).unwrap_or_default();
    let stopped = run_bounded(&mut command(&["stop"]));
    let ran = starts(&home);
    let _ = std::fs::remove_dir_all(&home);

    assert_eq!(refused.0, Some(1), "{}", refused.1);
    assert!(refused.1.contains("--api-key"), "{}", refused.1);
    assert_eq!(pid.unwrap(), still.unwrap(), "the server was stopped");
    assert_eq!(count, 1, "a server was started without its key");
    for (code, stderr) in [started, given, exported, stopped] {
        assert_eq!(code, Some(0), "{stderr}");
    }
    let line = |key: &str| format!("--model m --port {port} in {} key={key}", home.display());
    assert_eq!(ran, [line("k1"), line("k2"), line("k3")]);
    for key in ["k1", "k2", "k3"] {
        assert!(!meta.contains(key), "{meta}");
    }
}

#[cfg(unix)]
#[test]
fn a_restart_that_cannot_work_leaves_the_server_running() {
    let home = isolated_home();
    // Recorded without arguments, and by a build that did not note the key.
    for (args, says) in [
        (serde_json::json!([]), "nothing to restart"),
        (serde_json::json!(["--model", "m"]), "API key"),
    ] {
        let daemon = FakeDaemon::record_as(&home, &sleeping_server(&home), 1, args);
        let (code, stderr) = run_bounded(beside_stub_server(&home, "exit 1").arg("restart"));
        assert_eq!(code, Some(1), "{stderr}");
        assert!(stderr.contains(says), "{stderr}");
        assert!(!daemon.exited(), "the server was stopped: {stderr}");
        for flag in ["--help", "-h"] {
            let help = beside_stub_server(&home, "echo \"usage: $@\"")
                .args(["restart", flag])
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&help.stdout);
            assert_eq!(stdout, "usage: --help\n");
            assert!(!daemon.exited(), "asking for help stopped the server");
        }
    }
    let _ = std::fs::remove_dir_all(&home);
}

/// A crash or a reboot leaves the pid file behind, and the pid then goes to
/// some other process of the same user.
#[cfg(unix)]
#[test]
fn a_recycled_pid_is_neither_reported_nor_signalled() {
    let home = isolated_home();
    let sleep = std::path::Path::new("/bin/sleep");
    let args = serde_json::json!(["--model", "m"]);
    let other = FakeDaemon::record_as(&home, sleep, 1, args);
    let status = isolated(&home, &["status", "--json"]);
    let kept = home.join("run/server.pid").exists();
    let stop = isolated(&home, &["stop"]);
    std::thread::sleep(std::time::Duration::from_millis(200));
    let alive = !other.exited();
    let _ = std::fs::remove_dir_all(&home);
    assert!(alive, "stop signalled a process that is not the server");
    assert!(stop.status.success());
    let stderr = String::from_utf8_lossy(&stop.stderr);
    assert!(stderr.contains("not running"), "{stderr}");
    let status: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(status["running"], false);
    assert!(kept, "status only reads");
}

/// The positive half, also after an update removed the running executable.
#[cfg(unix)]
#[test]
fn the_real_server_is_stopped_even_when_its_executable_is_gone() {
    let home = isolated_home();
    for delete in [false, true] {
        let program = sleeping_server(&home);
        let args = serde_json::json!(["--model", "m"]);
        let daemon = FakeDaemon::record_as(&home, &program, 1, args);
        if delete {
            std::fs::remove_file(&program).unwrap();
        }
        let stop = isolated(&home, &["stop"]);
        let stderr = String::from_utf8_lossy(&stop.stderr);
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(daemon.exited(), "deleted {delete}: {stderr}");
        assert!(!home.join("run/server.pid").exists());
    }
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_computer_use_step_is_checked_before_a_model_opens() {
    let cua = |args: &[&str]| {
        let output = turbospark().arg("cua").args(args).output().unwrap();
        let text = [output.stdout, output.stderr].concat();
        (
            output.status.code(),
            String::from_utf8_lossy(&text).into_owned(),
        )
    };
    let (code, help) = cua(&["--help"]);
    assert_eq!(code, Some(0));
    assert!(help.contains("never carries the step out"), "{help}");
    let step = ["--model", "/none", "--task", "go", "--image"];
    let (code, text) = cua(&[&step[..], &["/none.png"]].concat());
    assert_ne!(code, Some(0));
    if cfg!(target_os = "macos") {
        assert_eq!(code, Some(2));
        assert!(text.contains("/none.png"), "{text}");
        let (code, text) = cua(&[&step[..], &["/none.png", "--mode", "auto"]].concat());
        assert_eq!(code, Some(2));
        assert!(text.contains("--mode auto"), "{text}");
    }
}
