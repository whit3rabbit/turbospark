//! `turbospark-model`: the model catalog, the Hugging Face probe, and `pull`.
//!
//! A SECOND binary rather than subcommands on `turbospark-check`, and that is
//! a decision rather than convenience. `crates/invocation` is a pure, flat
//! option parser whose whole contract is "`--model` is required and exactly
//! one mode flag is set"; it carries a five-place rule for every new flag and
//! a hardcoded option-count assertion. A subcommand grammar does not belong
//! in it, and bending it into one would put a required `--model` in front of
//! a command whose entire job is that there is no model yet.
//!
//! This file is a shell: parse argv, call `turbospark-catalog`, print, pick
//! an exit code. Every decision it renders is computed there, the same way
//! `turbospark-check` delegates to `invocation`.

use std::process::ExitCode;

use catalog::{Catalog, Client, RepoRef, Store};

mod model_cmd;
#[path = "../out_path.rs"]
mod out_path;
#[path = "../ui/mod.rs"]
mod ui;

const USAGE: &str = "\
turbospark-model -- find, inspect and install models

USAGE:
    turbospark-model <COMMAND> [OPTIONS]

COMMANDS:
    list [--filter TEXT]        curated models, marking the ones installed,
                                then every install with its library and
                                whether it is available, not connected, or
                                missing
    list-speech                 bundled whisper entries (STT installs)
    list-audio                  every pinned audio model (speech, TTS, music,
                                diarization), marking the ones installed
    info <ALIAS>                one model in full, with its gate targets
    probe <REPO>[@REV]          what this engine makes of a Hugging Face repo,
                                reading headers only: no download
    recommend                   what this machine should run, ranked
    pull <ALIAS>                install a curated model
    pull --repo <REPO>[@REV]    install any repo the probe accepts
    pull-image --source ROOT --alias NAME --model-id ID --model-revision REV
                                install a pinned local Diffusers image export
    pull-image --repo REPO@REV --alias NAME
                                download and install a pinned HF image export
    pull-image --alias z-image-turbo
                                install the pinned image-catalog source
    pull-audio <ALIAS> [--accept ID]...
                                install one pinned audio model; a model with
                                terms prints them and needs each --accept ID
    pull-drama3 --out <DIR> --accept-fish-license
                                install Fish Audio Drama 3 (44.1 kHz speech)
                                from its pinned MLX conversion, about 22 GiB
    pull-local <PATH> --alias NAME [--tokenizer-from DIR]
                                install Inkling 2 Mini from a local
                                LookAtMyQuant release directory or an Inkling
                                2 GGUF (a GGUF needs --tokenizer-from, a
                                directory holding its tokenizer.json)
    graft-mtp <INSTALL_DIR> <HEAD_GGUF> --out <DIR>
                                write a NEW qwen4exp install: INSTALL_DIR plus
                                the multi-token-prediction head in a
                                standalone head GGUF; unchanged files are
                                cloned (copy-on-write on APFS) and
                                INSTALL_DIR is never modified
    pull-vision <ALIAS>         install a curated vision-tower sidecar
    pull-vision --repo <REPO>[@REV] --alias <NAME>
                                install any repo's vision tower directly,
                                skipping the trunk probe (a tower has no
                                quantization block for it to check)
    path <ALIAS>                print an install directory, for scripts
    rm <ALIAS>                  delete an install
    auth                        inspect Hugging Face credentials, save one
                                from stdin with --set, or clear with --clear
    library list                the libraries that hold model files: This
                                Mac and folders on connected drives
    library add <PATH> [--name NAME]
                                add a folder on a directly connected drive,
                                or the library already there with its models
    library remove <NAME> [--yes]
                                stop listing a library and its models; the
                                files on the drive stay untouched
    library default <NAME>      the library new downloads go to
                                (<NAME> is a library name or its id)
    move <ALIAS> --to <LIBRARY> [--kind KIND]
                                move an install to another library (a name
                                or id from `library list`, or This Mac):
                                copy, verify the copy, then delete the
                                original. Refused before copying when the
                                destination lacks the free space. Ctrl-C
                                cancels and leaves the original in place.
                                Embedding and OCR models stay on This Mac.
                                There is no cross-process guard: do not run
                                an install, or load the model in another
                                process, while it moves

OPTIONS:
    --out <DIR>                 install here instead of the default store. DIR must be
                                new, empty, or a TurboSpark install: a folder holding
                                other files is refused, since a pull can replace it whole
    --library <NAME>            for `pull`, `pull-vision`, `pull-image` and
                                `pull-audio`: install into this library (a
                                name or id from `library list`). Without it
                                a pull goes to the default library, or to
                                This Mac when that drive is not connected.
                                Not with --out
    --source <DIR>              local Diffusers export for `pull-image`
    --repo <REPO>[@REV]         pinned Hugging Face source for `pull-image`
    --model-id <ID>             source model id for `pull-image`
    --model-revision <REV>      immutable 40-hex source revision for `pull-image`
    --alias <NAME>              name a --repo pull (required for one)
    --name <NAME>               name a library for `library add`
    --to <LIBRARY>              the library `move` puts the install in
    --kind <KIND>               for `move`: text, vision, audio, or image,
                                when the alias names installs of more than
                                one kind
    --file <NAME.gguf>          pick one file where a repo offers several,
                                or (with `pull-vision`) an explicit filename
                                for a repo whose shard index does not name
                                the vision tower's shard on its own
    --sidecar-repo <REPO>[@REV] take tokenizer files from another repo. A GGUF
                                carries llama.cpp's tokenizer, not an HF
                                tokenizer.json, so a GGUF pull needs this
    --quantize <2|4|8>          for a --repo pull of an UNQUANTIZED (BF16/FP16)
                                checkpoint: the MLX affine width to quantize to
                                at group 64 (2-bit: group 128; default 4).
                                Refused on a
                                checkpoint that is already quantized
    --reuse-trunk-from <ALIAS>  for a row naming an mtp source: read an
                                already-installed alias's resident trunk back
                                off disk instead of re-streaming it, so only
                                the head crosses the network. Refused unless
                                that install's recorded repo and revision
                                match this row's exactly
    --filter <TEXT>             substring match for `list`
    --context <N>               window to fit against for `recommend` (4096)
    --budget <BYTES>            override the memory probe for `recommend`
    --load-guard <TIER|BYTES>   how much of the machine a session may commit:
                                off, relaxed (default), balanced, strict, or a
                                size that caps what the engine allocates. MUST
                                match what the session will open with.
    --discover [N]              also rank the N most-downloaded GGUF repos on
                                Hugging Face, filtered through the probe
    --probe                     read every curated row's header too, which is
                                what turns `recommend`'s unknowns into
                                arithmetic. Slower: one header per row
    --newest                    also list the fitting rows with a confirmed
                                release date, newest first (`recommend` only)
    --clear                     clear saved Hugging Face token (for `auth`)
    --status                    verify and show authentication status (for `auth`)
    --set                       read and save a Hugging Face token (for `auth`)
    --accept <ID>               accept one of a model's terms by id (repeatable,
                                for `pull-audio`; `list-audio` shows the ids)
    --accept-fish-license       accept the Fish Audio Community License
                                (for `pull-drama3`; the terms print first)
    --tokenizer-from <DIR>      tokenizer files for a GGUF (for `pull-local`)
    --force                     install past a probe refusal
    --yes                       do not prompt before deleting or removing
    --help                      print this text
    --version                   print the version

ENVIRONMENT:
    TURBOSPARK_HOME             the store root (default ~/.turbospark)
    HF_TOKEN                    for gated repositories
    TURBOSPARK_DISABLE_DOWNLOAD_CACHE=1
                                reduce peak disk use for pinned model pulls;
                                interrupted downloads must fetch ranges again

NOTE: an install streams multi-GB weights and CANNOT RESUME. A failure
restarts the walk from the beginning.
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Error::Usage(message)) => {
            eprintln!("{message}\n\n{USAGE}");
            ExitCode::from(2)
        }
        Err(Error::Failed(message)) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The two failure kinds, which get different exit codes: a malformed
/// invocation is the caller's mistake (2, matching `turbospark-check`'s
/// invalid-invocation status) and everything else is a run that was asked for
/// correctly and did not work (1).
pub enum Error {
    Usage(String),
    Failed(String),
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Error::Failed(message)
    }
}

/// Parsed options, flat: every command reads the ones it needs and
/// [`Options::reject_unused`] refuses the rest, so a flag on the wrong
/// command is an error rather than a silent no-op.
#[derive(Debug, Default)]
pub struct Options {
    pub out: Option<String>,
    pub source: Option<String>,
    pub model_id: Option<String>,
    pub model_revision: Option<String>,
    pub context: Option<u32>,
    pub budget: Option<u64>,
    /// How much of the machine a session would be allowed to commit.
    ///
    /// **`recommend` MUST rank under the tier the session will OPEN with.**
    /// The two share a budget by construction, which is what makes a
    /// recommendation trustworthy; ranking under `relaxed` while sessions
    /// open under `strict` promises a fit the loader then refuses.
    pub load_guard: model_io::LoadGuard,
    pub discover: Option<usize>,
    pub probe: bool,
    /// `recommend --newest`: also list the fitting rows that carry a
    /// confirmed release date, newest first.
    pub newest: bool,
    pub alias: Option<String>,
    /// The name for `library add`.
    pub name: Option<String>,
    /// The library a pull installs into, by name or id. Absent means the
    /// default library.
    pub library: Option<String>,
    /// The library `move` puts the install in, by name or id.
    pub to: Option<String>,
    /// Which install `move` means when the alias names several kinds.
    pub kind: Option<String>,
    pub file: Option<String>,
    pub sidecar_repo: Option<String>,
    /// `--tokenizer-from <DIR>`: where `pull-local` copies a GGUF's tokenizer
    /// files from (a GGUF carries no tokenizer.json).
    pub tokenizer_from: Option<String>,
    /// `--quantize <2|4|8>`: quantize-on-install width for a `--repo` pull.
    pub quantize: Option<u32>,
    /// An already-installed alias to reuse the trunk's resident bytes from,
    /// instead of re-streaming them, when the row being pulled names an
    /// `mtp` source. Only meaningful with `pull`.
    pub reuse_trunk_from: Option<String>,
    pub filter: Option<String>,
    pub force: bool,
    pub accept_fish_license: bool,
    /// Acknowledgment ids accepted with `--accept`, for `pull-audio`.
    pub accept: Vec<String>,
    pub yes: bool,
    pub set: bool,
    pub clear: bool,
    pub status: bool,
    /// Machine-readable output, for `ls`, `search`, `show` and `doctor`.
    pub json: bool,
    /// The provenance `show` leaves out by default.
    pub verbose: bool,
    /// Which options actually appeared, so [`Options::reject_unused`] can
    /// tell "not set" from "set to its default".
    seen: Vec<String>,
}

fn run(args: &[String]) -> Result<(), Error> {
    let Some(command) = args.first() else {
        println!("{USAGE}");
        return Ok(());
    };
    if command == "--help" || command == "-h" || command == "help" {
        println!("{USAGE}");
        return Ok(());
    }
    // Ahead of `parse`, which would report it as an unknown command. Same
    // string as the other two binaries, from cargo rather than a literal:
    // every crate here inherits `version.workspace = true`, so this is the
    // version of whichever binary printed it.
    if command == "--version" || command == "-V" || command == "version" {
        println!("turbospark {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let (positionals, options) = parse(&args[1..])?;
    let store = Store::default_store().map_err(Error::Failed)?;
    let catalog = Catalog::load(store.root()).map_err(Error::Failed)?;
    let client = Client::new();

    match command.as_str() {
        "list" => {
            options.reject_unused(&["filter"])?;
            model_cmd::list(&catalog, &store, options.filter.as_deref());
            Ok(())
        }
        // The user views (model_cmd/views.rs). New verbs rather than new
        // output for `list`/`info`/`recommend`, whose text is quoted by
        // scripts and docs. `home` is what a bare `turbospark` prints.
        "ls" => {
            options.reject_unused(&["json", "filter"])?;
            model_cmd::ls(&catalog, &store, &options)
        }
        "search" => {
            options.reject_unused(&["json"])?;
            let needle = (!positionals.is_empty()).then(|| positionals.join(" "));
            model_cmd::search(&catalog, &store, needle.as_deref(), &options)
        }
        "show" => {
            options.reject_unused(&["json", "verbose"])?;
            let name = one_positional(&positionals, "show", "<NAME>")?;
            model_cmd::show(&catalog, &store, name, &options)
        }
        "doctor" => {
            options.reject_unused(&["json", "context", "budget", "load-guard"])?;
            model_cmd::doctor(&catalog, &store, &options)
        }
        "home" => {
            options.reject_unused(&[])?;
            model_cmd::home(&catalog, &store, &options)
        }
        "list-speech" => {
            options.reject_unused(&[])?;
            model_cmd::list_speech(&store);
            Ok(())
        }
        "list-audio" => {
            options.reject_unused(&[])?;
            if !positionals.is_empty() {
                return Err(Error::Usage("list-audio takes no arguments".to_string()));
            }
            model_cmd::list_audio(&store)
        }
        "info" => {
            options.reject_unused(&[])?;
            let alias = one_positional(&positionals, "info", "<ALIAS>")?;
            model_cmd::info(&catalog, &store, alias)
        }
        "probe" => {
            options.reject_unused(&["file", "sidecar-repo"])?;
            let target = one_positional(&positionals, "probe", "<REPO>[@REV]")?;
            let repo = RepoRef::parse(target).map_err(Error::Usage)?;
            let sidecars = parse_sidecar_repo(&options)?;
            model_cmd::probe(&client, &repo, options.file.as_deref(), sidecars.as_ref())
        }
        "recommend" => {
            options.reject_unused(&[
                "context",
                "budget",
                "load-guard",
                "discover",
                "probe",
                "newest",
            ])?;
            if !positionals.is_empty() {
                return Err(Error::Usage(
                    "recommend takes no arguments; it describes this machine".to_string(),
                ));
            }
            model_cmd::recommend(&catalog, &client, &options)
        }
        "pull" => {
            options.reject_unused(&[
                "out",
                "library",
                "alias",
                "file",
                "sidecar-repo",
                "quantize",
                "reuse-trunk-from",
                "force",
            ])?;
            model_cmd::pull(&catalog, &store, &client, &positionals, &options)
        }
        "pull-image" => {
            options.reject_unused(&[
                "out",
                "library",
                "alias",
                "source",
                "model-id",
                "model-revision",
            ])?;
            model_cmd::pull_image(&catalog, &store, &client, &positionals, &options)
        }
        "pull-audio" => {
            options.reject_unused(&["library", "accept"])?;
            let alias = one_positional(&positionals, "pull-audio", "<ALIAS>")?;
            model_cmd::pull_audio(&catalog, &store, &client, alias, &options)
        }
        "pull-drama3" => {
            options.reject_unused(&["out", "accept-fish-license"])?;
            if !positionals.is_empty() {
                return Err(Error::Usage(
                    "pull-drama3 takes no arguments; it installs one pinned model".to_string(),
                ));
            }
            model_cmd::pull_drama3(&client, &options)
        }
        "pull-local" => {
            options.reject_unused(&["out", "library", "alias", "tokenizer-from"])?;
            model_cmd::pull_local(&store, &positionals, &options)
        }
        "graft-mtp" => {
            options.reject_unused(&["out"])?;
            let [install, gguf] = positionals.as_slice() else {
                return Err(Error::Usage(
                    "graft-mtp needs <INSTALL_DIR> <HEAD_GGUF> --out <DIR>".to_string(),
                ));
            };
            let out = options
                .out
                .as_deref()
                .ok_or_else(|| Error::Usage("graft-mtp needs --out <DIR>".to_string()))?;
            let report = repack::graft_qwen4exp_mtp_head(
                std::path::Path::new(install),
                std::path::Path::new(gguf),
                std::path::Path::new(out),
                |line| eprintln!("{line}"),
            )?;
            for t in &report.resident {
                println!("resident {} dtype {} shape {:?}", t.name, t.dtype, t.shape);
            }
            for (role, dtype, shape) in &report.expert_roles {
                println!(
                    "expert packed_experts/{} role {role} dtype {dtype} shape {shape:?} \
                     (stride {})",
                    report.expert_file, report.expert_stride
                );
            }
            for note in &report.skipped {
                println!("skipped {note}");
            }
            println!("wrote {}", report.out_dir.display());
            Ok(())
        }
        "pull-vision" => {
            options.reject_unused(&["out", "library", "alias", "file", "force"])?;
            model_cmd::pull_vision(&catalog, &store, &client, &positionals, &options)
        }
        "path" => {
            options.reject_unused(&[])?;
            let alias = one_positional(&positionals, "path", "<ALIAS>")?;
            model_cmd::path(&store, alias)
        }
        "rm" => {
            options.reject_unused(&["yes"])?;
            let alias = one_positional(&positionals, "rm", "<ALIAS>")?;
            model_cmd::remove(&store, alias, options.yes)
        }
        "auth" => {
            options.reject_unused(&["set", "clear", "status"])?;
            model_cmd::auth(&store, &positionals, &options)
        }
        // Each library command checks its own flags.
        "library" => model_cmd::library(&store, &positionals, &options),
        "move" => {
            options.reject_unused(&["to", "kind"])?;
            let alias = one_positional(&positionals, "move", "<ALIAS>")?;
            model_cmd::move_model(&store, alias, &options)
        }
        other => Err(Error::Usage(format!("unknown command {other:?}"))),
    }
}

/// How many popular repositories a bare `--discover` scans.
const DEFAULT_DISCOVER_SCAN: usize = 20;

/// `36`, `36G`, `36GB`, `36GiB` -- all the same number, because the flag
/// exists to be typed by hand. A bare number is BYTES rather than gigabytes:
/// every other size in this tool's output is in bytes, and guessing the unit
/// on `--budget 36` would be a factor of a billion in whichever direction the
/// guess was wrong.
fn parse_bytes(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    let digits_end = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    if digits_end == 0 {
        return None;
    }
    let (number, suffix) = trimmed.split_at(digits_end);
    let value: u64 = number.parse().ok()?;
    let scale: u64 = match suffix.trim().to_ascii_lowercase().as_str() {
        "" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        "g" | "gb" | "gib" => 1024 * 1024 * 1024,
        _ => return None,
    };
    value.checked_mul(scale)
}

fn parse_sidecar_repo(options: &Options) -> Result<Option<RepoRef>, Error> {
    match &options.sidecar_repo {
        Some(text) => RepoRef::parse(text).map(Some).map_err(Error::Usage),
        None => Ok(None),
    }
}

fn one_positional<'a>(
    positionals: &'a [String],
    command: &str,
    shape: &str,
) -> Result<&'a str, Error> {
    match positionals.len() {
        1 => Ok(&positionals[0]),
        0 => Err(Error::Usage(format!("{command} needs {shape}"))),
        n => Err(Error::Usage(format!(
            "{command} takes one argument, got {n}"
        ))),
    }
}

/// Split argv into positionals and options.
fn parse(args: &[String]) -> Result<(Vec<String>, Options), Error> {
    let mut positionals = Vec::new();
    let mut options = Options::default();
    let mut seen = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let token = &args[index];
        let value_for = |index: &mut usize, flag: &str| -> Result<String, Error> {
            *index += 1;
            args.get(*index)
                .cloned()
                .ok_or_else(|| Error::Usage(format!("{flag} needs a value")))
        };
        match token.as_str() {
            "--out" => {
                options.out = Some(value_for(&mut index, "--out")?);
                seen.push("out");
            }
            "--source" => {
                options.source = Some(value_for(&mut index, "--source")?);
                seen.push("source");
            }
            "--model-id" => {
                options.model_id = Some(value_for(&mut index, "--model-id")?);
                seen.push("model-id");
            }
            "--model-revision" => {
                options.model_revision = Some(value_for(&mut index, "--model-revision")?);
                seen.push("model-revision");
            }
            "--alias" => {
                options.alias = Some(value_for(&mut index, "--alias")?);
                seen.push("alias");
            }
            "--name" => {
                options.name = Some(value_for(&mut index, "--name")?);
                seen.push("name");
            }
            "--library" => {
                options.library = Some(value_for(&mut index, "--library")?);
                seen.push("library");
            }
            "--to" => {
                options.to = Some(value_for(&mut index, "--to")?);
                seen.push("to");
            }
            "--kind" => {
                options.kind = Some(value_for(&mut index, "--kind")?);
                seen.push("kind");
            }
            "--file" => {
                options.file = Some(value_for(&mut index, "--file")?);
                seen.push("file");
            }
            "--sidecar-repo" => {
                options.sidecar_repo = Some(value_for(&mut index, "--sidecar-repo")?);
                seen.push("sidecar-repo");
            }
            "--tokenizer-from" => {
                options.tokenizer_from = Some(value_for(&mut index, "--tokenizer-from")?);
                seen.push("tokenizer-from");
            }
            "--quantize" => {
                let value = value_for(&mut index, "--quantize")?;
                options.quantize = Some(match value.as_str() {
                    "4" => 4,
                    "8" => 8,
                    "2" => 2,
                    _ => {
                        return Err(Error::Usage(format!(
                            "--quantize {value:?}: only 2, 4 or 8 is supported"
                        )))
                    }
                });
                seen.push("quantize");
            }
            "--reuse-trunk-from" => {
                options.reuse_trunk_from = Some(value_for(&mut index, "--reuse-trunk-from")?);
                seen.push("reuse-trunk-from");
            }
            "--filter" => {
                options.filter = Some(value_for(&mut index, "--filter")?);
                seen.push("filter");
            }
            "--repo" => {
                // `--repo` is `pull`'s alternative to a positional alias, so
                // it lands in the positional list marked, keeping `pull`'s
                // two forms one code path.
                let value = value_for(&mut index, "--repo")?;
                positionals.push(format!("--repo={value}"));
            }
            "--context" => {
                let value = value_for(&mut index, "--context")?;
                options.context =
                    Some(value.parse().map_err(|_| {
                        Error::Usage(format!("--context {value:?} is not a number"))
                    })?);
                seen.push("context");
            }
            // A tier word or a byte ceiling, one flag, for the reason
            // `crates/invocation`'s arm gives.
            "--load-guard" => {
                let value = value_for(&mut index, "--load-guard")?;
                options.load_guard = match model_io::LoadGuard::parse(&value) {
                    Some(g) => g,
                    None => match parse_bytes(&value) {
                        Some(n) if n > 0 => model_io::LoadGuard::Custom {
                            max_counted_bytes: n,
                        },
                        _ => {
                            return Err(Error::Usage(format!(
                                "--load-guard {value:?} is not off, relaxed, balanced, \
                                 strict or a size"
                            )))
                        }
                    },
                };
                seen.push("load-guard");
            }
            "--budget" => {
                let value = value_for(&mut index, "--budget")?;
                options.budget =
                    Some(parse_bytes(&value).ok_or_else(|| {
                        Error::Usage(format!("--budget {value:?} is not a size"))
                    })?);
                seen.push("budget");
            }
            "--discover" => {
                // The count is OPTIONAL, so a bare `--discover` has to not
                // swallow the next token. Nothing else in this parser has an
                // optional value, which is why it is spelled out here rather
                // than going through `value_for`.
                let count = match args.get(index + 1) {
                    Some(next) if next.parse::<usize>().is_ok() => {
                        index += 1;
                        next.parse().expect("checked")
                    }
                    _ => DEFAULT_DISCOVER_SCAN,
                };
                options.discover = Some(count);
                seen.push("discover");
            }
            "--probe" => {
                options.probe = true;
                seen.push("probe");
            }
            "--newest" => {
                options.newest = true;
                seen.push("newest");
            }
            "--force" => {
                options.force = true;
                seen.push("force");
            }
            "--accept" => {
                let value = value_for(&mut index, "--accept")?;
                options.accept.push(value);
                seen.push("accept");
            }
            "--accept-fish-license" => {
                options.accept_fish_license = true;
                seen.push("accept-fish-license");
            }
            "--yes" | "-y" => {
                options.yes = true;
                seen.push("yes");
            }
            "--set" => {
                options.set = true;
                seen.push("set");
            }
            "--clear" => {
                options.clear = true;
                seen.push("clear");
            }
            "--status" => {
                options.status = true;
                seen.push("status");
            }
            "--json" => {
                options.json = true;
                seen.push("json");
            }
            "--verbose" | "-v" => {
                options.verbose = true;
                seen.push("verbose");
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with('-') => {
                return Err(Error::Usage(format!("unknown option {other:?}")))
            }
            other => positionals.push(other.to_string()),
        }
        index += 1;
    }
    options.seen = seen.into_iter().map(str::to_string).collect();
    Ok((positionals, options))
}

impl Options {
    /// Refuse any option the current command does not read.
    ///
    /// Worth the few lines: the alternative is `--force` on `list` doing
    /// nothing, which reads as the command having considered and ignored it.
    fn reject_unused(&self, allowed: &[&str]) -> Result<(), Error> {
        for flag in &self.seen {
            if !allowed.contains(&flag.as_str()) {
                return Err(Error::Usage(format!(
                    "--{flag} does not apply to this command"
                )));
            }
        }
        Ok(())
    }
}
