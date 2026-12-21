use super::*;

const UTC: &str = r#"{"nowMs": 1791581400000, "offsets": [[0, 0]]}"#;

fn rendered(text: &str, state: Option<&str>) -> Json {
    serde_json::from_str(&render(text, true, state, Some(UTC)).unwrap()).unwrap()
}

/// Every component with every prop, the way the prompt's signatures give them.
/// The Swift tests draw the same program, so the two sides cover one list.
const EVERYTHING: &str = include_str!("everything.ui");

#[test]
fn library_parses_and_has_24_components_and_list_item() {
    let names: Vec<&String> = library_spec()["schema"]["properties"]
        .as_object()
        .unwrap()
        .keys()
        .collect();
    assert_eq!(names.len(), 25);
    let spec = library_spec();
    for n in names {
        assert!(spec["components"][n]["signature"].is_string(), "{n}");
        assert!(EVERYTHING.contains(&format!("{n}(")), "{n} is not covered");
    }
    let _ = library();
}

#[test]
fn every_component_and_prop_renders_clean() {
    let r = rendered(EVERYTHING, None);
    for key in ["errors", "diagnostics", "unresolved", "orphans"] {
        assert_eq!(r[key], json!([]), "{key}");
    }
    assert_eq!(r["root"]["type"], "Col");
}

/// The prompt gives short signatures, so nothing in it would show that an
/// argument of OpenUI's own library had stopped being accepted here. A model
/// that learned that library elsewhere would then get a repair request for a
/// card that is right.
#[test]
fn openui_arguments_the_prompt_leaves_out_are_accepted() {
    for src in [
        r#"Row([Badge("a", "purple", "star"), Badge("b", "pink")], 2, null, null, true)"#,
        r##"Box([Text("x")], null, 1, 3, "#1d3557", 20, false, 110, "50%", 1, "start", "end", true)"##,
        r#"Text(["a ", Badge("b"), 3], "sm", "faint", null, false, true, true, 2)"#,
        r#"List([ListItem("a", null, null, [Row([Badge("b")])])], null, true)"#,
        r#"Button("Back", @Set($n, $n - 1), "ghost", null, "sm", "arrow-left", $n == 0, true)"#,
        r#"Input($s, "Name", "text", null, {required: true, minLength: 2})"#,
        r#"RadioGroup($s, ["a", "b"], "Pick", "pills", {required: true})"#,
        r#"SegmentedControl($s, ["a", "b"], true)"#,
        r#"Slider($n, 0, 10, 1, "N", "%", [{value: 0, label: "None"}])"#,
        r#"Chart("bar", [{d: "a", v: 1}], "d", ["v"], "number", false, 160)"#,
        r#""bare text""#,
    ] {
        let program = format!("root = Col([{src}])\n$n = 0\n$s = \"a\"");
        let r = rendered(&program, None);
        for key in ["errors", "diagnostics", "unresolved"] {
            assert_eq!(r[key], json!([]), "{key}: {src}");
        }
        assert_eq!(repair_prompt(&program, Some(UTC)).unwrap(), None, "{src}");
        assert_eq!(
            r["root"]["props"]["children"].as_array().unwrap().len(),
            1,
            "{src}"
        );
    }
}

/// What the app cannot draw must still be reported, or a card would silently
/// lose a part.
#[test]
fn components_the_app_cannot_draw_are_still_refused() {
    for src in [
        r#"Image("https://example.com/a.png")"#,
        r#"Link("a", "https://example.com")"#,
        r#"Text([Icon("star"), "a"])"#,
    ] {
        let r = rendered(&format!("root = Col([{src}])"), None);
        assert_ne!(
            (&r["errors"], &r["unresolved"]),
            (&json!([]), &json!([])),
            "{src}"
        );
    }
}

/// All 59 functions run here; the prompt teaches the 24 that cards use most.
#[test]
fn every_openui_function_is_accepted() {
    let spec = library_spec();
    let functions = spec["schema"]["functions"].as_object().unwrap();
    assert_eq!(functions.len(), 59);
    for taught in spec["functions"].as_object().unwrap().keys() {
        assert!(functions.contains_key(taught), "{taught}");
    }
    let r = rendered(
        r#"root = Col([Text(@Join(@Unique(["b", "a", "b"]), "-")), Text("" + @Includes(["a"], "a"))])"#,
        None,
    );
    assert_eq!(r["errors"], json!([]));
    let text = |i: usize| &r["root"]["props"]["children"][i]["props"]["text"];
    assert_eq!((text(0), text(1)), (&json!("b-a"), &json!("true")));
}

#[test]
fn prompt_teaches_every_component_and_no_tool_or_network() {
    let p = system_prompt().unwrap();
    for n in library_spec()["components"].as_object().unwrap().keys() {
        assert!(p.contains(&format!("{n}(")), "prompt is missing {n}");
    }
    assert!(p.contains("```ui ") && !p.contains("```openui-lang"));
    for absent in ["## Data Workflow", "OpenUrl", "@Run", "Image(", "Link("] {
        assert!(!p.contains(absent), "{absent} leaked into the prompt");
    }
}

/// With the example bare, Qwen2.5 7B wrote 0 of 5 cards in a fence, and the
/// app showed the programs as text.
#[test]
fn the_prompt_shows_the_example_as_a_reply_with_its_fence() {
    let p = system_prompt().unwrap();
    assert!(p.contains(&format!("\n\n```ui\n{EXAMPLE}\n```\n")));
    assert_eq!(p.matches("root = Col([title").count(), 1);
    // What the app reads out of that reply is the program itself.
    assert_eq!(
        genui_lang::prepare(&format!("Move.\n\n```ui\n{EXAMPLE}\n```")),
        EXAMPLE
    );
    // Every rule about the first line is about the first line of the block.
    assert!(!p.contains("FIRST line") && !p.contains("\nAlways write the root"));
    assert_eq!(p.matches("ui block").count(), 2, "{p}");
}

/// The library's own text says the step sends the message, with hidden context
/// beside it. The app fills the message box and drops the context.
#[test]
fn the_prompt_describes_to_assistant_as_the_app_runs_it() {
    let p = system_prompt().unwrap();
    assert_eq!(p.matches("@ToAssistant(message").count(), 1);
    assert!(p.contains("\n- @ToAssistant(message: string) "), "{p}");
    assert!(!p.contains("context?") && !p.contains("Send a message"));
    assert!(p.contains("they decide whether to send it"));
}

#[test]
fn the_prompt_example_renders_clean_and_follows_the_sliders() {
    let r = rendered(EXAMPLE, None);
    for key in ["errors", "diagnostics", "unresolved", "orphans"] {
        assert_eq!(r[key], json!([]), "{key}");
    }
    let payment = |r: &Json| {
        r["root"]["props"]["children"][4]["props"]["children"][1]["props"]["text"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(payment(&r), "$1,896.20");
    assert_eq!(
        payment(&rendered(EXAMPLE, Some(r#"{"$rate": 3}"#))),
        "$1,264.81"
    );
}

#[test]
fn dates_need_the_hosts_clock() {
    let src = "root = Col([Text(@FormatDate(@Today(), \"long\"))])";
    let r = rendered(src, None);
    assert_eq!(
        r["root"]["props"]["children"][0]["props"]["text"], "Friday, October 9, 2026",
        "{r}"
    );
    let bare: Json = serde_json::from_str(&render(src, true, None, None).unwrap()).unwrap();
    assert!(
        bare["errors"].to_string().contains("current time"),
        "{bare}"
    );
}

#[test]
fn random_values_stay_put_while_a_card_is_used() {
    let src = "root = Col([Slider($n, 0, 9), Text(\"\" + @Random(1, 1000000)), Text(@Join(@Shuffle([1, 2, 3, 4, 5, 6, 7, 8])))])\n$n = 1";
    let words = |src: &str, state: Option<&str>| {
        let r = rendered(src, state);
        assert_eq!(r["errors"], json!([]));
        let kids = &r["root"]["props"]["children"];
        (
            kids[1]["props"]["text"].clone(),
            kids[2]["props"]["text"].clone(),
        )
    };
    let first = words(src, None);
    assert_eq!(words(src, Some(r#"{"$n": 5}"#)), first);
    assert_ne!(words(&format!("{src}\nextra = 1"), None).0, first.0);
}

#[test]
fn a_bad_environment_is_refused() {
    for bad in ["[]", "{", r#"{"offsets": 1}"#] {
        assert!(
            render("root = Col([])", true, None, Some(bad)).is_err(),
            "{bad}"
        );
        assert!(repair_prompt("root = Col([])", Some(bad)).is_err(), "{bad}");
        assert!(
            apply_repair("root = Col([])", "", Some(bad)).is_err(),
            "{bad}"
        );
    }
}

const POWER: &str = "root = Col([s, t])\n$r = 2\ns = Slider($r, 1, 9, 1, \"Rate\")\nt = Text(\"Total \" + (1 + $r)^3)";

#[test]
fn a_clean_card_asks_for_no_repair() {
    assert_eq!(repair_prompt(EXAMPLE, Some(UTC)).unwrap(), None);
}

/// `^` is dropped by the parser, so the card would show 3 for 27.
#[test]
fn a_wrong_number_is_found_and_repaired_by_a_patch_or_a_whole_program() {
    let ask = repair_prompt(POWER, Some(UTC)).unwrap().unwrap();
    assert!(ask.contains('^') || ask.contains("t"), "{ask}");
    let patch = "t = Text(\"Total \" + @Pow(1 + $r, 3))";
    let whole = format!("root = Col([s, t])\n$r = 2\ns = Slider($r, 1, 9, 1, \"Rate\")\n{patch}");
    for reply in [
        patch.to_string(),
        format!("```ui\n{patch}\n```"),
        format!("Sorry, here it is:\n\n```\n{patch}\n```"),
        format!("```ui\n{whole}\n```"),
    ] {
        let fixed = apply_repair(POWER, &reply, Some(UTC))
            .unwrap()
            .unwrap_or_else(|| panic!("not applied: {reply}"));
        let r = rendered(&fixed, None);
        assert_eq!(
            r["root"]["props"]["children"][1]["props"]["text"], "Total 27",
            "{reply}"
        );
        assert_eq!(repair_prompt(&fixed, Some(UTC)).unwrap(), None);
    }
}

#[test]
fn a_repair_that_is_no_better_is_not_used() {
    for reply in [
        "",
        "I cannot help with that.",
        "t = Text(\"Total \" + (1 + $r)^4)",
        "root = Col([Nothing()])",
        "root = null",
    ] {
        assert_eq!(
            apply_repair(POWER, reply, Some(UTC)).unwrap(),
            None,
            "{reply}"
        );
    }
}

/// `a` and `c` do not parse; `b` and `d` draw a wrong number.
const FOUR: &str = r#"root = Col([a, b, c, d])
$p = 250000
$r = 0.06
$n = 30
a = Text("Monthly " + ($p * $r / 12) / (1 - (1 + $r / 12)^(-12 * $n)))
b = Text("Total " + $p * (1 + $r)^$n)
c = Text("Interest " + ($p * (1 + $r)^$n - $p))
d = Text("Halved " + $p * 0.5^($n / 10))"#;

/// Merging leaves out what does not parse, so an answer with nothing in it
/// used to give back the card without `a` and `c`, as a repair.
#[test]
fn a_repair_that_removes_content_is_not_used() {
    for reply in [
        "",
        "I cannot help with that.",
        "a = Text(\"Monthly \" + (1 + $r)^(-12 * $n))",
        "root = Col([b, d])",
        "root = Col([a, b, d])",
        "a = null\nc = null\nroot = Col([b, d])",
        // Fixes one figure and drops another, so as many are drawn as before.
        "root = Col([a, c, d])\na = Text(\"Monthly\")",
        "root = Col([b, d])\nb = Text(\"Total\")\nd = Text(\"Halved\")",
    ] {
        assert_eq!(
            apply_repair(FOUR, reply, Some(UTC)).unwrap(),
            None,
            "{reply}"
        );
    }
}

#[test]
fn a_partial_repair_keeps_the_statements_it_did_not_fix() {
    let reply = "a = Text(\"Monthly\")\nb = Text(\"Total\")";
    let fixed = apply_repair(FOUR, reply, Some(UTC)).unwrap().unwrap();
    for line in FOUR.lines().filter(|l| !l.starts_with(['a', 'b'])) {
        assert!(fixed.contains(line), "lost {line:?} in:\n{fixed}");
    }
    let r = rendered(&fixed, None);
    assert_eq!(
        r["root"]["props"]["children"][0]["props"]["text"],
        "Monthly"
    );
    // Still broken, and still says so.
    assert!(repair_prompt(&fixed, Some(UTC)).unwrap().is_some());
}

#[test]
fn a_full_repair_applies_as_a_patch_inline_or_for_a_broken_number() {
    let patch = r#"a = Text("Monthly " + @Payment($p, $r * 100 / 12, 12 * $n))
b = Text("Total " + $p * @Pow(1 + $r, $n))
c = Text("Interest " + ($p * @Pow(1 + $r, $n) - $p))
d = Text("Halved " + $p * @Pow(0.5, $n / 10))"#;
    let inline =
        r#"root = Col([Text("Monthly"), Text("Total"), Text("Interest"), Text("Halved")])"#;
    // A broken number draws nothing itself, so fixing it adds no element.
    let number = "root = Col([t])\n$r = 2\nm = (1 + $r)^(-1 * $r)\nt = Text(\"Rate \" + m)";
    for (card, reply) in [
        (FOUR, patch),
        (FOUR, inline),
        (number, "m = @Pow(1 + $r, 2)"),
    ] {
        let fixed = apply_repair(card, reply, Some(UTC))
            .unwrap()
            .unwrap_or_else(|| panic!("not applied: {reply}"));
        assert_eq!(repair_prompt(&fixed, Some(UTC)).unwrap(), None, "{fixed}");
    }
}

#[test]
fn old_and_new_programs_do_not_read_as_each_other() {
    let old = "root = Card(\"T\", [Slider(\"Rate\", $r, 0, 10)])\n$r = 1";
    let r = rendered(old, None);
    assert_ne!(r["errors"], json!([]), "{r}");
    let new: Json =
        serde_json::from_str(&super::super::render(EXAMPLE, true, None).unwrap()).unwrap();
    assert_ne!(new["errors"], json!([]), "{new}");
}

/// Prints the prompt for a size check: `cargo test ... -- --nocapture sizes`.
#[test]
fn prompt_sizes_stay_small() {
    let (new, old) = (
        system_prompt().unwrap().len(),
        super::super::system_prompt().unwrap().len(),
    );
    println!("ui prompt {new} bytes, openui-lang prompt {old} bytes");
    // It is sent with every request of a local model.
    assert!(new < 16_000, "{new}");
}

#[test]
fn a_chart_names_its_default_columns_in_row_order() {
    let chart = |src: &str| {
        let r = rendered(&format!("root = Col([{src}])"), None);
        let p = &r["root"]["props"]["children"][0]["props"];
        (p["x"].clone(), p["series"].clone())
    };
    let rows = r#"[{day: "Mon", zeta: 1, alpha: 2}, {day: "Tue", zeta: 3, alpha: 4, mid: 5}]"#;
    assert_eq!(
        chart(&format!("Chart(\"bar\", {rows})")),
        (json!("day"), json!(["zeta", "alpha", "mid"]))
    );
    assert_eq!(
        chart(&format!("Chart(\"bar\", {rows}, \"day\", [\"alpha\"])")),
        (json!("day"), json!(["alpha"]))
    );
    assert_eq!(
        chart("Chart(\"scatter\", [{w: 1, h: 2}])"),
        (json!("w"), json!(["h"]))
    );
}
