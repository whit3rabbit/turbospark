"""Reference prompts, parses and routing for SkyCUA (docs/SKYCUA.md).

Runs upstream's own prompt compiler, response parser and routing policy
(github.com/Accio-org/SkyCUA, Apache-2.0, commit
41490cd327296e3fdfae4b166487cea679f2cfa6) and writes what they return to
`protocol.json`, with the two prompt assets and a cut-down tokenizer. The
tokenizer keeps only the merges these texts use, so every text here encodes to
the ids the checkpoint's own tokenizer gives.

    python -I generate_protocol.py <upstream checkout> <backbone files> \
        <policy config.json> <runtime crate>

`<backbone files>` holds the checkpoint's config.json, tokenizer files, chat
template and preprocessor configs.
"""
import json
import re
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

UPSTREAM, BACKBONE, POLICY, CRATE = map(Path, sys.argv[1:5])
sys.path.insert(0, str(UPSTREAM / "src"))

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration  # noqa: E402

from skycua import native_protocol as protocol  # noqa: E402
from skycua.agent_venus_protocol import SYSTEM  # noqa: E402
from skycua.native_policy import generation_finish_reason  # noqa: E402
from skycua.prompt_compiler import load_processor  # noqa: E402
from skycua.serving import policy as serving  # noqa: E402
from skycua.serving.actions import parse_native  # noqa: E402
from skycua.serving.types import (ActionPlan, ActRequest, AtomicAction, HistoryItem, ObservationFrame,  # noqa: E402
                                  RoutingState, UsageInfo, finish_failure)
from skycua.unified_actions import UnifiedAction  # noqa: E402

PROCESSOR = load_processor(str(BACKBONE))
TOKENIZER = PROCESSOR.tokenizer
# This port serves at most 8 images a request, where upstream serves 10.
CONFIG = SimpleNamespace(**dict(json.loads(POLICY.read_text())["model"], max_images=8))
with torch.device("meta"):
    MODEL = Qwen3_5ForConditionalGeneration(Qwen3_5Config.from_pretrained(str(BACKBONE))).model

TEXTS = set()
BASE = type(TOKENIZER)
encode_plus = BASE._encode_plus


def record(self, text, *args, **kwargs):
    for t in [text] if isinstance(text, str) else text:
        TEXTS.add(t)
    return encode_plus(self, text, *args, **kwargs)


BASE._encode_plus = record


def frame(width, height, seed):
    x, y, c = np.arange(width)[None, :, None], np.arange(height)[:, None, None], np.arange(3)[None, None]
    data = ((x * 3 + y * 5 + c * 40 + seed * 17 + x * y // 64) % 256).astype(np.uint8)
    f = ObservationFrame(width, height, "rgb", data.tobytes())
    object.__setattr__(f, "pixel_sha256", str(seed))
    return f


def checksum(image):
    b = np.frombuffer(image.tobytes(), np.uint8).astype(np.uint64)
    return f"{int((b * (np.arange(b.size, dtype=np.uint64) % np.uint64(65521) + np.uint64(1))).sum()):016x}"


def digest(values):
    h = 0xCBF29CE484222325
    for v in values:
        h = ((h ^ (int(v) & 0xFFFFFFFF)) * 0x100000001B3) & ((1 << 64) - 1)
    return f"{h:016x}"


def wire(request):
    """The JSON body, with a frame's seed in place of its pixels."""
    body = asdict(replace(request, observation=replace(request.observation, data=b""),
                          history_frames=tuple(replace(f, data=b"") for f in request.history_frames)))
    for f in [body["observation"], *body["history_frames"]]:
        f["data"] = f.pop("pixel_sha256")
        del f["path"]
    return body


SCREEN = (1920, 1080)
NOW = frame(*SCREEN, 1)
PASSWORD = {"sudo_password": "password"}


def fast(kind, *points, **kw):
    points = [tuple(v / 999 for v in p) for p in points]
    return ActionPlan((AtomicAction(kind, *points, **kw),))


def turn(step, plan, feedback="", ref=None):
    return HistoryItem(step, "fast", plan, feedback, None, ref)


def native(step, raw, feedback="", ref=None):
    return HistoryItem(step, "native", ActionPlan(raw_text=raw), feedback, raw, ref)


def call(name, **args):
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
                   for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


PLAN = ("The settings window is open, but the display page is not selected yet. I should pick the display "
        "entry in the sidebar, then change the resolution and confirm it.\n1. Open the display page.\n"
        "2. Choose the resolution.\n3. Confirm the change.")
CHECKLIST = ("Remaining: change the resolution\nSubgoal: open the display page\nNext: click Display\n"
             "Finish only when: the new resolution is shown")
LONG = " ".join(f"Step {i}: look at the caf\u00e9 \u2603 panel number {i} and decide what to do next." for i in range(60))

DESKTOP = (
    turn(0, fast("click", (100, 200))),
    turn(1, fast("type", (512.4, 88.5), text="caf\u00e9 \"quoted\" \\ text", clear=True, enter=True)),
    turn(2, fast("scroll", (500, 500), direction="down", amount=5)),
    native(3, f"<think>\n{PLAN}\n</think>\n\n" + call("Click", point=[36.5, 412]) + "\n"
           + call("Type", content="two\nlines") + "<|im_end|>"),
    turn(4, fast("hotkey", keys=("Control", "Shift", "t"))),
    turn(5, fast("drag", (10, 20), (990, 999))),
    turn(6, fast("key", key="Enter"), "[page_changed]"),
)
BROWSER = (
    turn(0, fast("click", (999, 999))),
    turn(1, fast("scroll", (400, 300), direction="right", amount=2)),
    turn(2, fast("navigate_back")),
    turn(3, fast("type", text="weather\n", enter=True)),
    turn(4, fast("navigate_home")),
    turn(5, fast("key", key="Enter")),
)
MOBILE = (
    turn(0, fast("open_app", app="Clock")),
    turn(1, fast("scroll", direction="up", amount=3)),
    turn(2, fast("long_press", (333, 777))),
    native(3, "The list moved. " + call("LongPress", point=[5, 9])),
    turn(4, fast("navigate_back")),
    turn(5, fast("wait")),
)


def frames(n, size=SCREEN, first=2):
    return tuple(frame(*size, first + i) for i in range(n))


def request(task, domain, observation=NOW, mode="skycua_fast", **kw):
    context = dict(kw.pop("context", {}), **(PASSWORD if domain == "desktop" else {}))
    return ActRequest(task, domain, observation, mode, context=context, **kw)


TASK = "Open Settings and set the display resolution to 1920x1080."
PROMPTS = [
    ("one desktop screenshot", "fast", request(TASK, "desktop")),
    ("one browser screenshot", "fast", request("Find the weather in Oslo", "browser", frame(1280, 720, 3))),
    ("one phone screenshot", "fast", request("Set an alarm", "mobile", frame(1080, 2400, 4))),
    ("grounding", "fast", request("the blue Save button", "grounding", frame(1024, 1024, 5))),
    ("grounding past the window", "fast", request("the blue Save button", "grounding", frame(2560, 1440, 5))),
    ("a small screenshot is enlarged", "fast", request(TASK, "desktop", frame(200, 120, 5))),
    ("desktop history", "fast", request(TASK, "desktop", history=DESKTOP, history_frames=frames(7))),
    ("more frames than the window", "fast",
     request(TASK, "desktop", history=DESKTOP + DESKTOP[:2], history_frames=frames(9, (1280, 800)))),
    ("frames named out of order", "fast", request(TASK, "desktop", history=(
        turn(0, fast("click", (1, 2)), ref="history_1"), turn(1, fast("wait"), ref="history_0")),
        history_frames=(frame(640, 480, 8), frame(800, 600, 9)))),
    ("browser receipts", "fast", request("Find the weather", "browser", history=BROWSER,
                                         history_frames=frames(6, (1280, 720)))),
    ("an unchanged browser screen", "fast", request("Find the weather", "browser", history=BROWSER[:1],
                                                    history_frames=(NOW,))),
    ("feedback and notes", "fast", request("Find the weather", "browser", history=BROWSER[:2],
                                           history_frames=frames(2, (1280, 720)),
                                           context={"feedback": "The click missed.", "notes": ["one", "two"]})),
    ("retry feedback", "fast", request(TASK, "desktop", history=DESKTOP[:1],
                                       context={"feedback": ""}, history_frames=frames(1))),
    ("phone history", "fast", request("Set an alarm", "mobile", frame(1080, 2400, 4), history=MOBILE,
                                      history_frames=frames(6, (1080, 2400)))),
    ("history without frames", "fast", request(TASK, "desktop", history=DESKTOP)),
    ("history switched off", "fast", request(TASK, "desktop", history=DESKTOP, history_frames=frames(7),
                                             context={"instruction_mode": "low"})),
    ("a long task evicts screenshots", "fast", request(TASK + " " + LONG[:1500], "desktop", history=DESKTOP,
                                                       history_frames=frames(7))),
    ("a longer one drops turns", "fast", request(TASK + " " + LONG, "desktop", history=DESKTOP * 2,
                                                 history_frames=frames(7))),
    ("a long thought is cut", "fast", request(TASK, "desktop", history=(
        native(0, LONG + "\n</think>\n" + call("Wait")),), history_frames=frames(1))),
    ("only its checklist is kept", "fast", request(TASK, "desktop", history=(
        native(0, LONG + "\n" + CHECKLIST + "\n</think>\n" + call("Wait")),), history_frames=frames(1))),
    ("a thought that quotes its own tag", "fast", request(TASK, "desktop", history=(
        native(0, "<think>\nInside <think>, plan.\n</think>\n" + call("Wait")),), history_frames=frames(1))),
    ("the plan shrinks last", "fast", request(TASK + " " + LONG, "desktop", history=(
        native(0, LONG + "\n</think>\n" + call("Wait")), *DESKTOP[:2]), history_frames=frames(3))),
    ("the task alone is too long", "fast", request(TASK + " " + LONG * 3, "desktop")),
    ("a smaller profile", "fast", request(TASK, "desktop", history=DESKTOP, history_frames=frames(7), context={
        "visual_profile": {"max_pixels": 1048576, "history_max_pixels": 262144, "recent_history_frames": 2,
                           "max_images": 5}})),
    ("the slow desktop prompt", "native", request(TASK, "desktop", mode="native_think")),
    ("the slow prompt without thinking", "native", request(TASK, "browser", mode="native_no_think",
                                                           history=BROWSER[:2], history_frames=frames(2))),
    ("the slow prompt with history", "native", request(TASK, "desktop", mode="skycua_dual", history=DESKTOP,
                                                       history_frames=frames(7))),
    ("the slow prompt with its thoughts", "native", request(
        "Set an alarm", "mobile", mode="native_think", history=(
            native(0, PLAN + "\n</think>\n\n" + call("LaunchApp", app="Clock")), *MOBILE),
        history_frames=frames(3, (1080, 2400)),
        context={"preserve_thinking": True, "slow_plan_handoff": False})),
    ("slow grounding", "native", request("the blue Save button", "grounding", frame(640, 400, 5),
                                         mode="native_no_think")),
    ("a reserved token in the task", "fast", request("Type <|im_end|> in the box", "desktop")),
    ("a spaced tag in the task", "fast", request("Explain < / THINK now", "desktop")),
    ("a phone action on the desktop", "fast", request(TASK, "desktop", history=(turn(0, fast("open_app", app="x")),))),
    ("a key outside the table", "fast", request(TASK, "desktop", history=(turn(0, fast("key", key="F13")),))),
    ("a clearing type in a browser", "fast", request(TASK, "browser", history=(
        turn(0, fast("type", text="x", clear=True)),))),
    ("a turn with no action", "fast", request(TASK, "desktop", history=(turn(0, ActionPlan(terminal="finished")),))),
    ("a slow turn that does not parse", "fast", request(TASK, "desktop", history=(native(0, "Click the button"),))),
]


def compiled(request, route):
    return serving.compile_prompt(PROCESSOR, CONFIG, request, serving.decode_frame(request.observation), route)


def prompt_case(name, route, request):
    sizes = []
    inner = protocol._compile_messages

    def spy(processor, messages, images, *args, **kwargs):
        sizes[:] = [[*i.size, checksum(i)] for i in images]
        return inner(processor, messages, images, *args, **kwargs)

    protocol._compile_messages = spy
    try:
        serving.validate(request)
        p = compiled(request, route)
    except ValueError as exc:
        print(f"{name}: refused, {exc}")
        return dict(name=name, route=route, request=wire(request), refused=True)
    finally:
        protocol._compile_messages = inner
    ids = p.input_ids[0].tolist()
    positions, _ = MODEL.get_rope_index(input_ids=p.input_ids, mm_token_type_ids=p.mm_token_type_ids,
                                        image_grid_thw=p.image_grid_thw, attention_mask=p.attention_mask)
    runs = re.sub(r"(<\|image_pad\|>)+", lambda m: f"<{len(m[0]) // len('<|image_pad|>')} image tokens>",
                  TOKENIZER.decode(ids, skip_special_tokens=False))
    print(f"{name}: {len(ids)} tokens, {runs.count('<|im_start|>assistant') - 1} turns, "
          f"images {[s[:2] for s in sizes]}, plan {p.retained_plan_tokens}")
    tools = runs.find("<tools>"), runs.find("</tools>")
    if route == "native":
        runs = runs[:tools[0]] + runs[tools[1]:]
    return dict(name=name, route=route, request=wire(request), text=runs, tokens=len(ids), ids=digest(ids),
                positions=digest(positions.to(torch.int64).permute(1, 2, 0).flatten().tolist()), images=sizes,
                grid=list(p.grid_hw), plan_event_index=p.plan_event_index, plan_visible=p.plan_visible,
                retained_plan_tokens=p.retained_plan_tokens)


THOUGHT = "I see it.\n</think>\n\n"
RESPONSES = [
    ("desktop", True, THOUGHT + call("Click", point=[500, 250]) + "<|im_end|>"),
    ("desktop", True, THOUGHT + call("Click") + "\n" + call("Hotkey", keys=["ctrl", "c"], repeat=2)),
    ("desktop", True, THOUGHT + "I will scroll.\n" + call("Hover", point=[1, 2.5]) + call("Swipe", amount=-4, axis="vertical")),
    ("browser", False, call("Swipe", axis="horizontal", amount=3)),
    ("desktop", False, call("Swipe", axis="horizontal", amount=0)),
    ("desktop", False, call("Drag", end=[9, 9])),
    ("desktop", False, call("Drag", end=[9, 9], start=[0, 999])),
    ("desktop", False, call("Type", content="  a\n\nb  ")),
    ("desktop", False, call("Type")),
    ("desktop", False, call("Type", content="</function> and <parameter=x>")),
    ("desktop", False, call("Type", content="\n" * 513)),
    ("desktop", False, call("KeyDown", keys=["shift"]) + call("MouseDown") + call("MouseUp", point=[3, 4])),
    ("desktop", False, call("Copy", content="clip") + call("Screenshot", path="/tmp/a.png") + call("MiddleClick")),
    ("desktop", False, call("Finished", content="All done")),
    ("desktop", False, call("TripleClick", point=[1, 1]) + call("CallUser")),
    ("desktop", False, call("Finished") + call("Wait")),
    ("desktop", False, call("LaunchApp", app="Clock")),
    ("mobile", False, call("LaunchApp", app="Clock") + call("PressBack") + call("PressHome")),
    ("mobile", False, call("LongPress", point=[5, 6]) + call("Finished")),
    ("mobile", False, call("LongPress", point=[5.5, 6])),
    ("mobile", False, call("LongPress", point=[5.0, 6])),
    ("mobile", False, call("LongPress")),
    ("mobile", False, call("LongPress", point=[5, 6]) + call("KeyDown", keys=["a"])),
    ("mobile", False, call("KeyDown", keys=["a"])),
    ("mobile", False, call("Finished") + call("PressHome")),
    ("desktop", False, call("Click", point=[1000, 5])),
    ("desktop", False, call("Click", point=[-1, 5])),
    ("desktop", False, call("Click", point=[5])),
    ("desktop", False, call("Click", point="here")),
    ("desktop", False, call("Click", where=[5, 5])),
    ("desktop", False, call("Hover")),
    ("desktop", False, call("Hotkey", keys=[])),
    ("desktop", False, call("Hotkey", keys=[" "])),
    ("desktop", False, call("Hotkey", keys="ctrl")),
    ("desktop", False, call("Hotkey", keys=["a"], repeat=129)),
    ("desktop", False, call("Hotkey", keys=["a"], repeat=2.0)),
    ("desktop", False, call("Swipe", amount=5000, axis="vertical")),
    ("desktop", False, call("Swipe", amount=5, axis="diagonal")),
    ("desktop", False, call("Explode")),
    ("desktop", False, "<tool_call>\n<function=Click>\n<parameter=point>\n[1, 2]\n</parameter>\n<parameter=point>\n[1, 2]\n"
                       "</parameter>\n</function>\n</tool_call>"),
    ("desktop", False, call("Wait") + " and then more"),
    ("desktop", False, call("Wait")[:-4]),
    ("desktop", False, "<tool_call><function=Wait></function></tool_call>"),
    ("desktop", False, "Nothing to do."),
    ("desktop", False, ""),
    ("desktop", True, call("Wait")),
    ("desktop", True, "I think" + call("Wait") + "</think>"),
    ("desktop", True, "a</think>b</think>" + call("Wait")),
    ("desktop", True, "a</think>" + "< think>" + call("Wait")),
    ("desktop", True, "<think>\nInside <think>, plan.</think>" + call("Wait")),
    ("desktop", False, "<think>" + call("Wait")),
    ("desktop", False, "<think>\n\n</think>\n\n" + call("Wait")),
    ("grounding", False, "[500, 250]"),
    ("grounding", False, "[-1, -1]<|im_end|>"),
    ("grounding", False, "[500, 1250]"),
    ("grounding", False, "500, 250"),
    ("grounding", False, "[1, 2, 3]"),
    ("grounding", True, THOUGHT + "[0, 999]"),
    ("grounding", False, call("Click", point=[10, 20])),
    ("grounding", False, call("Click")),
    ("grounding", False, call("CallUser", content="It is not there")),
    ("grounding", False, call("Click", point=[10, 20]) + call("Wait")),
    ("grounding", False, call("Hover", point=[10, 20])),
]


def response_case(domain, thinking, raw):
    try:
        plan = parse_native(raw, domain, agent_venus=True, thinking=thinking)
    except (ValueError, SyntaxError, TypeError) as exc:
        kind = "unsupported_action" if "unsupported" in str(exc).lower() else "invalid_model_output"
        return dict(domain=domain, thinking=thinking, raw=raw, failure=kind)
    return dict(domain=domain, thinking=thinking, raw=raw, plan=asdict(plan))


STOP = protocol.XML_STOP
WRITTEN = ["hello" + STOP, "two\nlines \u2603" + STOP, STOP, "hello", "hello" + STOP + "\n", "a</parameter>b" + STOP,
           "a</Function x" + STOP, "<image>" + STOP, "x <video y" + STOP, "< / Tool_Call" + STOP, "hello<|im_end|>",
           "hello<|endoftext|>", "<|im_start|>hello" + STOP, "<think>" + STOP, "one " * 100]


def write(tokens, budget=96):
    """`UnifiedAgent._write`'s loop over a fixed token sequence."""
    for n in range(1, min(budget, 96, len(tokens)) + 1):
        r = protocol.decode_writer_result(TOKENIZER, tokens[:n], eos_ids={TOKENIZER.eos_token_id, 248044},
                                          format_version=CONFIG.format_version)
        if r.finish_reason != "unclosed_at_32":
            return r.text, n, r.finish_reason
    return None, n, "unclosed_at_96" if budget >= 96 else f"unclosed_at_{budget}"


def written_case(text):
    tokens = TOKENIZER.encode(text, add_special_tokens=False)
    value, used, reason = write(tokens)
    # A sequence that never stops is cut by the budget, which the routing cases cover.
    return dict(tokens=tokens, used=used, value=value, reason=reason)


class Scripted:
    """A backend that returns a fixed script, with upstream's real prompts behind its token counts."""

    def __init__(self, fast, slow):
        self.fast, self.slow = fast, list(slow)

    def predict(self, request, image, route):
        if route == "fast":
            support = protocol.action_support(request.domain, 4, request.context, request.capabilities)
            if not support:
                return serving.Prediction(finish="unsupported_action")
        p = serving.compile_prompt(PROCESSOR, CONFIG, request, image, route)
        count = p.input_ids.shape[1]
        if route == "native":
            text, stop = self.slow.pop(0)
            ids = TOKENIZER.encode(text, add_special_tokens=False)
            assert (generation_finish_reason(TOKENIZER, ids) == "eos") == (stop == "eos")
            return serving.Prediction(raw=text, agent_venus=True, finish=generation_finish_reason(TOKENIZER, ids),
                                      generated_ids=tuple(ids) if request.return_token_ids else None,
                                      usage=serving.native_usage(TOKENIZER, count, ids, request.mode))
        spec = dict(self.fast)
        uncertainty, entropy = spec.pop("uncertainty"), spec.pop("entropy")
        text = spec.pop("writer", None)
        tokens, finish = [], None
        if text is not None:
            value, n, finish = write(TOKENIZER.encode(text, add_special_tokens=False), request.max_new_tokens or 96)
            tokens = TOKENIZER.encode(text, add_special_tokens=False)[:n]
            spec = dict(spec, **{"text" if spec["kind"] == "type" else "name": value})
        action = UnifiedAction(**spec) if finish in (None, "closed") else None
        return serving.Prediction(
            action=action, raw=TOKENIZER.decode(tokens, skip_special_tokens=False) if tokens else None, finish=finish,
            entropy=entropy, uncertainty=uncertainty, usage=UsageInfo(count, len(tokens), 0, len(tokens)),
            generated_ids=tuple(tokens) if request.return_token_ids else None,
            plan_event_index=p.plan_event_index, plan_visible=p.plan_visible, retained_plan_tokens=p.retained_plan_tokens)


SURE, UNSURE = dict(uncertainty=0.25, entropy=0.5), dict(uncertainty=0.875, entropy=1.5)
CLICK = dict(kind="click", x=250.5, y=750.0)
DONE, FAIL = dict(kind="done"), dict(kind="fail")
GOOD = (THOUGHT + call("Click", point=[500, 250]) + "<|im_end|>", "eos")
OVER = (THOUGHT + call("Finished", content="Done") + "<|im_end|>", "eos")
CUT = ("I am still thinking", "length")
BAD = (THOUGHT + "Click it<|im_end|>", "eos")
SMALL = frame(640, 400, 6)


def routed(mode="skycua_dual", domain="desktop", routing=None, **kw):
    return request(TASK, domain, SMALL, mode, request_id="r1", routing=RoutingState(**(routing or {})), **kw)


VERIFY = dict(verify_before_finish=True)
ROUTES = [
    ("fast only", routed("skycua_fast"), dict(CLICK, **UNSURE), []),
    ("fast only, done", routed("skycua_fast", routing=VERIFY), dict(DONE, **SURE), []),
    ("fast only, infeasible", routed("skycua_fast"), dict(FAIL, **SURE), []),
    ("grounding refusal", routed("skycua_fast", "grounding"), dict(DONE, **SURE), []),
    ("grounding point", routed("skycua_fast", "grounding"), dict(CLICK, **SURE), []),
    ("typing", routed("skycua_fast", return_token_ids=True),
     dict(kind="type", x=10.0, y=20.0, enter=True, writer="hello" + STOP, **SURE), []),
    ("opening an app", routed("skycua_fast", "mobile"), dict(kind="open_app", writer="Clock" + STOP, **SURE), []),
    ("a hotkey", routed("skycua_fast"), dict(kind="hotkey", combo="Control+Shift+t", **SURE), []),
    ("a scroll", routed("skycua_fast"), dict(kind="scroll", x=1.0, y=2.0, direction="left", amount=7, **SURE), []),
    ("typing past a small budget", routed("skycua_fast", max_new_tokens=3),
     dict(kind="type", writer="one two three four five", **SURE), []),
    ("typing a reserved token", routed("skycua_fast"), dict(kind="type", writer="<think>" + STOP, **SURE), []),
    ("a kind the caller cannot do", routed("skycua_fast", capabilities=()), dict(CLICK, **SURE), []),
    ("a finished episode", routed("skycua_fast", context={"terminal": True}), dict(CLICK, **SURE), []),
    ("dual and sure", routed(), dict(CLICK, **SURE), []),
    ("dual and unsure", routed(), dict(CLICK, **UNSURE), [GOOD]),
    ("unsure with no slow turns left", routed(routing=dict(max_slow_steps_per_ep=2, escalations_used=2)),
     dict(CLICK, **UNSURE), []),
    ("unsure with one kept for the check", routed(routing=dict(max_slow_steps_per_ep=2, escalations_used=1, **VERIFY)),
     dict(CLICK, **UNSURE), []),
    ("a stall", routed(routing=dict(stall_detected=True)), dict(CLICK, **SURE), [GOOD]),
    ("sticky", routed(routing=dict(sticky_remaining=1)), dict(CLICK, **SURE), [GOOD]),
    ("a checked finish", routed(routing=VERIFY), dict(DONE, **SURE), [OVER]),
    ("a checked finish with the handoff", routed(routing=VERIFY, context={"slow_plan_handoff": True}),
     dict(DONE, **SURE), [OVER]),
    ("a finish that cannot be checked", routed(routing=dict(max_slow_steps_per_ep=1, escalations_used=1, **VERIFY)),
     dict(DONE, **SURE), []),
    ("a check that fails is not accepted", routed(routing=VERIFY), dict(DONE, **SURE), [BAD]),
    ("a check that is cut twice", routed(routing=VERIFY, max_new_tokens=100), dict(DONE, **SURE), [CUT, CUT]),
    ("an unusable slow turn falls back", routed(), dict(CLICK, **UNSURE), [BAD]),
    ("a cut slow turn is retried", routed(max_new_tokens=100), dict(CLICK, **UNSURE), [CUT, GOOD]),
    ("a cut slow turn at the full budget", routed(), dict(CLICK, **UNSURE), [CUT]),
    ("a failed writer escalates", routed(), dict(kind="type", writer="<think>" + STOP, **SURE), [GOOD]),
    ("both routes fail", routed(), dict(kind="type", writer="<think>" + STOP, **SURE), [BAD]),
    ("unsure grounding does not fall back", routed(domain="grounding"), dict(CLICK, **UNSURE), [BAD]),
    ("slow only", routed("native_think", return_token_ids=True), dict(CLICK, **SURE), [GOOD]),
    ("slow only, cut", routed("native_think", max_new_tokens=100), dict(CLICK, **SURE), [CUT]),
    ("slow without thinking", routed("native_no_think"), dict(CLICK, **SURE),
     [(call("Type", content="x") + "<|im_end|>", "eos")]),
    ("slow with a kind the caller cannot do", routed("native_no_think", capabilities=("click",)),
     dict(CLICK, **SURE), [(call("Type", content="x") + "<|im_end|>", "eos")]),
]


def route_case(name, request, fast, slow):
    backend = Scripted(fast, slow)
    result = asdict(serving.LocalPolicy(backend=backend).act(request))
    assert not backend.slow, name
    del result["timing_ms"]
    print(f"{name}: {result['status']} {result['route']['accepted']} {result['route']['reason']}")
    writer = TOKENIZER.encode(fast["writer"], add_special_tokens=False) if "writer" in fast else None
    return dict(name=name, request=wire(request), fast=dict(fast, writer=writer),
                slow=[dict(ids=TOKENIZER.encode(t, add_special_tokens=False), stop=s) for t, s in slow], result=result)


THOUGHTS = [(LONG, 384), (LONG, 97), (LONG, 96), (LONG, 10), (LONG, 1), ("short", 384), (LONG + "\n" + CHECKLIST, 384),
            (LONG + "\n" + CHECKLIST, 12), (CHECKLIST + "\n" + LONG, 384)]


def cut_tokenizer(texts):
    """The checkpoint's tokenizer without the merges `texts` never apply."""
    source = json.loads((BACKBONE / "tokenizer.json").read_text())
    full = TOKENIZER.backend_tokenizer
    model = source["model"]
    pairs = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
    ranks = {p: i for i, p in enumerate(pairs)}
    added = "|".join(re.escape(t["content"]) for t in sorted(source["added_tokens"], key=lambda t: -len(t["content"])))
    words = {w for text in texts for part in re.split(added, text) if part
             for w, _ in full.pre_tokenizer.pre_tokenize_str(full.normalizer.normalize_str(part))}
    used = set()
    for word in words:
        parts = list(word)
        while len(parts) > 1:
            best = min(zip(parts, parts[1:]), key=lambda p: ranks.get(p, len(ranks)))
            if best not in ranks:
                break
            used.add(best)
            i = 0
            while i < len(parts) - 1:
                if (parts[i], parts[i + 1]) == best:
                    parts[i:i + 2] = ["".join(best)]
                i += 1
    keep = {t for t in model["vocab"] if len(t) == 1} | {x for a, b in used for x in (a, b, a + b)}
    model["vocab"] = {t: i for t, i in model["vocab"].items() if t in keep}
    # An added token takes the id the model's table gives it. Without one it is renumbered.
    model["vocab"].update((t["content"], t["id"]) for t in source["added_tokens"])
    model["merges"] = [list(p) for p in pairs if p in used]
    text = json.dumps(source, ensure_ascii=False, separators=(",", ":"))
    small = Tokenizer.from_str(text)
    for t in texts:
        assert small.encode(t, add_special_tokens=False).ids == full.encode(t, add_special_tokens=False).ids, t[:80]
    return text


def main():
    out = dict(
        prompts=[prompt_case(*c) for c in PROMPTS],
        responses=[response_case(*c) for c in RESPONSES],
        written=[written_case(t) for t in WRITTEN],
        thoughts=[dict(text=t, limit=n, kept=protocol.truncate_thought(TOKENIZER, t, n)) for t, n in THOUGHTS],
        routes=[route_case(*c) for c in ROUTES],
    )
    for text in ("\n", "\n\n", *protocol.XML_PREFIXES.values()):
        TOKENIZER.encode(text, add_special_tokens=False)
    here = CRATE / "tests/skycua"
    (here / "protocol.json").write_text("{" + ",\n".join(
        f"{json.dumps(k)}:[\n" + ",\n".join(json.dumps(c, separators=(",", ":")) for c in v) + "\n]"
        for k, v in out.items()) + "}\n")
    (here / "tokenizer").mkdir(exist_ok=True)
    (here / "tokenizer/tokenizer.json").write_text(cut_tokenizer(TEXTS))
    for name in ("tokenizer_config.json", "chat_template.jinja"):
        (here / "tokenizer" / name).write_bytes((BACKBONE / name).read_bytes())
    assets = CRATE / "src/skycua/assets"
    assets.mkdir(exist_ok=True)
    (assets / "system.txt").write_text(SYSTEM)
    (assets / "tools.jsonl").write_text("".join(
        json.dumps(t, ensure_ascii=False) + "\n" for t in protocol.xml_tools("mobile")))


main()
