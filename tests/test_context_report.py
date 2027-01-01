"""End-to-end tests for the panel's parser (sidecars/context/context_report.py) on synthetic conversation databases.

Run with: python -m unittest discover tests
"""

import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent.parent / "sidecars" / "context" / "context_report.py"

spec = importlib.util.spec_from_file_location("context_report", SCRIPT)
context_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(context_report)

# --- protobuf encoding -------------------------------------------------------


def varint(n: int) -> bytes:
    n &= 0xFFFFFFFFFFFFFFFF
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out += bytes([b | 0x80])
        else:
            return out + bytes([b])


def f(fn: int, val) -> bytes:
    if isinstance(val, int):
        return varint(fn << 3) + varint(val)
    if isinstance(val, str):
        val = val.encode()
    return varint(fn << 3 | 2) + varint(len(val)) + val


def m(*parts: bytes) -> bytes:
    return b"".join(parts)


# --- database builder --------------------------------------------------------


class ConversationDB:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            "CREATE TABLE steps (idx integer, step_type integer NOT NULL DEFAULT 0, status integer NOT NULL DEFAULT 0, "
            "has_subtrajectory numeric NOT NULL DEFAULT false, metadata blob, error_details blob, permissions blob, "
            "task_details blob, render_info blob, step_payload blob, step_format integer NOT NULL DEFAULT 0, PRIMARY KEY (idx))"
        )
        self.conn.execute("CREATE TABLE gen_metadata (idx integer, data blob, size integer NOT NULL DEFAULT 0, PRIMARY KEY (idx))")
        self.conn.execute("CREATE TABLE trajectory_metadata_blob (id text DEFAULT 'main', data blob, PRIMARY KEY (id))")
        self.conn.execute("CREATE TABLE executor_metadata (idx integer, data blob, PRIMARY KEY (idx))")
        self.n = 0

    def trajectory_meta(
        self,
        parent_id: str = "",
        root_id: str = "",
        role: str = "",
        type_name: str = "",
        created_at: int = 0,
        nesting_depth: int = 1,
    ):
        parts = []
        if created_at:
            parts.append(f(2, f(1, created_at)))
        if parent_id:
            parts.append(f(5, parent_id))
        if root_id:
            parts.append(f(6, root_id))
        if role or type_name:
            parts.append(f(8, m(f(1, type_name), f(2, role))))
        if parent_id and nesting_depth:
            parts.append(f(17, nesting_depth))
        self.conn.execute("INSERT OR REPLACE INTO trajectory_metadata_blob (id, data) VALUES ('main', ?)", (m(*parts),))

    def executor_meta(self, term_reason: int = 4, last_step_idx: int = 0):
        data = m(f(1, term_reason), f(3, last_step_idx))
        self.conn.execute("INSERT INTO executor_metadata (idx, data) VALUES ((SELECT COUNT(*) FROM executor_metadata), ?)", (data,))

    def step(self, step_type: int, metadata: bytes = b"", payload_field: int | None = None, payload: bytes = b"", status: int = 3, task_details: bytes | None = None):
        pb = m(f(1, step_type), f(4, status), f(5, metadata), f(payload_field, payload) if payload_field else b"")
        self.conn.execute(
            "INSERT INTO steps (idx, step_type, status, metadata, task_details, step_payload) VALUES (?, ?, ?, ?, ?, ?)",
            (self.n, step_type, status, metadata, task_details, pb),
        )
        self.n += 1

    def generation(self, groups: list[bytes], max_context: int = 1_000_000, usage: bytes = b"", checkpoint_index: int = -1,
                   model: str = "test-model", display_name: str = "Test Model", ttft_sec: int = 0, stream_sec: int = 0):
        cwm = m(f(1, 0), f(3, m(*[f(1, g) for g in groups])), f(4, max_context))
        chat = m(
            f(4, usage),
            f(9, m(f(2, checkpoint_index), f(10, cwm))),
            f(11, f(1, ttft_sec)) if ttft_sec else b"",
            f(12, f(1, stream_sec)) if stream_sec else b"",
            f(21, display_name) if display_name else b"",
        )
        data = m(f(1, chat), f(3, f(28, model)))
        self.conn.execute("INSERT INTO gen_metadata (idx, data) VALUES ((SELECT COUNT(*) FROM gen_metadata), ?)", (data,))

    def close(self):
        if self.conn is not None:
            self.conn.commit()
            self.conn.close()
            self.conn = None


def group(token_type: int, tokens: int, *children: tuple[str, int], name: str = "group") -> bytes:
    return m(f(1, name), f(2, token_type), f(4, tokens), *[f(5, m(f(1, n), f(3, t))) for n, t in children])


def user_input(text: str) -> bytes:
    return f(2, text)


def planner(text: str) -> bytes:
    return f(1, text)


def usage(input_tokens: int = 0, output: int = 0, cache_read: int = 0, thinking: int = 0, response: int = 0) -> bytes:
    parts = [f(2, input_tokens), f(3, output), f(5, cache_read)]
    if thinking:
        parts.append(f(9, thinking))
    if response:
        parts.append(f(10, response))
    return m(*parts)


def tool_call(args: str) -> bytes:
    return f(4, m(f(2, "tool"), f(3, args)))


def ts_pb(sec: float) -> bytes:
    whole = int(sec)
    nanos = int(round((sec - whole) * 1_000_000_000))
    return m(f(1, whole), f(2, nanos)) if nanos else f(1, whole)


def error_msg(msg: str, title: str = "", terminal: bool = False) -> bytes:
    err_parts = []
    if title:
        err_parts.append(f(1, title))
    if msg:
        err_parts.append(f(2, msg))
    parts = [f(3, m(*err_parts))]
    if terminal:
        parts.append(f(5, 1))
    return m(*parts)


# Step types and payload fields used below.
USER_INPUT, PLANNER_RESPONSE, ERROR_MESSAGE, CHECKPOINT, FINISH, VIEW_FILE, CODE_ACTION, GENERIC = 14, 15, 17, 23, 2, 8, 5, 132
P_USER, P_PLANNER, P_ERROR, P_CHECKPOINT, P_VIEW_FILE, P_CODE_ACTION, P_GENERIC = 19, 20, 24, 30, 14, 10, 140


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.db_path = self.home / "conv.db"
        self.db = ConversationDB(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def run_report(self, *args: str) -> str:
        self.db.close()
        env = dict(os.environ, HOME=str(self.home), USERPROFILE=str(self.home), PYTHONIOENCODING="utf-8")
        res = subprocess.run(
            [sys.executable, str(SCRIPT), "--db", str(self.db_path), *args],
            capture_output=True, env=env, text=True, encoding="utf-8", check=True,
        )
        return res.stdout

    def report(self, *args: str) -> dict:
        data = json.loads(self.run_report("--json", *args))
        data["by_name"] = {c["name"]: c["tokens"] for c in data["categories"]}
        return data

    def basic_steps(self):
        self.db.step(USER_INPUT, payload_field=P_USER, payload=user_input("hello world!!"))  # 13 bytes -> 3
        self.db.step(PLANNER_RESPONSE, metadata=f(9, usage(900, 50)), payload_field=P_PLANNER, payload=planner("r" * 400))
        self.db.step(GENERIC, metadata=tool_call("a" * 40))  # 40 bytes -> 10

    # --- breakdown from the latest generation ---

    def test_exact_breakdown_from_chat_items(self):
        self.basic_steps()
        self.db.generation([
            group(1, 1000, ("skills", 200), ("user_rules", 50), ("subagents", 30), ("flows", 20)),
            group(2, 500),
            group(3, 30),
            group(4, 40),
            group(7, 370, ("0: USER_INPUT", 20), ("1: PLANNER_RESPONSE", 200), ("2: GENERIC", 80),
                  ("3: FINISH", 30), ("4: CHECKPOINT", 40)),
            group(8, 11),
            group(9, 12),
            group(10, 13),
        ])
        r = self.report()
        c = r["by_name"]
        self.assertEqual(c["User messages"], 20)
        self.assertEqual(c["Agent responses"], 240)  # planner + checkpoint
        self.assertEqual(c["Tool calls"], 80)
        self.assertEqual(c["System messages"], 30)  # FINISH
        self.assertEqual(c["System prompt"], 750)  # user_rules stays in the system prompt
        self.assertEqual(c["Skills"], 200)
        self.assertEqual(c["Subagents"], 30)
        self.assertEqual(c["Workflows"], 33)  # flows item + FLOWS group
        self.assertEqual(c["Legacy workflows"], 11)
        self.assertEqual(c["Plugins"], 12)
        self.assertEqual(c["Rules"], 30)
        self.assertEqual(c["MCP tools"], 40)
        self.assertNotIn("System overhead", c)
        self.assertEqual(r["used_tokens"], sum(v for v in c.values()))
        self.assertEqual(r["limit_tokens"], 1_000_000)
        self.assertTrue(r["has_breakdown"])

    def test_latest_generation_wins_over_larger_one(self):
        self.basic_steps()
        self.db.generation([group(1, 90000), group(7, 10, ("0: USER_INPUT", 10))])
        self.db.generation([group(1, 100), group(7, 10, ("0: USER_INPUT", 10))])
        self.assertEqual(self.report()["by_name"]["System prompt"], 100)

    def test_unknown_item_scales_step_estimates(self):
        self.basic_steps()
        self.db.generation([group(7, 315, ("0: USER_INPUT", 20), ("1: NOT_A_STEP_TYPE", 1))])
        c = self.report()["by_name"]
        # Step estimates 3 / 50 / 10 scaled by 315 / 63 = 5.
        self.assertEqual((c["User messages"], c["Agent responses"], c["Tool calls"]), (15, 250, 50))

    def test_overhead_only_without_prompt_or_tools(self):
        self.basic_steps()
        self.db.generation([group(7, 300, ("0: USER_INPUT", 300))], usage=usage(1000, 0, 500))
        self.assertEqual(self.report()["by_name"]["System overhead"], 1200)

    def test_no_overhead_with_system_prompt(self):
        self.basic_steps()
        self.db.generation([group(1, 100), group(7, 300, ("0: USER_INPUT", 300))], usage=usage(1000, 0, 500))
        self.assertNotIn("System overhead", self.report()["by_name"])

    # --- estimates without a breakdown ---

    def test_awaiting_generation_uses_step_estimates(self):
        self.basic_steps()
        self.db.step(FINISH, metadata=tool_call("b" * 8))
        r = self.report()
        c = r["by_name"]
        self.assertFalse(r["has_breakdown"])
        self.assertEqual((c["User messages"], c["Agent responses"], c["Tool calls"], c["System messages"]), (3, 50, 10, 2))
        self.assertEqual(r["limit_tokens"], 0)
        self.assertIn("Estimated usage (awaiting generation)", self.run_report())

    def test_tool_call_output_tokens_take_precedence(self):
        self.db.step(GENERIC, metadata=m(tool_call("a" * 400), f(23, 7)))
        self.assertEqual(self.report()["by_name"]["Tool calls"], 7)

    # --- compaction ---

    def test_compaction_zeroes_summarized_steps(self):
        self.basic_steps()
        self.db.step(CHECKPOINT, payload_field=P_CHECKPOINT,
                     payload=m(f(1, 0), f(11, 0), f(12, 2), f(4, "Fix the login bug"), f(5, "s" * 383)))
        self.db.step(USER_INPUT, payload_field=P_USER, payload=user_input("next question please"))  # 20 -> 5
        self.db.generation([group(1, 800), group(7, 370, ("0: USER_INPUT", 370))])
        r = self.report()
        c = r["by_name"]
        self.assertTrue(r["compacted"])
        self.assertEqual(c["User messages"], 5)
        self.assertEqual(c["Agent responses"], 100)  # (17 + 383) / 4 summary estimate
        self.assertEqual(c["Tool calls"], 0)
        self.assertEqual(c["System prompt"], 800)
        self.assertEqual(r["active_checkpoint"], 0)
        out = self.run_report()
        self.assertIn("Estimated after compaction · updates next turn", out)
        self.assertIn("Checkpoints (1) · /rewind", out)
        self.assertIn("└ Checkpoint 1 (active, in context): Fix the login bug", out)

    def test_checkpoint_already_in_generation_is_not_newer(self):
        self.basic_steps()
        self.db.step(CHECKPOINT, payload_field=P_CHECKPOINT, payload=m(f(1, 0), f(11, 0), f(12, 2)))
        self.db.generation([group(7, 10, ("0: USER_INPUT", 10))], checkpoint_index=0)
        r = self.report()
        self.assertFalse(r["compacted"])
        self.assertIn("steps 0–2", self.run_report())

    def test_checkpoint_buffer_counts_checkpoint_steps(self):
        self.db.step(CHECKPOINT, metadata=tool_call("c" * 80), payload_field=P_CHECKPOINT, payload=f(1, 0))
        self.db.step(PLANNER_RESPONSE, metadata=f(9, usage(0, 5)), payload_field=P_PLANNER, payload=planner("x"))
        r = self.report()
        self.assertEqual(r["checkpoint_buffer"], 20)
        self.assertNotIn(20, [v for k, v in r["by_name"].items()])

    # --- files ---

    def test_file_sections(self):
        home_uri = "file:///" + str(self.home).replace("\\", "/").lstrip("/")
        self.db.step(VIEW_FILE, metadata=tool_call("v" * 40), payload_field=P_VIEW_FILE,
                     payload=m(f(1, home_uri + "/.gemini/skills/foo/SKILL.md"), f(17, 1)))
        edit = lambda path: f(2, f(1, f(8, home_uri + path)))  # noqa: E731
        self.db.step(CODE_ACTION, metadata=tool_call("w" * 80), payload_field=P_CODE_ACTION, payload=m(edit("/brain/task.md"), f(21, 1)))
        self.db.step(CODE_ACTION, metadata=tool_call("w" * 80), payload_field=P_CODE_ACTION, payload=m(edit("/brain/task.md"), f(21, 1)))
        self.db.step(CODE_ACTION, metadata=tool_call("k" * 40), payload_field=P_CODE_ACTION, payload=m(edit("/knowledge/a.md"), f(24, 1)))
        (self.home / ".gemini" / "skills").mkdir(parents=True)
        (self.home / ".gemini" / "GEMINI.md").write_text("x")
        (self.home / ".gemini" / "antigravity" / "skills").mkdir(parents=True)
        (self.home / ".gemini" / "config" / "skills").mkdir(parents=True)  # not an auto-loaded folder
        (self.home / "ws" / ".agents" / "rules").mkdir(parents=True)
        (self.home / "ws" / ".agents" / "hooks.json").write_text("{}")
        r = self.report("--workspace", str(self.home / "ws"))
        self.assertEqual(r["skill_files"], [{"path": "~/.gemini/skills/foo/SKILL.md", "tokens": 10}])
        self.assertEqual(r["artifact_files"], [{"path": "~/brain/task.md", "tokens": 20}])
        self.assertEqual(r["knowledge_files"], [{"path": "~/knowledge/a.md", "tokens": 10}])
        self.assertEqual([s["path"] for s in r["system_files"]],
                         ["~/.gemini/GEMINI.md", "~/.gemini/skills/", "~/.gemini/antigravity/skills/",
                          ".agents/rules/", ".agents/hooks.json"])
        out = self.run_report("--workspace", str(self.home / "ws"))
        self.assertIn("Knowledge files · /rules\n └ ~/knowledge/a.md: 10 tokens", out)
        self.assertIn("System files · auto-loaded\n └ ~/.gemini/GEMINI.md\n", out)

    def test_generic_steps_are_rehydrated(self):
        home_uri = "file:///" + str(self.home).replace("\\", "/").lstrip("/")
        # Desktop app: a write wrapped in a GENERIC step that packs the original code_action step.
        original = m(f(1, CODE_ACTION), f(4, 3), f(5, tool_call("w" * 80)),
                     f(P_CODE_ACTION, m(f(2, f(1, f(8, home_uri + "/brain/plan.md"))), f(21, 1))))
        packed = m(f(1, "type.googleapis.com/gemini_coder.Step"), f(2, original))
        self.db.step(GENERIC, metadata=tool_call("ignored"), payload_field=140, payload=f(2, f(6, packed)))
        # A GENERIC view_file with no packed original: rebuilt from the tool call arguments.
        args = json.dumps({"AbsolutePath": str(self.home / "skills" / "x" / "SKILL.md")})
        self.db.step(GENERIC, metadata=f(4, m(f(2, "view_file"), f(3, args))), payload_field=140, payload=f(2, b""))
        r = self.report()
        self.assertEqual(r["artifact_files"], [{"path": "~/brain/plan.md", "tokens": 20}])
        self.assertEqual(r["skill_files"], [{"path": "~/skills/x/SKILL.md", "tokens": len(args) // 4}])

    # --- model label and context limit ---

    def test_native_window_and_label_from_model_id(self):
        self.basic_steps()
        self.db.generation([group(7, 300, ("0: USER_INPUT", 300))], max_context=256_000,
                           model="gemini-3.8-flash-medium", display_name="")
        r = self.report()
        self.assertEqual(r["model"], "Gemini 3.8 Flash (Medium)")
        self.assertEqual(r["limit_tokens"], 1_048_576)
        self.assertEqual(r["request_budget_tokens"], 256_000)
        self.assertIn("Gemini 3.8 Flash (Medium) · 300/1.0M tokens", self.run_report())

    def test_model_catalog_overrides_table(self):
        self.basic_steps()
        self.db.generation([group(1, 100), group(7, 300, ("0: USER_INPUT", 300))],
                           model="gemini-9-test-high", display_name="")
        catalog = self.home / "catalog.json"
        catalog.write_text(json.dumps({"gemini-9-test-high": {"maxTokens": 2_000_000, "displayName": "Gemini 9 Test (High)"}}))
        r = self.report("--model-catalog", str(catalog))
        self.assertEqual((r["model"], r["limit_tokens"]), ("Gemini 9 Test (High)", 2_000_000))
        self.assertEqual(r["heading"], "Token usage by category")
        self.assertEqual(r["grid_segments"], [100, 300, 0, 0, 0])
        self.assertTrue(r["text"].startswith("└ Context Usage"))
        self.assertIn("Gemini 9 Test (High) · 400/2M tokens", r["text"])

    def test_unknown_model_falls_back_to_request_budget(self):
        self.basic_steps()
        self.db.generation([group(7, 300, ("0: USER_INPUT", 300))], max_context=256_000, model="new-model-x", display_name="")
        r = self.report()
        self.assertEqual((r["model"], r["limit_tokens"]), ("New Model X", 256_000))

    # --- rendering ---

    def test_text_layout(self):
        self.basic_steps()
        self.db.generation([group(1, 1000), group(7, 300, ("0: USER_INPUT", 300))], max_context=256_000)
        out = self.run_report()
        lines = out.splitlines()
        self.assertEqual(lines[0], "└ Context Usage")
        self.assertTrue(lines[2].endswith("Test Model · 1.3k/256.0k tokens"))
        self.assertIn("◉ Agent responses: 0 tokens (0.0%)", out)  # always shown
        self.assertNotIn("Plugins", out)  # zero, hidden
        self.assertTrue(out.rstrip().endswith("Related: /artifact · /skill · /rewind"))
        grid_rows = [l for l in lines if l.startswith(("◉", "□"))]
        self.assertEqual(len(grid_rows[0].split("   ")[0].split(" ")), 20)  # 20 columns at width 100

    def test_limit_override_and_narrow_layout(self):
        self.basic_steps()
        self.db.generation([group(7, 300, ("0: USER_INPUT", 300))])
        out = self.run_report("--limit", "200000", "--width", "60")
        lines = out.splitlines()
        self.assertEqual(lines[2], "Test Model · 300/200.0k tokens")  # stats above the grid
        self.assertTrue(lines[-3].startswith("□"))

    # --- subagents ---

    def test_subagent_discovery_and_summary(self):
        self.basic_steps()
        sub1_id = "11111111-2222-3333-4444-555555555555"
        sub2_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

        # Parent step invokes sub1
        invoke_args = json.dumps({"Role": "Codebase Researcher", "TypeName": "research", "Prompt": "inspect files"})
        invoke_out = f'Created the following subagent:\n{{\n  "conversationId": "{sub1_id}"\n}}'
        self.db.step(
            GENERIC,
            metadata=f(4, m(f(2, "invoke_subagent"), f(3, invoke_args))),
            payload_field=140,
            payload=f(2, f(1, invoke_out)),
        )
        self.db.generation([group(1, 500), group(7, 300, ("0: USER_INPUT", 300))], max_context=256_000, model="gemini-4-argon-high")

        # Subagent 1: completed and reported back after 1 compaction
        sub1 = ConversationDB(self.home / f"{sub1_id}.db")
        sub1.trajectory_meta(parent_id="conv", root_id="conv", role="Codebase Researcher", type_name="research", created_at=1000)
        sub1.step(
            GENERIC,
            metadata=m(f(1, f(1, 1005)), f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": "/repo/app/main.py", "StartLine": 1, "EndLine": 50}))))),
        )
        sub1.step(CHECKPOINT, payload_field=P_CHECKPOINT, payload=m(f(1, 0), f(11, 0), f(12, 1), f(4, "Initial scan")))
        sub1.step(
            GENERIC,
            metadata=m(
                f(1, f(1, 1060)),
                f(8, f(1, 1065)),
                f(4, m(f(2, "send_message"), f(3, json.dumps({"Message": "# Audit Summary\nAll clean."})))),
            ),
        )
        sub1.step(
            PLANNER_RESPONSE,
            metadata=m(
                f(1, f(1, 1061)),
                f(6, m(f(1, 1062), f(2, 500_000_000))),
                f(7, f(1, 1066)),
                f(9, usage(10_000, 500, 40_000, thinking=300, response=200)),
            ),
            payload_field=P_PLANNER,
            payload=planner("Done."),
        )
        sub1.generation(
            [group(1, 10_000), group(7, 41_200, ("0: USER_INPUT", 41_200))],
            max_context=256_000,
            usage=usage(10_000, 500, 40_000, thinking=300, response=200),
            checkpoint_index=0,
            model="gemini-4-argon-high",
            display_name="Gemini 4 Argon (High)",
        )
        sub1.executor_meta(term_reason=4, last_step_idx=2)
        sub1.close()

        # Subagent 2: discovered via trajectory_metadata_blob, currently generating
        sub2 = ConversationDB(self.home / f"{sub2_id}.db")
        sub2.trajectory_meta(parent_id="conv", root_id="conv", role="Security Auditor", type_name="research", created_at=1010)
        sub2.step(
            GENERIC,
            metadata=m(
                f(1, f(1, 1012)),
                f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "pytest -q", "toolSummary": "Run unit tests"})))),
            ),
        )
        sub2.step(
            PLANNER_RESPONSE,
            metadata=f(1, f(1, 1030)),
            payload_field=P_PLANNER,
            payload=planner("Checking test output..."),
            status=8,  # GENERATING
        )
        sub2.generation(
            [group(1, 8_000), group(7, 200_000, ("0: USER_INPUT", 200_000))],
            max_context=256_000,
            model="gemini-3.8-flash-tiered",
            display_name="",
        )
        sub2.close()

        r = self.report()
        self.assertEqual(len(r["subagents"]), 2)

        # Active subagent (sub2, generating, last_active_at=1030) is placed above
        # completed subagent (sub1, reported, last_active_at=1066).
        s2, s1 = r["subagents"][0], r["subagents"][1]
        self.assertEqual(s1["conversation_id"], sub1_id)
        self.assertEqual(s1["role"], "Codebase Researcher")
        self.assertEqual(s1["type_name"], "research")
        self.assertEqual(s1["model"], "Gemini 4 Argon (High)")
        self.assertEqual(s1["state"], "reported")
        self.assertTrue(s1["has_reported"])
        self.assertEqual(s1["used_tokens"], 51_200)
        self.assertEqual(s1["request_budget_tokens"], 256_000)
        self.assertEqual(s1["budget_pct"], 20.0)
        self.assertEqual(s1["checkpoint_count"], 1)
        self.assertEqual(s1["duration_seconds"], 66)
        self.assertEqual(s1["current_action"], "Sent report to parent")
        self.assertEqual(s1["recent_steps"][0]["label"], "Read main.py (L1-50)")
        self.assertEqual(
            (
                s1["recent_steps"][-1]["input_tokens"],
                s1["recent_steps"][-1]["output_tokens"],
                s1["recent_steps"][-1]["cache_read_tokens"],
                s1["recent_steps"][-1]["ttft_seconds"],
                s1["recent_steps"][-1]["duration_seconds"],
            ),
            (10_000, 500, 40_000, 1.5, 5.0),
        )
        self.assertEqual(
            s1["cache_stats"],
            {
                "turns": 1,
                "last_input_tokens": 10_000,
                "last_cache_read_tokens": 40_000,
                "last_prompt_tokens": 50_000,
                "last_hit_pct": 80.0,
                "total_input_tokens": 10_000,
                "total_cache_read_tokens": 40_000,
                "total_prompt_tokens": 50_000,
                "total_hit_pct": 80.0,
            },
        )
        self.assertEqual(r["cache_stats"]["turns"], 1)
        self.assertEqual(r["cache_stats"]["last_input_tokens"], 900)
        self.assertEqual(r["cache_stats"]["last_cache_read_tokens"], 0)
        self.assertEqual(
            s1["output_stats"],
            {
                "turns": 1,
                "last_output_tokens": 500,
                "last_thinking_tokens": 300,
                "last_response_tokens": 200,
                "last_ttft_seconds": 1.5,
                "last_stream_seconds": 3.5,
                "last_duration_seconds": 5.0,
                "last_tps": 100.0,
                "total_output_tokens": 500,
                "total_duration_seconds": 5.0,
                "avg_tps": 100.0,
            },
        )
        self.assertIn("100.0 tok/s", r["text"])

        self.assertEqual(s2["conversation_id"], sub2_id)
        self.assertEqual(s2["role"], "Security Auditor")
        self.assertEqual(s2["model"], "Gemini 3.8 Flash (Tiered)")
        self.assertEqual(s2["state"], "generating")
        self.assertEqual(s2["used_tokens"], 208_000)
        self.assertEqual(s2["budget_pct"], 81.2)
        self.assertEqual(s2["current_action"], "Generating response…")
        self.assertIn("Subagents (2)", r["text"])
        self.assertIn("[REPORTED] Codebase Researcher (research): 51.2k/256.0k budget (20.0%) · Gemini 4 Argon (High)", r["text"])
        self.assertIn("[GENERATING] Security Auditor (research): 208.0k/256.0k budget (81.2%) · Gemini 3.8 Flash (Tiered)", r["text"])

    def test_subagent_direct_report_lineage(self):
        self.db.trajectory_meta(
            parent_id="parent-uuid-1234",
            root_id="root-uuid-5678",
            role="Database Debugger",
            type_name="self",
            created_at=2000,
            nesting_depth=2,
        )
        self.basic_steps()
        r = self.report()
        self.assertEqual(r["parent_conversation_id"], "parent-uuid-1234")
        self.assertEqual(r["root_conversation_id"], "root-uuid-5678")
        self.assertEqual(
            r["subagent_info"],
            {"type_name": "self", "role": "Database Debugger", "nesting_depth": 2},
        )

    def test_main_agent_activity_and_aggregated_step_metrics(self):
        self.db.step(USER_INPUT, payload_field=P_USER, payload=user_input("inspect and test"))
        # Turn 1 (idx 1..3): LLM reasoning step + 2 tool executions (read_file + run_command)
        self.db.step(
            PLANNER_RESPONSE,
            metadata=m(
                f(1, f(1, 2000)),
                f(6, m(f(1, 2001), f(2, 200_000_000))),
                f(7, m(f(1, 2003), f(2, 800_000_000))),
                f(9, usage(4_000, 220, 36_000, thinking=140, response=80)),
            ),
            payload_field=P_PLANNER,
            payload=m(f(1, "Checking repo"), f(8, "Need to read config and run tests")),
        )
        self.db.step(
            GENERIC,
            metadata=f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": "/repo/config.py", "StartLine": 1, "EndLine": 40})))),
        )
        self.db.step(
            GENERIC,
            metadata=f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "pytest -q", "toolSummary": "Run pytest"})))),
            status=2,  # RUNNING
        )
        self.db.generation(
            [group(1, 8_000), group(7, 32_000, ("0: USER_INPUT", 32_000))],
            max_context=256_000,
            model="gemini-4-argon-medium",
        )
        r = self.report()
        self.assertEqual(r["state"], "running")
        self.assertEqual(r["step_count"], 4)
        self.assertEqual(r["observed_step_count"], 1)
        self.assertEqual(r["current_step_idx"], 3)
        self.assertEqual(r["current_action"], "Run: Run pytest")
        self.assertEqual(len(r["recent_steps"]), 1)
        st0 = r["recent_steps"][0]
        self.assertEqual((st0["idx"], st0["end_idx"], st0["status"]), (1, 3, "running"))
        self.assertEqual(st0["label"], "Read config.py (L1-40) · Run: Run pytest")
        self.assertEqual(st0["input_tokens"], 4_000)
        self.assertEqual(st0["output_tokens"], 220)
        self.assertEqual(st0["thinking_tokens"], 140)
        self.assertEqual(st0["response_tokens"], 80)
        self.assertEqual(st0["cache_read_tokens"], 36_000)
        self.assertEqual(st0["ttft_seconds"], 1.2)
        self.assertEqual(st0["duration_seconds"], 3.8)

    def test_effective_budget_tokens_and_lifecycle_hook(self):
        self.db.step(USER_INPUT, payload_field=P_USER, payload=user_input("initial prompt"))
        self.db.step(
            PLANNER_RESPONSE,
            metadata=f(9, usage(20_000, 2_000, 200_000)),  # 222,000 prefix tokens (86.7% of 256k)
            payload_field=P_PLANNER,
            payload=planner("working..."),
        )
        self.db.step(
            GENERIC,
            metadata=tool_call("a" * 400),  # 100 tokens
            payload_field=140,
            payload=f(2, f(1, "b" * 3_600)),  # 900 tokens in generic tool output -> +1,000 delta
        )
        self.db.generation(
            [group(1, 10_000), group(7, 170_000, ("0: USER_INPUT", 170_000))],
            max_context=256_000,
            model="gemini-3-1-pro-high",
        )
        r = self.report()
        self.assertEqual(r["used_tokens"], 180_000)
        self.assertEqual(r["budget_used_tokens"], 223_000)
        self.assertEqual(r["budget_pct"], 87.1)

        main_mjs = SCRIPT.parent / "main.mjs"
        js_code = (
            f"import {{ evaluateLifecycleHook, readHookConfig, writeHookConfig }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const stateMap = {{}};\n"
            f"const dbPath = {json.dumps(str(self.db_path))};\n"
            f"const r1 = evaluateLifecycleHook('PostInvocation', {{ initialNumSteps: 0 }}, {{ dbPath, stateMap, config: {{ agentAlert: 'tiered' }} }});\n"
            f"const r2 = evaluateLifecycleHook('PostInvocation', {{ initialNumSteps: 0 }}, {{ dbPath, stateMap, config: {{ agentAlert: 'tiered' }} }});\n"
            f"const rCrit = evaluateLifecycleHook('PostInvocation', {{ initialNumSteps: 0 }}, {{ dbPath, stateMap: {{}}, config: {{ agentAlert: 'critical' }} }});\n"
            f"writeHookConfig({{ activityLimit: 2, sectionOrder: ['activity', 'subagents', 'invalid_sec'], hiddenSections: ['system_files', 'bogus'] }});\n"
            f"const cfg = readHookConfig();\n"
            f"writeHookConfig({{ activityLimit: 99 }});\n"
            f"const cfgInvalid = readHookConfig();\n"
            f"writeHookConfig({{ activityLimit: 'all' }});\n"
            f"const cfgAll = readHookConfig();\n"
            f"console.log(JSON.stringify({{ r1, r2, rCrit, cfg, cfgInvalid, cfgAll }}));\n"
        )
        node_env = dict(os.environ, ANTIGRAVITY_GEMINI_DIR=str(self.home))
        out = subprocess.check_output(["node", "--input-type=module", "-e", js_code], text=True, env=node_env)
        parsed = json.loads(out)
        self.assertIn("87.1%", parsed["r1"]["injectSteps"][0]["ephemeralMessage"])
        self.assertEqual(parsed["r2"], {})  # deduplicated within the same warn85 tier
        self.assertEqual(parsed["rCrit"], {})  # suppressed when mode is critical (>=95%)
        self.assertEqual(parsed["cfg"]["activityLimit"], 2)
        self.assertEqual(parsed["cfgInvalid"]["activityLimit"], 8)
        self.assertEqual(parsed["cfgAll"]["activityLimit"], "all")
        self.assertEqual(
            parsed["cfg"]["sectionOrder"],
            ["activity", "subagents", "grid", "token_usage", "checkpoints", "context_files", "system_files"],
        )
        self.assertEqual(parsed["cfg"]["hiddenSections"], ["system_files"])

    def test_waiting_ttft_and_compacting_states(self):
        # 1. In-DB PLANNER_RESPONSE before first token arrives -> waiting_ttft (even if gen_metadata holds prior call usage)
        self.db.step(USER_INPUT, payload_field=P_USER, payload=user_input("hello"))
        self.db.step(
            PLANNER_RESPONSE,
            metadata=f(1, f(1, 3000)),
            payload_field=P_PLANNER,
            payload=b"",
            status=8,  # GENERATING with empty text and no first_token_at
        )
        self.db.generation(
            [group(1, 4000)],
            usage=usage(input_tokens=4000, output=120, cache_read=1000),
            ttft_sec=2,
            stream_sec=3,
        )
        r_ttft = self.report()
        self.assertEqual(r_ttft["state"], "waiting_ttft")
        self.assertEqual(r_ttft["current_action"], "Waiting for first token…")
        self.assertEqual(r_ttft["current_step_started_at"], 3000.0)
        self.assertEqual(r_ttft["recent_steps"][-1]["phase"], "waiting_ttft")
        self.assertFalse(r_ttft["recent_steps"][-1]["has_usage"])
        self.assertIsNone(r_ttft["recent_steps"][-1]["ttft_seconds"])
        self.assertEqual(r_ttft["recent_steps"][-1]["started_at"], 3000.0)

        # 2. In-DB CHECKPOINT with status=RUNNING -> compacting
        ck_db_path = self.home / "ck_inflight.db"
        ck_db = ConversationDB(ck_db_path)
        ck_db.step(USER_INPUT, payload_field=P_USER, payload=user_input("<USER_REQUEST>\n/compact \n</USER_REQUEST>"))
        ck_db.step(
            CHECKPOINT,
            metadata=f(1, f(1, 3050)),
            payload_field=P_CHECKPOINT,
            payload=f(1, 0),
            status=2,  # RUNNING
        )
        ck_db.close()
        r_ck = json.loads(subprocess.check_output([sys.executable, str(SCRIPT), "--db", str(ck_db_path), "--json"], text=True))
        self.assertEqual(r_ck["state"], "compacting")
        self.assertEqual(r_ck["current_action"], "Compacting context… (Checkpoint #1)")
        self.assertEqual(r_ck["recent_steps"][-1]["status"], "compacting")

        # 3. Pre-SQLite-flush live synthesis via applyLiveAgentState (/compact vs normal TTFT wait)
        pre_db_path = self.home / "pre_flush.db"
        pre_db = ConversationDB(pre_db_path)
        pre_db.step(USER_INPUT, metadata=f(1, f(1, 3100)), payload_field=P_USER, payload=user_input("<USER_REQUEST>\n/compact \n</USER_REQUEST>"))
        pre_db.close()
        r_pre_compact = json.loads(subprocess.check_output([sys.executable, str(SCRIPT), "--db", str(pre_db_path), "--json"], text=True))
        self.assertTrue(r_pre_compact["last_step_is_compact_cmd"])
        self.assertFalse(r_pre_compact["has_inflight_step"])

        main_mjs = SCRIPT.parent / "main.mjs"
        js_code = (
            f"import {{ applyLiveAgentState }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const c1 = {json.dumps(r_pre_compact)};\n"
            f"applyLiveAgentState(c1, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 2 }});\n"
            f"const c2 = {{ ...{json.dumps(r_pre_compact)}, conversation_id: 'ttft-conv', last_step_is_compact_cmd: false, recent_steps: [] }};\n"
            f"applyLiveAgentState(c2, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 2 }});\n"
            f"console.log(JSON.stringify({{ c1, c2 }}));\n"
        )
        synced = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_code], text=True))
        self.assertEqual(synced["c1"]["state"], "compacting")
        self.assertIn("/compact · Checkpoint #1", synced["c1"]["current_action"])
        self.assertEqual(synced["c1"]["recent_steps"][-1]["status"], "compacting")
        self.assertEqual(synced["c2"]["state"], "waiting_ttft")
        self.assertEqual(synced["c2"]["current_action"], "Waiting for first token…")
        self.assertEqual(synced["c2"]["recent_steps"][-1]["phase"], "waiting_ttft")

        # 4. Multi-tool LLM turn with a running child tool surfaces the active tool in recent_steps[-1]
        mt_db_path = self.home / "multi_tool_running.db"
        mt_db = ConversationDB(mt_db_path)
        mt_db.step(PLANNER_RESPONSE, metadata=f(1, f(1, 3200)), payload_field=P_PLANNER, payload=planner("Checking"))
        mt_db.step(GENERIC, metadata=m(f(1, f(1, 3201)), f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": "/repo/a.py"}))))))
        mt_db.step(GENERIC, metadata=m(f(1, f(1, 3202)), f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": "/repo/b.py"}))))))
        mt_db.step(
            GENERIC,
            metadata=m(f(1, f(1, 3205)), f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "pytest", "toolSummary": "Run pytest"}))))),
            status=2,  # RUNNING
        )
        mt_db.close()
        r_mt = json.loads(subprocess.check_output([sys.executable, str(SCRIPT), "--db", str(mt_db_path), "--json"], text=True))
        self.assertEqual(r_mt["recent_steps"][-1]["status"], "running")
        self.assertEqual(r_mt["recent_steps"][-1]["tool"], "run_command")
        self.assertEqual(r_mt["recent_steps"][-1]["label"], "Run: Run pytest (+2)")
        self.assertEqual(r_mt["recent_steps"][-1]["active_tool_started_at"], 3205.0)

        # 5. Detached background tasks (STATUS_RUNNING / later STATUS_CANCELED) do not block Waiting TTFT or stick as running
        bg_db_path = self.home / "bg_task.db"
        bg_db = ConversationDB(bg_db_path)
        bg_db.step(PLANNER_RESPONSE, metadata=f(1, f(1, 3300)), payload_field=P_PLANNER, payload=planner("Start daemon"))
        bg_db.step(
            GENERIC,
            metadata=m(f(1, f(1, 3301)), f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "node server.mjs", "toolSummary": "Start server"}))))),
            payload_field=140,
            payload=f(2, f(1, "Tool is running as a background task with task id: conv/task-1\n")),
            status=2,  # RUNNING in background while executor already moved on
        )
        bg_db.close()
        r_bg = json.loads(subprocess.check_output([sys.executable, str(SCRIPT), "--db", str(bg_db_path), "--json"], text=True))
        self.assertFalse(r_bg["has_inflight_step"])
        self.assertIsNone(r_bg["last_step_at"])
        self.assertEqual(r_bg["recent_steps"][-1]["status"], "done")

        js_bg = (
            f"import {{ applyLiveAgentState }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const c = {json.dumps(r_bg)};\n"
            f"applyLiveAgentState(c, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 3 }});\n"
            f"console.log(JSON.stringify(c));\n"
        )
        synced_bg = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_bg], text=True))
        self.assertEqual(synced_bg["state"], "waiting_ttft")
        self.assertEqual(synced_bg["recent_steps"][-1]["phase"], "waiting_ttft")
        self.assertEqual(synced_bg["recent_steps"][-2]["status"], "done")

        # 6. Superseded or terminated in-flight steps close cleanly without stuck live statuses
        stale_db_path = self.home / "stale_inflight.db"
        stale_db = ConversationDB(stale_db_path)
        stale_db.step(CHECKPOINT, metadata=f(1, f(1, 3400)), payload_field=P_CHECKPOINT, payload=f(1, 0), status=2)
        stale_db.step(PLANNER_RESPONSE, metadata=f(1, f(1, 3410)), payload_field=P_PLANNER, payload=b"", status=8)
        stale_db.executor_meta(term_reason=2, last_step_idx=1)  # USER_CANCELED covering both steps
        stale_db.close()
        r_stale = json.loads(subprocess.check_output([sys.executable, str(SCRIPT), "--db", str(stale_db_path), "--json"], text=True))
        self.assertEqual(r_stale["state"], "canceled")
        self.assertEqual(r_stale["current_action"], "Model response")
        self.assertEqual([s["status"] for s in r_stale["recent_steps"]], ["done", "done"])
        self.assertEqual(r_stale["recent_steps"][0]["label"], "Compacted context (Checkpoint #1)")
        self.assertEqual(r_stale["recent_steps"][1]["phase"], "done")

        # 7. Foreground running tool finishing before SQLite flush + auto-compact + IDLE cleanup + drilled subagent maxRecent=24
        self.assertIsNone(r_mt["last_step_at"])  # uncompleted foreground tool does not seed last_step_at with its start time
        js_edges = (
            f"import {{ applyLiveAgentState }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const fg = {json.dumps(r_mt)};\n"
            f"applyLiveAgentState(fg, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 5 }});\n"
            f"const autoCk = {{ conversation_id: 'auto-ck', step_count: 3, request_budget_tokens: 200000, budget_used_tokens: 205000, checkpoint_count: 2, recent_steps: [] }};\n"
            f"applyLiveAgentState(autoCk, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 4 }});\n"
            f"const idleClose = JSON.parse(JSON.stringify(autoCk));\n"
            f"applyLiveAgentState(idleClose, {{ status: 'CASCADE_RUN_STATUS_IDLE' }});\n"
            f"const drilledSub = {{ conversation_id: 'sub-24', step_count: 10, recent_steps: Array.from({{ length: 10 }}, (_, i) => ({{ idx: i, status: 'done', label: 's' + i }})) }};\n"
            f"applyLiveAgentState(drilledSub, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 11 }}, true, 24);\n"
            f"console.log(JSON.stringify({{ fg, autoCk, idleClose, drilledLen: drilledSub.recent_steps.length }}));\n"
        )
        edges = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_edges], text=True))
        self.assertEqual(edges["fg"]["state"], "waiting_ttft")
        self.assertGreater(edges["fg"]["recent_steps"][-1]["started_at"], 1_000_000_000)
        self.assertEqual(edges["fg"]["recent_steps"][-2]["status"], "done")
        self.assertEqual(edges["autoCk"]["state"], "compacting")
        self.assertIn("auto · Checkpoint #3", edges["autoCk"]["current_action"])
        self.assertEqual(edges["idleClose"]["state"], "idle")
        self.assertIsNone(edges["idleClose"]["current_step_started_at"])
        self.assertEqual(edges["idleClose"]["recent_steps"][-1]["status"], "done")
        self.assertEqual(edges["idleClose"]["recent_steps"][-1]["label"], "Compacted context (auto · Checkpoint #3)")
        self.assertEqual(edges["drilledLen"], 11)

    def test_report_cache_incremental_and_worker_protocol(self):
        self.db.close()
        # 1. Start with an in-flight waiting-TTFT planner step and an in-flight tool step
        db_path = self.home / "inc_main.db"
        sub_path = self.home / "inc_sub.db"

        sub = ConversationDB(sub_path)
        sub.trajectory_meta(parent_id="inc_main", root_id="inc_main", role="Worker", type_name="research", created_at=100)
        sub.step(USER_INPUT, metadata=f(1, f(1, 100)), payload_field=P_USER, payload=f(2, "go"))
        sub.step(PLANNER_RESPONSE, metadata=f(1, f(1, 101)), payload_field=P_PLANNER, payload=f(1, "working"), status=8)
        sub.close()

        # Also place a bogus directory named *.db and a corrupt .db file in the same folder
        (self.home / "not_a_file.db").mkdir()
        corrupt_path = self.home / "corrupt.db"
        corrupt_path.write_bytes(b"not a sqlite database")

        db = ConversationDB(db_path)
        db.step(USER_INPUT, metadata=f(1, f(1, 1000)), payload_field=P_USER, payload=f(2, "hello"))
        # Earlier in-flight tool step (pos 1) that will finish later
        db.step(GENERIC, metadata=m(f(1, f(1, 1001)), f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "echo hi"}))))),
                payload_field=context_report.STEP_GENERIC, payload=f(2, f(1, "running")), status=2)
        # Tail waiting-TTFT planner step (pos 2)
        db.step(PLANNER_RESPONSE, metadata=f(1, f(1, 1002)), payload_field=P_PLANNER, payload=b"", status=8)
        db.generation([group(7, 10)], usage=usage(input_tokens=10, output=5, cache_read=10))
        db.close()

        cache = context_report.ReportCache()
        p1, *_ = context_report.build_report(db_path, cache=cache)
        p1_full, *_ = context_report.build_report(db_path, cache=None)
        self.assertEqual(p1, p1_full)
        self.assertEqual(p1["state"], "waiting_ttft")
        self.assertEqual(len(p1["subagents"]), 1)
        self.assertEqual(p1["subagents"][0]["state"], "generating")
        # Corrupt file must not be negative-cached in dir_lineage
        dir_bucket = cache.dir_lineage.get(str(self.home.resolve()), {})
        self.assertNotIn("corrupt", dir_bucket)

        # 2. In-place TTFT -> Thinking/Gen update + earlier in-flight tool completes + same-length gen_metadata update + new step appended
        conn = sqlite3.connect(db_path)
        md_tool_done = m(f(1, f(1, 1001)), f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "echo hi"})))), f(7, f(1, 1005)))
        pb_tool_done = m(f(1, GENERIC), f(4, 3), f(5, md_tool_done), f(context_report.STEP_GENERIC, f(2, f(1, "done"))))
        conn.execute("UPDATE steps SET status = 3, metadata = ?, step_payload = ? WHERE idx = 1", (md_tool_done, pb_tool_done))

        md_gen = m(f(1, f(1, 1002)), f(6, f(1, 1004)))
        pb_gen = m(f(1, PLANNER_RESPONSE), f(4, 8), f(5, md_gen), f(P_PLANNER, f(8, "thinking now")))
        conn.execute("UPDATE steps SET status = 8, metadata = ?, step_payload = ? WHERE idx = 2", (md_gen, pb_gen))

        # Same-length in-place update on gen_metadata (10 -> 20 keeps exact byte length)
        cwm2 = m(f(1, 0), f(3, m(f(1, group(7, 20)))), f(4, 1_000_000))
        gen_same_len = m(
            f(1, m(f(4, usage(input_tokens=20, output=5, cache_read=20)), f(9, m(f(2, -1 & 0xFFFFFFFFFFFFFFFF), f(10, cwm2))), f(21, "Test Model"))),
            f(3, f(28, "test-model")),
        )
        old_gen_bytes = conn.execute("SELECT data FROM gen_metadata WHERE idx = 0").fetchone()[0]
        self.assertEqual(len(old_gen_bytes), len(gen_same_len))
        conn.execute("UPDATE gen_metadata SET data = ? WHERE idx = 0", (gen_same_len,))
        conn.commit()
        conn.close()
        st = db_path.stat()
        os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        p2, *_ = context_report.build_report(db_path, cache=cache)
        p2_full, *_ = context_report.build_report(db_path, cache=None)
        self.assertEqual(p2, p2_full)
        self.assertEqual(p2["state"], "generating")
        self.assertEqual(p2["recent_steps"][-1]["phase"], "thinking")
        self.assertEqual(p2["recent_steps"][0]["status"], "done")
        self.assertEqual(p2["cache_stats"]["last_cache_read_tokens"], 20)

        # 2b. Append a brand new step (idx = 3)
        conn = sqlite3.connect(db_path)
        md_done = m(f(1, f(1, 1002)), f(6, f(1, 1004)), f(7, f(1, 1008)))
        pb_done = m(f(1, PLANNER_RESPONSE), f(4, 3), f(5, md_done), f(P_PLANNER, f(1, "all set")))
        conn.execute("UPDATE steps SET status = 3, metadata = ?, step_payload = ? WHERE idx = 2", (md_done, pb_done))
        md_u2 = f(1, f(1, 1010))
        pb_u2 = m(f(1, USER_INPUT), f(4, 3), f(5, md_u2), f(P_USER, f(2, "next")))
        conn.execute("INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (3, ?, 3, ?, ?)", (USER_INPUT, md_u2, pb_u2))
        conn.commit()
        conn.close()
        st = db_path.stat()
        os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_500_000))

        p2b, *_ = context_report.build_report(db_path, cache=cache)
        p2b_full, *_ = context_report.build_report(db_path, cache=None)
        self.assertEqual(p2b, p2b_full)
        self.assertEqual(p2b["step_count"], 4)

        # 3. Update subagent DB -> cached subagent invalidates and updates
        conn_s = sqlite3.connect(sub_path)
        md_s_done = m(f(1, f(1, 101)), f(7, f(1, 105)))
        pb_s_done = m(f(1, PLANNER_RESPONSE), f(4, 3), f(5, md_s_done), f(P_PLANNER, f(1, "finished")))
        conn_s.execute("UPDATE steps SET status = 3, metadata = ?, step_payload = ? WHERE idx = 1", (md_s_done, pb_s_done))
        conn_s.execute("INSERT INTO executor_metadata (idx, data) VALUES (0, ?)", (m(f(1, 4), f(3, 1)),))
        conn_s.commit()
        conn_s.close()
        st_s = sub_path.stat()
        os.utime(sub_path, ns=(st_s.st_atime_ns, st_s.st_mtime_ns + 1_000_000))

        p3, *_ = context_report.build_report(db_path, cache=cache)
        p3_full, *_ = context_report.build_report(db_path, cache=None)
        self.assertEqual(p3, p3_full)
        self.assertEqual(p3["subagents"][0]["state"], "idle")

        # 4. Simulate /rewind (step deletion) -> incremental loader falls back to full reload cleanly
        conn = sqlite3.connect(db_path)
        conn.execute("DELETE FROM steps WHERE idx >= 2")
        conn.commit()
        conn.close()
        st = db_path.stat()
        os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))

        p4, *_ = context_report.build_report(db_path, cache=cache)
        p4_full, *_ = context_report.build_report(db_path, cache=None)
        self.assertEqual(p4, p4_full)
        self.assertEqual(p4["step_count"], 2)

        # 5. Persistent --worker NDJSON protocol handles valid, error, and follow-up requests
        with subprocess.Popen(
            [sys.executable, str(SCRIPT), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        ) as proc:
            reqs = [
                {"id": 1, "db": str(db_path)},
                {"id": 2, "db": str(self.home / "missing.db")},
                {"id": 3, "db": str(db_path)},
            ]
            for r in reqs:
                proc.stdin.write(json.dumps(r) + "\n")
            proc.stdin.flush()
            proc.stdin.close()
            lines = [json.loads(ln) for ln in proc.stdout.read().splitlines() if ln.strip()]
            proc.wait(timeout=10)
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0]["ok"])
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(lines[0]["result"], p4)
        self.assertFalse(lines[1]["ok"])
        self.assertEqual(lines[1]["id"], 2)
        self.assertTrue(lines[2]["ok"])
        self.assertEqual(lines[2]["result"], p4)

        # 6. Node main.mjs runReportWorker / stopReportWorker: concurrent calls + restart after stop
        main_mjs = SCRIPT.parent / "main.mjs"
        js_worker = (
            f"import {{ runReportWorker, stopReportWorker }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const db = {json.dumps(str(db_path))};\n"
            f"const [a, b] = await Promise.all([runReportWorker({{ db }}), runReportWorker({{ db }})]);\n"
            f"stopReportWorker();\n"
            f"const c = await runReportWorker({{ db }});\n"
            f"stopReportWorker();\n"
            f"console.log(JSON.stringify({{ a: a.step_count, b: b.step_count, c: c.step_count }}));\n"
        )
        node_out = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_worker], text=True))
        self.assertEqual(node_out, {"a": 2, "b": 2, "c": 2})

    def test_retrying_and_terminal_error_steps(self):
        # 1. Trailing transient ERROR_MESSAGE steps -> live retrying state (not overwritten by waiting_ttft)
        self.db.step(USER_INPUT, metadata=f(1, ts_pb(4000.0)), payload_field=P_USER, payload=user_input("hi"))
        self.db.step(
            ERROR_MESSAGE,
            metadata=m(f(1, ts_pb(4012.0)), f(8, ts_pb(4012.0))),
            payload_field=P_ERROR,
            payload=error_msg('API error (attempt 1): request failed: Post "https://daily-cloudcode-pa.googleapis.com/v1": EOF'),
        )
        self.db.step(
            ERROR_MESSAGE,
            metadata=m(f(1, ts_pb(4020.0)), f(8, ts_pb(4020.0))),
            payload_field=P_ERROR,
            payload=error_msg("API error (attempt 2): UNAVAILABLE (code 503): overload"),
        )
        r_retry = self.report()
        self.assertEqual(r_retry["state"], "retrying")
        self.assertEqual(r_retry["current_step_started_at"], 4012.0)
        self.assertIn("Retrying (attempt 3)", r_retry["current_action"])
        self.assertIn("UNAVAILABLE (code 503)", r_retry["current_action"])
        tail = r_retry["recent_steps"][-1]
        self.assertEqual(tail["kind"], "retry")
        self.assertEqual(tail["status"], "retrying")
        self.assertEqual(tail["retry_count"], 2)
        self.assertEqual(tail["started_at"], 4012.0)

        # main.mjs keeps retrying intact while running and closes to error/canceled on IDLE
        main_mjs = SCRIPT.parent / "main.mjs"
        js_retry = (
            f"import {{ applyLiveAgentState }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const liveRun = {json.dumps(r_retry)};\n"
            f"applyLiveAgentState(liveRun, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 4 }});\n"
            f"const liveErr = {json.dumps(r_retry)};\n"
            f"applyLiveAgentState(liveErr, {{ status: 'CASCADE_RUN_STATUS_IDLE', latestExecutorTerminationReason: 'EXECUTOR_TERMINATION_REASON_ERROR' }});\n"
            f"const liveCancel = {json.dumps(r_retry)};\n"
            f"applyLiveAgentState(liveCancel, {{ status: 'CASCADE_RUN_STATUS_IDLE', latestExecutorTerminationReason: 'EXECUTOR_TERMINATION_REASON_USER_CANCELED' }});\n"
            f"console.log(JSON.stringify({{ liveRun, liveErr, liveCancel }}));\n"
        )
        synced = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_retry], text=True))
        self.assertEqual(synced["liveRun"]["state"], "retrying")
        self.assertEqual(len(synced["liveRun"]["recent_steps"]), 1)
        self.assertEqual(synced["liveErr"]["state"], "error")
        self.assertEqual(synced["liveErr"]["recent_steps"][-1]["status"], "error")
        self.assertEqual(synced["liveCancel"]["state"], "canceled")
        self.assertEqual(synced["liveCancel"]["recent_steps"][-1]["status"], "canceled")

        # 2. In-flight PLANNER_RESPONSE after retries stays retrying until first token, then preserves retry stats
        db2_path = self.home / "retry_recover.db"
        db2 = ConversationDB(db2_path)
        db2.step(USER_INPUT, metadata=f(1, ts_pb(4100.0)), payload_field=P_USER, payload=user_input("go"))
        db2.step(
            ERROR_MESSAGE,
            metadata=m(f(1, ts_pb(4110.0)), f(8, ts_pb(4110.0))),
            payload_field=P_ERROR,
            payload=error_msg("API error (attempt 1): request failed: timeout"),
        )
        db2.step(
            PLANNER_RESPONSE,
            metadata=f(1, ts_pb(4125.5)),
            payload_field=P_PLANNER,
            payload=b"",
            status=8,  # GENERATING before first token
        )
        db2.close()
        r_inflight, *_ = context_report.build_report(db2_path)
        self.assertEqual(r_inflight["state"], "retrying")
        self.assertEqual(r_inflight["recent_steps"][-1]["phase"], "retrying")
        self.assertEqual(r_inflight["recent_steps"][-1]["retry_count"], 1)
        self.assertEqual(r_inflight["recent_steps"][-1]["retry_seconds"], 25.5)
        self.assertIsNone(r_inflight["recent_steps"][-1]["prep_seconds"])

        # After completion + executor_metadata termination, retry_count/retry_seconds/retry_reason survive
        conn = sqlite3.connect(db2_path)
        done_md = m(f(1, ts_pb(4125.5)), f(6, ts_pb(4128.0)), f(7, ts_pb(4130.0)), f(8, ts_pb(4130.0)), f(9, usage(500, 40)))
        done_pb = m(f(1, PLANNER_RESPONSE), f(4, 3), f(5, done_md), f(P_PLANNER, planner("Recovered")))
        conn.execute("UPDATE steps SET status=3, metadata=?, step_payload=? WHERE idx=2", (done_md, done_pb))
        conn.execute("INSERT INTO executor_metadata (idx, data) VALUES (0, ?)", (m(f(1, 4), f(3, 2)),))
        conn.commit()
        conn.close()
        r_done, *_ = context_report.build_report(db2_path)
        self.assertEqual(r_done["state"], "idle")
        st_done = r_done["recent_steps"][-1]
        self.assertEqual(st_done["status"], "done")
        self.assertEqual(st_done["retry_count"], 1)
        self.assertEqual(st_done["retry_seconds"], 25.5)
        self.assertIn("request failed", st_done["retry_reason"])
        self.assertEqual(st_done["ttft_seconds"], 2.5)
        self.assertIsNone(st_done["prep_seconds"])

        # 3. Terminal ERROR_MESSAGE (p24.f5=1) reports error, never retrying
        db3_path = self.home / "terminal_err.db"
        db3 = ConversationDB(db3_path)
        db3.step(USER_INPUT, metadata=f(1, ts_pb(4200.0)), payload_field=P_USER, payload=user_input("go"))
        db3.step(
            ERROR_MESSAGE,
            metadata=m(f(1, ts_pb(4202.0)), f(8, ts_pb(4202.0))),
            payload_field=P_ERROR,
            payload=error_msg("FAILED_PRECONDITION (code 400): bad request", title="Agent execution terminated due to error.", terminal=True),
        )
        db3.close()
        r_term, *_ = context_report.build_report(db3_path)
        self.assertEqual(r_term["state"], "error")
        self.assertEqual(r_term["recent_steps"], [])

    def test_prep_gap_and_parallel_tool_bounds(self):
        # 1. Historical prep_seconds measured from USER_INPUT and from MAX md.8 across parallel tools
        self.db.step(USER_INPUT, metadata=f(1, ts_pb(5000.0)), payload_field=P_USER, payload=user_input("inspect"))
        self.db.step(
            PLANNER_RESPONSE,
            metadata=m(f(1, ts_pb(5000.35)), f(6, ts_pb(5004.35)), f(7, ts_pb(5006.35)), f(8, ts_pb(5006.35)), f(9, usage(1000, 80))),
            payload_field=P_PLANNER,
            payload=planner("Reading two files"),
        )
        # Parallel tools finishing out of index order (idx 2 finishes at 5010.8, idx 3 finishes at 5010.2)
        self.db.step(
            GENERIC,
            metadata=m(f(1, ts_pb(5006.4)), f(7, ts_pb(5006.5)), f(8, ts_pb(5010.8)), f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": "/repo/a.py"}))))),
        )
        self.db.step(
            GENERIC,
            metadata=m(f(1, ts_pb(5006.4)), f(7, ts_pb(5006.5)), f(8, ts_pb(5010.2)), f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": "/repo/b.py"}))))),
        )
        self.db.step(
            PLANNER_RESPONSE,
            metadata=m(f(1, ts_pb(5011.45)), f(6, ts_pb(5014.45)), f(7, ts_pb(5016.0)), f(8, ts_pb(5016.0)), f(9, usage(1200, 90))),
            payload_field=P_PLANNER,
            payload=planner("Done"),
        )
        r = self.report()
        self.assertEqual(len(r["recent_steps"]), 2)
        self.assertEqual(r["recent_steps"][0]["prep_seconds"], 0.35)
        self.assertEqual(r["recent_steps"][0]["ttft_seconds"], 4.0)
        self.assertEqual(r["recent_steps"][1]["prep_seconds"], 0.65)
        self.assertEqual(r["recent_steps"][1]["ttft_seconds"], 3.0)

        # 2. Pre-first-token live synthesis stays waiting_ttft even when liveSteps == dbSteps
        main_mjs = SCRIPT.parent / "main.mjs"
        js_live = (
            f"import {{ applyLiveAgentState }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const base = {{ conversation_id: 'ttft-eq-conv', step_count: 4, has_inflight_step: false, term_step_idx: -1, last_step_at: Math.floor(Date.now()/1000) - 1, recent_steps: [] }};\n"
            f"const s1 = structuredClone(base);\n"
            f"applyLiveAgentState(s1, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 4 }});\n"
            f"const sIdle = structuredClone(s1);\n"
            f"applyLiveAgentState(sIdle, {{ status: 'CASCADE_RUN_STATUS_IDLE' }});\n"
            f"console.log(JSON.stringify({{ s1, sIdle }}));\n"
        )
        out = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_live], text=True))
        self.assertEqual(out["s1"]["state"], "waiting_ttft")
        self.assertEqual(out["s1"]["recent_steps"][-1]["phase"], "waiting_ttft")
        self.assertEqual(out["s1"]["current_action"], "Waiting for first token…")
        self.assertEqual(out["sIdle"]["state"], "idle")
        self.assertEqual(out["sIdle"]["recent_steps"][-1]["status"], "done")

        # 3. Out-of-order parallel tools: earlier running tool blocks waiting_ttft; completed max md.8 sets last_step_at
        par_path = self.home / "parallel_ooo.db"
        par_db = ConversationDB(par_path)
        par_db.step(USER_INPUT, metadata=f(1, ts_pb(6000.0)), payload_field=P_USER, payload=user_input("run"))
        par_db.step(
            PLANNER_RESPONSE,
            metadata=m(f(1, ts_pb(6000.2)), f(6, ts_pb(6002.0)), f(7, ts_pb(6003.0)), f(8, ts_pb(6003.0))),
            payload_field=P_PLANNER,
            payload=planner("Parallel"),
        )
        par_db.step(
            GENERIC,
            metadata=m(f(1, ts_pb(6003.1)), f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "sleep 30", "toolSummary": "Long task"}))))),
            status=2,  # RUNNING
        )
        par_db.step(
            GENERIC,
            metadata=m(f(1, ts_pb(6003.1)), f(7, ts_pb(6003.1)), f(8, ts_pb(6003.15)), f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": "/repo/a.py"}))))),
            status=3,  # DONE while sibling is still running
        )
        par_db.close()
        r_par_run, *_ = context_report.build_report(par_path)
        self.assertTrue(r_par_run["has_inflight_step"])
        self.assertIsNone(r_par_run["last_step_at"])
        self.assertEqual(r_par_run["state"], "running")
        self.assertEqual(r_par_run["current_step_started_at"], 6003.1)
        js_par = (
            f"import {{ applyLiveAgentState }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const p = {json.dumps(r_par_run)};\n"
            f"applyLiveAgentState(p, {{ status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 4 }});\n"
            f"console.log(JSON.stringify(p));\n"
        )
        par_synced = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_par], text=True))
        self.assertEqual(par_synced["state"], "running")
        self.assertEqual(len(par_synced["recent_steps"]), 1)

        # Once step 2 finishes at 6033.0, last_step_at uses max md.8 (6033.0), not step 3's 6003.15
        conn = sqlite3.connect(par_path)
        done2_md = m(f(1, ts_pb(6003.1)), f(7, ts_pb(6003.1)), f(8, ts_pb(6033.0)), f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "sleep 30", "toolSummary": "Long task"})))))
        done2_pb = m(f(1, GENERIC), f(4, 3), f(5, done2_md))
        conn.execute("UPDATE steps SET status=3, metadata=?, step_payload=? WHERE idx=2", (done2_md, done2_pb))
        conn.commit()
        conn.close()
        r_par_done, *_ = context_report.build_report(par_path)
        self.assertFalse(r_par_done["has_inflight_step"])
        self.assertEqual(r_par_done["last_step_at"], 6033.0)

    def test_background_task_status_db_and_live_rollup(self):
        self.db.close()
        parent_id = "11111111-1111-4111-8111-111111111111"
        sub_id = "22222222-2222-4222-8222-222222222222"
        parent_path = self.home / f"{parent_id}.db"
        sub_path = self.home / f"{sub_id}.db"

        p_db = ConversationDB(parent_path)
        p_db.step(USER_INPUT, payload_field=P_USER, payload=user_input("start timer"))
        p_db.step(
            GENERIC,
            metadata=f(4, m(f(2, "schedule"), f(3, json.dumps({"DurationSeconds": 180})))),
            payload_field=P_GENERIC,
            payload=m(f(2, f(1, "Tool is running as a background task"))),
            status=2,
            task_details=m(f(1, f"{parent_id}/task-1"), f(7, "3m timer")),
        )
        p_db.executor_meta(term_reason=4, last_step_idx=1)
        p_db.close()

        s_db = ConversationDB(sub_path)
        s_db.trajectory_meta(parent_id=parent_id, root_id=parent_id, role="monitor", type_name="worker", created_at=100)
        s_db.step(USER_INPUT, payload_field=P_USER, payload=user_input("watch"))
        s_db.step(
            GENERIC,
            metadata=f(4, m(f(2, "schedule"), f(3, json.dumps({"CronExpression": "*/3 * * * *", "IsDaemon": True})))),
            payload_field=P_GENERIC,
            payload=m(f(2, f(1, "Tool is running as a background task"))),
            status=2,
            task_details=m(f(1, f"{sub_id}/task-1"), f(6, 1), f(7, "cron")),
        )
        s_db.executor_meta(term_reason=4, last_step_idx=1)
        s_db.close()

        r, *_ = context_report.build_report(parent_path)
        self.assertEqual(r["state"], "idle")
        self.assertEqual(r["background_tasks_running"], 2)
        self.assertEqual(r["background_tasks_source"], "db")
        self.assertEqual(len(r["subagents"]), 1)
        self.assertEqual(r["subagents"][0]["state"], "idle")
        self.assertEqual(r["subagents"][0]["background_tasks_running"], 1)
        self.assertIn("BG ×2", r["text"])
        self.assertIn("[IDLE · BG ×1]", r["text"])

        # Live ListBackgroundTasks overrides DB counts authoritatively (and rolls up subagents)
        main_mjs = SCRIPT.parent / "main.mjs"
        js_bg = (
            f"import {{ applyLiveBackgroundTaskCounts }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const p1 = {json.dumps(r)};\n"
            f"applyLiveBackgroundTaskCounts(p1, {json.dumps(parent_id)}, {{ ok: true, counts: new Map([[{json.dumps(sub_id)}, 1]]) }}, {{}});\n"
            f"const p2 = {json.dumps(r)};\n"
            f"applyLiveBackgroundTaskCounts(p2, {json.dumps(parent_id)}, {{ ok: true, counts: new Map() }}, {{}});\n"
            f"console.log(JSON.stringify({{ p1, p2 }}));\n"
        )
        out = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_bg], text=True))
        self.assertEqual(out["p1"]["background_tasks_running"], 1)
        self.assertEqual(out["p1"]["background_tasks_source"], "live")
        self.assertEqual(out["p1"]["subagents"][0]["background_tasks_running"], 1)
        self.assertEqual(out["p2"]["background_tasks_running"], 0)
        self.assertEqual(out["p2"]["subagents"][0]["background_tasks_running"], 0)


    def test_report_cache_subagent_dynamic_cap_no_thrashing(self):
        self.db.close()
        self.assertGreaterEqual(context_report.ReportCache.MAX_SUBAGENTS, 2048)
        main_path = self.home / "many_subs.db"
        main_db = ConversationDB(main_path)
        main_db.step(USER_INPUT, payload_field=P_USER, payload=user_input("fan out"))
        main_db.close()

        sub_ids = [f"00000000-0000-4000-8000-{i:012d}" for i in range(6)]
        for i, sid in enumerate(sub_ids):
            sdb = ConversationDB(self.home / f"{sid}.db")
            sdb.trajectory_meta(parent_id="many_subs", root_id="many_subs", role=f"W{i}", type_name="research", created_at=100 + i)
            sdb.step(USER_INPUT, metadata=f(1, f(1, 100 + i)), payload_field=P_USER, payload=user_input("go"))
            sdb.close()

        cache = context_report.ReportCache()
        cache.MAX_SUBAGENTS = 2  # smaller than len(sub_ids) to exercise dynamic floor
        calls = 0
        orig_load = context_report._load_conn_bundle
        orig_sub_load = cache.load_subagent_conversation

        def counting_load(conn):
            nonlocal calls
            calls += 1
            return orig_load(conn)

        def counting_sub_load(db_path):
            nonlocal calls
            calls += 1
            return orig_sub_load(db_path)

        context_report._load_conn_bundle = counting_load
        cache.load_subagent_conversation = counting_sub_load
        try:
            p1, *_ = context_report.build_report(main_path, cache=cache)
            self.assertEqual(len(p1["subagents"]), 6)
            self.assertEqual(len(cache.subagent_summaries), 6)
            self.assertEqual(calls, 6)
            p2, *_ = context_report.build_report(main_path, cache=cache)
            self.assertEqual(p2, p1)
            self.assertEqual(calls, 6)  # 0 reloads on second pass
        finally:
            context_report._load_conn_bundle = orig_load
            cache.load_subagent_conversation = orig_sub_load

    def test_step_uses_slots_and_drops_msg_and_raw_bytes(self):
        big_out = "x" * 20_000
        args = json.dumps({"CommandLine": "cat huge.txt", "toolSummary": "Read huge file"})
        md = m(f(1, ts_pb(1000.0)), f(4, m(f(2, "run_command"), f(3, args))))
        pb = m(f(1, GENERIC), f(4, 3), f(5, md), f(P_GENERIC, f(2, f(1, big_out))))
        step = context_report.Step(0, pb, GENERIC, 3, md)
        self.assertFalse(hasattr(step, "__dict__"))
        for attr in step.__slots__:
            val = getattr(step, attr)
            self.assertNotIsInstance(val, context_report.Msg, f"slot {attr} retained Msg")
            self.assertNotIsInstance(val, (bytes, bytearray), f"slot {attr} retained raw bytes")
            if isinstance(val, tuple):
                for item in val:
                    self.assertNotIsInstance(item, context_report.Msg)
                    self.assertNotIsInstance(item, (bytes, bytearray))
        # post_turn_tokens still reflects the dropped 20k output payload.
        self.assertEqual(step.post_turn_tokens, step.tokens + 5_000)

    def test_prefix_incremental_aggregation_parity(self):
        self.db.close()
        db_path = self.home / "prefix_parity.db"
        db = ConversationDB(db_path)
        home_uri = "file:///" + str(self.home).replace("\\", "/").lstrip("/")
        sub_id = "33333333-3333-4333-8333-333333333333"
        sub = ConversationDB(self.home / f"{sub_id}.db")
        sub.trajectory_meta(parent_id="prefix_parity", root_id="prefix_parity", role="Helper", type_name="research", created_at=100)
        sub.step(USER_INPUT, metadata=f(1, ts_pb(100.0)), payload_field=P_USER, payload=user_input("hi"))
        sub.close()

        def bump_mtime():
            st = db_path.stat()
            os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        def add_turn(t: float, idx_in: int):
            db.step(
                PLANNER_RESPONSE,
                metadata=m(f(1, ts_pb(t)), f(6, ts_pb(t + 0.5)), f(7, ts_pb(t + 1.5)), f(8, ts_pb(t + 1.5)),
                           f(9, usage(100 + idx_in, 20, 500, thinking=5, response=15))),
                payload_field=P_PLANNER,
                payload=planner(f"turn {idx_in}"),
            )
            db.step(
                GENERIC,
                metadata=m(f(1, ts_pb(t + 1.6)), f(8, ts_pb(t + 2.0)),
                           f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": f"/repo/f{idx_in}.py"}))))),
            )

        db.step(USER_INPUT, metadata=f(1, ts_pb(1000.0)), payload_field=P_USER, payload=user_input("start"))
        db.step(
            VIEW_FILE,
            metadata=m(f(1, ts_pb(1000.5)), tool_call("v" * 40)),
            payload_field=P_VIEW_FILE,
            payload=m(f(1, home_uri + "/.gemini/skills/s1/SKILL.md"), f(17, 1)),
        )
        db.step(
            CODE_ACTION,
            metadata=m(f(1, ts_pb(1000.6)), tool_call("w" * 80)),
            payload_field=P_CODE_ACTION,
            payload=m(f(2, f(1, f(8, home_uri + "/brain/art.md"))), f(21, 1)),
        )
        db.step(
            GENERIC,
            metadata=m(f(1, ts_pb(1000.7)), f(4, m(f(2, "invoke_subagent"), f(3, json.dumps({"Role": "Helper", "TypeName": "research"}))))),
            payload_field=P_GENERIC,
            payload=f(2, f(1, f'{{"conversationId": "{sub_id}"}}')),
        )
        for i in range(12):
            add_turn(1010.0 + i * 5.0, i)
        # Leave an in-flight tool near the end and a pending retry error at the tail
        db.step(ERROR_MESSAGE, metadata=m(f(1, ts_pb(1100.0)), f(8, ts_pb(1100.0))), payload_field=P_ERROR,
                payload=error_msg("API error (attempt 1): timeout"))
        db.step(GENERIC, metadata=m(f(1, ts_pb(1101.0)), f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "echo a"}))))),
                status=2)  # pos 30: pending
        db.generation([group(1, 500), group(7, 200, ("0: USER_INPUT", 200))], usage=usage(150, 20, 500))
        db.close()

        cache = context_report.ReportCache()
        def check_parity(label: str):
            p_inc, *_ = context_report.build_report(db_path, cache=cache)
            p_full, *_ = context_report.build_report(db_path, cache=None)
            self.assertEqual(p_inc, p_full, f"parity mismatch at {label}")
            return p_inc

        p1 = check_parity("cold")
        entry = cache.conversations[str(db_path.resolve())]
        self.assertGreater(entry["prefix"]["len"], 0)
        old_prefix_len = entry["prefix"]["len"]

        # Append 5 steps (< PREFIX_ADVANCE_BATCH) -> reuses frozen prefix
        db.conn = sqlite3.connect(db_path)
        db.n = p1["step_count"]
        add_turn(1110.0, 20)
        add_turn(1120.0, 21)
        db.step(USER_INPUT, metadata=f(1, ts_pb(1125.0)), payload_field=P_USER, payload=user_input("more"))
        db.close()
        bump_mtime()
        check_parity("append_5_reuse_prefix")
        self.assertEqual(entry["prefix"]["len"], old_prefix_len)

        # Complete earlier pending step (pos 29) -> invalidates prefix cleanly and advances
        db.conn = sqlite3.connect(db_path)
        db.n = p1["step_count"] + 5
        pending_pos = p1["step_count"] - 1
        md_done = m(f(1, ts_pb(1101.0)), f(8, ts_pb(1103.0)), f(4, m(f(2, "run_command"), f(3, json.dumps({"CommandLine": "echo a"})))))
        pb_done = m(f(1, GENERIC), f(4, 3), f(5, md_done))
        db.conn.execute("UPDATE steps SET status = 3, metadata = ?, step_payload = ? WHERE idx = ?", (md_done, pb_done, pending_pos))
        for i in range(10):
            add_turn(1130.0 + i * 5.0, 30 + i)
        db.close()
        bump_mtime()
        check_parity("resolve_pending_and_advance")
        self.assertGreater(entry["prefix"]["len"], old_prefix_len)

        # Add a newer checkpoint (has_newer=True compaction fallback) + later update gen checkpoint_index
        db.conn = sqlite3.connect(db_path)
        db.n = p1["step_count"] + 25
        db.step(CHECKPOINT, metadata=f(1, ts_pb(1200.0)), payload_field=P_CHECKPOINT,
                payload=m(f(1, 0), f(11, 0), f(12, 20), f(4, "Mid summary"), f(5, "s" * 200)))
        db.step(USER_INPUT, metadata=f(1, ts_pb(1201.0)), payload_field=P_USER, payload=user_input("after ck"))
        db.close()
        bump_mtime()
        p_ck = check_parity("newer_checkpoint")
        self.assertTrue(p_ck["compacted"])

        # Advance gen_metadata to include checkpoint 0 + add executor termination
        db.conn = sqlite3.connect(db_path)
        db.generation([group(1, 500), group(7, 300, ("0: USER_INPUT", 300))], usage=usage(200, 30, 600), checkpoint_index=0)
        db.executor_meta(term_reason=4, last_step_idx=p_ck["step_count"] - 1)
        db.close()
        bump_mtime()
        p_post = check_parity("gen_after_checkpoint_and_term")
        self.assertFalse(p_post["compacted"])

    def test_discover_subagents_dir_mtime_fast_path_and_pending_lineage(self):
        self.db.close()
        main_path = self.home / "main_dir.db"
        child_id = "44444444-4444-4444-8444-444444444444"
        grandchild_id = "55555555-5555-4555-8555-555555555555"
        child_path = self.home / f"{child_id}.db"
        grandchild_path = self.home / f"{grandchild_id}.db"

        m_db = ConversationDB(main_path)
        m_db.step(USER_INPUT, metadata=f(1, ts_pb(100.0)), payload_field=P_USER, payload=user_input("go"))
        m_db.close()

        # child_pending starts with NO trajectory_metadata_blob row
        c_db = ConversationDB(child_path)
        c_db.step(USER_INPUT, metadata=f(1, ts_pb(105.0)), payload_field=P_USER, payload=user_input("wait"))
        c_db.close()

        # grandchild has nesting_depth=2 pointing to child_id parent and main_dir root
        g_db = ConversationDB(grandchild_path)
        g_db.trajectory_meta(parent_id=child_id, root_id="main_dir", role="Grandchild", type_name="research", created_at=110, nesting_depth=2)
        g_db.step(USER_INPUT, metadata=f(1, ts_pb(110.0)), payload_field=P_USER, payload=user_input("leaf"))
        g_db.close()

        cache = context_report.ReportCache()
        p1, *_ = context_report.build_report(main_path, cache=cache)
        self.assertEqual([s["conversation_id"] for s in p1["subagents"]], [grandchild_id])
        self.assertEqual(p1["subagents"][0]["nesting_depth"], 2)
        dir_key = str(self.home.resolve())
        self.assertIn(child_id, cache.dir_meta[dir_key]["pending_lineage"])

        # Populate child's trajectory_metadata_blob in-place without creating/removing journal files in dir
        d_before = os.stat(self.home.resolve())
        c_db.conn = sqlite3.connect(child_path)
        c_db.conn.execute("PRAGMA journal_mode=MEMORY")
        c_db.trajectory_meta(parent_id="main_dir", root_id="main_dir", role="Pending Child", type_name="self", created_at=105)
        c_db.close()
        st_c = child_path.stat()
        os.utime(child_path, ns=(st_c.st_atime_ns, st_c.st_mtime_ns + 1_000_000))
        d_after = os.stat(self.home.resolve())
        self.assertEqual((d_before.st_mtime_ns, d_before.st_ctime_ns), (d_after.st_mtime_ns, d_after.st_ctime_ns))

        # Wrap os.scandir to assert fast path skips full directory scan while discovering child via pending_lineage
        scandir_calls = 0
        orig_scandir = os.scandir

        def counting_scandir(path="."):
            nonlocal scandir_calls
            scandir_calls += 1
            return orig_scandir(path)

        os.scandir = counting_scandir
        try:
            p2, *_ = context_report.build_report(main_path, cache=cache)
            self.assertEqual(scandir_calls, 0)
            self.assertEqual({s["conversation_id"] for s in p2["subagents"]}, {child_id, grandchild_id})
            self.assertNotIn(child_id, cache.dir_meta[dir_key]["pending_lineage"])

            # extra_subagent_ids probes a DB passed explicitly even without a directory scandir
            extra_id = "66666666-6666-4666-8666-666666666666"
            extra_path = self.home / f"{extra_id}.db"
            e_db = ConversationDB(extra_path)
            e_db.trajectory_meta(parent_id="main_dir", root_id="main_dir", role="Extra", type_name="research", created_at=120)
            e_db.step(USER_INPUT, metadata=f(1, ts_pb(120.0)), payload_field=P_USER, payload=user_input("extra"))
            e_db.close()
            # Force dir_sig match to simulate caller supplying live child ID before next full scan
            d_st = os.stat(self.home.resolve())
            cache.dir_meta[dir_key]["dir_sig"] = (d_st.st_mtime_ns, d_st.st_ctime_ns)
            p3, *_ = context_report.build_report(main_path, cache=cache, extra_subagent_ids=[extra_id])
            self.assertEqual(scandir_calls, 0)
            self.assertEqual({s["conversation_id"] for s in p3["subagents"]}, {child_id, grandchild_id, extra_id})

            # Malicious/malformed extra_subagent_ids are ignored safely without reading outside conv_dir
            secret_db = self.home.parent / "secret.db"
            try:
                s_db = ConversationDB(secret_db)
                s_db.trajectory_meta(parent_id="main_dir", root_id="main_dir", role="Secret", type_name="self", created_at=130)
                s_db.close()
                for bad_extra in ("../secret", ["../secret", ["bad"], 123, None, ".", "..", "a/b", "a\\b"]):
                    p_bad, *_ = context_report.build_report(main_path, cache=cache, extra_subagent_ids=bad_extra)
                    self.assertEqual({s["conversation_id"] for s in p_bad["subagents"]}, {child_id, grandchild_id, extra_id})
                self.assertEqual(scandir_calls, 0)
            finally:
                if secret_db.exists():
                    secret_db.unlink()

            # Child opened first -> parent opened second on fast_path still discovers child
            fresh_cache = context_report.ReportCache()
            p_child_first, *_ = context_report.build_report(child_path, cache=fresh_cache)
            self.assertEqual([s["conversation_id"] for s in p_child_first["subagents"]], [grandchild_id])
            self.assertIn(child_id, fresh_cache.dir_lineage[dir_key])
            p_parent_second, *_ = context_report.build_report(main_path, cache=fresh_cache)
            self.assertEqual(scandir_calls, 1)  # only the initial scan when child was opened
            self.assertEqual({s["conversation_id"] for s in p_parent_second["subagents"]}, {child_id, grandchild_id, extra_id})
        finally:
            os.scandir = orig_scandir

    def test_slim_payload_expand_and_main_mjs_view_shaping(self):
        self.db.close()
        conv_dir = self.home / "antigravity" / "conversations"
        conv_dir.mkdir(parents=True)
        main_id = "10000000-0000-4000-8000-000000000000"
        main_path = conv_dir / f"{main_id}.db"
        m_db = ConversationDB(main_path)
        m_db.step(USER_INPUT, metadata=f(1, ts_pb(1000.0)), payload_field=P_USER, payload=user_input("fan out"))
        m_db.generation([group(1, 200), group(7, 100, ("0: USER_INPUT", 100))], max_context=256_000)
        m_db.close()

        sub_ids = [f"20000000-0000-4000-8000-{i:012d}" for i in range(20)]
        for i, sid in enumerate(sub_ids):
            sdb = ConversationDB(conv_dir / f"{sid}.db")
            sdb.trajectory_meta(parent_id=main_id, root_id=main_id, role=f"S{i}", type_name="research", created_at=100 + i)
            sdb.step(
                GENERIC,
                metadata=m(f(1, ts_pb(100.0 + i)), f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": f"/repo/s{i}.py"}))))),
            )
            sdb.executor_meta(term_reason=4, last_step_idx=0)
            sdb.close()

        # 1. Python build_report: include_text=False omits text, strips omitted steps without mutating cache
        cache = context_report.ReportCache()
        p_slim, *_ = context_report.build_report(main_path, cache=cache, include_text=False, subagent_steps_limit=1)
        self.assertNotIn("text", p_slim)
        self.assertEqual(len(p_slim["subagents"]), 20)
        self.assertTrue(p_slim["subagents"][0]["recent_steps"])
        self.assertNotIn("recent_steps_omitted", p_slim["subagents"][0])
        oldest_id = p_slim["subagents"][-1]["conversation_id"]
        self.assertEqual(p_slim["subagents"][-1]["recent_steps"], [])
        self.assertTrue(p_slim["subagents"][-1]["recent_steps_omitted"])
        # Underlying ReportCache entry MUST keep full recent_steps
        self.assertTrue(cache.subagent_summaries[oldest_id][1]["recent_steps"])

        # expand_subagent_ids restores recent_steps on the requested historical subagent
        p_exp, *_ = context_report.build_report(
            main_path, cache=cache, include_text=False, subagent_steps_limit=1, expand_subagent_ids=[oldest_id],
        )
        self.assertTrue(p_exp["subagents"][-1]["recent_steps"])
        self.assertNotIn("recent_steps_omitted", p_exp["subagents"][-1])

        # 2. Node main.mjs report(): collapsed/all shaping, subagents_summary, report_version short-circuit,
        #    config invalidation, expand on omitted subagent, and format='text' on-demand copy
        main_mjs = SCRIPT.parent / "main.mjs"
        js_code = (
            f"import {{ report, stopReportWorker, writeHookConfig }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const mainId = {json.dumps(main_id)};\n"
            f"const oldestId = {json.dumps(oldest_id)};\n"
            "const collapsed = await report(mainId, '', '');\n"
            "const unchanged = await report(mainId, '', '', { v: collapsed.report_version });\n"
            "writeHookConfig({ agentAlert: 'off' });\n"
            "const afterCfg = await report(mainId, '', '', { v: collapsed.report_version });\n"
            "const all = await report(mainId, '', '', { subagents: 'all' });\n"
            "const expanded = await report(mainId, '', '', { expand: oldestId });\n"
            "const expandedHit = await report(mainId, '', '', { expand: oldestId, v: expanded.report_version });\n"
            "const txt = await report(mainId, '', '', { format: 'text' });\n"
            "stopReportWorker();\n"
            "console.log(JSON.stringify({\n"
            "  collapsedHasText: 'text' in collapsed,\n"
            "  collapsedLen: collapsed.subagents.length,\n"
            "  collapsedSummary: collapsed.subagents_summary,\n"
            "  unchanged,\n"
            "  afterCfgUnchanged: Boolean(afterCfg.unchanged),\n"
            "  afterCfgAlert: afterCfg.hookConfig?.agentAlert,\n"
            "  allLen: all.subagents.length,\n"
            "  allOldestOmitted: Boolean(all.subagents.find((s) => s.conversation_id === oldestId)?.recent_steps_omitted),\n"
            "  expOldest: expanded.subagents.find((s) => s.conversation_id === oldestId),\n"
            "  expandedHit,\n"
            "  txtStarts: (txt.text || '').startsWith('└ Context Usage'),\n"
            "  txtHasSubagents: (txt.text || '').includes('Subagents (20)'),\n"
            "}));\n"
        )
        node_env = dict(os.environ, ANTIGRAVITY_GEMINI_DIR=str(self.home))
        out = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_code], text=True, env=node_env))
        self.assertFalse(out["collapsedHasText"])
        self.assertEqual(out["collapsedLen"], 3)
        self.assertEqual(out["collapsedSummary"]["total"], 20)
        self.assertEqual(out["collapsedSummary"]["active"], 0)
        self.assertTrue(out["unchanged"]["unchanged"])
        self.assertTrue(out["unchanged"]["report_version"])
        self.assertFalse(out["afterCfgUnchanged"])
        self.assertEqual(out["afterCfgAlert"], "off")
        self.assertEqual(out["allLen"], 20)
        self.assertTrue(out["allOldestOmitted"])
        self.assertTrue(out["expOldest"]["recent_steps"])
        self.assertFalse(bool(out["expOldest"].get("recent_steps_omitted")))
        self.assertTrue(out["expandedHit"]["unchanged"])
        self.assertTrue(out["txtStarts"])
        self.assertTrue(out["txtHasSubagents"])

        # 3. Regression: subagentCacheSignatures detects DB changes on resumed/live-BG/post-transition subagents within 30s TTL
        sub_db_path = conv_dir / f"{oldest_id}.db"
        js_memo = (
            f"import fs from 'node:fs';\n"
            f"import {{ subagentCacheSignatures }} from {json.dumps(main_mjs.as_uri())};\n"
            f"const mainId = {json.dumps(main_id)};\n"
            f"const sid = {json.dumps(oldest_id)};\n"
            f"const subDb = {json.dumps(str(sub_db_path))};\n"
            "const cached = [{ conversation_id: sid, state: 'idle', background_tasks_running: 0, last_active_at: 100 }];\n"
            "const idleLive = { [sid]: { status: 'CASCADE_RUN_STATUS_IDLE', stepCount: 1 } };\n"
            "const runLive = { [sid]: { status: 'CASCADE_RUN_STATUS_RUNNING', stepCount: 2 } };\n"
            "const s1 = subagentCacheSignatures(mainId, idleLive, cached, { ok: true, counts: new Map() });\n"
            "const bump = (extra) => { const st = fs.statSync(subDb); fs.utimesSync(subDb, st.atime, st.mtimeMs / 1000 + extra); };\n"
            "bump(1);\n"
            "const s2Throttled = subagentCacheSignatures(mainId, idleLive, cached, { ok: true, counts: new Map() });\n"
            "const s3LiveBg = subagentCacheSignatures(mainId, idleLive, cached, { ok: true, counts: new Map([[sid, 1]]) });\n"
            "bump(2);\n"
            "const s4Running = subagentCacheSignatures(mainId, runLive, cached, { ok: true, counts: new Map() });\n"
            "bump(3);\n"
            "const s5JustIdled = subagentCacheSignatures(mainId, idleLive, cached, { ok: true, counts: new Map() });\n"
            "bump(4);\n"
            "const s6PostTransition = subagentCacheSignatures(mainId, idleLive, cached, { ok: true, counts: new Map() });\n"
            "console.log(JSON.stringify({\n"
            "  throttledEq: s1.dbSig === s2Throttled.dbSig,\n"
            "  bgDetected: s3LiveBg.dbSig !== s1.dbSig,\n"
            "  runDetected: s4Running.dbSig !== s3LiveBg.dbSig,\n"
            "  idledDetected: s5JustIdled.dbSig !== s4Running.dbSig,\n"
            "  postTransDetected: s6PostTransition.dbSig !== s5JustIdled.dbSig,\n"
            "}));\n"
        )
        memo_out = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_memo], text=True, env=node_env))
        self.assertEqual(
            memo_out,
            {"throttledEq": True, "bgDetected": True, "runDetected": True, "idledDetected": True, "postTransDetected": True},
        )

    def test_inspect_conversation_budget_indexed_queries(self):
        self.db.close()
        main_mjs = SCRIPT.parent / "main.mjs"

        # 1. 0-checkpoint conversation (backward scan finds latest planner usage + tail delta)
        no_ck = self.home / "no_ck.db"
        d1 = ConversationDB(no_ck)
        d1.step(USER_INPUT, payload_field=P_USER, payload=user_input("hello"))
        d1.step(PLANNER_RESPONSE, metadata=f(9, usage(10_000, 1_000, 90_000)), payload_field=P_PLANNER, payload=planner("old"))
        d1.step(PLANNER_RESPONSE, metadata=f(9, usage(20_000, 2_000, 150_000)), payload_field=P_PLANNER, payload=planner("new"))
        d1.step(GENERIC, metadata=tool_call("a" * 400))  # 100 tokens
        d1.generation([group(1, 5_000), group(7, 100_000)], max_context=256_000, model="gemini-4-argon-high")
        d1.close()

        # 2. Multi-checkpoint with non-contiguous idx gaps + cleared old checkpoint + post-ck awaiting generation
        gap_ck = self.home / "gap_ck.db"
        d2 = ConversationDB(gap_ck)
        d2.step(USER_INPUT, payload_field=P_USER, payload=user_input("q0"))  # idx 0
        # Cleared historical checkpoint (status=5) must not count
        d2.step(CHECKPOINT, payload_field=P_CHECKPOINT, payload=m(f(1, 0), f(11, 0), f(12, 0), f(4, "old")), status=5)  # idx 1
        d2.n = 5  # gap: idx 2,3,4 missing
        d2.step(CHECKPOINT, metadata=f(9, usage(50_000, 0, 150_000)), payload_field=P_CHECKPOINT,
                payload=m(f(1, 1), f(11, 0), f(12, 4), f(4, "ck1"), f(5, "x" * 400)), status=3)  # idx 5 (pos 2)
        d2.n = 10  # gap: idx 6..9 missing
        d2.step(CHECKPOINT, metadata=f(9, usage(60_000, 0, 200_000)), payload_field=P_CHECKPOINT,
                payload=m(f(1, 2), f(11, 5), f(12, 9), f(4, "ck2"), f(5, "y" * 397)), status=3)  # idx 10 (pos 3)
        d2.step(USER_INPUT, payload_field=P_USER, payload=user_input("u" * 80))  # idx 11 -> 20 tok
        d2.generation([group(1, 10_000), group(7, 50_000)], max_context=256_000, model="gemini-4-argon-high")
        d2.close()

        # 3. reqBudget >= limitTokens early return
        no_budget = self.home / "no_budget.db"
        d3 = ConversationDB(no_budget)
        d3.step(USER_INPUT, payload_field=P_USER, payload=user_input("hi"))
        d3.generation([group(1, 1_000)], max_context=1_048_576, model="gemini-4-argon-high")
        d3.close()

        js_code = (
            f"import {{ inspectConversationBudget }} from {json.dumps(main_mjs.as_uri())};\n"
            "console.log(JSON.stringify({\n"
            f"  noCk: inspectConversationBudget('', {json.dumps(str(no_ck))}),\n"
            f"  gapCk: inspectConversationBudget('', {json.dumps(str(gap_ck))}),\n"
            f"  noBudget: inspectConversationBudget('', {json.dumps(str(no_budget))}),\n"
            "}));\n"
        )
        out = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js_code], text=True))
        self.assertEqual(out["noCk"]["checkpointCount"], 0)
        self.assertIsNone(out["noCk"]["lastCheckpoint"])
        self.assertEqual(out["noCk"]["budgetUsedTokens"], 172_100)

        self.assertEqual(out["gapCk"]["checkpointCount"], 2)
        self.assertEqual(
            out["gapCk"]["lastCheckpoint"],
            {"pos": 3, "stepIndex": 10, "index": 2, "start": 5, "end": 9, "preTokens": 260_000, "summaryTokens": 100},
        )
        self.assertEqual(out["gapCk"]["budgetUsedTokens"], 10_120)

        self.assertEqual(out["noBudget"]["requestBudget"], 0)
        self.assertEqual(out["noBudget"]["budgetUsedTokens"], 0)

    def test_active_subagent_incremental_loading_and_eviction(self):
        self.db.close()
        main_path = self.home / "parent_act.db"
        active_id = "77777777-7777-4777-8777-777777777777"
        old_id = "88888888-8888-4888-8888-888888888888"
        forced_id = "99999999-9999-4999-8999-999999999999"
        active_path = self.home / f"{active_id}.db"
        old_path = self.home / f"{old_id}.db"
        forced_path = self.home / f"{forced_id}.db"

        m_db = ConversationDB(main_path)
        m_db.step(USER_INPUT, metadata=f(1, ts_pb(1000.0)), payload_field=P_USER, payload=user_input("go"))
        m_db.close()

        # Active subagent with > 10 steps (recent mtime, status generating on tail)
        a_db = ConversationDB(active_path)
        a_db.trajectory_meta(parent_id="parent_act", root_id="parent_act", role="Active", type_name="self", created_at=1000)
        for i in range(10):
            a_db.step(
                PLANNER_RESPONSE,
                metadata=m(f(1, ts_pb(1000.0 + i * 2)), f(7, ts_pb(1001.0 + i * 2)), f(9, usage(100, 10, 50))),
                payload_field=P_PLANNER,
                payload=planner(f"step {i}"),
            )
        a_db.step(PLANNER_RESPONSE, metadata=f(1, ts_pb(1030.0)), payload_field=P_PLANNER, payload=b"", status=8)
        a_db.close()

        # Old finished subagent (mtime 10 minutes ago -> must NOT linger in active_subagent_convs)
        o_db = ConversationDB(old_path)
        o_db.trajectory_meta(parent_id="parent_act", root_id="parent_act", role="Old", type_name="research", created_at=100)
        o_db.step(USER_INPUT, metadata=f(1, ts_pb(100.0)), payload_field=P_USER, payload=user_input("done"))
        o_db.executor_meta(term_reason=4, last_step_idx=0)
        o_db.close()
        old_ts = os.stat(old_path).st_mtime - 600
        os.utime(old_path, (old_ts, old_ts))

        # Old finished subagent forced via active_subagent_ids -> MUST be tracked incrementally
        f_db = ConversationDB(forced_path)
        f_db.trajectory_meta(parent_id="parent_act", root_id="parent_act", role="Forced", type_name="research", created_at=100)
        f_db.step(USER_INPUT, metadata=f(1, ts_pb(100.0)), payload_field=P_USER, payload=user_input("done"))
        f_db.executor_meta(term_reason=4, last_step_idx=0)
        f_db.close()
        os.utime(forced_path, (old_ts, old_ts))

        cache = context_report.ReportCache()
        p1, *_ = context_report.build_report(main_path, cache=cache, active_subagent_ids=[forced_id])
        p1_full, *_ = context_report.build_report(main_path, cache=None)
        self.assertEqual(p1, p1_full)
        self.assertIn(str(active_path.resolve()), cache.active_subagent_convs)
        self.assertIn(str(forced_path.resolve()), cache.active_subagent_convs)
        self.assertNotIn(str(old_path.resolve()), cache.active_subagent_convs)
        old_prefix_len = cache.active_subagent_convs[str(active_path.resolve())]["prefix"]["len"]
        self.assertGreater(old_prefix_len, 0)

        # Append a step to active subagent -> incremental reload matches uncached full scan exactly
        a_db.conn = sqlite3.connect(active_path)
        a_db.n = 11
        md_done = m(f(1, ts_pb(1030.0)), f(7, ts_pb(1032.0)), f(9, usage(200, 20, 60)))
        pb_done = m(f(1, PLANNER_RESPONSE), f(4, 3), f(5, md_done), f(P_PLANNER, planner("finished")))
        a_db.conn.execute("UPDATE steps SET status = 3, metadata = ?, step_payload = ? WHERE idx = 10", (md_done, pb_done))
        a_db.step(GENERIC, metadata=m(f(1, ts_pb(1033.0)), f(4, m(f(2, "read_file"), f(3, json.dumps({"Path": "/repo/x.py"}))))))
        a_db.close()
        st_a = active_path.stat()
        os.utime(active_path, ns=(st_a.st_atime_ns, st_a.st_mtime_ns + 1_000_000))

        p2, *_ = context_report.build_report(main_path, cache=cache, active_subagent_ids=[forced_id])
        p2_full, *_ = context_report.build_report(main_path, cache=None)
        self.assertEqual(p2, p2_full)
        self.assertIn(str(active_path.resolve()), cache.active_subagent_convs)
        self.assertEqual(cache.active_subagent_convs[str(active_path.resolve())]["prefix"]["len"], old_prefix_len)

        # Backdate active subagent mtime > 60s and mark idle -> evicted cleanly when reloaded without active_subagent_ids
        a_db.conn = sqlite3.connect(active_path)
        a_db.executor_meta(term_reason=4, last_step_idx=11)
        a_db.close()
        stale_ts = st_a.st_mtime - 120
        os.utime(active_path, (stale_ts, stale_ts))
        p3, *_ = context_report.build_report(main_path, cache=cache)
        p3_full, *_ = context_report.build_report(main_path, cache=None)
        self.assertEqual(p3, p3_full)
        self.assertNotIn(str(active_path.resolve()), cache.active_subagent_convs)


class FormatTest(unittest.TestCase):
    def test_model_label(self):
        cases = {
            "gemini-4-argon-medium": "Gemini 4 Argon (Medium)",
            "gemini-3.8-flash-low": "Gemini 3.8 Flash (Low)",
            "claude-opus-5-5-high": "Claude Opus 5.5 (High)",
            "gpt-oss-120b-medium": "GPT-OSS 120B (Medium)",
        }
        for slug, label in cases.items():
            self.assertEqual(context_report.model_label(slug), label)

    def test_native_windows(self):
        for slug, tokens in {"claude-sonnet-5-5-low": 1_000_000, "claude-opus-4-6-thinking": 250_000,
                             "gpt-oss-120b-medium": 131_072, "gemini-4-argon-high": 1_048_576}.items():
            gen = context_report.Msg(f(3, f(28, slug)))
            self.assertEqual(context_report.context_limit(gen), tokens)

    def test_fmt_tok(self):
        self.assertEqual(context_report.fmt_tok(999), "999")
        self.assertEqual(context_report.fmt_tok(1500), "1.5k")
        self.assertEqual(context_report.fmt_tok(1_000_000), "1M")
        self.assertEqual(context_report.fmt_tok(1_250_000), "1.2M")

    def test_shorten_path_cross_platform(self):
        self.assertEqual(
            context_report.shorten_path("file:///c:/Users/Alice/.gemini/GEMINI.md", r"C:\Users\Alice"),
            "~/.gemini/GEMINI.md",
        )
        self.assertEqual(
            context_report.shorten_path("file:///Users/alice2/file.py", "/Users/alice"),
            "/Users/alice2/file.py",
        )

    def test_sort_subagents(self):
        items = [
            {"conversation_id": "reused-reported", "state": "reported", "created_at": 100, "last_active_at": 500},
            {"conversation_id": "run-older", "state": "running", "created_at": 150, "last_active_at": 450},
            {"conversation_id": "early-reported", "state": "reported", "created_at": 200, "last_active_at": 300},
            {"conversation_id": "gen-newer", "state": "generating", "created_at": 180, "last_active_at": 250},
        ]
        ordered = [s["conversation_id"] for s in context_report.sort_subagents(items)]
        self.assertEqual(ordered, ["gen-newer", "run-older", "reused-reported", "early-reported"])


if __name__ == "__main__":
    unittest.main()
