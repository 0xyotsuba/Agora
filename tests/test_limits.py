"""Regression tests for exploration that continues beyond the original limits."""

import asyncio
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import agora
from board import Field
from harness import Harness
from harness_tool import respond


class LimitTests(unittest.TestCase):
    def test_long_run_keeps_explicit_limits_and_stops_on_external_acceptance(self):
        def invoke(model, state):
            return {"text": str(len(state["field"]) + 1)}, {"input_tokens": 2, "output_tokens": 1}

        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stderr(io.StringIO()),
            redirect_stdout(io.StringIO()),
        ):
            check = Path(tmp) / "judge.py"
            check.write_text(
                'import json,sys\nprint("checked")\nsys.exit(int(json.load(sys.stdin)["answer"]!="17"))'
            )
            board = Field.create("goal", checker=agora.identity(check))
            args = {"workers": 1, "model": lambda state: invoke(None, state), "checker": check}
            path = Path(tmp) / "api.json"
            self.assertIsNone(asyncio.run(agora.run(board, path, budget=16, **args)))
            self.assertEqual(len(board.events), 16)
            other = Field.create("goal", checker=agora.identity(check))
            self.assertEqual(asyncio.run(agora.run(other, path, **args)), "17")
            self.assertEqual(len(other.events), 17)
            cli = Path(tmp) / "cli.json"
            with (
                patch.object(Harness, "__call__", invoke),
                patch("sys.argv", ["agora", "-j", "1", "--check", str(check), "-b", str(cli), "goal"]),
            ):
                agora.main()
            self.assertEqual(Field.load(cli).answer, "17")

    @unittest.skipUnless(importlib.util.find_spec("py_mini_racer"), "optional V8")
    def test_large_tool_value_is_reusable_without_sending_full_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "inputs.json").write_text('{"goal":"g","inputs":{}}')
            r = respond(
                {
                    "method": "tools/call",
                    "params": {"name": "calculate", "arguments": {"code": "return 'z'.repeat(80000)"}},
                },
                path,
            )
            self.assertFalse(r["isError"])
            self.assertLess(len(r["content"][0]["text"]), 2100)
            self.assertEqual(len(json.loads((path / "calls.jsonl").read_text())["value"]), 80000)

    def test_limit_is_a_default_and_budget_is_recorded(self):
        def invoke(_):
            return {"text": "still working"}, {"input_tokens": 2, "output_tokens": 1}

        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            p = Path(tmp) / "field.json"
            default = Field.create("task")
            asyncio.run(agora.run(default, p, model=invoke, workers=1))
            self.assertEqual(len(default.events), 64)
            self.assertEqual(default.events[-1]["budget_limit"], 64)
            explicit = Field.create("task")
            asyncio.run(agora.run(explicit, p, model=invoke, workers=1, budget=65))
            self.assertEqual(len(explicit.events), 65)
            self.assertEqual(explicit.events[-1]["budget_limit"], 65)

    @unittest.skipUnless(importlib.util.find_spec("py_mini_racer"), "optional V8")
    def test_user_selected_calculator_bounds_are_shared(self):
        import compute
        from harness import write_inputs

        opts = {"timeout": 8, "max_chars": 50000}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_inputs(path, "goal", {}, {}, limits=opts)
            code = "return 'y'.repeat(70000)"
            with self.assertRaisesRegex(ValueError, "50000"):
                compute.evaluate(code, "goal", {}, **opts)
            r = respond(
                {"method": "tools/call", "params": {"name": "calculate", "arguments": {"code": code}}}, path
            )
            self.assertTrue(r["isError"])
            self.assertIn("50000", r["content"][0]["text"])
            self.assertEqual(
                len(compute.evaluate("return 'x'.repeat(210000)", "goal", {}, max_chars=250000)), 210000
            )

    def test_cli_propagates_tool_bounds_to_both_native_modes(self):
        import sys

        script = """
import json, sys
from pathlib import Path
sys.stdin.readline() if sys.argv[1]=="True" else sys.stdin.read()
bounds=json.loads(Path('inputs.json').read_text())["compute_limits"]
print(json.dumps(dict(type="result",result=json.dumps(dict(text=bounds,submit=True)),
                      usage=dict(input_tokens=5,output_tokens=2))),flush=True)
"""
        with tempfile.TemporaryDirectory() as tmp:
            for keep in (False, True):
                path = Path(tmp) / f"b{keep}.json"
                argv = [
                    "agora",
                    "-b",
                    str(path),
                    "--compute",
                    "--compute-timeout",
                    "45",
                    "--result-chars",
                    "345678",
                    "--harness",
                    "claude",
                    "-j",
                    "1",
                    "-n",
                    "70",
                    "goal",
                ]
                if keep:
                    argv.append("--keep-alive")
                cmd = ([sys.executable, "-c", script, str(keep)], {})
                with (
                    self.subTest(keep=keep),
                    patch("sys.argv", argv),
                    patch("agora.importlib.util.find_spec", return_value=True),
                    patch("harness.command", return_value=cmd),
                    patch("native.command", return_value=cmd),
                    redirect_stderr(io.StringIO()),
                    redirect_stdout(io.StringIO()),
                ):
                    agora.main()
                    b = Field.load(path)
                    self.assertEqual(json.loads(b.answer), {"timeout": 45, "max_chars": 345678})
                    self.assertEqual(b.events[0]["compute_limits"], json.loads(b.answer))
                    self.assertEqual(b.events[0]["budget_limit"], 70)
                    self.assertEqual(b.events[0]["attempt"], 1)

    def test_nonpositive_compute_limits_stop_before_creating_a_board(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            for option in ("--compute-timeout", "--result-chars"):
                with (
                    self.subTest(option=option),
                    patch("sys.argv", ["agora", "-b", str(path), "--compute", option, "0", "goal"]),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    agora.main()
                self.assertFalse(path.exists())
