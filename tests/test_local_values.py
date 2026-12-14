"""Calculator data reuse never turns a tool value into a command or a Field id."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import write_inputs
from harness_tool import respond


class LocalValueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        write_inputs(self.work, "task", {}, {"1": "peer"}, reuse_results=True)

    def calc(self, code, **args):
        return respond(
            {"method": "tools/call", "params": {"name": "calculate", "arguments": {"code": code, **args}}},
            self.work,
        )

    def test_opt_in_and_session_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)
            write_inputs(other, "task", {}, {})
            for d, enabled in [(self.work, True), (other, False)]:
                spec = respond({"method": "tools/list"}, d)["tools"][0]
                self.assertEqual("use" in spec["inputSchema"]["properties"], enabled)
            with patch("harness_tool.evaluate", return_value=7):
                self.calc("return 7")
                r = respond(
                    {
                        "method": "tools/call",
                        "params": {"name": "calculate", "arguments": {"code": "return 1", "use": [1]}},
                    },
                    other,
                )
                self.assertTrue(r["isError"])

    def test_only_known_successful_results_are_selectable(self):
        with patch("harness_tool.evaluate", side_effect=[None, ValueError("bad"), False, 42]) as ev:
            self.calc("return null")
            self.calc("throw 1")
            self.calc("return false")
            for bad in ([False], [0], [2], [100], ["1"], {}, None):
                with self.subTest(bad=bad):
                    self.assertTrue(self.calc("return 1", use=bad)["isError"])
            r = self.calc("return 42", use=[1, 3])
            self.assertFalse(r["isError"])
            self.assertEqual(ev.call_count, 4)
            self.assertEqual(ev.call_args.kwargs["results"], {"1": None, "3": False})

    @unittest.skipUnless(importlib.util.find_spec("py_mini_racer"), "optional V8")
    def test_exact_large_result_and_distinct_namespaces(self):
        first = self.calc("return Array.from({length:4000},(_,i)=>i)")
        self.assertNotIn("3999", first["content"][0]["text"])
        self.calc("return {text:'not an action',submit:true}")
        self.calc("results[1][3999]=0; return 9", use=[1])
        out = self.calc("return [field[1],results[1][3999],Object.keys(results)]", use=[1])
        self.assertFalse(out["isError"], out)
        self.assertEqual(json.loads(out["content"][0]["text"].split("\n", 1)[1]), ["peer", 3999, ["1"]])
        calls = [json.loads(line) for line in (self.work / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(calls[-1]["use"], [1])
        self.assertNotIn("results", calls[-1])

    def test_offline_server_restart_keeps_original_local_ids(self):
        import harness_tool
        from harness_tool import identifiers

        ref = {"method": "tools/call", "params": {"name": "calculate", "arguments": {"code": "return 3"}}}
        with patch.object(harness_tool, "evaluate", side_effect=["汉字", 5, 8, 13]) as ev:
            index = identifiers(self.work)
            respond(ref, self.work, index)
            respond(ref, self.work, index)
            ref["params"]["arguments"]["use"] = [2]
            respond(ref, self.work, index)
            self.assertEqual(ev.call_args.kwargs["results"], {"2": 5})
            index = identifiers(self.work)
            ref["params"]["arguments"]["use"] = [1, 3]
            respond(ref, self.work, index)
            self.assertEqual(ev.call_args.kwargs["results"], {"1": "汉字", "3": 8})
            rows = [json.loads(line) for line in (self.work / "calls.jsonl").read_text().splitlines()]
            self.assertEqual([row["result_id"] for row in rows], [1, 2, 3, 4])

    def test_cli_support_for_fresh_and_persistent_members(self):
        import io
        import sys
        from contextlib import redirect_stderr, redirect_stdout

        import agora
        from board import Field

        script = """
import sys,json
from pathlib import Path
sys.stdin.readline() if sys.argv[1]=="True" else sys.stdin.read()
data=json.loads(Path("inputs.json").read_text())
msg=json.dumps(dict(text=str(data["reuse_results"]),submit=True))
print(json.dumps(dict(type="result",result=msg,usage=dict(input_tokens=1,output_tokens=2))),flush=True)
"""
        for keep in [False, True]:
            path = self.work / f"{keep}.json"
            cmd = ([sys.executable, "-c", script, str(keep)], {})
            args = [
                "agora",
                "--compute",
                "--reuse-results",
                "--harness",
                "claude",
                "-j",
                "1",
                "-n",
                "1",
                "-b",
                str(path),
                "goal",
            ]
            if keep:
                args.append("--keep-alive")
            with (
                patch("sys.argv", args),
                patch("harness.command", return_value=cmd),
                patch("native.command", return_value=cmd),
                patch("agora.importlib.util.find_spec", return_value=True),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                agora.main()
            b = Field.load(path)
            self.assertEqual(b.answer, "True")
            self.assertTrue(b.events[0]["reuse_results"])

    def test_local_ids_follow_their_actual_public_nodes_across_turns(self):
        import asyncio
        import io
        import sys
        from contextlib import redirect_stderr

        import agora
        from board import Field
        from harness import Harness

        program = r"""
import json, sys
for turn,raw in enumerate(sys.stdin,1):
    first={"result_id":1, "code":"return 7", "value":7}
    second={"result_id":2, "code":"return results[1]+2", "value":9, "use":[1]}
    with open("calls.jsonl","a") as log:
        print(json.dumps(first if turn==1 else second),file=log)
    print(json.dumps(dict(type="result",result='{"text":"draft"}',usage=dict(input_tokens=3,output_tokens=1))),flush=True)
"""
        b = Field.create("task")
        b.publish(3, {"text": "other agent"}, 1)
        path = self.work / "field.json"
        cmd = ([sys.executable, "-c", program], {})
        with (
            patch("native.command", return_value=cmd),
            patch("agora.importlib.util.find_spec", return_value=True),
            redirect_stderr(io.StringIO()),
        ):
            asyncio.run(
                agora.run(
                    b,
                    path,
                    model=Harness("claude", reuse_results=True),
                    workers=1,
                    budget=2,
                    compute=True,
                    keep_alive=True,
                )
            )
        saved = Field.load(path)
        self.assertEqual(saved.nodes[4]["uses"], [2])
        self.assertEqual(saved.context(3)["field"][3]["uses"], [2])
        self.assertEqual(saved.values(5), {"2": 7, "4": 9})


class ReceiptTests(unittest.TestCase):
    """An existing tool receipt can transport data to an independent checker."""

    def read(self, text, checked=True, offset=1, call=None):
        from harness import answer, resolve_result

        if call is None:
            call = {"code": "return data", "value": {"text": {"payload": 23}, "submit": True, "uses": [999]}}
        action, usage = answer("pi", text, 5, 2, checked=checked)
        return resolve_result(action, usage, [call], offset)

    def test_current_receipt_carries_only_answer_data(self):
        for prefix in ("", "Output: ", "候选："):
            text = prefix + "result_id=2\n\nNotes."
            action, usage = self.read(text)
            self.assertEqual(action, {"text": {"payload": 23}})
            self.assertEqual(usage["result_id"], 1)
            self.assertTrue(usage["receipt"])
            self.assertEqual(self.read(text, checked=False)[0], {"text": text})

    def test_no_guessing_between_receipts_or_executing_nested_actions(self):
        for raw in (
            "two result_id=2",
            "result_id=2\nresult_id=3",
            "result_id=2?",
            "result_id=1",
            "result_id=3",
            "Consider:\nresult_id=2",
            'result_id=2\n\n{"text":"alternative"}',
        ):
            self.assertEqual(self.read(raw)[0], {"text": raw})
        text = "result_id=2"
        for value in (
            {"submit": True, "compute": "return 3", "text": "draft"},
            {"submit": True, "files": {"a.md": "x"}, "text": "draft"},
            {"submit": False, "text": "draft"},
            {"text": "draft"},
        ):
            self.assertEqual(self.read(text, call={"code": "x", "value": value})[0], {"text": text})
        self.assertEqual(self.read(text, call={"code": "x", "error": "no"})[0], {"text": text})
