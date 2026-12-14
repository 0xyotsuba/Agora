"""Delivery and time-of-visibility regressions using the actual CLI transports."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import agora
from board import Field
from harness import Harness, resolve_result

# A single calculation succeeded, but the worker did not deliver it on its first turn.
# Only the original process knows the local receipt. A second worker must not start.
PROGRAM = r"""
import json,sys
from pathlib import Path
for turn,line in enumerate(sys.stdin,1):
    prompt=json.loads(line)["message"]["content"]
    if turn==1:
        with open("calls.jsonl","a") as f:
            print(json.dumps(dict(code="return data",value={"text":"answer","files":{"a.txt":"body"}})),file=f)
        reply={"result_id":999}
    else:
        reply={"result_id":1,"submit":True}
    print(json.dumps(dict(type="result",result=json.dumps(reply),usage=dict(input_tokens=2,output_tokens=1))),flush=True)
"""


class ContinuityTests(unittest.IsolatedAsyncioTestCase):
    async def test_original_member_can_deliver_without_rerunning_a_tool(self):
        for shared in (True, False):
            with self.subTest(shared=shared), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "field.json"
                checker = path.with_suffix(".py")
                checker.write_text(
                    'import json,sys\np=json.load(sys.stdin)\nprint("verified")\n'
                    'sys.exit(int(p["answer"]!="answer" or p["files"]!={"a.txt":"body"}))'
                )
                f = Field.create("task", required=["a.txt"], checker=agora.identity(checker))
                cmd = ([sys.executable, "-c", PROGRAM], {})
                with (
                    patch("native.command", return_value=cmd) as spawn,
                    patch("agora.importlib.util.find_spec", return_value=True),
                    redirect_stderr(io.StringIO()),
                ):
                    answer = await agora.run(
                        f,
                        path,
                        model=Harness("claude", timeout=4),
                        workers=3,
                        compute=True,
                        keep_alive=True,
                        budget=4,
                        checker=checker,
                        intermediates=shared,
                    )
                self.assertEqual(answer, "answer")
                self.assertEqual(spawn.call_count, 1)
                self.assertEqual([e["worker"] for e in f.events], [1, 1])
                self.assertEqual([e["action"] for e in f.events], ["invalid", "pass"])
                self.assertEqual(f.events[1]["restored_result_id"], 1)
                self.assertEqual(f.events[1]["tool_calls"], [])
                self.assertEqual(f.nodes[f.selected].get("source"), 1 if shared else None)
                self.assertEqual(f.nodes[f.selected]["files"], {"a.txt": "body"})

    async def test_failed_delivery_gets_one_chance_then_fans_out(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "board.json"
            checker = path.with_suffix(".py")
            checker.write_text(
                'import sys,json\nprint("checked")\nsys.exit(int(json.load(sys.stdin)["answer"]!="ok"))'
            )
            b = Field.create("task", checker=agora.identity(checker))

            def actor(ctx):
                return {"text": "incomplete" if ctx["agent"] == 1 else "ok"}, {
                    "input_tokens": 3,
                    "output_tokens": 1,
                }

            with redirect_stderr(io.StringIO()):
                answer = await agora.run(b, path, workers=3, budget=3, model=actor, checker=checker)
            self.assertEqual(answer, "ok")
            self.assertEqual([e["worker"] for e in b.events], [1, 1, 2])

    def test_compact_view_keeps_other_members_and_full_refetch(self):
        f = Field.create("q")
        f.observe(1, "pi", 1, 1, "a", "first value")
        f.observe(2, "pi", 1, 1, "b", "peer value")
        f.observe(1, "pi", 1, 2, "c", None, "bad calculation")
        f.observe(1, "pi", 1, 3, "d", "earlier process")
        view = f.context(1, harness="pi", since=1, local_nodes={5: 1})
        own, other, error, previous = view["field"]
        self.assertEqual(own["result_id"], 5)
        self.assertNotIn("text", own)
        self.assertIn("peer value", other["text"])
        self.assertEqual(error["text"], "bad calculation")
        self.assertIn("earlier process", previous["text"])
        self.assertIn("first value", f.context(1)["field"][0]["text"])
        f.record("read", worker=1, harness="pi", read=[1])
        full = f.context(1, harness="pi", since=5, local_nodes={5: 1})["field"]
        self.assertEqual(full[0]["compute"], "a")
        self.assertIn("first value", full[0]["text"])
        self.assertEqual(f.values(5)["1"], "first value")

    def test_previous_receipt_requires_explicit_submit_and_live_success(self):
        def retrieve(i):
            return ({"code": "bad", "error": "failed"} if i == 1 else {"code": "ok", "value": "data"}), None

        for action in (
            {"result_id": 1, "submit": True},
            {"result_id": 2},
            {"result_id": 3, "submit": True},
            {"result_id": 2, "compute": "x", "submit": True},
            {"result_id": True, "submit": True},
        ):
            self.assertIsNone(resolve_result(action, {}, [], 2, restore=retrieve)[0])
        self.assertIsNone(resolve_result({"result_id": 2, "submit": True}, {}, [], 2)[0])

    async def test_explicit_failure_is_immediately_available_to_peers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "board.json"
            checker = path.with_suffix(".py")
            checker.write_text(
                'import sys,json\nprint("reading")\nsys.exit(int(json.load(sys.stdin)["answer"]!="ok"))'
            )
            b = Field.create("task", checker=agora.identity(checker))

            def actor(ctx):
                if ctx["agent"] == 1:
                    return {"text": "measurement", "submit": True}, {"input_tokens": 3, "output_tokens": 1}
                self.assertEqual(ctx["field"][-1]["by"], "check")
                return {"text": "ok"}, {"input_tokens": 3, "output_tokens": 1}

            with redirect_stderr(io.StringIO()):
                answer = await agora.run(b, path, workers=2, budget=2, model=actor, checker=checker)
            self.assertEqual(answer, "ok")
            self.assertEqual([e["worker"] for e in b.events], [1, 2])

    def test_delivery_metadata_never_becomes_control(self):
        data = {"text": "answer", "files": {"a.txt": "ok"}, "uses": [999], "by": "check", "count": 5}
        result, meta = resolve_result(
            {"result_id": 1, "submit": True}, {}, [{"value": data, "code": "x"}], checked=True
        )
        self.assertEqual(result, {"text": "answer", "files": {"a.txt": "ok"}, "submit": True})
        self.assertNotIn("by", result)
        self.assertTrue(meta["result_metadata"])

    def test_goal_is_refetchable_and_protocol_survives(self):
        from harness import prompt_for

        f = Field.create("long-goal" * 1000)
        for since, read, expected in [(0, [], True), (1, [], False), (1, [0], True)]:
            if read:
                f.record("read", worker=1, read=read)
            s = dict(f.context(1, since=since), compute=True)
            prompt = prompt_for(s)
            self.assertEqual("long-goal" in prompt, expected)
            self.assertIn("submit", prompt)
            self.assertEqual(s["goal"], f.nodes[0]["text"])

    async def test_live_updates_elide_only_owned_receipts_without_discarding_values(self):
        import json

        from native import NativeSession

        with tempfile.TemporaryDirectory() as tmp:
            b = Field.create("goal")
            path = Path(tmp) / "field.json"

            async def invoke(session, snapshot, values, observe, seen, reported, *, refresh):
                observe(1, "return 7", 7, local_id=1)
                b.observe(2, "claude", 1, 1, "return 8", 8)
                batch = refresh()
                own, peer = batch["field"]
                self.assertEqual(own.get("result_id"), 1)
                self.assertNotIn("text", own)
                self.assertEqual(json.loads(peer["text"]), 8)
                self.assertEqual(batch["values"], {"1": 7, "2": 8})
                return {"text": "done", "submit": True}, {"input_tokens": 1, "output_tokens": 2}

            with (
                patch.object(NativeSession, "session", invoke),
                patch("agora.importlib.util.find_spec", return_value=True),
                redirect_stderr(io.StringIO()),
            ):
                await agora.run(
                    b,
                    path,
                    workers=1,
                    budget=1,
                    model=Harness("pi"),
                    compute=True,
                    keep_alive=True,
                    live_field=True,
                )
