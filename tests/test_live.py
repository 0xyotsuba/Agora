"""A peer commits while a real stdio calculator is still running."""

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import agora
from board import Field
from harness import Harness

# Both workers use the same transport. The fast one publishes a public value.
# The other calls the real MCP adapter, checks for updates, then refers to it.
CLI = r"""
import json,sys,time,subprocess
from pathlib import Path
keep=sys.argv[1]=="True"
prompt=json.loads(sys.stdin.readline())["message"]["content"] if keep else sys.stdin.read()
agent=int(prompt)
if agent==1:
    Path("calls.jsonl").write_text(json.dumps({"code":"return 7","value":7})+"\n")
    reply={"text":"peer post","files":{"data.txt":"not in preview"}}
else:
    calc=subprocess.Popen([sys.executable,sys.argv[2],str(Path.cwd())],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def call(code):
        msg={"method":"tools/call","id":5,"params":{"name":"calculate","arguments":{"code":code}}}
        print(json.dumps(msg),file=calc.stdin,flush=True)
        result=json.loads(calc.stdout.readline())["result"]
        return result["content"][0]["text"]
    # Wait until kernel publishes the public batch, without using its contents.
    if sys.argv[3]=="True":
        until=time.monotonic()+4
        while not list(Path.cwd().glob("delta-*.json")) and time.monotonic()<until:
            time.sleep(.01)
    else:
        time.sleep(.6)
    first=call("return 4")
    second=call("return field[1] ?? null")
    calc.stdin.close()
    calc.wait()
    reply={"text":[first,second],"uses":[1,2]} if "peer post" in first else {"text":"stale"}
print(json.dumps(dict(type="result",result=json.dumps(reply),usage=dict(input_tokens=4,output_tokens=2))),flush=True)
"""


class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def run_pair(self, keep, live):
        with tempfile.TemporaryDirectory() as tmp:
            b = Field.create("goal")
            path = Path(tmp) / "board.json"
            tool = str(Path(agora.__file__).with_name("harness_tool.py"))
            cmd = [sys.executable, "-c", CLI, str(keep), tool, str(live)]
            with (
                patch("harness.command", return_value=(cmd, {})),
                patch("native.command", return_value=(cmd, {})),
                redirect_stderr(io.StringIO()),
            ):
                await agora.run(
                    b,
                    path,
                    workers=2,
                    budget=2,
                    eager=True,
                    compute=True,
                    keep_alive=keep,
                    model=Harness("claude", render=lambda s: str(s["agent"]), timeout=8),
                    live_field=live,
                )
            return Field.load(path)

    @unittest.skipUnless(importlib.util.find_spec("py_mini_racer"), "optional V8")
    async def test_visibility_is_bounded_by_real_tool_receipts(self):
        for keep in (False, True):
            for live in (False, True):
                with self.subTest(keep=keep, live=live):
                    b = await self.run_pair(keep, live)
                    e = next(e for e in b.events if e["worker"] == 2)
                    self.assertEqual(e["seen"], 1)
                    final = b.nodes[e["node"]]
                    if not live:
                        self.assertEqual(final["text"], "stale")
                        self.assertNotIn("seen_after", e)
                        continue
                    self.assertEqual(e["seen_after"], 3)
                    self.assertTrue(e["live_field"])
                    output = io.StringIO()
                    with redirect_stdout(output):
                        agora.show(b, history=True)
                    self.assertIn("新增可见 #1–#2", output.getvalue())
                    self.assertEqual(final["uses"], [1, 2])
                    first, second = json.loads(final["text"])
                    self.assertIn("peer post", first)
                    self.assertEqual(
                        e["tool_calls"][0]["update_bytes"], len(first[first.index("\n{") :].encode())
                    )
                    self.assertNotIn("update_bytes", e["tool_calls"][1])
                    self.assertNotIn("not in preview", first)
                    self.assertNotIn("peer post", second)
                    self.assertTrue(second.endswith("\n7"))
                    self.assertEqual(b.nodes[e["intermediates"]["1"]]["seen"], 1)
                    self.assertEqual(b.nodes[e["intermediates"]["2"]]["seen"], 3)

    async def test_publication_alone_never_authorizes_references(self):
        for receipt in ("absent", "invented", "real"):
            board = Field.create("goal")
            with self.subTest(receipt=receipt), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)

                async def invoke(
                    actor, snapshot, values, observe, reported, *, refresh, mode=receipt, f=board
                ):
                    f.publish(2, {"text": "published"}, 1)
                    refresh()
                    f.publish(2, {"text": "still unseen"}, 2)
                    if mode != "absent":
                        observe(1, "return 4", 4, seen_after=2 if mode == "real" else 3)
                    return {"text": "attempt", "uses": [2 if mode == "real" else 1]}, {
                        "input_tokens": 1,
                        "output_tokens": 1,
                    }

                with (
                    patch.object(Harness, "session", invoke),
                    patch("agora.importlib.util.find_spec", return_value=True),
                    redirect_stderr(io.StringIO()),
                ):
                    coro = agora.run(
                        board,
                        work / "state.json",
                        workers=1,
                        budget=1,
                        model=Harness("pi"),
                        compute=True,
                        intermediates=False,
                        live_field=True,
                    )
                    if receipt == "invented":
                        with self.assertRaisesRegex(RuntimeError, "Field"):
                            await coro
                    else:
                        await coro
                e = board.events[0]
                self.assertEqual(e["action"], "error" if receipt == "invented" else "invalid")
                self.assertEqual(e.get("seen_after"), 2 if receipt == "real" else None)
                self.assertEqual(len(board.nodes), 3)

    def test_refresh_is_a_single_use_snapshot_even_across_pause_and_resume(self):
        from harness import write_inputs
        from harness_tool import respond

        request = {"method": "tools/call", "params": {"name": "calculate", "arguments": {"code": "return 3"}}}
        with tempfile.TemporaryDirectory() as tmp, patch("harness_tool.evaluate", return_value=3):
            work = Path(tmp)
            write_inputs(work, "goal", {}, {"1": 1})
            for i in [11, 2]:
                payload = {"field": [{"id": i, "text": "public"}], "values": {str(i): i}}
                (work / f"delta-{i:020d}.json").write_text(json.dumps(payload))
            reply = respond(request, work)["content"][0]["text"]
            self.assertEqual([e["id"] for e in json.loads(reply.split("\n")[-1])["field"]], [2, 11])
            self.assertNotIn("public", respond(request, work)["content"][0]["text"])
            (work / "delta-00000000000000000012.json").write_text(
                '{"field":[{"id":12,"text":"old"}],"values":{}}'
            )
            write_inputs(work, "goal", {}, {"12": 42})
            self.assertNotIn("old", respond(request, work)["content"][0]["text"])
