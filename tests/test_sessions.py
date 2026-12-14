"""Exercise real process lifetimes with offline stand-ins for native transports."""

import asyncio
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import agora
from board import Field
from harness import Harness, resolve_result
from native import NativeSession

# The child records only synthetic prompts and process ids. Each native protocol
# has a distinct boundary, including Pi's acknowledgement before completion.
FAKE_CLI = r"""
import sys,os,json
from pathlib import Path
api = sys.argv[1]
def send(**event):
    print(json.dumps(event),flush=True)
turn=0
for raw in sys.stdin:
    data=json.loads(raw)
    if api=="codex":
        op=data["method"]
        if op=="initialized": continue
        if op=="initialize":
            send(id=data["id"],result={})
            continue
        if op=="thread/start":
            assert data["params"]["sandbox"]=="read-only"
            send(id=data["id"],result={"thread":{"id":"T"}})
            continue
        assert op=="turn/start"
        msg=data["params"]["input"][0]["text"]
        send(id=data["id"],result={"turn":{"id":str(turn+1)}})
    elif api=="pi":
        msg=data["message"]
        send(type="response",id=data["id"],success=True,data={"disposition":"started"})
    else:
        msg=data["message"]["content"]
    turn+=1
    text=json.dumps({"text":{"pid":os.getpid(),"ordinal":turn,"prompt":msg}})
    if api=="pi":
        send(type="message_end",message={"role":"assistant","content":[{"type":"text","text":text}],
               "usage":{"input":7,"output":3}})
        send(type="agent_end")
        send(type="agent_settled")
    elif api=="claude":
        send(type="result",result=text,usage={"input_tokens":7,"output_tokens":3})
    else:
        meta={"threadId":"T","turnId":str(turn)}
        send(method="thread/tokenUsage/updated",params=dict(meta,tokenUsage={"total":{
             "inputTokens":turn*7,"outputTokens":turn*3}}))
        send(method="item/completed",params=dict(meta,item={"type":"agentMessage","text":text}))
        send(method="turn/completed",params={"threadId":"T","turn":{"id":str(turn),"status":"completed"}})
"""


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_native_transports_and_followup_context(self):
        for name in ("pi", "claude", "codex"):
            for full in (False, True):
                with self.subTest(name=name, full=full), tempfile.TemporaryDirectory() as tmp:
                    board = Field.create("task")
                    board.publish(4, {"text": "old-material"}, 1)
                    starts = []
                    real = asyncio.create_subprocess_exec

                    async def start(*argv, starts=starts, real=real, name=name, **kw):
                        starts.append((argv, kw["cwd"]))
                        return await real(sys.executable, "-u", "-c", FAKE_CLI, name, **kw)

                    with (
                        patch("native.asyncio.create_subprocess_exec", start),
                        patch("harness.executable", return_value=name),
                        redirect_stderr(io.StringIO()),
                    ):
                        await agora.run(
                            board,
                            Path(tmp) / "board.json",
                            1,
                            2,
                            Harness(name, timeout=3),
                            keep_alive=True,
                            full_context=full,
                        )
                    self.assertEqual(len(starts), 1)
                    self.assertFalse(Path(starts[0][1]).exists())
                    first, second = [json.loads(n["text"]) for n in board.nodes[2:]]
                    self.assertEqual(first["pid"], second["pid"])
                    self.assertEqual(second["ordinal"], 2)
                    self.assertEqual([e["input_tokens"] for e in board.events], [7, 7])
                    self.assertEqual([e["native_turn"] for e in board.events], [1, 2])
                    self.assertEqual(
                        [e["prompt_bytes"] for e in board.events],
                        [len(t["prompt"].encode("utf-8")) for t in (first, second)],
                    )
                    self.assertIn("old-material", first["prompt"])
                    self.assertEqual('"id":1,' in second["prompt"], full)
                    self.assertIn('"id":2,', second["prompt"])

    async def test_inflight_timeout_resets_process_and_cursor(self):
        s = NativeSession(Harness("pi", timeout=0.15))
        real = asyncio.create_subprocess_exec
        pids = []

        async def start(*args, **kw):
            child = await real(sys.executable, "-u", "-c", "import time; time.sleep(10)", **kw)
            pids.append(child)
            return child

        with (
            patch("native.asyncio.create_subprocess_exec", start),
            patch("harness.executable", return_value="pi"),
            self.assertRaises(subprocess.TimeoutExpired),
        ):
            await s.session(dict(Field.create("task").context(1), compute=False), {}, None, 1)
        self.assertIsNotNone(pids[0].returncode)
        self.assertIsNone(s.process)
        self.assertEqual(s.seen, 0)
        self.assertFalse(s.work.exists())

    async def test_old_results_cannot_be_rebound_to_new_ids(self):
        log = [{"code": "return 2", "value": 2}]
        self.assertIsNone(resolve_result({"result_id": 1}, {}, log, 1)[0])
        reply, usage = resolve_result({"result_id": "2", "submit": True}, {}, log, 1)
        self.assertEqual(reply, {"text": "2", "submit": True})
        self.assertEqual(usage["result_id"], 1)

    async def test_delta_supports_refetch(self):
        f = Field.create("goal", {"data": "a" * 2000})
        f.publish(1, {"text": "first"}, 1)
        f.publish(2, {"text": "next"}, 2)
        f.record("read", worker=1, read=["data", 1])
        view = f.context(1, since=2)
        self.assertEqual([n["id"] for n in view["field"]], [1, 2])
        self.assertEqual(view["sources"], f.inputs)
        self.assertEqual([n["id"] for n in f.context(2, since=2)["field"]], [2])


class StopTests(unittest.IsolatedAsyncioTestCase):
    async def race(self, keep_alive, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            check = folder / "check.py"
            check.write_text(
                'import sys,json\nprint("checked")\nsys.exit(int(json.load(sys.stdin)["answer"]!="correct"))'
            )
            f = Field.create("task", checker=agora.identity(check))
            # The winner waits for the slow member to record a completed operation.
            marker = folder / "ready"
            script = """
import json,os,time,sys
from pathlib import Path
marker=Path(sys.argv[1])
if sys.argv[2]=='slow':
    Path('calls.jsonl').write_text(json.dumps(dict(code="return 7",value=7))+'\\n')
    marker.write_text(str(os.getpid()))
    time.sleep(1)
else:
    while not marker.exists(): time.sleep(.01)
answer = 'correct' if sys.argv[2]=='fast' else 'other'
print(json.dumps(dict(type='result',result=answer,usage=dict(input_tokens=7,output_tokens=1))),flush=True)
"""

            def command(name, work, compute):
                return [sys.executable, "-c", script, str(marker), name], {}

            actors = (Harness("claude", timeout=3), Harness("claude", timeout=3))
            seq = iter(["slow", "fast"])

            def select(*args, **kwargs):
                return command(next(seq), *args[1:])

            with (
                patch("native.command", select),
                patch("harness.command", select),
                patch("agora.importlib.util.find_spec", return_value=True),
                redirect_stderr(io.StringIO()),
            ):
                await agora.run(
                    f,
                    folder / "field.json",
                    model=actors,
                    checker=check,
                    compute=True,
                    eager=True,
                    budget=2,
                    keep_alive=keep_alive,
                    **kwargs,
                )
            self.assertEqual(f.answer, "correct")
            self.assertEqual(
                f.values(len(f.nodes)), {str(i): 7 for i, n in enumerate(f.nodes) if n.get("intermediate")}
            )
            self.assertTrue(any(n.get("intermediate") for n in f.nodes))
            return sorted(e["action"] for e in f.events)

    async def test_stop_outstanding_cli_after_pass(self):
        for keep in (False, True):
            with self.subTest(keep=keep):
                self.assertEqual(await self.race(keep), ["cancelled", "pass"])

    async def test_drain_for_control(self):
        self.assertEqual(await self.race(True, drain=True), ["pass", "post"])


class AccountingTests(unittest.IsolatedAsyncioTestCase):
    async def test_interrupted_turn_preserves_reported_usage(self):
        script = """
import json,time
print(json.dumps(dict(type='message_end',message={'role':'assistant','content':[],
    'usage':{'input':12,'cacheRead':2,'output':3}})),flush=True)
time.sleep(10)
"""
        for keep in (False, True):
            with self.subTest(keep=keep), tempfile.TemporaryDirectory() as tmp:
                f = Field.create("task")
                cmd = [sys.executable, "-c", script, "--mode", "json", "-p"]
                with (
                    patch("native.command", return_value=(cmd, {})),
                    patch("harness.command", return_value=(cmd, {})),
                    redirect_stderr(io.StringIO()),
                ):
                    await agora.run(
                        f,
                        Path(tmp) / "field.json",
                        model=Harness("pi", timeout=0.25),
                        budget=1,
                        workers=1,
                        keep_alive=keep,
                    )
                event = f.events[0]
                self.assertTrue(event["usage_unknown"])
                self.assertEqual(event["action"], "timeout")
                self.assertEqual((event["input_tokens"], event["output_tokens"]), (14, 3))


class CounterTests(unittest.TestCase):
    def test_tool_ids_survive_failure_and_server_restart(self):
        from harness_tool import identifiers, respond

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "inputs.json").write_text('{"goal":"test","inputs":{}}')
            req = {"method": "tools/call", "params": {"name": "calculate", "arguments": {"code": "js"}}}
            ids = identifiers(path)
            with patch("harness_tool.evaluate", side_effect=[1, ValueError("no"), 3, 4]):
                for i in range(1, 5):
                    if i == 4:
                        ids = identifiers(path)
                    reply = respond(req, path, ids)
                    if i == 2:
                        self.assertTrue(reply["isError"])
                    else:
                        self.assertTrue(reply["content"][0]["text"].startswith(f"result_id={i}\n"))


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_admission_includes_usage_reported_by_running_peer(self):
        import asyncio

        emitted = asyncio.Event()
        finished = asyncio.Event()

        async def invoke(session, snapshot, values, observe, seen, reported):
            if snapshot["agent"] == 1:
                reported.update(input_tokens=20, output_tokens=2)
                emitted.set()
                await finished.wait()
                return {"text": "a"}, dict(reported)
            await emitted.wait()
            finished.set()
            return {"text": "b"}, {"input_tokens": 1, "output_tokens": 1}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(NativeSession, "session", invoke),
            redirect_stderr(io.StringIO()),
        ):
            f = Field.create("task")
            await agora.run(
                f, Path(tmp) / "field.json", workers=2, budget=4, tokens=20, eager=True, keep_alive=True
            )
            self.assertEqual(len(f.events), 2)
            self.assertEqual(sum(e["input_tokens"] for e in f.events), 21)
