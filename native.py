"""Opt-in, run-scoped native CLI sessions. No shared conversation or on-disk transcript."""

import asyncio
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from harness import (
    MODEL,
    add_pi_usage,
    answer,
    command,
    completed,
    forward,
    parse,
    resolve_result,
    stage_updates,
    terminate,
    write_inputs,
)


class NativeSession:
    """One worker owns one native dialogue. The kernel owns admission and termination."""

    def __init__(self, actor):
        self.actor = actor
        self.process = None
        self.directory = None
        self.seen = 0
        self.offset = 0
        self.positions = []
        self.local_nodes = {}
        self.turn = 0
        self.usage = (0, 0)

    async def close(self):
        proc = self.process
        if proc is not None:
            terminate(proc)
            await proc.communicate()
            self.process = None
        if self.directory:
            self.directory.cleanup()
            self.directory = None
        self.local_nodes.clear()
        self.positions.clear()
        self.seen = self.offset = self.turn = 0
        self.usage = (0, 0)

    async def start(self, compute):
        argv, env = command(self.actor.name, self.work, compute, keep_alive=True)
        self.process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=self.work,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
            limit=16 * 1024 * 1024,
        )
        if self.actor.name == "codex":
            await self.request("initialize", {"clientInfo": {"name": "agora", "version": "1"}})
            await self.send({"method": "initialized"})
            result = await self.request(
                "thread/start",
                {
                    "model": MODEL,
                    "modelProvider": "magpie",
                    "cwd": str(self.work),
                    "sandbox": "read-only",
                    "approvalPolicy": "untrusted",
                    "ephemeral": True,
                },
            )
            self.thread = result["thread"]["id"]

    async def send(self, obj):
        pipe = self.process.stdin
        pipe.write((json.dumps(obj) + "\n").encode())
        await pipe.drain()

    async def receive(self):
        line = await self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.actor.name} 会话提前退出")
        obj = json.loads(line)
        if obj.get("method") and "id" in obj:
            # The native app server may request interaction. Never grant it here.
            await self.send({"id": obj["id"], "error": {"code": -32601, "message": "No interactive client"}})
        return obj

    async def request(self, method, params):
        key = f"{method}-{self.turn}"
        await self.send({"method": method, "params": params, "id": key})
        while True:
            msg = await self.receive()
            if msg.get("id") == key:
                if "error" in msg:
                    raise RuntimeError(f"Codex {method}: {str(msg['error'])[:240]}")
                return msg["result"]

    async def codex(self, prompt):
        started = await self.request(
            "turn/start",
            {"threadId": self.thread, "effort": "high", "input": [{"type": "text", "text": prompt}]},
        )
        turn = started["turn"]["id"]
        text, total = None, None
        while True:
            msg = await self.receive()
            method, p = msg.get("method"), msg.get("params", {})
            if p.get("threadId") != self.thread or p.get("turnId", turn) != turn:
                continue
            if method == "item/completed" and p["item"]["type"] == "agentMessage":
                text = p["item"]["text"]
            if method == "thread/tokenUsage/updated":
                usage = p["tokenUsage"]["total"]
                total = (usage["inputTokens"], usage["outputTokens"])
                sent, received = (a - b for a, b in zip(total, self.usage))
                if min(sent, received) < 0:
                    raise RuntimeError("Codex 累计用量回退")
                self.reported.update(input_tokens=sent, output_tokens=received)
            if method == "turn/completed" and p["turn"]["id"] == turn:
                if p["turn"]["status"] != "completed" or not text or total is None:
                    raise RuntimeError("Codex 未完成本轮或没有用量记录")
                self.usage = total
                return answer("codex", text, sent, received, checked=self.checked)

    async def exchange(self, prompt):
        name = self.actor.name
        if name == "codex":
            return await self.codex(prompt)
        if name == "claude":
            await self.send({"type": "user", "message": {"role": "user", "content": prompt}})
            while True:
                event = await self.receive()
                if event.get("type") == "result":
                    return parse(name, json.dumps(event), checked=self.checked)
        await self.send({"type": "prompt", "message": prompt, "id": str(self.turn)})
        text, error, count = None, None, 0
        while True:
            event = await self.receive()
            if event["type"] == "response" and event.get("id") == str(self.turn):
                if not event.get("success") or (event.get("data") or {}).get("disposition") == "handled":
                    raise RuntimeError(f"Pi 请求未启动: {event.get('error', 'handled')}")
            elif event["type"] == "message_end" and event["message"]["role"] == "assistant":
                msg = event["message"]
                error = msg.get("errorMessage", "模型请求失败") if msg.get("stopReason") == "error" else None
                if "usage" in msg:
                    add_pi_usage(self.reported, msg)
                text = "".join(c["text"] for c in msg["content"] if c["type"] == "text")
                count += 1
            elif event["type"] == "agent_settled":
                if event.get("aborted"):
                    raise RuntimeError("Pi 请求被取消")
                if error or not self.reported:
                    raise RuntimeError(f"Pi: {error or '没有用量记录'}")
                return answer(
                    name,
                    text,
                    self.reported["input_tokens"],
                    self.reported["output_tokens"],
                    count,
                    checked=self.checked,
                )

    async def session(self, snapshot, values, observe, seen, reported=None, *, refresh=None):
        self.reported = reported if reported is not None else {}
        self.checked = snapshot.get("checked", False)
        if not self.directory:
            self.directory = TemporaryDirectory(prefix="agora-member-")
            self.work = Path(self.directory.name)
        if snapshot["compute"]:
            write_inputs(
                self.work,
                snapshot["goal"],
                self.actor.inputs,
                values,
                limits=snapshot.get("compute_limits"),
                reuse_results=self.actor.reuse_results,
            )
        self.turn += 1
        prior = len(self.positions)
        calls = []
        task = None
        try:
            async with asyncio.timeout(self.actor.timeout):
                if not self.process:
                    await self.start(snapshot["compute"])
                prompt = self.actor.render(snapshot)
                task = asyncio.create_task(self.exchange(prompt))
                while not task.done():
                    await asyncio.wait({task}, timeout=0.25)
                    self.drain(calls, observe)
                    if refresh and not task.done():
                        stage_updates(self.work, refresh)
                action, usage = task.result()
                self.drain(calls, observe)
                usage.update(
                    native_turn=self.turn,
                    since=snapshot.get("since", 0),
                    prompt_bytes=len(prompt.encode("utf-8")),
                )
                self.seen = seen
                return resolve_result(action, usage, calls, prior, restore=self.restore, checked=self.checked)
        except BaseException as exc:
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if self.process:
                terminate(self.process)
                await self.process.communicate()
                self.process = None
            try:
                self.drain(calls, observe)
            finally:
                await self.close()
            if isinstance(exc, TimeoutError):
                raise subprocess.TimeoutExpired(self.actor.name, self.actor.timeout) from exc
            raise

    def restore(self, index):
        """Recover one value from this live dialogue, with its original public source if shared."""
        row = next(completed(self.work / "calls.jsonl", self.positions[index - 1]), None)
        if row is None:
            raise ValueError("本地试算记录已不可用")
        return row[1], self.local_nodes.get(index)

    def drain(self, calls, observe):
        for offset, call in completed(self.work / "calls.jsonl", self.offset):
            self.positions.append(self.offset)
            self.offset = offset
            calls.append(call)
            forward(observe, len(calls), call)
