"""A roster describes available peers. Concurrency limits simultaneous contributions."""

import asyncio
import io
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import agora
from board import Field
from harness import Harness


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "field.json"

    async def run_team(self, team, limit, **opts):
        f = Field.create("task")
        with redirect_stderr(io.StringIO()):
            await asyncio.wait_for(agora.run(f, self.path, workers=limit, model=team, eager=True, **opts), 5)
        return Field.load(self.path)

    async def test_narrow_execution_retains_all_members_and_reads_at_admission(self):
        def actor(ctx):
            return {"text": str(ctx["agent"])}, {"input_tokens": 2, "output_tokens": 1}

        async def immediate(fn, *args):
            return fn(*args)

        with patch("agora.asyncio.to_thread", immediate):
            b = await self.run_team((actor, actor, actor), 1, budget=6)
        self.assertEqual(len(b.events), 6)
        self.assertEqual({e["worker"] for e in b.events}, {1, 2, 3})
        self.assertEqual([e["seen"] for e in b.events], list(range(1, 7)))

    async def test_waiting_peers_recheck_stop_and_token_limit(self):
        def candidate(_):
            return {"text": "answer", "submit": True}, {"input_tokens": 10, "output_tokens": 5}

        def post(_):
            return {"text": "post"}, {"input_tokens": 10, "output_tokens": 5}

        for fn, options in [(candidate, {}), (post, {"tokens": 12})]:
            b = await self.run_team((fn, fn, fn), 1, budget=10, **options)
            self.assertEqual(len(b.events), 1)

    async def test_two_slots_do_not_admit_three_calls_or_drop_a_peer(self):
        rendezvous = threading.Barrier(2, timeout=2)

        def pair(ctx):
            rendezvous.wait()
            return {"text": str(ctx["agent"])}, {"input_tokens": 1, "output_tokens": 2}

        b = await self.run_team((pair, pair, pair), 2, budget=4)
        self.assertEqual({e["worker"] for e in b.events}, {1, 2, 3})
        self.assertEqual(sorted(e["seen"] for e in b.events)[:2], [1, 1])
        self.assertGreater(min(e["seen"] for e in b.events if e["worker"] == 3), 1)

    def test_cli_explicit_roster_survives_lower_limit(self):
        def invoke(agent, snapshot):
            return {"text": agent.name, "submit": snapshot["agent"] == 3}, {
                "input_tokens": 1,
                "output_tokens": 2,
            }

        argv = [
            "agora.py",
            "--harness",
            "pi,claude,codex",
            "-j",
            "1",
            "-n",
            "3",
            "-b",
            str(self.path),
            "goal",
        ]
        with (
            patch("sys.argv", argv),
            patch.object(Harness, "__call__", invoke),
            redirect_stderr(io.StringIO()),
            redirect_stdout(io.StringIO()),
        ):
            agora.main()
        saved = Field.load(self.path)
        self.assertEqual(saved.answer, "codex")
        self.assertEqual([e["harness"] for e in saved.events], ["pi", "claude", "codex"])
        self.assertEqual([e["concurrency_limit"] for e in saved.events], [1, 1, 1])

    async def test_explicit_roster_cannot_implicitly_clone(self):
        with self.assertRaises(ValueError):
            await self.run_team((lambda _: None, lambda _: None), 3, budget=3)
