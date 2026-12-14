"""The tool has one immutable input snapshot and an append-only view of values."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from board import Field
from harness_tool import respond


class SnapshotTests(unittest.TestCase):
    def test_disjoint_intervals_preserve_exact_keys(self):
        f = Field.create("task")
        f.observe(1, "pi", 1, 1, "a", False)
        f.observe(1, "pi", 1, 2, "b", None, "bad")
        f.publish(1, {"text": "draft"}, 3)
        f.observe(2, "claude", 4, 1, "c", None)
        f.observe(2, "claude", 4, 2, "d", ["later"])
        self.assertEqual(f.values(5, since=3), {"4": None})
        self.assertEqual(f.values(3) | f.values(5, since=3), f.values(5))
        self.assertEqual(f.values(6, since=5), {"5": ["later"]})

    @unittest.skipUnless(importlib.util.find_spec("py_mini_racer"), "optional V8")
    def test_across_turns_dynamically_computed_indices_and_fresh_isolates(self):
        from harness import write_inputs

        def calculate(code):
            request = {"method": "tools/call", "params": {"name": "calculate", "arguments": {"code": code}}}
            result = respond(request, work)
            self.assertFalse(result["isError"], result)
            return json.loads(result["content"][0]["text"].split("\n", 1)[1])

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            goal = "task"
            data = {"a": "1", "b": "3"}
            value = {"__proto__": {"x": True}, "k": "中文\n\u2028' \u0000 </script>", "n": 2}
            write_inputs(work, goal, data, {"1": value})
            first = (work / "inputs.json").stat()
            self.assertEqual(
                calculate("return [goal, field[sources.a], Object.keys(field)]"), [goal, value, ["1"]]
            )
            self.assertTrue(calculate("field[1].n = 55; return true"))
            write_inputs(work, goal, data, {"3": False, "6": None})
            self.assertEqual((work / "inputs.json").stat().st_mtime_ns, first.st_mtime_ns)
            self.assertEqual(
                calculate("return [field[sources.b], field[1].n, Object.keys(field), 6 in field]"),
                [False, 2, ["1", "3", "6"], True],
            )
            self.assertEqual(calculate("return eval('fie'+'ld')[1]"), value)
            self.assertEqual(calculate("return new Function('return fie'+'ld[1]')()"), value)
            self.assertEqual(
                calculate("return Object.keys(field).map(id => field[id])"), [value, False, None]
            )
            self.assertEqual(calculate("return 1 + 1"), 2)


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_snapshot_has_no_gaps_or_retransmits(self):
        import asyncio
        import io
        from contextlib import redirect_stderr
        from unittest.mock import patch

        import agora
        from harness import Harness
        from native import NativeSession

        for full in (True, False):
            f = Field.create("task")
            f.observe(1, "pi", 1, 1, "return 5", 5)
            history = []

            async def run_turn(session, snapshot, values, observe, seen, reported, history=history):
                history.append(values)
                observe(1, "return 6", 6)
                session.seen = seen
                await asyncio.sleep(0)
                return {"text": "post"}, {"input_tokens": 1, "output_tokens": 1}

            with (
                self.subTest(full=full),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(NativeSession, "session", run_turn),
                patch("agora.importlib.util.find_spec", return_value=True),
                redirect_stderr(io.StringIO()),
            ):
                await agora.run(
                    f,
                    Path(tmp) / "field.json",
                    1,
                    2,
                    Harness("pi"),
                    compute=True,
                    keep_alive=True,
                    full_context=full,
                )
                self.assertEqual(history, [{"1": 5}, {"2": 6}])
