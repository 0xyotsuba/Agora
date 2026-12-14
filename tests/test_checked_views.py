"""Negative acceptance feedback is public evidence, not a refutation of a draft."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import agora
from board import PREVIEW, Field


class CheckedViewTests(unittest.IsolatedAsyncioTestCase):
    async def test_unselected_draft_keeps_status_for_every_peer_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "field.json"
            check = path.with_suffix(".py")
            check.write_text('print("not accepted")\nraise SystemExit(1)')
            b = Field.create("task", checker=agora.identity(check))
            with redirect_stderr(io.StringIO()):
                await agora.run(
                    b, path, workers=1, budget=1, model=lambda _: ({"text": "partial"}, {}), checker=check
                )
            b = Field.load(path)
            node = b.context(2, since=1)["field"][0]
            self.assertEqual(node["check"], {"accepted": False, "text": "not accepted"})
            self.assertNotIn("challenges", node)
            self.assertEqual(b.context(1)["check"], "not accepted")
            self.assertNotIn("diagnostic", b.events[0])
            self.assertNotIn("check", b.context(1, harness="direct"))
            self.assertEqual(b.context(2, harness="pi")["field"][0]["check"], node["check"])
            self.assertEqual(b.events[0]["action"], "post")
            self.assertIsNone(b.selected)
            with self.assertRaises(ValueError):
                b.publish(1, {"text": "message", "check": {"accepted": True}}, 2)

    async def test_preview_and_refetch_checker_report(self):
        b = Field.create("task")
        report = "a" * (PREVIEW + 1000)
        with patch("agora.verify", return_value=(False, report)):
            await agora.commit(
                b, {"text": "draft"}, {"compute": False}, {"worker": 1, "seen": 1}, Path("unused")
            )
        self.assertLessEqual(len(b.preview([1])[0]["check"]["text"]), PREVIEW)
        b.record("read", worker=2, read=[1])
        self.assertEqual(b.context(2)["field"][0]["check"]["text"], report)

    async def test_incomplete_output_without_check_has_no_verdict(self):
        b = Field.create("task", required=["x.txt"])
        with patch("agora.verify") as verify:
            await agora.commit(
                b, {"text": "draft"}, {"compute": False}, {"worker": 2, "seen": 1}, Path("unused")
            )
        verify.assert_not_called()
        self.assertNotIn("check", b.nodes[1])
