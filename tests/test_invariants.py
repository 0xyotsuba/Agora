"""Runtime regressions, independent of local CLIs, benchmark data and network access."""

import asyncio
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import agora
import harness
from board import Field


def reply(text):
    return harness.parse(
        "claude",
        json.dumps({"type": "result", "result": text, "usage": {"input_tokens": 5, "output_tokens": 2}}),
    )


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "field.json"
        self.checker = self.path.with_suffix(".py")
        self.checker.write_text(
            'import json,sys\np=json.load(sys.stdin)\nprint("exact match")\n'
            'sys.exit(int(p["answer"]!="correct"))\n'
        )
        self.field = Field.create("goal")

    def run_model(self, model, budget=1, **options):
        with redirect_stderr(io.StringIO()):
            return asyncio.run(
                asyncio.wait_for(agora.run(self.field, self.path, model=model, budget=budget, **options), 5)
            )

    def test_failed_checkpoint_preserves_old_file_and_no_partial_copy(self):
        self.field.save(self.path)
        self.field.record("post", worker=1, bad=object())
        with self.assertRaises(TypeError):
            self.field.save(self.path)
        self.field.events.clear()
        self.field.publish(1, {"text": "new"}, 1)
        with patch.object(Path, "replace", side_effect=OSError("write failed")), self.assertRaises(OSError):
            self.field.save(self.path)
        self.assertEqual(set(self.path.parent.iterdir()), {self.path, self.checker})
        self.assertEqual(len(Field.load(self.path).nodes), 1)
        self.field.save(self.path)
        self.assertEqual(len(Field.load(self.path).nodes), 2)

    def test_codex_text_without_turn_completed_is_not_a_delivery(self):
        frame = {"type": "item.completed", "item": {"type": "agent_message", "text": "draft"}}
        with self.assertRaises(RuntimeError):
            harness.parse("codex", json.dumps(frame))

    def test_usage_gap_stops_admission_but_keeps_work(self):
        def missing(_):
            return {"text": "progress"}, {"input_tokens": 11}

        with self.assertRaisesRegex(RuntimeError, "用量"):
            self.run_model(missing, 3, workers=1, tokens=100)
        saved = Field.load(self.path)
        self.assertEqual(len(saved.events), 1)
        self.assertEqual(saved.nodes[1]["text"], "progress")
        self.assertTrue(saved.events[0]["usage_unknown"])
        self.assertEqual(saved.events[0]["input_tokens"], 11)
        self.field.checker = agora.identity(self.checker)
        self.assertEqual(
            self.run_model(
                lambda _: ({"text": "correct"}, {}), 3, workers=1, tokens=100, checker=self.checker
            ),
            "correct",
        )
        self.assertTrue(self.field.events[-1]["usage_unknown"])

    def test_no_implicit_submission(self):
        for raw in ("还没有解出", '{"pending":true}', '{"text":"wait"', '["trial"]'):
            with self.subTest(raw=raw):
                self.assertIsNone(self.run_model(lambda _, raw=raw: reply(raw)))
                self.assertIsNone(self.field.selected)
        self.assertEqual(self.run_model(lambda _: reply('{"text":"done","submit":true}')), "done")

    def test_business_json_is_data(self):
        raw = '{"text":"note","price":10}'
        self.assertEqual(reply(raw)[0], {"text": raw})
        payload = {"read": [1], "submit": True, "compute": "x"}
        self.assertEqual(
            reply(json.dumps({"text": payload, "submit": True}))[0], {"text": payload, "submit": True}
        )
        self.assertEqual(
            reply('{"agora":{"text":{"read":[1]},"submit":true}}')[0], {"text": {"read": [1]}, "submit": True}
        )

    def test_checked_raw_json_does_not_need_submit(self):
        self.checker.write_text(
            'import sys,json\np=json.load(sys.stdin)\nprint("checked")\n'
            'sys.exit(int(json.loads(p["answer"]) != {"price": 47}))\n'
        )
        self.field.checker = agora.identity(self.checker)
        self.assertEqual(
            self.run_model(lambda _: reply('{"price":47}'), checker=self.checker), '{"price":47}'
        )
        self.assertEqual(self.field.events[-1]["action"], "pass")

    def test_only_outer_action_can_request_submission(self):
        with (
            patch("compute.evaluate", return_value={"text": "draft", "files": {}, "submit": True}),
            patch("agora.importlib.util.find_spec", return_value=True),
        ):
            self.assertIsNone(self.run_model(lambda _: ({"compute": "return 1"}, {}), compute=True))

    def test_worker_failure_does_not_hold_other_members_hostage(self):
        def model(c):
            if c["agent"] == 1:
                raise OSError("first worker unavailable")
            return reply('{"text":"done","submit":true}')

        self.assertEqual(self.run_model(model, 2, workers=3), "done")
        self.assertEqual([e["worker"] for e in self.field.events], [1, 2])

    def test_explicit_read_cannot_be_omitted_by_short_prompt(self):
        f = Field.create("short", {"long.txt": "abc" * 1000}, checker=agora.identity(self.checker))
        f.record("read", worker=1, read=["long.txt"])
        self.assertIn("abc" * 1000, harness.prompt_for(dict(f.context(1), compute=True)))

    def test_no_partial_publication_on_checker_failure(self):
        self.field.checker = agora.identity(self.checker)
        with (
            patch("agora.verify", side_effect=RuntimeError("offline")),
            self.assertRaisesRegex(RuntimeError, "offline"),
        ):
            self.run_model(lambda _: reply("correct"), checker=self.checker)
        saved = Field.load(self.path)
        self.assertEqual(len(saved.nodes), 1)
        self.assertEqual(saved.events[-1]["action"], "error")
        self.assertIsNone(saved.answer)

    def test_checker_never_exposes_an_inflight_draft(self):
        self.field.checker = agora.identity(self.checker)
        seen = []

        def inspect(path, identity, payload):
            seen.append(len(self.field.nodes))
            return True, "ok"

        with patch("agora.verify", inspect):
            self.assertEqual(self.run_model(lambda _: reply("correct"), checker=self.checker), "correct")
        self.assertEqual(seen, [1])

    def test_late_error_preserves_verified_answer(self):
        self.field.checker = agora.identity(self.checker)
        started = threading.Barrier(2, timeout=2)

        def model(ctx):
            started.wait()
            if ctx["agent"] == 1:
                return reply("correct")
            for _ in range(100):
                if self.field.answer:
                    raise OSError("late outage")
                threading.Event().wait(0.01)
            self.fail("no verified result")

        self.assertEqual(self.run_model(model, 2, workers=2, eager=True, checker=self.checker), "correct")
        self.assertEqual(Field.load(self.path).answer, "correct")

    def test_verifier_accepts_payload_but_not_unseen_evidence(self):
        self.field.checker = agora.identity(self.checker)
        self.field.publish(2, {"text": "earlier"}, 1)
        result = {"text": "correct", "submit": True, "uses": [1, 17], "supports": [25]}
        self.assertEqual(self.run_model(lambda _: (result, {}), checker=self.checker), "correct")
        saved = Field.load(self.path)
        winner = saved.nodes[saved.selected]
        self.assertEqual(winner["uses"], [1])
        self.assertNotIn("supports", winner)
        self.assertEqual(saved.events[-1]["rejected_links"], {"uses": [17], "supports": [25]})
        self.assertEqual(result["uses"], [1, 17])

    def test_rejected_links_cannot_hide_independent_feedback(self):
        self.checker.write_text(
            'import json,sys\np=json.load(sys.stdin)\nprint("reading=" + str(len(p["answer"])))\nsys.exit(1)'
        )
        self.field.checker = agora.identity(self.checker)
        request = {"text": "sample", "submit": True, "uses": [5], "supports": [3]}
        self.assertIsNone(self.run_model(lambda _: (request, {}), checker=self.checker))
        f = Field.load(self.path)
        self.assertIsNone(f.selected)
        event = f.events[-1]
        self.assertEqual(event["rejected_links"], {"uses": [5], "supports": [3]})
        self.assertEqual(event["action"], "fail")
        attempt, observation = f.context(2)["field"]
        self.assertNotIn("uses", attempt)
        self.assertNotIn("supports", attempt)
        self.assertEqual(observation["by"], "check")
        self.assertEqual(observation["challenges"], [attempt["id"]])
        self.assertEqual(observation["text"], "reading=6")

    def test_unseen_reference_cannot_self_select_or_inherit(self):
        result = {"text": "wrong", "submit": True, "uses": [1]}
        self.assertIsNone(self.run_model(lambda _: (result, {})))
        self.assertEqual(len(self.field.nodes), 1)
        self.field.checker = agora.identity(self.checker)
        self.field.required = ["missing.csv"]
        self.assertIsNone(self.run_model(lambda _: (dict(result, text="correct"), {}), checker=self.checker))
        self.assertEqual(len(self.field.nodes), 1)
        self.assertTrue(all(e["action"] == "invalid" for e in self.field.events))

    def test_extra_paragraph_is_not_part_of_checked_delivery(self):
        actor = harness.Harness("pi")
        raw = '{"text":"correct","submit":true,"uses":[3]}\n\nAn explanation.'
        self.assertIsNone(self.run_model(lambda _: reply(raw)))
        self.field.checker = agora.identity(self.checker)
        msg = {
            "role": "assistant",
            "content": [{"type": "text", "text": raw}],
            "usage": {"input": 3, "output": 1},
        }
        line = json.dumps({"type": "message_end", "message": msg})
        cmd = [sys.executable, "-c", f"print({line!r})"]
        with patch("harness.command", return_value=(cmd, {})):
            self.assertEqual(self.run_model(actor, checker=self.checker, workers=1), "correct")
        self.assertEqual(self.field.events[-1]["rejected_links"], {"uses": [3]})
        self.assertTrue(self.field.events[-1]["extra_paragraph"])

    def test_paragraph_recovery_cannot_run_controls_or_pick_between_actions(self):
        from board import decode_reply

        for raw in (
            '{"compute":"return 1","submit":true}\n\nNotes',
            '{"text":"done","read":[0],"submit":true}\n\nNotes',
            '{"text":"done"}\n\nNotes',
            '{"text":"answer","submit":true}\n\n{"text":"second","submit":true}',
            '{"text":"answer","submit":true} trailing content',
        ):
            with self.subTest(raw=raw):
                self.assertEqual(decode_reply(raw, checked=True), {"text": raw})

    def test_file_conflict_requires_explicit_resolution(self):
        f = self.field
        for name in ("a", "b"):
            f.publish(1, {"text": "base", "files": {"x.md": name}}, len(f.nodes))
        with self.assertRaisesRegex(ValueError, "x.md"):
            f.publish(2, {"text": "combined", "uses": [2, 1]}, 3)
        self.assertEqual(len(f.nodes), 3)
        i = f.publish(2, {"text": "combined", "uses": [2, 1], "files": {"x.md": "c"}}, 3)
        self.assertEqual(f.documents(f.nodes[i]), {"x.md": "c"})
        j = f.publish(2, {"text": "reuse", "uses": [i, 1]}, 4)
        self.assertEqual(f.documents(f.nodes[j]), {"x.md": "c"})

    def test_opening_cannot_consume_entire_team_on_timeout(self):
        def model(ctx):
            if ctx["agent"] == 1:
                raise subprocess.TimeoutExpired("cli", 1)
            return reply('{"text":"other","submit":true}')

        self.assertEqual(self.run_model(model, 3, workers=3), "other")

    def test_repeated_read_does_not_monopolize_team(self):
        def model(ctx):
            if ctx["agent"] == 1:
                return {"read": []}, {}
            return reply('{"text":"other","submit":true}')

        self.assertEqual(self.run_model(model, 4, workers=3), "other")


class IdentityTests(unittest.TestCase):
    def test_slot_reassigned_to_another_cli_has_own_focus(self):
        f = Field.create("x", {"data": "x" * 3000})
        f.record("read", worker=1, harness="pi", read=["data"])
        f.record("invalid", worker=1, harness="pi", reason="bad answer")
        other = f.context(1, harness="codex")
        self.assertEqual(other["sources"], {})
        self.assertNotIn("error", other)
        self.assertEqual(f.context(1, harness="pi")["sources"], f.inputs)

    def test_failed_calculation_is_visible_but_not_an_operand(self):
        f = Field.create("task")
        f.observe(1, "pi", 1, 1, "throw 0", None, "failed")
        f.observe(1, "pi", 1, 2, "return null", None)
        item = f.context(2)["field"][0]
        self.assertEqual(item["text"], "failed")
        self.assertTrue(item["failed"])
        self.assertNotIn("intermediate", item)
        self.assertEqual(f.values(3), {"2": None})
        f.record("read", worker=2, read=[1])
        self.assertEqual(f.context(2, since=3)["field"][0]["compute"], "throw 0")


class ComputedSubmissionTests(unittest.TestCase):
    def test_checked_reference_in_separate_paragraph_resolves_only_this_turn(self):
        raw = '{"result_id":3,"submit":true,"uses":[1]}\n\nDetails.'
        calls = [{"code": "return 7", "value": 7}]
        action, usage = harness.answer("pi", raw, 1, 2, checked=True)
        resolved, meta = harness.resolve_result(action, usage, calls, 2)
        self.assertEqual(resolved, {"text": "7", "submit": True, "uses": [1]})
        self.assertTrue(meta["extra_paragraph"])
        self.assertEqual(meta["result_id"], 1)
        self.assertIsNone(harness.resolve_result(action, {}, calls, 3)[0])
        self.assertIsNone(harness.resolve_result(action, {}, [{"code": "bad", "error": "error"}], 2)[0])
        self.assertEqual(harness.answer("pi", raw, 1, 2)[0], {"text": raw})

    def test_ambiguous_delivery_stays_unstructured(self):
        for obj in [
            {"result_id": 3, "text": "other"},
            {"result_id": 1, "read": [3]},
            {"result_id": 2, "compute": "return 1"},
        ]:
            raw = json.dumps(dict(obj, submit=True)) + "\n\nNotes."
            self.assertEqual(harness.answer("pi", raw, 1, 2, checked=True)[0], {"text": raw})

    def test_exactly_repeated_submission_can_supply_its_text(self):
        from board import with_value
        outer={"submit":True,"uses":[1,2]}
        data={"text":{"answer":42},**outer}
        self.assertEqual(with_value(outer,data), data)
        # No authority flows from the computed envelope. Conflicts stay plain data.
        for other in ({"uses":[1,2]}, {"submit":True, "uses":[2]}, {"submit":False,"uses":[1,2]}):
            self.assertEqual(with_value(other,data),{**other,"text":data})
        for extra in ({"compute":"return 7"},{"price":17},{"by":"check"}):
            value={**data,**extra}
            self.assertEqual(with_value(outer,value),{**outer,"text":value})
