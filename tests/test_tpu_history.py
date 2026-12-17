import unittest

from rsi_kernel_agent.workflow.tpu_history import restore_sections, validate_row


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "run_id": "r",
            "kernel": "k",
            "candidate_id": "a",
            "execution": "succeeded",
            "numerics": {"passed": True},
            "graph": {"passed": True},
            "eligible": True,
            "baseline": True,
            "parent_candidate_id": None,
            "fixture_sha256": "e" * 64,
            "profile": {
                "qualified": True,
                "windows": [
                    {"qualified": True, "samples_ps": [1000000] * 20, "raw_xplane": str(i)}
                    for i in range(3)
                ],
                "pooled_us": {"p50": 1.0},
            },
        }
        self.candidate = {"id": "a", "kernel": "k", "baseline": True, "parent_candidate_id": None}

    def test_pooled_units_and_unqualified(self):
        self.assertEqual(validate_row(self.row, self.candidate), 0.001)
        self.row["eligible"] = self.row["profile"]["qualified"] = False
        self.assertIsNone(validate_row(self.row, self.candidate))

    def test_refuse_wrong_identity_or_samples(self):
        with self.assertRaises(ValueError):
            validate_row(self.row, dict(self.candidate, id="wrong"))
        self.row["profile"]["pooled_us"]["p50"] = 10
        with self.assertRaises(ValueError):
            validate_row(self.row, self.candidate)

    def test_history_requires_exact_ids(self):
        row = "| hist-fwd-test / test | implementation | risks | proof |"
        self.assertIn("## hist-fwd-test", restore_sections(row, ["hist-fwd-test"]))
        with self.assertRaises(ValueError):
            restore_sections(row, ["hist-fwd-missing"])
        with self.assertRaises(ValueError):
            restore_sections(row + "\n" + row, ["hist-fwd-test"])


class PairedTests(unittest.TestCase):
    def test_retest_and_one_shot_are_distinguished(self):
        from rsi_kernel_agent.workflow.tpu_history import paired_summary

        rows = [
            {
                "candidate": k,
                "p50_us": [120, t, 120],
                "status": "descriptive_only",
                "is_direct_parent": True,
            }
            for k, t in zip(("A", "B", "C", "B-repeat", "A-repeat"), (100, 95, 94, 97, 100))
        ]
        data = paired_summary(rows)
        self.assertEqual(data["means_us"], {"A": 100, "B": 96, "C": 94})
        self.assertEqual(data["repeated_direction"], "B")
        self.assertFalse(data["winner_confirmed"])
        rows[3]["p50_us"][1] = 102
        self.assertIsNone(paired_summary(rows)["repeated_direction"])
        with self.assertRaises(ValueError):
            paired_summary(rows[:-1])


class FeedbackTests(unittest.TestCase):
    def test_feedback_is_visible_in_exact_route_and_context_after_resume(self):
        import tempfile

        from rsi_kernel_agent.contracts import Decision, EvaluationBundle
        from rsi_kernel_agent.memory import MemoryReader
        from rsi_kernel_agent.workflow.tpu_feedback import publish_feedback
        from memory_fixtures import Fixture

        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(tmp)
            fixture.run()
            fixture.context("Context:B")
            store = fixture.store
            note = Decision(
                "offline",
                "Task:A",
                "note",
                "Parent:A",
                "Reviewed batch",
                {"type": "method1.offline_batch.v1"},
            )
            store.append(note, note.id)
            (evaluation,) = [r for r in store.history("Task:A") if isinstance(r, EvaluationBundle)]
            details = {"evaluations": [evaluation.id], "method_id": "local"}
            first = publish_feedback(store, note, "Strategy:A", "Context:A", details)
            self.assertEqual(first, publish_feedback(store, note, "Strategy:A", "Context:A", details))
            decision, snapshot = first
            view = MemoryReader(store).open_snapshot(snapshot)
            for ctx, expected in [("Context:A", [decision.id]), ("Context:B", [])]:
                found = view.search_history(
                    "method1.feedback.v2", strategy_ids=["Strategy:A"], context_id=ctx, kinds=["Decision"]
                )
                self.assertEqual([r["payload"]["id"] for r in found["records"]], expected)
            self.assertEqual(decision.details["parent_id"], "Parent:A")
            with self.assertRaisesRegex(ValueError, "mismatched evaluation"):
                publish_feedback(store, note, "Strategy:A", "Context:B", details)


class AuditReplayTests(unittest.TestCase):
    def test_raw_measurements_are_immutable_across_temporary_parser_paths(self):
        from copy import deepcopy

        from rsi_kernel_agent.workflow.tpu_replay import same_measurements

        window = {
            "derived_parse": {"path": "runs/test.json", "sha256": "a" * 64},
            "raw_xplane": {"sha256": "b" * 64},
            "samples_ps": [1, 2, 3],
        }
        first = {"created_utc": "first", "rows": [{"profile": {"windows": [window]}}]}
        replay = deepcopy(first)
        replay["created_utc"] = "later"
        replay["rows"][0]["profile"]["windows"][0]["derived_parse"]["sha256"] = "c" * 64
        self.assertTrue(same_measurements(first, replay))
        self.assertEqual(window["derived_parse"]["sha256"], "a" * 64)
        for key, value in [
            ("raw_xplane", {"sha256": "d" * 64}),
            ("samples_ps", [1, 2, 4]),
            ("derived_parse", {"path": "other", "sha256": "c" * 64}),
        ]:
            changed = deepcopy(replay)
            changed["rows"][0]["profile"]["windows"][0][key] = value
            self.assertFalse(same_measurements(first, changed))
