"""Regression checks for prompt leakage, budget enforcement and policy publishing."""
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from fingerprint_agent.build import DEFAULT_ARTIFACTS
from fingerprint_agent.controller import POLICIES, decide
from fingerprint_agent.planner import EndpointPlanner
from fingerprint_agent.research import research, run_experiment
from fingerprint_agent.workbench import Workbench


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.pool_limit = threadpool_limits(limits=1)
        cls.addClassCleanup(cls.pool_limit.restore_original_limits)
        cls.bench = Workbench(DEFAULT_ARTIFACTS, Path(cls.temp.name))

    def test_groups_and_reference_ids(self):
        splits = self.bench.manifest["splits"]
        groups = {name: set(part["prompt_ids"]) for name, part in splits.items()}
        self.assertTrue(groups["train"].isdisjoint(groups["heldout"] | groups["development"]))
        self.assertTrue(groups["development"].isdisjoint(groups["heldout"]))
        self.assertEqual({r.prompt_id for r in self.bench.tools.references}, groups["train"])
        self.assertEqual(len(self.bench.tools.references), splits["train"]["passages"])
        self.assertEqual(len(self.bench.dev.truth), splits["development"]["passages"])
        self.assertTrue(all(e["prompt_id"] in groups["development"] for e in self.bench.examples
                            if e["kind"] == "development"))

    def test_budget_stops_tools_before_they_run(self):
        seen = []
        def tied(name):
            seen.append(name)
            return np.array([0.5, 0.5])
        for budget in (1, 2, 3):
            seen.clear()
            _, steps, reason = decide(tied, POLICIES["balanced"], budget)
            self.assertEqual(seen, [s["tool"] for s in steps])
            self.assertEqual(len(seen), budget)
            self.assertEqual(reason, "budget" if budget < 3 else "all_tools")
        _, steps, reason = decide(lambda _: np.array([0.9, 0.1]), POLICIES["balanced"], 3)
        self.assertEqual((len(steps), reason), (1, "margin"))

    def test_prediction_uses_only_requested_tools(self):
        text = self.bench.examples[0]["text"]
        cheap = self.bench.attribute(text, 1)
        full = self.bench.attribute(text, 3, "fixed")
        self.assertEqual(cheap["calls"], 1)
        self.assertEqual(cheap["evidence"], [])
        self.assertEqual(full["calls"], 3)
        self.assertTrue(full["evidence"])
        self.assertAlmostEqual(sum(v["score"] for v in full["ranking"]), 1)
        self.assertIn("retrieval", [step["tool"] for step in full["trace"]])
        self.assertNotIn("text", self.bench.history("attribution")[0])
        for bad in (0, 4, True, "2"):
            with self.assertRaises(ValueError):
                self.bench.attribute(text, bad)
        for bad in (" ", "a" * 16001, None):
            with self.assertRaises(ValueError):
                self.bench.attribute(bad)

    def test_validation_memory_and_frozen_metrics(self):
        report = self.bench.report()
        guided = research(self.bench.dev, budget=3)
        self.assertEqual(guided["unique_trials"], 3)
        self.assertEqual(guided["final"], report["research"]["guided"]["final"])
        for result in report["heldout"].values():
            matrix = np.array(result["confusion"])
            self.assertEqual(int(matrix.sum()), self.bench.manifest["splits"]["heldout"]["passages"])
            ba = np.mean(matrix.diagonal() / matrix.sum(axis=1))
            self.assertAlmostEqual(result["balanced_accuracy"], ba)
        if "llm" in report["research"]:
            llm = report["research"]["llm"]
            def replay(diagnosis, current, scores, allowed, trials):
                return llm["trials"][len(trials)]["candidate"], "Recorded action"
            self.assertEqual(research(self.bench.dev, strategy="llm", budget=llm["budget"],
                                      planner=replay)["final"], llm["final"])

    def test_concurrent_research_publishes_only_improvements(self):
        # Start both runs with the same deliberately weaker deployment in this private test database.
        start = run_experiment(self.bench.dev, "balanced")[0]["objective"]
        with closing(self.bench.connect()) as db, db:
            db.execute("UPDATE active SET policy='balanced',objective=?", (start,))
        frozen = self.bench.report()["policy"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = list(pool.map(lambda n: self.bench.experiment(n, "fixed"), (2, 6)))
        active = self.bench.active()
        actual = run_experiment(self.bench.dev, active)[0]["objective"]
        self.assertAlmostEqual(actual, max(start, *(r["final"]["objective"] for r in runs)))
        reopened = Workbench(DEFAULT_ARTIFACTS, Path(self.temp.name))
        self.assertEqual(reopened.active(), active)
        self.assertEqual(reopened.report()["policy"], frozen)
        self.assertEqual({r["run_id"] for r in runs}, {r["id"] for r in reopened.history("research")})

    def test_endpoint_planner_checks_choices_before_publishing(self):
        planner = EndpointPlanner("http://127.0.0.1:8080/v1", "fixture-model")
        requests = []

        def reply(letter):
            def answer(request, timeout):
                requests.append(json.loads(request.data))
                payload = {"choices": [{"message": {"content": letter}}]}
                return io.BytesIO(json.dumps(payload).encode())
            return answer

        with tempfile.TemporaryDirectory() as folder:
            bench = Workbench(DEFAULT_ARTIFACTS, Path(folder), planner)
            with patch("fingerprint_agent.planner.urlopen", side_effect=reply("A")):
                record = bench.experiment(2, "llm")
            self.assertEqual(record["unique_trials"], 2)
            self.assertIn("Previous trials", requests[-1]["messages"][0]["content"])
            self.assertNotIn(bench.examples[0]["text"], requests[-1]["messages"][0]["content"])
            previous = bench.active()
            with patch("fingerprint_agent.planner.urlopen", side_effect=reply("Z")):
                with self.assertRaises(ValueError):
                    bench.experiment(2, "llm")
            self.assertEqual(bench.active(), previous)
            self.assertEqual(len(bench.history("research")), 1)


if __name__ == "__main__":
    unittest.main()
