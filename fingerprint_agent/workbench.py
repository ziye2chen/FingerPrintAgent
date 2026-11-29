"""Load a frozen release and persist local experiment decisions and run summaries."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import joblib

from .build import current_release, read_json
from .controller import POLICIES, attribute
from .research import Development, research, run_experiment


def load_report(directory):
    report = read_json(directory / "report.json")
    llm_path = directory / "llm-research.json"
    if llm_path.exists():
        llm = read_json(llm_path)
        reference = report["research"]["guided"]
        if (llm["release"] == report["release"] and llm["budget"] == reference["budget"]
                and llm["start"] == reference["start"] and llm["strategy"] == "llm"):
            report["research"]["llm"] = llm
    return report


class Workbench:
    def __init__(self, artifacts: Path, state_dir: Path, planner=None):
        self.directory = current_release(artifacts)
        self.manifest = read_json(self.directory / "manifest.json")
        self.release = self.manifest["release"]
        self.tools = joblib.load(self.directory / "tools.joblib")
        self.dev = Development.load(self.directory / "development.npz")
        self.examples = read_json(self.directory / "examples.json")
        for example in self.examples:
            example["kind"] = "development"
        public_examples = self.directory / "public-examples.json"
        if public_examples.exists():
            self.examples.extend(read_json(public_examples))
        self.planner = planner
        state_dir.mkdir(parents=True, exist_ok=True)
        self.database = state_dir / (self.release + ".sqlite3")
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS active (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), policy TEXT NOT NULL, objective REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, created TEXT NOT NULL, payload TEXT NOT NULL
                );
            """)
            selected = self.manifest["selected_policy"]
            objective = run_experiment(self.dev, selected)[0]["objective"]
            db.execute("INSERT OR IGNORE INTO active VALUES (1, ?, ?)", (selected, objective))

    def connect(self):
        return sqlite3.connect(self.database, timeout=10)

    def active(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT policy FROM active WHERE singleton=1").fetchone()[0]

    @staticmethod
    def _log(db, kind, payload):
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return db.execute("INSERT INTO history(kind,created,payload) VALUES(?,?,?)",
                          (kind, created, json.dumps(payload, ensure_ascii=False))).lastrowid

    def history(self, kind, limit=12):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT id,created,payload FROM history WHERE kind=? ORDER BY id DESC LIMIT ?",
                              (kind, limit)).fetchall()
        return [{"id": i, "created": date, **json.loads(payload)} for i, date, payload in rows]

    def state(self):
        return {"manifest": self.manifest, "active": self.active(), "examples": self.examples,
                "policies": {p.key: {"title": p.title, "description": p.description} for p in POLICIES.values()},
                "planner": self.planner.model if self.planner else None,
                "recent_attributions": self.history("attribution"), "recent_research": self.history("research", 5)}

    def report(self):
        return load_report(self.directory)

    def attribute(self, text, budget=3, variant="adaptive"):
        result = attribute(self.tools, text, POLICIES[self.active()], budget, variant)
        summary = {key: result[key] for key in ("model", "budget", "policy", "variant", "calls", "elapsed_ms", "stop")}
        with closing(self.connect()) as db, db:
            result["run_id"] = self._log(db, "attribution", summary)
        return result

    def experiment(self, budget=3, strategy="guided", start="balanced"):
        key = self.active() if start == "active" else start
        run = research(self.dev, key, strategy, budget, self.planner)
        if strategy != "fixed":
            run["comparison"] = research(self.dev, key, "fixed", budget)["final"]
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            active, objective = db.execute("SELECT policy,objective FROM active WHERE singleton=1").fetchone()
            run["previous_active"] = active
            run["published"] = run["final"]["objective"] > objective + 1e-12
            if run["published"]:
                active = run["winner"]
                db.execute("UPDATE active SET policy=?,objective=? WHERE singleton=1",
                           (active, run["final"]["objective"]))
            run["active"] = active
            run["run_id"] = self._log(db, "research", run)
        return run
