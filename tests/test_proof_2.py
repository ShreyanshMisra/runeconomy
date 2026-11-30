from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Proof2AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = _load("proof_2_agent", ROOT / "examples" / "proof_2" / "agent.py")

    def test_question_parser_supports_both_families(self) -> None:
        self.assertEqual(
            self.agent._search_phrase(
                "Which Python function or class encloses the exact string literal 'alpha beta gamma'?"
            ),
            "alpha beta gamma",
        )
        self.assertEqual(
            self.agent._search_phrase(
                'Which Python function or class encloses the exact call expression "client.capture(payload)"?'
            ),
            "client.capture(payload)",
        )

    def test_backend_profiles_change_identity_not_source_revision(self) -> None:
        baseline = self.agent._identity_attributes("baseline")
        candidate = self.agent._identity_attributes("candidate")
        self.assertNotEqual(baseline["llm.model_name"], candidate["llm.model_name"])
        self.assertEqual(
            baseline["llm.model_revision"], candidate["llm.model_revision"]
        )
        self.assertEqual(
            baseline["runeconomy.chat_template_digest"],
            candidate["runeconomy.chat_template_digest"],
        )

    def test_plan_schema_constrains_the_supplied_query(self) -> None:
        schema = self.agent._plan_schema("client.capture(payload)")
        self.assertEqual(
            schema["properties"]["query"]["enum"], ["client.capture(payload)"]
        )
        self.assertNotIn("enum", self.agent._PLAN_SCHEMA["properties"]["query"])

    def test_plan_validation_ignores_quote_style_and_surrounding_prose(self) -> None:
        question = (
            "Which Python function or class encloses the exact call expression "
            "\"client.capture({'value': 1})\"?"
        )
        output = json.dumps(
            {"query": 'Search for: client.capture({"value": 1}) in the repository.'}
        )
        self.assertEqual(
            self.agent._plan_query(output, question), "client.capture({'value': 1})"
        )
        expanded = json.dumps(
            {"query": 'Search for client.capture({"value": number 1}) exactly.'}
        )
        self.assertEqual(
            self.agent._plan_query(expanded, question),
            "client.capture({'value': 1})",
        )

    def test_search_returns_only_bounded_ast_owner_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "module.py"
            source.write_text(
                "def selected_owner():\n    return 'unique proof phrase'\n",
                encoding="utf-8",
            )
            evidence = self.agent._search_candidate_paths(
                root, ["module.py"], "unique proof phrase"
            )
            self.assertEqual(
                evidence,
                "PATH: module.py\nMATCH_LINE: 2\nENCLOSING_IDENTIFIER: selected_owner",
            )


class Proof2WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.builder = _load(
            "proof_2_builder", ROOT / "scripts" / "build_proof_2_workload.py"
        )

    def test_builder_creates_disjoint_stratified_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "proof-2"
            record = self.builder.build(output)
            self.assertEqual(record["status"], "draft_heldout_not_frozen")
            self.assertEqual(record["splits"]["pilot"]["task_count"], 5)
            self.assertEqual(record["splits"]["calibration"]["task_count"], 40)
            self.assertEqual(record["splits"]["draft_heldout_pool"]["task_count"], 240)
            self.assertEqual(
                record["splits"]["draft_heldout_pool"]["family_counts"],
                {"call_expression": 120, "string_literal": 120},
            )
            task_ids: list[set[str]] = []
            for name in ("pilot", "calibration", "draft-heldout"):
                payload = json.loads(
                    (output / f"{name}-tasks.json").read_text(encoding="utf-8")
                )
                ids = {task["task_id"] for task in payload["tasks"]}
                families = {task["family"] for task in payload["tasks"]}
                self.assertTrue(
                    all(
                        len(task["answer_choices"]) == 4
                        and len(set(task["answer_choices"])) == 4
                        for task in payload["tasks"]
                    )
                )
                self.assertEqual(families, {"call_expression", "string_literal"})
                task_ids.append(ids)
            self.assertFalse(task_ids[0] & task_ids[1])
            self.assertFalse(task_ids[0] & task_ids[2])
            self.assertFalse(task_ids[1] & task_ids[2])

    def test_candidates_have_one_search_match_and_simple_owner(self) -> None:
        files = self.builder._source_files()
        sources = {
            path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
            for path in files
        }
        candidates = self.builder._collect_candidates(files)
        self.assertGreater(len(candidates), 285)
        for candidate in candidates:
            self.assertLessEqual(len(candidate.answer), 24)
            self.assertFalse(candidate.answer.startswith("_"))
            self.assertLessEqual(len(candidate.query), 64)
            self.assertEqual(
                sum(source.count(candidate.query) for source in sources.values()), 1
            )

    def test_generated_evaluator_accepts_only_exact_answer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "proof-2"
            self.builder.build(output)
            tasks = json.loads(
                (output / "pilot-tasks.json").read_text(encoding="utf-8")
            )["tasks"]
            evaluator = output / "pilot-evaluator.py"
            answers_source = evaluator.read_text(encoding="utf-8")
            namespace: dict[str, object] = {}
            prefix = answers_source.split("\n\nrequest =", 1)[0]
            exec(prefix, namespace)
            answers = namespace["ANSWERS"]
            assert isinstance(answers, dict)
            task_id = tasks[0]["task_id"]
            self.assertIn(answers[task_id], tasks[0]["answer_choices"])
            completed = subprocess.run(
                [sys.executable, str(evaluator)],
                input=json.dumps({"task_id": task_id, "output_text": answers[task_id]}),
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertTrue(json.loads(completed.stdout)["success"])


class SnapshotPreflightTests(unittest.TestCase):
    def test_worktree_edits_cannot_change_the_packaged_query(self) -> None:
        from runeconomy.repository_snapshot import build_snapshot, verify_snapshot

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = root / "checkout"
            repository.mkdir()
            for part in ("src/runeconomy", "scripts", "deploy", "examples"):
                folder = repository / part
                folder.mkdir(parents=True)
                (folder / "example.py").write_text("# fixture\n")
            source = repository / "deploy" / "example.py"
            original = "def first(processes):\n    return processes.values()\n"
            duplicate = original + "def second(processes):\n    return processes.values()\n"
            source.write_text(original)
            subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
            subprocess.run(["git", "add", "."], cwd=repository, check=True)
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                            "commit", "-qm", "workload"], cwd=repository, check=True)
            source.write_text(duplicate)
            snapshot = root / "repo"
            digest = build_snapshot(repository, "HEAD", snapshot)
            task = {"task_id": "shared", "family": "call_expression",
                    "question": "Which function encloses the exact call expression 'processes.values()'?",
                    "candidate_paths": ["deploy/example.py"], "snapshot_sha256": digest}
            self.assertEqual(verify_snapshot(snapshot, [task]), digest)
            self.assertEqual((snapshot / "deploy/example.py").read_text(), original)
            (snapshot / "deploy/example.py").write_text(duplicate)
            with self.assertRaisesRegex(ValueError, "file digest mismatch"):
                verify_snapshot(snapshot, [task])
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                            "commit", "-qam", "drift"], cwd=repository, check=True)
            broken = root / "drift"
            task["snapshot_sha256"] = build_snapshot(repository, "HEAD", broken)
            with self.assertRaisesRegex(ValueError, "expected one repository match, found 2"):
                verify_snapshot(broken, [task])


class Proof2ModalTests(unittest.TestCase):
    def test_runner_pins_intervention_and_separates_calibration_from_heldout(
        self,
    ) -> None:
        source = (ROOT / "deploy" / "modal_proof_2.py").read_text(encoding="utf-8")
        self.assertIn('GPU = "L40S:2"', source)
        self.assertIn('"candidate": "fp8_per_tensor"', source)
        self.assertIn('"baseline": None', source)
        self.assertIn("Selected CutlassFP8ScaledMMLinearKernel", source)
        self.assertIn("quantization used an undeclared fallback", source)
        self.assertIn("expected_task_count not in {5, 40}", source)
        self.assertIn("def heldout(", source)
        self.assertIn("FROZEN_HELDOUT_TASKS_SHA256", source)
        self.assertIn("FROZEN_HELDOUT_EVALUATOR_SHA256", source)
        self.assertIn("skip_if_exists=True", source)
        self.assertIn('optimization_target="engine_change_latency"', source)


if __name__ == "__main__":
    unittest.main()
