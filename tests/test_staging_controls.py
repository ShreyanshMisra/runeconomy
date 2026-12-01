import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from runeconomy.staging_history import connect, handler, record
from runeconomy.staging_policy import change, read_decision


class StagingControlTests(unittest.TestCase):
    def test_evidence_admission_and_rollback(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            result = root / "result.json"
            data = {
                "preregistration": {"status": "intact", "record_sha256": "freeze"},
                "decision": {
                    "status": "verified",
                    "checks": [{"required": True, "passed": True}],
                },
            }
            result.write_text(json.dumps(data))
            actual = hashlib.sha256(result.read_bytes()).hexdigest()
            state = {
                "status": "intact",
                "record_sha256": "freeze",
                "design_completeness": "complete",
            }
            with patch("runeconomy.staging_policy.verify_freeze", return_value=state):
                self.assertEqual(
                    read_decision(result, root, actual), (actual, "freeze")
                )
                with self.assertRaises(ValueError):
                    read_decision(result, root, "other")
                data["decision"]["checks"][0]["passed"] = False
                result.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    read_decision(
                        result, root, hashlib.sha256(result.read_bytes()).hexdigest()
                    )
            with self.assertRaises(ValueError):
                change(root, "alpha", 501, 300, "too large", {"result": actual})
            live = change(
                root, "alpha", 500, 300, "reviewed deployment", {"result": actual}
            )
            reverted = change(root, "alpha", 0, 0, "latency")
            self.assertEqual(reverted["previous_epoch"], live["policy"]["epoch"])
            self.assertEqual(
                json.loads((root / "policy.json").read_text())[
                    "candidate_basis_points"
                ],
                0,
            )
            with self.assertRaises(ValueError):
                change(root, "other", 0, 0, "wrong directory")

    def test_history_is_idempotent_and_tenant_scoped(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            result = root / "result.json"
            result.write_text(
                json.dumps(
                    {
                        "preregistration": {"status": "intact", "record_sha256": "x"},
                        "decision": {"status": "regression"},
                        "secret": "private-marker",
                    }
                )
            )
            path = root / "history.db"
            db = connect(path)
            try:
                with patch(
                    "runeconomy.staging_history.verify_freeze",
                    return_value={"status": "intact", "record_sha256": "x"},
                ):
                    for _ in range(2):
                        record(db, "first", result, root)
                self.assertEqual(
                    db.execute("SELECT count(*) FROM runs").fetchone()[0], 1
                )
            finally:
                db.close()
            tokens = {
                hashlib.sha256(t.encode()).digest(): t for t in ("first", "second")
            }
            with ThreadingHTTPServer(("127.0.0.1", 0), handler(path, tokens)) as srv:
                thread = threading.Thread(target=srv.serve_forever)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{srv.server_port}/alerts"
                    for tenant, count in [("first", 1), ("second", 0)]:
                        req = urllib.request.Request(
                            url, headers={"Authorization": "Bearer " + tenant}
                        )
                        with urllib.request.urlopen(req) as resp:
                            body = resp.read()
                        self.assertNotIn(b"private-marker", body)
                        self.assertEqual(len(json.loads(body)["records"]), count)
                    with self.assertRaises(urllib.error.HTTPError):
                        urllib.request.urlopen(url)
                finally:
                    srv.shutdown()
                    thread.join()
