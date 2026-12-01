"""Private SQLite verification history and authenticated read API for staging teams."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3

from .freeze import verify_freeze


def connect(path):
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS runs (
        tenant TEXT NOT NULL, result_digest TEXT NOT NULL, freeze_digest TEXT NOT NULL,
        observed_at TEXT NOT NULL, verdict TEXT NOT NULL, PRIMARY KEY (tenant, result_digest)
    )""")
    return db


def record(db, tenant, result, workspace):
    data = result.read_bytes()
    payload = json.loads(data)
    verdict = payload["decision"]["status"]
    if verdict not in {"verified", "inconclusive", "regression", "invalid"}:
        raise ValueError("unknown verdict")
    evidence = verify_freeze(workspace)
    registration = payload.get("preregistration") or {}
    if (
        evidence["status"] != "intact"
        or registration.get("status") != "intact"
        or evidence["record_sha256"] != registration.get("record_sha256")
    ):
        raise ValueError("result and intact freeze must match")
    digest = hashlib.sha256(data).hexdigest()
    with db:
        db.execute(
            "INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?)",
            (
                tenant,
                digest,
                evidence["record_sha256"],
                datetime.now(timezone.utc).isoformat(),
                verdict,
            ),
        )
    return digest


def handler(db_path, tenants):
    class History(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or self.headers.get("Origin"):
                self.send_error(403)
                return
            tenant = tenants.get(hashlib.sha256(auth[7:].encode()).digest())
            if tenant is None:
                self.send_error(401)
                return
            if self.path not in ("/runs", "/alerts"):
                self.send_error(404)
                return
            sql = "SELECT observed_at, result_digest, freeze_digest, verdict FROM runs WHERE tenant=?"
            if self.path == "/alerts":
                sql += " AND verdict IN ('regression','invalid')"
            with closing(connect(db_path)) as db:
                rows = db.execute(
                    sql + " ORDER BY observed_at DESC, result_digest LIMIT 100",
                    (tenant,),
                )
                body = json.dumps(
                    {"tenant": tenant, "records": [dict(row) for row in rows]}
                ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return History


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    subs = parser.add_subparsers(dest="action", required=True)
    ingest = subs.add_parser("record")
    ingest.add_argument("--tenant", required=True)
    ingest.add_argument("--result", type=Path, required=True)
    ingest.add_argument("--workspace", type=Path, required=True)
    serve = subs.add_parser("serve")
    serve.add_argument(
        "--config",
        type=Path,
        required=True,
        help="ingress JSON with tenant names and token_env keys",
    )
    serve.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    os.umask(0o077)
    args.db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(connect(args.db)) as db:
        if args.action == "record":
            print(record(db, args.tenant, args.result, args.workspace))
            return
    tokens = {}
    for tenant in json.loads(args.config.read_text())["tenants"]:
        value = os.environ[tenant["token_env"]]
        digest = hashlib.sha256(value.encode()).digest()
        if len(value) < 32 or digest in tokens:
            parser.error("configure a distinct strong token for each tenant")
        tokens[digest] = tenant["name"]
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler(args.db, tokens)
    ) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
