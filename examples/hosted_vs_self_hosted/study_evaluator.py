"""Grade the requested order field using the split's independent answer key."""
import json
import sys
from pathlib import Path

attempt = json.load(sys.stdin)
answers = json.loads(Path(__file__).with_name("answers.json").read_text())
success = str(attempt.get("output_text", "")).strip().casefold() == answers[attempt["task_id"]].casefold()
json.dump({"success": success, "score": float(success)}, sys.stdout)
