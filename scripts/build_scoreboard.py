"""Build verification cards and the scoreboard page from published decision records.

    uv run python scripts/build_scoreboard.py

Writes the public scoreboard, aggregate cards and shareable images.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from runeconomy.scoreboard import build_cards, render_card_svg, render_markdown

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "docs" / "proof-records"
REPOSITORY = "https://github.com/ShreyanshMisra/runeconomy"


def main() -> None:
    paths = sorted(RECORDS.glob("*.json"))
    cards = build_cards(paths, ROOT)
    output = ROOT / "docs" / "scoreboard"
    output.mkdir(exist_ok=True)
    (output / "cards.json").write_text(json.dumps(cards, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (ROOT / "docs" / "scoreboard.md").write_text(render_markdown(cards, REPOSITORY), encoding="utf-8")
    images = ROOT / "site/assets/cards"
    images.mkdir(exist_ok=True)
    for card in cards:
        svg = images / f"{card['id']}.svg"
        svg.write_text(render_card_svg(card), encoding="utf-8")
        subprocess.run(["rsvg-convert", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)
    print(f"wrote {len(cards)} cards")


if __name__ == "__main__":
    main()
