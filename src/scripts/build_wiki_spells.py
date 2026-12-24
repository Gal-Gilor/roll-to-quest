"""Build the fabled-campaigns Wiki spells dataset from the SRD spell descriptions.

Parses `spell_list.md` and writes the records sorted by name as a JSON list, ready to
copy over fabled-campaigns' `data/spells.json`. No model calls.

Example Usage:
    python -m src.scripts.build_wiki_spells
    python -m src.scripts.build_wiki_spells --output ../fabled-campaigns/data/spells.json
"""

import argparse
import json
from pathlib import Path

from src.wiki.spells import parse_spells

ROOT = Path(__file__).parents[2]


def main(source: Path, output: Path) -> None:
    spells = parse_spells(source.read_text(encoding="utf-8"))
    records = [spell.model_dump() for spell in spells]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {len(records)} spells to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the Wiki spells dataset from the SRD spell descriptions."
    )
    parser.add_argument("--source", type=Path, default=ROOT / "spell_list.md")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "wiki" / "spells.json")
    args = parser.parse_args()
    main(args.source, args.output)
