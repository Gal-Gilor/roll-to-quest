"""Parse the SRD Spell Descriptions markdown (`spell_list.md`) into WikiSpell records.

Every spell has the same shape, so no model is needed:
    ### Acid Arrow
    Level 2 Evocation (Wizard)     | Evocation Cantrip (Sorcerer, Wizard)
    **Casting Time:** / **Range:** / **Components:** / **Duration:**
    description, sometimes ending in a stat block
"""

import re

from src.wiki.models import WikiSpell

_SPELL_HEADING = re.compile(r"^### (.+)$", re.MULTILINE)
_SPELL = re.compile(
    r"\s*(?:Level (?P<level>[1-9]) (?P<school>\w+)|(?P<cantrip>\w+) Cantrip)"
    r" \((?P<classes>[^)]+)\)\n\n"
    r"\*\*Casting Time:\*\* (?P<casting_time>.+)\n"
    r"\*\*Range:\*\* (?P<range>.+)\n"
    r"\*\*Components:\*\* (?P<components>[VSM](?:, [VSM])*)(?: \((?P<material>.+)\))?\n"
    r"\*\*Duration:\*\* (?P<duration>.+)\n\n"
    r"(?P<body>(?s:.+))"
)
_BODY_HEADING = re.compile(r"^(#+) ", re.MULTILINE)
_STAT_LINE_BREAK = re.compile(r"^(\*\*[^*\n]+\*\* .+)\n(?=\*\*)", re.MULTILINE)


def _normalize_body(body: str) -> str:
    """Start headings at H2, and keep consecutive stat lines on their own lines."""
    levels = [len(hashes) for hashes in _BODY_HEADING.findall(body)]
    if levels:
        shift = min(levels) - 2
        body = _BODY_HEADING.sub(lambda m: "#" * (len(m[1]) - shift) + " ", body)
    # Two trailing spaces are a markdown line break.
    return _STAT_LINE_BREAK.sub(r"\1  \n", body).strip()


def parse_spell(name: str, text: str) -> WikiSpell:
    match = _SPELL.fullmatch(text)
    if not match:
        raise ValueError(f"unexpected spell layout: {name!r}")
    return WikiSpell(
        name=name,
        level=int(match["level"] or 0),
        school=match["school"] or match["cantrip"],
        classes=match["classes"].split(", "),
        casting_time=match["casting_time"],
        range=match["range"],
        components=match["components"].split(", "),
        material=match["material"],
        duration=match["duration"],
        body=_normalize_body(match["body"]),
    )


def parse_spells(markdown: str) -> list[WikiSpell]:
    """Return every spell sorted by name. Raises if two spells share a slug."""
    _, *parts = _SPELL_HEADING.split(markdown)
    spells = [parse_spell(n.strip(), text) for n, text in zip(parts[::2], parts[1::2])]
    spells.sort(key=lambda spell: spell.name)
    slugs = [spell.slug for spell in spells]
    if len(set(slugs)) != len(slugs):
        raise ValueError("two spells share a slug")
    return spells
