import re
from collections import Counter
from pathlib import Path

import pytest

from src.wiki.spells import parse_spell
from src.wiki.spells import parse_spells

ROOT = Path(__file__).parents[2]
SPELLS = parse_spells((ROOT / "spell_list.md").read_text(encoding="utf-8"))
BY_SLUG = {spell.slug: spell for spell in SPELLS}

# Keys of `Spell` in fabled-campaigns types/wiki.ts.
WIKI_SPELL_KEYS = {
    "slug", "name", "level", "school", "classes", "castingTime", "ritual", "range",
    "components", "material", "duration", "concentration", "body",
}  # fmt: skip


def class_list_rows():
    """Yield (class, level, spell, school, flags) from the class chapters' spell tables."""
    class_name = level = None
    for line in (ROOT / "srd_extraction.md").read_text(encoding="utf-8").splitlines():
        if match := re.match(r"### (\w+) Spell List$", line):
            class_name, level = match[1], None
        elif line.startswith("#"):
            class_name = None
        elif class_name and (match := re.match(r"\*\*.*Level (\d)", line)):
            level = int(match[1])
        elif class_name and line.startswith("|"):
            name, school, special = [cell.strip() for cell in line.strip("|").split("|")]
            if name != "Spell" and not name.startswith((":", "-")):
                yield class_name, level, name, school, set(re.findall("[CRM]", special))


def test_every_spell_is_parsed():
    assert len(SPELLS) == len(BY_SLUG) == 339


def test_records_have_the_wiki_keys():
    for spell in SPELLS:
        assert set(spell.model_dump()) == WIKI_SPELL_KEYS


@pytest.mark.parametrize(
    ("name", "slug"),
    [
        ("Acid Arrow", "acid-arrow"),
        ("Antipathy/Sympathy", "antipathy-sympathy"),
        ("Hunter's Mark", "hunter-s-mark"),
    ],
)
def test_slugs(name, slug):
    assert BY_SLUG[slug].name == name


# Where the class lists and the spell descriptions disagree in the source. The records
# follow the descriptions.
KNOWN_FIELD_CONFLICTS = {
    ("Flaming Sphere", "Druid"), ("Flaming Sphere", "Sorcerer"),
    ("Flaming Sphere", "Wizard"),
    ("Poison Spray", "Warlock"),
}  # fmt: skip
KNOWN_MISSING_FROM_LISTS = {
    ("Animate Objects", "Bard"),  # listed as 'Animate Object'
    ("Mind Spike", "Sorcerer"),
    ("Phantasmal Force", "Bard"),
    ("Phantasmal Force", "Sorcerer"),
    ("Phantasmal Force", "Wizard"),
}


def test_matches_the_class_spell_lists():
    by_name = {spell.name: spell for spell in SPELLS}
    listed, conflicts = set(), set()
    for class_name, level, name, school, flags in class_list_rows():
        listed.add((name, class_name))
        if spell := by_name.get(name):
            found = (spell.level, spell.school, spell.concentration, spell.ritual)
            if found != (level, school, "C" in flags, "R" in flags):
                conflicts.add((name, class_name))
    described = {(spell.name, class_name) for spell in SPELLS for class_name in spell.classes}

    assert conflicts == KNOWN_FIELD_CONFLICTS
    assert described - listed == KNOWN_MISSING_FROM_LISTS
    assert listed - described == {("Animate Object", "Bard")}


def test_stat_blocks_start_at_h2_and_keep_line_breaks():
    body = BY_SLUG["giant-insect"].body
    assert "\n## Giant Insect\n" in body
    assert "\n### Actions\n" in body
    assert "**AC** 11 + the spell's level  \n**HP**" in body


def test_unexpected_layout_is_rejected():
    with pytest.raises(ValueError, match="unexpected spell layout"):
        parse_spell("Broken", "Level 2 Evocation (Wizard)\n\nNo fields.")


def test_counts_match_the_srd():
    levels = Counter(spell.level for spell in SPELLS)
    assert [levels[n] for n in range(10)] == [27, 57, 57, 42, 34, 38, 31, 20, 17, 16]
    assert sum(spell.ritual for spell in SPELLS) == 29
    assert sum(spell.concentration for spell in SPELLS) == 133


def test_magic_weapon_matches_the_srd_pdf():
    spell = BY_SLUG["magic-weapon"]
    assert (spell.components, spell.material) == (["V", "S"], None)
    assert (spell.duration, spell.concentration) == ("1 hour", False)


def test_telekinesis_stops_where_the_srd_stops():
    assert BY_SLUG["telekinesis"].body.endswith("such as manipulating a simple tool.")


@pytest.mark.parametrize(
    ("slug", "text"),
    [
        ("find-steed", "**AC** 10 + 1 per spell level  \n**HP** 5 + 10 per spell level"),
        ("find-steed", "\n### Bonus Actions\n"),
        ("animate-objects", "**AC** 15  \n**HP** 10 (Medium or smaller)"),
        ("animate-objects", "\n### Actions\n"),
        ("alter-self", "\n***Aquatic Adaptation.*** You sprout gills"),
        ("alarm", "\n- **Audible Alarm.** "),
        ("enlarge-reduce", "one category—from Medium to Large"),
    ],
)
def test_corrected_text(slug, text):
    assert text in BY_SLUG[slug].body


def test_no_body_has_deep_headings_or_split_sentences():
    for spell in SPELLS:
        assert not re.search(r"^####|\n\n[a-z]", spell.body, re.MULTILINE), spell.name
