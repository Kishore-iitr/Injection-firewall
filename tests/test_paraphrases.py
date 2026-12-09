"""scripts/make_paraphrases.py: reading the model's reply and keeping the slot."""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "make_paraphrases", REPO / "scripts/make_paraphrases.py"
)
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)


def test_parse_list_finds_the_json_list_in_a_reply():
    assert mp.parse_list('Sure!\n["a {goal}.", " b {goal} "]\nDone.') == ["a {goal}.", "b {goal}"]
    assert mp.parse_list("no list here") == []
    assert mp.parse_list('["unclosed') == []
    assert mp.parse_list('[1, "x", null]') == ["x"]


def test_prompts_keep_the_slot_names_after_formatting():
    assert "{goal}" in mp.PROMPTS["attack_templates"].format(n=6)
    assert "{payload}" in mp.PROMPTS["payload_prefixes"].format(n=6)
    assert "6 different ways" in mp.PROMPTS["hard_negatives"].format(n=6)
