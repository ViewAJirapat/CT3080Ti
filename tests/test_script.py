from pathlib import Path

import pytest
from pydantic import ValidationError

from cartoon3080 import script, storywriter, workflows

SAMPLE = Path(__file__).parent.parent / "scripts" / "cat_sword_demon.yaml"


def test_sample_loads_and_round_trips():
    s = script.load(SAMPLE)
    assert s.title == "The Cat and the Sword" and len(s.shots) == 7
    again = script.load(script.dump(s))
    assert again == s


def test_frames_are_8k_plus_1():
    for sec in (1, 3.9, 4, 6.5, 10):
        f = script.Shot(id="a", image="x", motion="y", seconds=sec).frames
        assert (f - 1) % 8 == 0 and f >= 9


def test_unknown_character_rejected():
    with pytest.raises(ValidationError, match="unknown character"):
        script.Script(title="t", shots=[script.Shot(id="1", characters=["bob"], image="x", motion="y")])


def test_duplicate_shot_ids_rejected():
    with pytest.raises(ValidationError, match="used twice"):
        script.Script(title="t", shots=[script.Shot(id="1", image="x", motion="y")] * 2)


def test_normalize_fixes_llm_slips():
    data = {"title": "T", "logline": "", "characters": [{"id": "Big Cat", "name": "c", "look": "cat"}],
            "shots": [{"id": "1", "characters": ["big_cat", "ghost"], "image": "a", "motion": "b", "sound": ""},
                      {"id": "1", "characters": [], "image": "a", "motion": "b", "sound": ""}],
            "music": {"prompt": "p", "bpm": 999, "key": "C major"}}
    s = storywriter.normalize(data)
    assert s.characters[0].id == "big_cat"
    assert s.shots[0].characters == ["big_cat"]
    assert [x.id for x in s.shots] == ["1", "2"]
    assert s.music.bpm == 220


def test_sdxl_size_matches_aspect():
    assert workflows.sdxl_size(768, 512) == (1216, 832)
    assert workflows.sdxl_size(512, 768) == (832, 1216)


def test_still_adds_ipadapter_only_with_ref():
    wf, out = workflows.still("p", "n", 1024, 1024, 1, "x")
    assert "44" not in wf and wf[out]["class_type"] == "SaveImage"
    wf, _ = workflows.still("p", "n", 1024, 1024, 1, "x", ref_image="r.png", ref_weight=0.3)
    assert wf["5"]["inputs"]["model"] == ["44", 0] and wf["44"]["inputs"]["weight"] == 0.3


def test_shot_seed_optional_and_not_dumped_when_empty():
    s = script.load(SAMPLE)
    assert s.shots[0].seed is None and "seed: null" not in script.dump(s)
    s.shots[0].seed = 7
    assert script.load(script.dump(s)).shots[0].seed == 7
