"""Runs the clip step against a fake ComfyUI: which model is used, and what gets reused."""
from cartoon3080 import pipeline, script


class FakeComfy:
    url = "fake"

    def __init__(self):
        self.runs, self.freed = [], 0

    def upload(self, path, name):
        return name

    def free(self):
        self.freed += 1

    def run(self, wf, should_cancel=None):
        self.runs.append({n["class_type"] for n in wf.values()})
        return {k: {"gifs": [{"filename": "x.mp4"}]} for k in wf}

    def download(self, info, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")
        return dest


def clip(tmp_path, comfy, engine):
    s = script.Script(title="t", shots=[script.Shot(id="1", image="x", motion="y")])
    s.settings.engine = engine
    r = pipeline.Renderer(s, tmp_path, comfy)
    r._clip(0, s.shots[0], tmp_path / "kf.png", "kfhash")
    return r


def test_engine_picks_the_model_and_caches_per_engine(tmp_path):
    comfy = FakeComfy()
    clip(tmp_path, comfy, "ltx")
    assert "LTXVImgToVideo" in comfy.runs[-1] and comfy.freed == 0
    clip(tmp_path, comfy, "ltx")
    assert len(comfy.runs) == 1                      # reused
    clip(tmp_path, comfy, "h3")
    assert "MiniMaxH3ImageToVideo" in comfy.runs[-1] and comfy.freed == 1
    r = clip(tmp_path, comfy, "h3")
    assert len(comfy.runs) == 2 and comfy.freed == 1  # reused: nothing loaded, nothing freed
    assert r.size == (1152, 768)


def test_ltx_clips_from_before_the_engine_setting_are_still_reused(tmp_path):
    comfy = FakeComfy()
    h = pipeline._hash(["clip", pipeline.W.LTXV, "kfhash", "y", 3580, 768, 512, 97])   # the pre-H3 cache key
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / "1.mp4").write_bytes(b"old")
    (tmp_path / "state.json").write_text('{"clip:1": "%s"}' % h)
    clip(tmp_path, comfy, "ltx")
    assert comfy.runs == []


def test_a_shot_can_use_its_own_picture(tmp_path):
    from PIL import Image
    Image.new("RGB", (120, 80), "orange").save(tmp_path / "mine.png")
    comfy, shot = FakeComfy(), script.Shot(id="1", image="x", motion="y", keyframe="mine.png")
    r = pipeline.Renderer(script.Script(title="t", shots=[shot]), tmp_path / "p", comfy, script_dir=tmp_path)
    dest, h = r._keyframe(0, shot, {})
    assert dest.read_bytes() == (tmp_path / "mine.png").read_bytes() and comfy.runs == []
    Image.new("RGB", (120, 80), "blue").save(tmp_path / "mine.png")
    assert r._keyframe(0, shot, {})[1] != h           # a changed picture means a new clip


def test_an_end_picture_reaches_h3_and_changes_the_clip(tmp_path):
    (tmp_path / "end.png").write_bytes(b"open flower")
    (tmp_path / "p").mkdir()
    comfy, seen = FakeComfy(), []
    run = comfy.run
    comfy.run = lambda wf, should_cancel=None: (seen.append(wf), run(wf))[1]
    hashes = []
    for engine, end in (("h3", None), ("h3", "end.png"), ("ltx", "end.png")):
        shot = script.Shot(id="1", image="x", motion="y", end_keyframe=end)
        r = pipeline.Renderer(script.Script(title="t", shots=[shot], settings={"engine": engine}), tmp_path / "p", comfy,
                              script_dir=tmp_path)
        hashes.append(r._clip(0, shot, tmp_path / "kf.png", "kfhash")[1])
    assert len(set(hashes)) == 3
    node = [next((n for n in wf.values() if n["class_type"] == "MiniMaxH3ImageToVideo"), None) for wf in seen]
    assert "last_frame" not in node[0]["inputs"] and "<Picture 2>" in node[1]["inputs"]["prompt"]
    assert seen[1][node[1]["inputs"]["last_frame"][0]]["class_type"] == "LoadImage" and node[2] is None
