"""Render a Script into a finished cartoon, one cached step at a time.

Project folder layout (projects/<id>/):
  script.yaml  state.json  status.json
  characters/<id>.png   keyframes/<shot>.png   clips/<shot>.mp4
  audio/music.flac  audio/sfx/<shot>.flac  audio/mix.wav
  cards/title.png cards/end.png   thumbs/...
  <slug>.mp4  (+ <slug>_silent.mp4, <slug>_1080p.mp4)
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import media, workflows as W
from .comfy import Cancelled, ComfyClient, ComfyError, first_file
from .script import Script, dump

TITLE_SECONDS, END_SECONDS = 2.5, 2.0
SFX_GAIN = 0.8


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class Status:
    state: str = "queued"            # queued | running | done | error | cancelled
    stage: str = ""
    done: int = 0
    total: int = 1
    message: str = ""
    error: str = ""
    started: float = 0.0
    finished: float = 0.0
    log: list[str] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)   # name -> relative path

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class Renderer:
    def __init__(self, script: Script, project_dir: Path, comfy: ComfyClient,
                 on_update: Callable[[Status], None] | None = None,
                 should_cancel: Callable[[], bool] | None = None,
                 script_dir: Path | None = None):
        self.s = script
        self.dir = project_dir
        self.comfy = comfy
        self.on_update = on_update
        self.should_cancel = should_cancel or (lambda: False)
        self.script_dir = script_dir
        self.status = Status()
        self.state_file = self.dir / "state.json"
        self.state: dict[str, str] = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.size = script.settings.video_size
        self.hd_chunk = 25 if self.size[0] * self.size[1] <= 500_000 else 12   # frames upscaled at once (RAM)
        self._h3_loaded = False
        self.tag = self.dir.name  # unique prefix for ComfyUI inputs/outputs

    # ---------- bookkeeping ----------
    def _update(self, msg: str | None = None, step: bool = False) -> None:
        if step:
            self.status.done += 1
        if msg:
            self.status.message = msg
            self.status.log.append(time.strftime("%H:%M:%S ") + msg)
            self.status.log = self.status.log[-200:]
        (self.dir / "status.json").write_text(json.dumps(self.status.as_dict(), indent=1), encoding="utf-8")
        if self.on_update:
            self.on_update(self.status)

    def _check(self) -> None:
        if self.should_cancel():
            raise Cancelled()

    def _cached(self, key: str, path: Path, h: str) -> bool:
        return path.exists() and self.state.get(key) == h

    def _remember(self, key: str, h: str) -> None:
        self.state[key] = h
        self.state_file.write_text(json.dumps(self.state, indent=1), encoding="utf-8")

    def _run(self, wf_out: tuple[dict, str], kind: str, dest: Path) -> Path:
        wf, node = wf_out
        outs = self.comfy.run(wf, should_cancel=self.should_cancel)
        return self.comfy.download(first_file(outs, node, kind), dest)

    def _own_picture(self, path: str, what: str, key: str, dest: Path) -> str:
        """Copy a picture the script points to into the project. Returns its hash."""
        src = Path(path)
        if not src.is_absolute() and self.script_dir:
            src = self.script_dir / src
        if not src.exists():
            raise FileNotFoundError(f"{what} not found: {src}")
        data = src.read_bytes()
        h = _hash(["own", hashlib.sha1(data).hexdigest()])
        if not self._cached(key, dest, h):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            self._remember(key, h)
        return h

    # ---------- steps ----------
    def _character(self, cid: str) -> tuple[str, str]:
        """Returns (ComfyUI input name, hash) of the character's reference image."""
        c = self.s.character(cid)
        dest = self.dir / "characters" / f"{cid}.png"
        if c.reference:
            h = self._own_picture(c.reference, f"reference image for '{cid}'", f"char:{cid}", dest)
            self._update(f"Character '{cid}': using reference {Path(c.reference).name}", step=True)
        else:
            prompt = f"{self.s.style}, {c.look}, solo, full body, standing, looking at viewer, simple background, white background, clean lineart"
            params = ["char", W.CKPT, prompt, self.s.negative, self.s.settings.seed]
            h = _hash(params)
            if self._cached(f"char:{cid}", dest, h):
                self._update(f"Character '{cid}': reused", step=True)
            else:
                self._update(f"Designing character '{cid}'")
                neg = ", ".join(x for x in (W.NEGATIVE, self.s.negative) if x)
                self._run(W.still(prompt, neg, 1024, 1024, self.s.settings.seed, f"cartoon3080/{self.tag}/char_{cid}"),
                          "images", dest)
                self._remember(f"char:{cid}", h)
                self._update(f"Character '{cid}' designed", step=True)
        media.thumbnail(dest, self.dir / "thumbs" / f"char_{cid}.jpg")
        name = self.comfy.upload(dest, f"c3080_{self.tag}_char_{cid}.png")
        return name, h

    def _keyframe(self, i: int, shot, refs: dict[str, tuple[str, str]]) -> tuple[Path, str]:
        st = self.s.settings
        if shot.keyframe:
            dest = self.dir / "keyframes" / f"{shot.id}.png"
            h = self._own_picture(shot.keyframe, f"keyframe for shot {shot.id}", f"kf:{shot.id}", dest)
            self._update(f"Shot {shot.id}: using picture {Path(shot.keyframe).name}", step=True)
            media.thumbnail(dest, self.dir / "thumbs" / f"kf_{shot.id}.jpg")
            return dest, h
        kw, kh = W.sdxl_size(st.width, st.height)
        looks = [self.s.character(c).look for c in shot.characters]
        prompt = ", ".join(x for x in [self.s.style, *looks, shot.image] if x)
        ref = refs.get(shot.characters[0]) if shot.characters else None
        neg = ", ".join(x for x in (W.NEGATIVE, self.s.negative, W.PLAIN_BG if ref else "", shot.negative) if x)
        seed = shot.seed if shot.seed is not None else st.seed + 1000 * (i + 1)
        h = _hash(["kf", W.CKPT, prompt, neg, kw, kh, seed, ref[1] if ref else None, st.character_weight if ref else None])
        dest = self.dir / "keyframes" / f"{shot.id}.png"
        if self._cached(f"kf:{shot.id}", dest, h):
            self._update(f"Shot {shot.id}: keyframe reused", step=True)
        else:
            self._update(f"Shot {shot.id}: drawing keyframe")
            self._run(W.still(prompt, neg, kw, kh, seed, f"cartoon3080/{self.tag}/kf_{shot.id}",
                              ref_image=ref[0] if ref else None, ref_weight=st.character_weight), "images", dest)
            self._remember(f"kf:{shot.id}", h)
            self._update(f"Shot {shot.id}: keyframe done", step=True)
        media.thumbnail(dest, self.dir / "thumbs" / f"kf_{shot.id}.jpg")
        return dest, h

    def _clip(self, i: int, shot, kf: Path, kf_hash: str) -> tuple[Path, str]:
        st = self.s.settings
        seed = st.seed + 500 + i
        w, h_px = self.size
        h3 = st.engine == "h3"
        frames = shot.h3_frames if h3 else shot.frames
        end = self.dir / "keyframes" / f"{shot.id}_end.png" if h3 and shot.end_keyframe else None
        if h3:
            key = ["clip", W.H3_UNET, W.H3_LORA, W.H3_CLIP, W.H3_PROMPT, W.LTX_STYLE, kf_hash, shot.motion, seed, w, h_px, frames]
            if end:
                key += [W.H3_END_PROMPT, self._own_picture(shot.end_keyframe, f"end picture for shot {shot.id}",
                                                           f"kf_end:{shot.id}", end)]
            h = _hash(key)
        else:
            h = _hash(["clip", W.LTXV, kf_hash, shot.motion, seed, w, h_px, frames])
        dest = self.dir / "clips" / f"{shot.id}.mp4"
        if self._cached(f"clip:{shot.id}", dest, h):
            self._update(f"Shot {shot.id}: animation reused", step=True)
        else:
            self._update(f"Shot {shot.id}: animating with {'MiniMax H3' if h3 else 'LTX-Video'} ({frames} frames)")
            if h3 and not self._h3_loaded:
                self.comfy.free()      # H3 needs nearly all RAM and VRAM: drop the image models first
                self._h3_loaded = True
            name = self.comfy.upload(kf, f"c3080_{self.tag}_kf_{shot.id}.png")
            args = (name, shot.motion, seed, w, h_px, frames, f"cartoon3080/{self.tag}/clip_{shot.id}")
            if h3:
                wf = W.animate_h3(*args, end_image=self.comfy.upload(end, f"c3080_{self.tag}_end_{shot.id}.png") if end else None)
            else:
                wf = W.animate(*args)
            self._run(wf, "gifs", dest)
            self._remember(f"clip:{shot.id}", h)
            self._update(f"Shot {shot.id}: animation done", step=True)
        return dest, h

    def _music(self, seconds: float) -> Path | None:
        m = self.s.music
        if not m.enabled:
            self._update("Music: off", step=True)
            return None
        length = float(max(60, math.ceil(seconds * 1.6)))  # long takes keep playing past the cartoon's end
        h = _hash(["music", W.ACE, m.prompt, m.bpm, m.key, length, self.s.settings.seed])
        dest = self.dir / "audio" / "music.flac"
        if self._cached("music", dest, h):
            self._update("Music reused", step=True)
        else:
            self._update(f"Composing music ({int(length)} s take)")
            self._run(W.music(m.prompt, length, m.bpm, m.key, self.s.settings.seed, f"cartoon3080/{self.tag}/music"),
                      "audio", dest)
            self._remember("music", h)
            self._update("Music done", step=True)
        return dest

    def _sfx(self, i: int, shot, clip: Path, clip_hash: str) -> Path | None:
        if not shot.sound.strip():
            self._update(f"Shot {shot.id}: no sound effects", step=True)
            return None
        seconds = min(media.duration(clip), 8.0)
        seed = self.s.settings.seed + 900 + i
        h = _hash(["sfx", W.MMA, clip_hash, shot.sound, seed, seconds])
        dest = self.dir / "audio" / "sfx" / f"{shot.id}.flac"
        if self._cached(f"sfx:{shot.id}", dest, h):
            self._update(f"Shot {shot.id}: sound reused", step=True)
        else:
            self._update(f"Shot {shot.id}: sound effects")
            name = self.comfy.upload(clip, f"c3080_{self.tag}_clip_{shot.id}.mp4")
            self._run(W.sfx(name, shot.sound, seconds, seed, f"cartoon3080/{self.tag}/sfx_{shot.id}"), "audio", dest)
            self._remember(f"sfx:{shot.id}", h)
            self._update(f"Shot {shot.id}: sound done", step=True)
        return dest

    def _hd(self, silent: Path, mixwav: Path, out: Path) -> Path:
        hh = 1080
        hw = round(hh * self.size[0] / self.size[1] / 2) * 2
        frames = media.frame_count(silent)
        chunk = self.hd_chunk
        n = math.ceil(frames / chunk)
        name = self.comfy.upload(silent, f"c3080_{self.tag}_silent.mp4")
        parts = []
        for k in range(n):
            self._check()
            self._update(f"HD upscale {k + 1}/{n}")
            p = self.dir / "hd" / f"chunk_{k:03d}.mp4"
            self._run(W.upscale_chunk(name, k * chunk, min(chunk, frames - k * chunk), hw, hh,
                                      f"cartoon3080/{self.tag}/hd_{k:03d}"), "gifs", p)
            parts.append(p)
            self._update(step=True)
        joined = media.concat(parts, self.dir / "hd" / "joined.mp4")
        media.mux(joined, mixwav, out)
        for p in parts + [joined]:
            p.unlink(missing_ok=True)
        return out

    # ---------- main ----------
    def render(self) -> Status:
        s, st = self.s, self.s.settings
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "script.yaml").write_text(dump(s), encoding="utf-8")
        used_chars = list(dict.fromkeys(c for shot in s.shots for c in shot.characters))
        n = len(s.shots)
        self.status = Status(state="running", started=time.time(),
                             total=len(used_chars) + 3 * n + 1 + 2)   # chars, kf+clip+sfx per shot, music, assemble, mix
        try:
            if not self.comfy.alive():
                raise ComfyError(f"ComfyUI is not running at {self.comfy.url}")
            missing = W.missing(self.comfy.object_info(), st.engine)
            if missing:
                raise ComfyError("ComfyUI is missing: " + ", ".join(missing))

            self.status.stage = "characters"
            refs = {}
            for cid in used_chars:
                self._check(); refs[cid] = self._character(cid)

            self.status.stage = "keyframes"
            kfs = []
            for i, shot in enumerate(s.shots):
                self._check(); kfs.append(self._keyframe(i, shot, refs))

            self.status.stage = "animation"
            clips = []
            for i, shot in enumerate(s.shots):
                self._check(); clips.append(self._clip(i, shot, *kfs[i]))

            if self._h3_loaded:
                self.comfy.free()      # make room for the music and sound models

            self.status.stage = "assembly"
            self._check()
            w, h = self.size
            parts = [c for c, _ in clips]
            cards = self.dir / "cards"
            if st.title_card:
                title = media.title_card(kfs[0][0], s.title, s.logline[:80] if s.logline else "", w, h, cards / "title.png")
                end = media.title_card(kfs[-1][0], "The End", "", w, h, cards / "end.png")
                parts = [media.still_video(title, TITLE_SECONDS, w, h, cards / "title.mp4"), *parts,
                         media.still_video(end, END_SECONDS, w, h, cards / "end.mp4")]
            silent = self.dir / f"{s.slug}_silent.mp4"
            starts = media.assemble(parts, w, h, silent)
            clip_starts = starts[1:-1] if st.title_card else starts
            total = media.duration(silent)
            self.status.outputs["silent"] = silent.name
            self._update("Picture assembled", step=True)

            self.status.stage = "sound"
            music = self._music(total)
            sfx = []
            for i, shot in enumerate(s.shots):
                self._check()
                p = self._sfx(i, shot, *clips[i])
                if p:
                    sfx.append((p, clip_starts[i], SFX_GAIN))

            self.status.stage = "mix"
            mixwav = media.mix(total, sfx, music, s.music.volume, self.dir / "audio" / "mix.wav")
            final = media.mux(silent, mixwav, self.dir / f"{s.slug}.mp4")
            self.status.outputs["video"] = final.name
            self._update("Final video with sound ready", step=True)

            if st.hd:
                self.status.stage = "hd"
                self.status.total += math.ceil(media.frame_count(silent) / self.hd_chunk)
                hd = self._hd(silent, mixwav, self.dir / f"{s.slug}_1080p.mp4")
                self.status.outputs["hd"] = hd.name
                self._update("HD version ready")

            self.status.state, self.status.stage = "done", "done"
            self.status.done = self.status.total
        except Cancelled:
            self.status.state = "cancelled"
            self._update("Cancelled")
        except Exception as e:  # report every failure in the UI
            self.status.state, self.status.error = "error", str(e)
            self._update(f"Error: {e}")
        finally:
            self.status.finished = time.time()
            self._update()
        return self.status
