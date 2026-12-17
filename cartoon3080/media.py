"""ffmpeg helpers: durations, title cards, crossfaded assembly, audio mixing."""
from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FF = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 25
XFADE = 0.4


def ffmpeg(*args: str) -> None:
    r = subprocess.run([FF, "-y", "-loglevel", "error", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.strip()[-800:]}")


def duration(path: Path) -> float:
    err = subprocess.run([FF, "-i", str(path)], capture_output=True, text=True).stderr
    if "Duration: " not in err:
        raise RuntimeError(f"cannot read duration of {path}")
    h, m, s = err.split("Duration: ")[1].split(",")[0].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _font(size: int, bold_serif: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in (["georgiab.ttf", "timesbd.ttf"] if bold_serif else ["segoeuib.ttf", "arialbd.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def title_card(background: Path, title: str, subtitle: str, width: int, height: int, out: Path) -> Path:
    """A blurred, darkened keyframe with the title centered on it."""
    im = Image.open(background).convert("RGB")
    ar = width / height
    w, h = im.size
    if w / h > ar:
        nw = int(h * ar); im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w / ar); im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    im = im.resize((width, height), Image.LANCZOS)
    im = ImageEnhance.Brightness(im.filter(ImageFilter.GaussianBlur(6))).enhance(0.45)
    d = ImageDraw.Draw(im)
    big, small = _font(max(24, width // 15), True), _font(max(14, width // 35), False)
    # shrink the title until it fits
    size = max(24, width // 15)
    while d.textlength(title, font=big) > width * 0.9 and size > 18:
        size -= 2; big = _font(size, True)
    for text, font, y, color in ((title, big, height // 2 - size, (255, 214, 120)),
                                 (subtitle, small, height // 2 + size // 2, (240, 240, 240))):
        if not text:
            continue
        x = (width - d.textlength(text, font=font)) / 2
        d.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0))
        d.text((x, y), text, font=font, fill=color)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return out


def still_video(png: Path, seconds: float, width: int, height: int, out: Path) -> Path:
    ffmpeg("-loop", "1", "-i", str(png), "-t", f"{seconds}", "-r", str(FPS),
           "-vf", f"scale={width}:{height},format=yuv420p", "-c:v", "libx264", "-crf", "17", str(out))
    return out


def assemble(parts: list[Path], width: int, height: int, out: Path) -> list[float]:
    """Join videos with short crossfades and a fade in/out. Returns each part's start time."""
    durs = [duration(p) for p in parts]
    starts, t = [], 0.0
    for d in durs:
        starts.append(t); t += d - XFADE
    total = sum(durs) - XFADE * (len(parts) - 1)
    inputs = sum([["-i", str(p)] for p in parts], [])
    f = [f"[{i}:v]scale={width}:{height},fps={FPS},settb=AVTB,format=yuv420p[n{i}]" for i in range(len(parts))]
    prev = "[n0]"
    for i in range(1, len(parts)):
        f.append(f"{prev}[n{i}]xfade=transition=fade:duration={XFADE}:offset={starts[i]:.3f}[v{i}]")
        prev = f"[v{i}]"
    f.append(f"{prev}fade=t=in:st=0:d=0.6,fade=t=out:st={max(0.0, total - 0.8):.3f}:d=0.8,format=yuv420p[out]")
    ffmpeg(*inputs, "-filter_complex", ";".join(f), "-map", "[out]", "-r", str(FPS),
           "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", str(out))
    return starts


def mix(total: float, sfx: list[tuple[Path, float, float]], music: Path | None, music_volume: float, out: Path) -> Path:
    """Place each (sfx_file, start_seconds, gain) on the timeline; duck the music under them; normalise to -16 LUFS."""
    inputs, f, labels = [], [], []
    for i, (p, start, gain) in enumerate(sfx):
        d = duration(p); ms = int(start * 1000)
        inputs += ["-i", str(p)]
        f.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,volume={gain},"
                 f"afade=t=in:d=0.15,afade=t=out:st={max(0.0, d - 0.3):.2f}:d=0.3,adelay={ms}|{ms}[s{i}]")
        labels.append(f"[s{i}]")
    if labels:
        f.append("".join(labels) + f"amix=inputs={len(labels)}:normalize=0,apad=whole_dur={total:.3f}[sfx]")
    else:
        f.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{total:.3f}[sfx]")
    if music is not None:
        mi = len(sfx)
        inputs += ["-i", str(music)]
        f.append("[sfx]asplit=2[sfxmix][sfxkey]")
        f.append(f"[{mi}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{total:.3f},volume={music_volume},"
                 f"afade=t=in:d=0.5,afade=t=out:st={max(0.0, total - 3):.3f}:d=3,apad=whole_dur={total:.3f}[mus]")
        f.append("[mus][sfxkey]sidechaincompress=threshold=0.08:ratio=4:attack=20:release=350[duck]")
        f.append("[duck][sfxmix]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[mix]")
    else:
        f.append("[sfx]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[mix]")
    ffmpeg(*inputs, "-filter_complex", ";".join(f), "-map", "[mix]", "-t", f"{total:.3f}", str(out))
    return out


def mux(video: Path, audio: Path, out: Path, reencode: bool = False) -> Path:
    v = ["-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p"] if reencode else ["-c:v", "copy"]
    ffmpeg("-i", str(video), "-i", str(audio), "-map", "0:v", "-map", "1:a", *v,
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out))
    return out


def concat(parts: list[Path], out: Path) -> Path:
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out))
    lst.unlink(missing_ok=True)
    return out


def frame_count(path: Path) -> int:
    err = subprocess.run([FF, "-i", str(path), "-map", "0:v", "-f", "null", "-"], capture_output=True, text=True).stderr
    lines = [l for l in err.replace("\r", "\n").splitlines() if l.startswith("frame=")]
    return int(lines[-1].split("=")[1].split()[0]) if lines else round(duration(path) * FPS)


def thumbnail(src: Path, out: Path, width: int = 320) -> Path:
    im = Image.open(src).convert("RGB")
    im.thumbnail((width, width))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=85)
    return out
