"""Local web app: write or paste a script, render it, watch progress, play the result."""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ValidationError

from ..comfy import ComfyClient
from ..config import settings
from ..pipeline import Renderer
from ..script import Script, dump, load
from ..storywriter import LLMError, StoryWriter

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Cartoon3080")

comfy = ComfyClient(settings.comfy_url)
writer = StoryWriter(settings.llm_url, settings.llm_model)
gpu = threading.Lock()          # one GPU job at a time: rendering or story writing
jobs: dict[str, dict] = {}      # project id -> {"status": dict, "cancel": bool}
job_queue: "queue.Queue[str]" = queue.Queue()


# ---------------- worker ----------------
def _worker() -> None:
    while True:
        pid = job_queue.get()
        job = jobs.get(pid)
        if job is None or job["cancel"]:
            if job:
                job["status"].update(state="cancelled", message="Cancelled before it started")
                _write_status(pid, job["status"])
            continue
        pdir = settings.projects_dir / pid
        try:
            script = load(pdir / "script.yaml")
        except Exception as e:
            job["status"].update(state="error", error=str(e), message=f"Error: {e}")
            _write_status(pid, job["status"])
            continue
        job["status"].update(state="waiting", message="Waiting for the GPU")
        with gpu:
            Renderer(script, pdir, ComfyClient(settings.comfy_url),
                     on_update=lambda st, j=job: j["status"].update(st.as_dict()),
                     should_cancel=lambda j=job: j["cancel"],
                     script_dir=settings.scripts_dir).render()


threading.Thread(target=_worker, daemon=True, name="render-worker").start()


def _write_status(pid: str, status: dict) -> None:
    (settings.projects_dir / pid / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")


def _project_dir(pid: str) -> Path:
    p = (settings.projects_dir / pid).resolve()
    if p.parent != settings.projects_dir.resolve() or not p.is_dir():
        raise HTTPException(404, "no such project")
    return p


def _status(pid: str) -> dict:
    if pid in jobs:
        return jobs[pid]["status"]
    f = settings.projects_dir / pid / "status.json"
    st = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"state": "new"}
    if st.get("state") in ("queued", "waiting", "running"):
        st["state"] = "interrupted"   # the server stopped while this was rendering
        st["message"] = "Interrupted - press Resume to continue where it stopped"
    return st


# ---------------- pages ----------------
@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


# ---------------- health ----------------
@app.get("/api/health")
def health() -> dict:
    return {"comfy": comfy.alive(), "comfy_url": settings.comfy_url,
            "llm": writer.alive(), "llm_url": settings.llm_url,
            "llm_models": writer.models(), "llm_default": settings.llm_model,
            "busy": gpu.locked(), "queued": job_queue.qsize()}


@app.post("/api/start/comfy")
def start_comfy() -> dict:
    if comfy.alive():
        return {"ok": True, "message": "ComfyUI is already running"}
    bat = Path(settings.comfy_launcher)
    if not bat.exists():
        raise HTTPException(400, f"launcher not found: {bat}")
    subprocess.Popen(["cmd", "/c", str(bat), "--disable-auto-launch"], cwd=bat.parent,
                     creationflags=subprocess.CREATE_NEW_CONSOLE)
    return {"ok": True, "message": "Starting ComfyUI (takes about 30 s)"}


@app.post("/api/start/llm")
def start_llm() -> dict:
    if writer.alive():
        return {"ok": True, "message": "Ollama is already running"}
    exe = shutil.which("ollama")
    if not exe:
        raise HTTPException(400, "Ollama is not installed")
    # On Windows any ollama command starts the Ollama app (and its server) when it is not running.
    subprocess.Popen([exe, "list"], creationflags=subprocess.CREATE_NO_WINDOW,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"ok": True, "message": "Starting Ollama"}


# ---------------- scripts ----------------
@app.get("/api/samples")
def samples() -> list[dict]:
    out = []
    for f in sorted(settings.scripts_dir.glob("*.y*ml")):
        try:
            out.append({"name": f.name, "title": load(f).title})
        except Exception:
            out.append({"name": f.name, "title": f.stem})
    return out


@app.get("/api/samples/{name}")
def sample(name: str) -> dict:
    f = (settings.scripts_dir / name).resolve()
    if f.parent != settings.scripts_dir.resolve() or not f.exists():
        raise HTTPException(404, "no such script")
    return {"yaml": f.read_text(encoding="utf-8")}


class YamlIn(BaseModel):
    yaml: str


def _parse(text: str) -> Script:
    try:
        return load(text if "\n" in text else text + "\n")
    except ValidationError as e:
        msgs = [f"{'.'.join(str(x) for x in err['loc']) or 'script'}: {err['msg']}" for err in e.errors()]
        raise HTTPException(422, "; ".join(msgs))
    except Exception as e:
        raise HTTPException(422, f"YAML error: {e}")


def _summary(s: Script) -> dict:
    engine = s.settings.engine
    secs = sum(sh.clip_seconds(engine) for sh in s.shots)
    per_shot, hd = (6.5, 7) if engine == "h3" else (1.3, 4)      # minutes, measured on an RTX 3080 Ti
    per_shot += hd if s.settings.hd else 0
    return {"title": s.title, "shots": len(s.shots), "characters": [c.id for c in s.characters], "engine": engine,
            "seconds": round(secs + (4.5 if s.settings.title_card else 0) - 0.4 * len(s.shots), 1),
            "minutes_estimate": round(1 + len(s.shots) * per_shot)}


@app.post("/api/validate")
def validate(body: YamlIn) -> dict:
    return _summary(_parse(body.yaml))


class StoryIn(BaseModel):
    story: str
    shots: int = 6
    model: str | None = None


@app.post("/api/write")
def write(body: StoryIn) -> dict:
    if not writer.alive():
        raise HTTPException(503, "Ollama is not running")
    if not 2 <= body.shots <= 20:
        raise HTTPException(422, "shots must be between 2 and 20")
    if not gpu.acquire(timeout=5):
        raise HTTPException(409, "The GPU is busy rendering. Try again when the render finishes.")
    try:
        comfy.free()                       # give the LLM the VRAM
        t = time.time()
        script = writer.write(body.story, body.shots, body.model)
        return {"yaml": dump(script), "seconds": round(time.time() - t, 1), **_summary(script)}
    except LLMError as e:
        raise HTTPException(502, str(e))
    except ValidationError as e:
        raise HTTPException(502, f"The LLM's script did not validate: {e.errors()[0]['msg']}. Try again.")
    finally:
        gpu.release()


# ---------------- projects ----------------
class RenderIn(BaseModel):
    yaml: str
    hd: bool = False
    project: str | None = None   # re-render into an existing project (reuses finished steps)


def _enqueue(pid: str) -> None:
    jobs[pid] = {"status": {"state": "queued", "message": "Queued", "done": 0, "total": 1, "log": [], "outputs": {}},
                 "cancel": False}
    _write_status(pid, jobs[pid]["status"])
    job_queue.put(pid)


@app.post("/api/render")
def render(body: RenderIn) -> dict:
    s = _parse(body.yaml)
    if body.hd:
        s.settings.hd = True
    if body.project:
        pdir = _project_dir(body.project)
        if _status(body.project).get("state") in ("queued", "waiting", "running"):
            raise HTTPException(409, "that project is already rendering")
        pid = pdir.name
    else:
        pid = f"{time.strftime('%Y%m%d-%H%M%S')}_{s.slug}"
        pdir = settings.projects_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "script.yaml").write_text(dump(s), encoding="utf-8")
    _enqueue(pid)
    return {"project": pid}


@app.post("/api/projects/{pid}/resume")
def resume(pid: str) -> dict:
    _project_dir(pid)
    if _status(pid).get("state") in ("queued", "waiting", "running"):
        raise HTTPException(409, "already rendering")
    _enqueue(pid)
    return {"project": pid}


@app.post("/api/projects/{pid}/cancel")
def cancel(pid: str) -> dict:
    if pid not in jobs:
        raise HTTPException(404, "not rendering")
    jobs[pid]["cancel"] = True
    return {"ok": True}


@app.get("/api/projects")
def projects() -> list[dict]:
    out = []
    if settings.projects_dir.exists():
        for d in sorted((p for p in settings.projects_dir.iterdir() if p.is_dir()), reverse=True):
            st = _status(d.name)
            try:
                title = load(d / "script.yaml").title
            except Exception:
                title = d.name
            out.append({"id": d.name, "title": title, "state": st.get("state"), "done": st.get("done", 0),
                        "total": st.get("total", 1), "message": st.get("message", ""),
                        "thumb": _first_thumb(d)})
    return out


def _first_thumb(d: Path) -> str | None:
    t = sorted((d / "thumbs").glob("kf_*.jpg"), key=lambda p: p.stat().st_mtime) if (d / "thumbs").exists() else []
    return f"/files/{d.name}/thumbs/{t[0].name}" if t else None


@app.get("/api/projects/{pid}")
def project(pid: str) -> dict:
    d = _project_dir(pid)
    st = dict(_status(pid))
    text = (d / "script.yaml").read_text(encoding="utf-8") if (d / "script.yaml").exists() else ""
    shots = []
    try:
        s = load(d / "script.yaml")
        for sh in s.shots:
            thumb = d / "thumbs" / f"kf_{sh.id}.jpg"
            clip = d / "clips" / f"{sh.id}.mp4"
            shots.append({"id": sh.id, "motion": sh.motion,
                          "thumb": f"/files/{pid}/thumbs/{thumb.name}?t={int(thumb.stat().st_mtime)}" if thumb.exists() else None,
                          "clip": f"/files/{pid}/clips/{clip.name}?t={int(clip.stat().st_mtime)}" if clip.exists() else None})
        chars = [{"id": c.id, "thumb": f"/files/{pid}/thumbs/char_{c.id}.jpg"}
                 for c in s.characters if (d / "thumbs" / f"char_{c.id}.jpg").exists()]
    except Exception:
        chars = []
    outs = {k: f"/files/{pid}/{v}?t={int((d / v).stat().st_mtime)}" for k, v in (st.get("outputs") or {}).items() if (d / v).exists()}
    return {"id": pid, "status": st, "yaml": text, "shots": shots, "characters": chars, "outputs": outs}


@app.get("/files/{pid}/{path:path}")
def files(pid: str, path: str) -> FileResponse:
    d = _project_dir(pid)
    f = (d / path).resolve()
    if d not in f.parents or not f.is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(f)
