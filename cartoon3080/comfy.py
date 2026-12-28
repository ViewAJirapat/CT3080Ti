"""Small client for the ComfyUI HTTP API: upload inputs, queue a workflow, wait, download outputs."""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Callable

import httpx


class ComfyError(RuntimeError):
    pass


class Cancelled(RuntimeError):
    pass


class ComfyClient:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url.rstrip("/")
        self.http = httpx.Client(base_url=self.url, timeout=timeout)
        self.client_id = uuid.uuid4().hex

    # ---- health ----
    def alive(self) -> bool:
        try:
            return self.http.get("/system_stats", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def object_info(self) -> dict:
        """Every node ComfyUI has, with its inputs (model inputs list the installed files)."""
        return self.http.get("/object_info", timeout=60).json()

    def free(self) -> None:
        """Unload models from VRAM (e.g. before the LLM runs)."""
        try:
            self.http.post("/free", json={"unload_models": True, "free_memory": True}, timeout=10)
        except httpx.HTTPError:
            pass

    # ---- files ----
    def upload(self, path: Path, name: str | None = None) -> str:
        """Copy a local file into ComfyUI's input folder; returns the name to use in loader nodes."""
        name = name or path.name
        with open(path, "rb") as f:
            r = self.http.post("/upload/image", files={"image": (name, f)},
                               data={"type": "input", "overwrite": "true"})
        if r.status_code != 200:
            raise ComfyError(f"upload of {path.name} failed: {r.status_code} {r.text[:200]}")
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def download(self, info: dict, dest: Path) -> Path:
        params = {"filename": info["filename"], "subfolder": info.get("subfolder", ""), "type": info.get("type", "output")}
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.http.stream("GET", "/view", params=params, timeout=300) as r:
            if r.status_code != 200:
                raise ComfyError(f"download of {info['filename']} failed: {r.status_code}")
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        return dest

    # ---- run ----
    def run(self, workflow: dict, should_cancel: Callable[[], bool] | None = None, poll: float = 1.0) -> dict:
        """Queue an API-format workflow and block until it finishes. Returns the outputs dict."""
        r = self.http.post("/prompt", json={"prompt": workflow, "client_id": self.client_id})
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code != 200 or body.get("node_errors"):
            raise ComfyError(_format_errors(body) or f"ComfyUI rejected the workflow: {r.status_code} {r.text[:300]}")
        pid = body["prompt_id"]
        while True:
            if should_cancel and should_cancel():
                self.http.post("/interrupt", json={"prompt_id": pid})
                self.http.post("/queue", json={"delete": [pid]})
                raise Cancelled()
            h = self.http.get(f"/history/{pid}").json()
            if pid in h:
                st = h[pid].get("status", {})
                if st.get("status_str") == "error":
                    msgs = [m[1] for m in st.get("messages", []) if m[0] == "execution_error"]
                    m = msgs[0] if msgs else {}
                    raise ComfyError(f"{m.get('node_type', 'node')} failed: {m.get('exception_message', 'unknown error').strip()}")
                if st.get("completed"):
                    return h[pid]["outputs"]
            time.sleep(poll)


def _format_errors(body: dict) -> str:
    out = []
    err = body.get("error")
    if isinstance(err, dict) and err.get("message"):
        out.append(err["message"])
    for nid, ne in (body.get("node_errors") or {}).items():
        for e in ne.get("errors", []):
            out.append(f"{ne.get('class_type', nid)}: {e.get('message')} {e.get('details', '')}".strip())
    return "; ".join(out)


def first_file(outputs: dict, node: str, key: str) -> dict:
    """Pick the first saved file from a node's outputs (key: 'images', 'gifs' or 'audio')."""
    items = outputs.get(node, {}).get(key) or []
    if not items:
        raise ComfyError(f"node {node} produced no {key}")
    return items[0]
