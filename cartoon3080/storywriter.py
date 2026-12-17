"""Turn a plain-language story into a Script using a local LLM served by Ollama."""
from __future__ import annotations

import json

import httpx

from .script import Script

# A flat schema (no $refs) so Ollama's structured-output grammar handles it reliably.
SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "logline": {"type": "string"},
        "characters": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}, "look": {"type": "string"}},
            "required": ["id", "name", "look"]}},
        "shots": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"},
            "characters": {"type": "array", "items": {"type": "string"}},
            "image": {"type": "string"}, "motion": {"type": "string"}, "sound": {"type": "string"}},
            "required": ["id", "characters", "image", "motion", "sound"]}},
        "music": {"type": "object", "properties": {
            "prompt": {"type": "string"}, "bpm": {"type": "integer"}, "key": {"type": "string"}},
            "required": ["prompt", "bpm", "key"]},
    },
    "required": ["title", "logline", "characters", "shots", "music"],
}

SYSTEM = """You are a storyboard writer for short 2D anime cartoons made with local AI models.
Turn the user's story into a shot list. Each shot becomes one ~4 second animated clip.

Rules:
- characters: one entry per recurring character. `id` is short lowercase (e.g. "cat"). `look` is
  comma-separated Danbooru tags for an anime image model describing ONLY appearance, with distinctive,
  consistent details (colors, clothing, accessories). For animals write "no humans, cat, solo, ..." style tags.
- shots[].image: comma-separated Danbooru tags for the still frame: action/pose, setting, time of day,
  lighting, camera (wide shot, close-up, from below...). Do not repeat the character's look; it is added
  automatically. Put at most ONE character in `characters` per shot: the image model cannot draw a small
  character and a giant monster together, so split such moments into two shots.
  A shot with no listed character (e.g. a villain reveal, scenery) must describe everything in its tags.
- shots[].motion: one or two plain English sentences describing movement and camera for a video model.
- shots[].sound: short comma-separated sound effects (no music, no speech).
- music: an instrumental score description with an emotional arc matching the story, plus bpm and key
  (e.g. "D minor").
- Keep it visual and wordless: no dialogue, no text on screen.

Example of one character and one shot:
{"characters":[{"id":"cat","name":"Cat hero","look":"no humans, cat, solo, orange tabby cat, green eyes, red scarf, four legs"}],
 "shots":[{"id":"1","characters":["cat"],
   "image":"sitting, looking up in awe, a sword in the stone, glowing golden blade, light rays, forest ruins, medium shot",
   "motion":"The cat looks up in awe at a glowing golden sword stuck in a boulder. The glow pulses, sparkles rise.",
   "sound":"magical shimmering chimes, sparkling twinkle, glowing hum"}]}
"""


class LLMError(RuntimeError):
    pass


class StoryWriter:
    def __init__(self, url: str, model: str, timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.model = model
        self.http = httpx.Client(base_url=self.url, timeout=timeout)

    def alive(self) -> bool:
        try:
            return self.http.get("/api/version", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def models(self) -> list[str]:
        try:
            return [m["name"] for m in self.http.get("/api/tags", timeout=5).json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return []

    def write(self, story: str, shots: int = 6, model: str | None = None, temperature: float = 0.7) -> Script:
        """Ask the LLM for a shot list; validates it against the Script model."""
        if not story.strip():
            raise LLMError("the story is empty")
        user = f"Story: {story.strip()}\n\nWrite exactly {shots} shots that tell the whole story from beginning to end."
        schema = json.loads(json.dumps(SCHEMA))
        schema["properties"]["shots"].update(minItems=shots, maxItems=shots)
        body = {
            "model": model or self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "format": schema,
            "stream": False,
            "keep_alive": 0,             # unload right away so ComfyUI gets the GPU back
            "options": {"temperature": temperature, "num_ctx": 8192},
        }
        try:
            r = self.http.post("/api/chat", json=body)
        except httpx.ConnectError as e:
            raise LLMError(f"cannot reach Ollama at {self.url} - is it running?") from e
        except httpx.TimeoutException as e:
            raise LLMError("the LLM took too long to answer") from e
        if r.status_code == 404:
            raise LLMError(f"model '{body['model']}' is not installed in Ollama (ollama pull {body['model']})")
        if r.status_code != 200:
            raise LLMError(f"Ollama error {r.status_code}: {r.text[:300]}")
        content = r.json().get("message", {}).get("content", "")
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise LLMError(f"the LLM did not return valid JSON: {content[:200]}") from e
        got = len(data.get("shots") or [])
        if got < max(2, shots // 2):
            raise LLMError(f"the LLM wrote {got} shot(s) instead of {shots}; try again or pick another model")
        return normalize(data)


def normalize(data: dict) -> Script:
    """Clean up common LLM slips before validation (ids, unknown character references)."""
    chars = data.get("characters") or []
    for c in chars:
        c["id"] = "".join(ch for ch in str(c.get("id", "")).lower().replace(" ", "_") if ch.isalnum() or ch in "_-") or "hero"
    ids = {c["id"] for c in chars}
    seen = set()
    for n, s in enumerate(data.get("shots") or [], 1):
        sid = str(s.get("id") or n)
        s["id"] = sid if sid not in seen else str(n)
        seen.add(s["id"])
        s["characters"] = [c for c in (s.get("characters") or []) if c in ids][:1]
    m = data.get("music") or {}
    if "bpm" in m:
        m["bpm"] = min(220, max(40, int(m["bpm"])))
    data["music"] = m
    return Script.model_validate(data)
