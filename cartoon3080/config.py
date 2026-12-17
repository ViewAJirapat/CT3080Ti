"""Settings, read from environment variables (prefix CARTOON_) with defaults for this machine."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"CARTOON_{name}", default)


@dataclass(frozen=True)
class Settings:
    # ComfyUI server and (optional) launcher
    comfy_url: str = field(default_factory=lambda: _env("COMFY_URL", "http://127.0.0.1:8188"))
    comfy_launcher: str = field(default_factory=lambda: _env("COMFY_LAUNCHER", r"E:\AI\ComfyUI\run_comfyui.bat"))
    # Local LLM (Ollama) for story -> script
    llm_url: str = field(default_factory=lambda: _env("LLM_URL", "http://127.0.0.1:11434"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5-coder:14b"))
    # Where rendered projects and sample scripts live
    projects_dir: Path = field(default_factory=lambda: Path(_env("PROJECTS_DIR", str(REPO / "projects"))))
    scripts_dir: Path = field(default_factory=lambda: Path(_env("SCRIPTS_DIR", str(REPO / "scripts"))))


settings = Settings()
