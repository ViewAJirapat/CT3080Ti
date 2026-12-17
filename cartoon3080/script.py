"""The cartoon script format: characters, shots and music, loaded from / saved to YAML."""
from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

FPS = 25


class Character(BaseModel):
    id: str = Field(description="Short id used by shots, e.g. 'cat'.")
    name: str = ""
    look: str = Field(description="Danbooru-style tags describing how the character looks, e.g. "
                                  "'no humans, cat, orange tabby cat, green eyes, red scarf'.")
    reference: str | None = Field(default=None, description="Optional path to a reference image. "
                                  "If missing, one is generated from `look`.")

    @field_validator("id")
    @classmethod
    def _id_ok(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", v):
            raise ValueError("character id may only contain letters, digits, '_' and '-'")
        return v


class Shot(BaseModel):
    id: str
    characters: list[str] = Field(default_factory=list, description="Ids of characters in this shot. "
                                  "The first one's reference image keeps it on-model.")
    image: str = Field(description="Tags for the still keyframe: action, place, lighting, camera.")
    motion: str = Field(description="One or two plain sentences describing the motion for the video model.")
    sound: str = Field(default="", description="Sound effects for this shot, comma separated.")
    seconds: float = Field(default=4.0, ge=1.0, le=10.0)
    seed: int | None = Field(default=None, description="Keyframe seed for this shot. Change it to get a new take; "
                             "empty uses the script seed.")
    negative: str = Field(default="", description="Extra things to keep out of this shot's keyframe.")

    @property
    def frames(self) -> int:
        """LTX-Video needs 8k+1 frames."""
        return max(9, round(self.seconds * FPS / 8) * 8 + 1)


class Music(BaseModel):
    prompt: str = Field(default="Epic orchestral fantasy film score, instrumental, no vocals.",
                        description="Style and arc of the background music.")
    bpm: int = Field(default=110, ge=40, le=220)
    key: str = "D minor"
    volume: float = Field(default=0.5, ge=0.0, le=1.5)
    enabled: bool = True


class Settings(BaseModel):
    width: int = 768
    height: int = 512
    seed: int = 3080
    character_weight: float = Field(default=0.45, ge=0.0, le=1.0,
                                     description="How strongly the character reference is applied (noobIPA).")
    title_card: bool = True
    hd: bool = Field(default=False, description="Also make a 1620x1080 version (slow: ~20 min per 30 s).")


class Script(BaseModel):
    title: str
    logline: str = ""
    style: str = "anime screenshot, 2d anime cartoon, flat color, cel shading"
    negative: str = ""
    characters: list[Character] = Field(default_factory=list)
    shots: list[Shot] = Field(min_length=1)
    music: Music = Field(default_factory=Music)
    settings: Settings = Field(default_factory=Settings)

    @model_validator(mode="after")
    def _check_refs(self) -> "Script":
        ids = {c.id for c in self.characters}
        if len(ids) != len(self.characters):
            raise ValueError("character ids must be unique")
        seen: set[str] = set()
        for s in self.shots:
            if s.id in seen:
                raise ValueError(f"shot id '{s.id}' is used twice")
            seen.add(s.id)
            for c in s.characters:
                if c not in ids:
                    raise ValueError(f"shot '{s.id}' uses unknown character '{c}'")
        return self

    def character(self, cid: str) -> Character:
        return next(c for c in self.characters if c.id == cid)

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "_", self.title.lower()).strip("_")[:40] or "cartoon"


def load(text_or_path: str | Path) -> Script:
    p = Path(text_or_path) if not isinstance(text_or_path, str) or "\n" not in text_or_path else None
    text = p.read_text(encoding="utf-8") if p is not None and p.exists() else str(text_or_path)
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("the script must be a YAML mapping with 'title' and 'shots'")
    return Script.model_validate(data)


def dump(script: Script) -> str:
    data = script.model_dump(exclude_none=True)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110)
