"""Command line: `cartoon3080 web`, `cartoon3080 render script.yaml`, `cartoon3080 write "story"`."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import settings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cartoon3080")
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("web", help="start the web app")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8380)
    r = sub.add_parser("render", help="render a script file")
    r.add_argument("script", type=Path)
    r.add_argument("--hd", action="store_true")
    r.add_argument("--engine", choices=["ltx", "h3"], help="video model (default: what the script says)")
    s = sub.add_parser("write", help="write a script from a story with the local LLM")
    s.add_argument("story")
    s.add_argument("--shots", type=int, default=6)
    s.add_argument("--model", default=None)
    s.add_argument("-o", "--out", type=Path)
    a = p.parse_args(argv)

    if a.cmd == "web":
        import uvicorn
        uvicorn.run("cartoon3080.web.app:app", host=a.host, port=a.port)
        return 0

    if a.cmd == "write":
        from .script import dump
        from .storywriter import StoryWriter
        text = dump(StoryWriter(settings.llm_url, settings.llm_model).write(a.story, a.shots, a.model))
        if a.out:
            a.out.write_text(text, encoding="utf-8"); print(f"wrote {a.out}")
        else:
            print(text)
        return 0

    from .comfy import ComfyClient
    from .pipeline import Renderer
    from .script import load
    script = load(a.script)
    if a.hd:
        script.settings.hd = True
    if a.engine:
        script.settings.engine = a.engine
    pdir = settings.projects_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{script.slug}"
    status = Renderer(script, pdir, ComfyClient(settings.comfy_url),
                      on_update=lambda st: print(f"[{st.done}/{st.total}] {st.message}", flush=True) if st.message else None,
                      script_dir=a.script.parent).render()
    print(f"{status.state}: {pdir}")
    return 0 if status.state == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
