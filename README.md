# Cartoon3080

Turn a short story or a shot-list script into an animated 2D cartoon with music and sound effects. Everything runs locally on one PC (built for an RTX 3080 Ti 12 GB).

```
story ──(local LLM, Ollama)──► script.yaml ──► character design ──► keyframes ──► animation ──► music + sound ──► mix ──► cartoon.mp4
                                                 Illustrious XL     + noobIPA     LTX-Video     ACE-Step, MMAudio   ffmpeg   (+ 1080p)
```

## Run it

Needs ComfyUI set up as in [local_ai_cartoon_creation_workflow.md](local_ai_cartoon_creation_workflow.md) (at `E:\AI\ComfyUI`), and Ollama for the story step.

```powershell
uv sync
uv run cartoon3080 web
```

Then open http://127.0.0.1:8380. The header shows whether ComfyUI and the local LLM are running and has Start buttons for both.

1. **From a story**: type a few sentences, pick the number of shots and an Ollama model, press *Write script*.
2. **Script**: check or edit the YAML (or load an example from `scripts/`), press *Render cartoon*.
3. **Projects**: watch progress, play the result and each shot, download. *Edit script* then *Re-render* reuses every step whose inputs did not change, so fixing one shot only redraws that shot.

Command line works too:

```powershell
uv run cartoon3080 write "A fox with a lantern gets lost in the snow..." --shots 6 -o scripts/fox.yaml
uv run cartoon3080 render scripts/fox.yaml          # add --hd for a 1080p version
```

Renders go to `projects/<date>_<title>/`.

## Script format

See [scripts/cat_sword_demon.yaml](scripts/cat_sword_demon.yaml). In short:

| Field | What it does |
|---|---|
| `characters[].look` | Danbooru tags for the character's appearance. A reference image is designed from it once, then keeps the character on-model in every shot (noobIPA). `reference:` can point to your own image instead. |
| `shots[].characters` | Who is in the shot. Put one character per shot: the image model cannot draw a small hero and a giant monster together, so split such moments. |
| `shots[].image` | Tags for the still frame: pose, place, light, camera. |
| `shots[].motion` | One or two plain sentences for the video model. |
| `shots[].sound` | Sound effects (no music or speech). |
| `shots[].seconds` | 1 to 10, default 4. |
| `music` | Score description, bpm, key, volume. |
| `settings` | Size, seed, character weight, title card, HD. |

## Settings

Environment variables (all optional): `CARTOON_COMFY_URL`, `CARTOON_COMFY_LAUNCHER`, `CARTOON_LLM_URL`, `CARTOON_LLM_MODEL` (default `qwen2.5-coder:14b`), `CARTOON_PROJECTS_DIR`, `CARTOON_SCRIPTS_DIR`.

## Quality notes

See [docs/quality.md](docs/quality.md) for what was measured to keep the 2D look crisp (the "clay look" problem).
