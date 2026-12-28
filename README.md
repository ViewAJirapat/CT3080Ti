# Cartoon3080

Turn a short story or a shot-list script into an animated 2D cartoon with music and sound effects. Everything runs locally on one PC (built for an RTX 3080 Ti 12 GB).

```
story ──(local LLM, Ollama)──► script.yaml ──► character design ──► keyframes ──► animation ──► music + sound ──► mix ──► cartoon.mp4
                                                 Illustrious XL     + noobIPA     LTX or H3     ACE-Step, MMAudio   ffmpeg   (+ 1080p)
```

## Run it

Needs ComfyUI set up as in [local_ai_cartoon_creation_workflow.md](local_ai_cartoon_creation_workflow.md) (at `E:\AI\ComfyUI`), and Ollama for the story step.

```powershell
uv sync
uv run cartoon3080 web
```

Then open http://127.0.0.1:8380. The header shows whether ComfyUI and the local LLM are running and has Start buttons for both.

1. **From a story**: type a few sentences, pick the number of shots and an Ollama model, press *Write script*.
2. **Script**: check or edit the YAML (or load an example from `scripts/`), pick the video model under *Animate with*, press *Render cartoon*.
3. **Projects**: watch progress, play the result and each shot, download. *Edit script* then *Re-render* reuses every step whose inputs did not change, so fixing one shot only redraws that shot.

Command line works too:

```powershell
uv run cartoon3080 write "A fox with a lantern gets lost in the snow..." --shots 6 -o scripts/fox.yaml
uv run cartoon3080 render scripts/fox.yaml          # add --hd for a 1080p version, --engine h3 for MiniMax H3
```

Renders go to `projects/<date>_<title>/`.

## Script format

See [scripts/cat_sword_demon.yaml](scripts/cat_sword_demon.yaml). In short:

| Field | What it does |
|---|---|
| `characters[].look` | Danbooru tags for the character's appearance. A reference image is designed from it once, then keeps the character on-model in every shot (noobIPA). `reference:` can point to your own image instead. |
| `shots[].characters` | Who is in the shot. Put one character per shot: the image model cannot draw a small hero and a giant monster together, so split such moments. |
| `shots[].image` | Tags for the still frame: pose, place, light, camera. |
| `shots[].keyframe` | Optional: path to your own picture (next to the script), used instead of drawing one. |
| `shots[].end_keyframe` | Optional, H3 only: picture the shot ends on, e.g. an open flower when the shot starts on a bud. |
| `shots[].motion` | One or two plain sentences for the video model. |
| `shots[].sound` | Sound effects (no music or speech). |
| `shots[].seconds` | 1 to 10, default 4. |
| `music` | Score description, bpm, key, volume. |
| `settings` | Video model (`engine`), size, seed, character weight, title card, HD. |

## Video models

`settings.engine` in the script (or the *Animate with* menu) picks what animates the keyframes:

| `engine` | Model | Clip size for a 3:2 script | Time per shot (RTX 3080 Ti) |
|---|---|---|---|
| `ltx` (default) | LTX-Video 2B distilled | 768×512 | about 1 min |
| `h3` | MiniMax H3, 4-step turbo | 1152×768 | about 5 to 6 min |

H3 follows the motion text better and keeps characters intact, but it uses nearly all of 12 GB VRAM and 32 GB RAM, so close other big programs first. It always draws at 768 px on the short edge; `width` and `height` only set the shape. Clips are rounded up to H3's frame grid, so a 4 s shot becomes 4.5 s. The 1080p option adds about 7 min per H3 shot.

H3 needs the [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) nodes and these files in `ComfyUI/models` (about 33 GB):

| Folder | File | From |
|---|---|---|
| `diffusion_models` | `minimax_h3_fl2va_pruned_w6a8.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| `loras` | `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | same |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` | same |
| `text_encoders` | `MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-11.5G_vis.gguf` | [pottokao](https://huggingface.co/pottokao/MiniMax-H3-TextEncoder-16GB-abliterated-GGUF) (uncensored encoder) |

**Licence:** the [MiniMax H3 licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) does not allow using the model, or showing its output, in the EU, the UK, South Korea or the US. Read it before you publish an H3 cartoon.

## Settings

Environment variables (all optional): `CARTOON_COMFY_URL`, `CARTOON_COMFY_LAUNCHER`, `CARTOON_LLM_URL`, `CARTOON_LLM_MODEL` (default `qwen2.5-coder:14b`), `CARTOON_PROJECTS_DIR`, `CARTOON_SCRIPTS_DIR`.

## Quality notes

See [docs/quality.md](docs/quality.md) for what was measured to keep the 2D look crisp (the "clay look" problem).
