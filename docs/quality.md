# Keeping the 2D look crisp (the "clay look")

AI video models tend to turn flat 2D cartoons into soft, glossy, clay-like images: outlines blur, flat colors smear and highlights bloom. This note records which of the usual fixes apply to this pipeline, and what was measured on it.

## What the pipeline already does right

- **Image-to-video, not text-to-video.** Every shot starts from a crisp keyframe drawn by Illustrious XL, a dedicated 2D anime image model. LTX-Video only animates it, so line weight and palette are locked in from frame one.
- **Full precision.** LTX-Video 2B 0.9.8 distilled runs in bf16 and its VAE is not quantized. The T5 text encoder is fp8 (it does not draw pixels).
- **Flow-matching DiT.** LTX-Video is a DiT with a video VAE, and it runs at cfg 1 with an 8-step distilled schedule, so there is no high-cfg gloss.

## Changes made

| Where | Change | Why |
|---|---|---|
| Keyframes (Illustrious) | Default style adds `flat color, cel shading`. The negative adds `3d, 3d render, cgi, realistic, photorealistic, clay, claymation, plastic, glossy skin, airbrushed, smooth shading, realistic lighting`. | Keeps the keyframes flat 2D. The tag `lineart` is not used: on Danbooru it means uncolored line drawings. |
| Animation (LTX) | Positive suffix: `2D hand-drawn anime cel animation, flat cel shading, flat colors, crisp clean black lineart, sharp outlines, traditional animation.` | The distilled model runs at cfg 1, where **the negative prompt is ignored**, so the style has to be steered from the positive prompt. The anti-clay negative is kept for when cfg is raised. |
| Animation (LTX) | `LTXVPreprocess` image compression 35 → **20** | Less artificial compression on the input keyframe keeps more of its lineart. |

## A/B test (2026-12-18)

Two shots from *The Cat and the Sword*: a calm one with a glowing sword, and a fast charge. Same seed, 97 frames each. **Edge kept** is the mean absolute Laplacian of each frame divided by the keyframe's, all measured at 768×512.

| Variant | Calm shot: mean / worst frame | Charge shot: mean / worst frame | Look |
|---|---|---|---|
| A: old prompt, compression 35, 768×512 | 0.90 / 0.79 | 0.62 / 0.42 | The sword glow blooms into a glossy blob that swallows the cat. |
| B: new prompt, compression 35 | 0.86 / 0.66 | 0.61 / 0.42 | Similar to A. |
| **C: new prompt, compression 20** | 0.87 / **0.80** | **0.66 / 0.59** | **Cleanest. Outlines and flat colors hold through the shot.** |
| D: new prompt, 960×640 | 0.57 / 0.46 | 0.44 / 0.31 | The camera wanders off the subject. |
| E: new prompt, 1216×800 | 1.14 / 0.63 | 0.63 / 0.54 | The character is redesigned (off-model, extra wing). |

C became the default. Raising LTX's native resolution hurts this 2B model, so resolution comes from the **HD option** instead: 4x-AnimeSharp upscales and re-sharpens the lines to 1620×1080.

## MiniMax H3 against LTX (2026-12-28)

One shot, *The Robot Gardener* shot 4, from the same keyframe. H3 runs as the pruned w6a8 model with the 4-step turbo LoRA (euler, shift 12/3), the uncensored Qwen3-VL-32B GGUF encoder and 107 frames. **Edge kept** here is the mean absolute pixel difference between neighbors, divided by the first frame's, so it is not comparable with the table above.

| Variant | Edge kept, worst frame | Time | Look |
|---|---|---|---|
| LTX, 768×512 | 0.87 | about 1 min | The raised hand melts into a plant and the robot grows a mouth. |
| H3, 768×512 | 0.95 | 360 s | The hand moves down to hold the cup, the face holds, the sprout grows. |
| H3, 1152×768 | (scene changed) | 322 s | Sharper, but the gray rooftop turns into a garden. |
| **H3, 1152×768, keep-the-keyframe prompt** | **0.97** | 414 s | **Same seed: the rooftop stays and the robot stays on-model.** |

- H3 fills in whatever the prompt leaves open. `H3_PROMPT` in `workflows.py` tells every shot to keep the place, light and design of the keyframe, which fixed the garden.
- It still adds light effects that the motion text mentions ("morning sun", "eyes glow brighter"). Leave such words out for a flatter shot.
- Peak use was 11.6 GB VRAM and 31.0 GB RAM for the whole PC, so the renderer unloads the image models before H3 and unloads H3 before the sound models.
- A second render through the app (shots 3 and 4, other seeds) kept both scenes and the robot intact. The storm shot was clean; the teacup shot gained steam from the cup and a small antenna, so H3 can still invent details.
- The full six-shot cartoon was then rendered from the same keyframes as the LTX version (34 min, about 5 min per shot). H3 was better in every shot: LTX left the seed in the robot's hand, lost the butterflies and the lightning, and pushed the raised hands out of frame. H3's own flaws: the dust in shot 1 grows into thick clouds, and the flower in shot 5 changes shape as it opens.
- The table is one shot with one seed. The normal (not uncensored) encoder was not compared.

## Not applicable here, or not tried

- **Steps 25–30, the `beta` scheduler, flow shift 3–5:** these are for full (non-distilled) DiT models such as Wan. The distilled LTX model uses a fixed 8-step sigma schedule; more steps would need the full LTX model, which is not installed.
- **TeaCache:** not used.
- **Wan 2.2:** not tested. MiniMax H3 was tried instead (above).

## Keeping a character identical (2026-12-28)

The Robot Gardener looked like a different robot in every shot. What was tried on its five robot shots:

- **Reference weight, wording and seeds** (noobIPA 0.45 to 0.8): closer, but the face still changed from picture to picture. Vague or
  doubled features drift most: "goggles on head" kept turning into extra eyes. Simple shapes and one clear color per part hold best.
- **Draw the character, then blend** (what the final version uses): paint it from fixed shapes in each pose, place it on a background
  drawn without characters, then redraw the whole picture lightly (image-to-image). A denoise of 0.35 keeps the design; 0.55 already
  rubs out small parts such as the ear bolts.
- H3 kept the design through every clip, including a turn to the side, with small inventions (a backpack appears in shot 1).

Use such pictures with `shots[].keyframe`; see `scripts/robot_gardener_h3.yaml`.

## Shots where something changes (2026-12-28)

H3 starts from the keyframe, so a keyframe that already shows the result leaves it nothing to do: asked to "open" an open flower, it
curled the petals shut. Make the keyframe the *start* (a closed bud) and give the result as `shots[].end_keyframe` (the open flower).
Build one picture from the other so everything else matches. The flower then bloomed cleanly on the first try.
