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

## Not applicable here, or not tried

- **Steps 25–30, the `beta` scheduler, flow shift 3–5:** these are for full (non-distilled) DiT models such as Wan. The distilled LTX model uses a fixed 8-step sigma schedule; more steps would need the full LTX model, which is not installed.
- **TeaCache:** not used.
- **Switching video models:** Wan 2.2 TI2V 5B (720p, flow matching, 3D VAE) fits 12 GB and might keep lines better at higher resolution. It is a ~10 GB download and has not been tested.
