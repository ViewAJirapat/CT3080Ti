# Local AI Cartoon & Comic Creation Workflow

This guide provides an end-to-end, production-ready workflow for creating AI-generated cartoons, manga, webtoons, and short animations locally on your own machine. By running open-weight models locally, you gain complete control over art style, character consistency, and privacy without recurring subscription fees.

---

## 1. Hardware & System Prerequisites

Before installing the software, ensure your system meets the recommended specifications for smooth local generation:

*   **GPU (Most Critical):** NVIDIA RTX series with CUDA support.
    *   *Minimum:* 8 GB VRAM (e.g., RTX 3060 Ti / 4060) – Suitable for SDXL still images with optimization flags.
    *   *Recommended:* 12–16 GB VRAM (e.g., RTX 3060 12GB / 4070 Ti Super) – Ideal for SDXL + ControlNet + IP-Adapter + light Image-to-Video.
    *   *Enthusiast:* 24 GB+ VRAM (e.g., RTX 3090 / 4090 / 5090) – Required for heavy local video generation and fast LoRA training.
*   **System RAM:** 32 GB minimum (64 GB recommended for loading large video models and multitasking).
*   **Storage:** NVMe SSD with at least 100–200 GB of free space (checkpoints, LoRAs, and video models consume significant disk space).
*   **OS:** Windows 10/11 or Linux (Ubuntu).

---

## 2. Core Tools & Software Stack

### A. Generation Engine
*   **ComfyUI (Recommended):** A node-based interface offering maximum flexibility, lower VRAM usage, and native support for both image and video pipelines.
    *   *Must-Have Extension:* **ComfyUI-Manager** (for one-click installation of custom nodes and models).
    *   *Key Custom Nodes:* `ComfyUI_IPAdapter_plus`, `comfyui_controlnet_aux`, `ComfyUI-Impact-Pack` (for FaceDetailer), `ComfyUI-AnimateDiff-Evolved` or `ComfyUI-VideoHelperSuite`.
*   *(Alternative)* **Stable Diffusion WebUI Forge:** Easier for beginners who prefer a traditional form-based UI over nodes, though less flexible for complex animation pipelines.

### B. Character Training (Optional but Recommended)
*   **Kohya_ss (GUI)** or **OneTrainer:** Used to train custom Character LoRAs locally so your characters look identical across every panel.

### C. Layout, Lettering & Post-Processing
*   **Comic / Webtoon Assembly:** Clip Studio Paint, Adobe Photoshop, Krita (Free), or Canva.
*   **Animation & Audio Editing:** DaVinci Resolve (Free), CapCut, or Adobe Premiere Pro.
*   **Local Voice / TTS (Optional):** F5-TTS, Kokoro-82M, or ElevenLabs (Cloud) for character dialogue.

---

## 3. Essential Models & Assets

Download these models from **Hugging Face** or **Civitai** and place them in their respective ComfyUI folders.

### A. Base Checkpoints (SDXL Architecture)
Choose one primary checkpoint to maintain a consistent art style throughout your project:
*   **Animagine XL 4.0 / 3.1:** Industry-standard anime model with exceptional understanding of Danbooru-style tags.
*   **Illustrious XL:** Known for crisp lineart, vibrant colors, and massive community LoRA support.
*   **Pony Diffusion V6 XL:** Excellent for dynamic poses, expressive anatomy, and Western cartoon/fantasy styles.

### B. Consistency & Control Models
*   **ControlNet (SDXL):**
    *   `OpenPose` – Controls exact character poses and limb placement.
    *   `Depth` / `Canny` – Locks background composition, perspective, and lineart structure.
*   **IP-Adapter (SDXL):** Transfers a character's look or an art style from a single reference image without training a LoRA. Pick the adapter that matches your Base Checkpoint:
    *   **Illustrious XL / NoobAI-based checkpoints:** `noobIPAMARK1_mark1` (1.4 GB) with the `CLIP-ViT-bigG-14-laion2B-39B-b160k` vision encoder (3.7 GB, the `sdxl_models/image_encoder` from `h94/IP-Adapter`). It is trained for this model family.
        *   *Warning:* the standard `h94` SDXL adapters (`IP-Adapter Plus` / `Plus Face`, ViT-H) do **not** work on Illustrious XL v2. They give washed-out, pastel images and lose the character's face at any weight (tested on an RTX 3080 Ti).
    *   **Base SDXL, Animagine XL or other SDXL checkpoints:** `IP-Adapter Plus Face` or `IP-Adapter Plus` (ViT-H) with the `CLIP-ViT-H-14-laion2B-s32B-b79K` vision encoder.
*   **Upscalers:**
    *   `4x-AnimeSharp` or `4x-UltraSharp` – Sharpens lineart and scales images to print/webtoon resolution.

### C. Local Video Models (For Animation)
*   **Wan 2.1 (I2V) / LTX-Video / HunyuanVideo:** Modern open-weight Image-to-Video (I2V) models supported in ComfyUI for turning static cartoon keyframes into smooth animated clips.
*   **AnimateDiff:** Lightweight alternative for stylized looping animations and subtle camera movements.

---

## 4. Step-by-Step Production Workflow

### Phase 1: Pre-Production
1.  **Script & Dialogue:** Write the complete script and break it down into scenes and individual panels/shots.
2.  **Rough Storyboard:** Sketch stick figures or simple layouts to define camera angles (close-up, wide shot, over-the-shoulder) and leave empty space for speech bubbles.
3.  **Character Design Sheet:** Generate a turnaround sheet (front, side, back, and expressions) for each main character using your chosen Base Checkpoint.

### Phase 2: Locking Character Consistency
To prevent your character's face and outfit from changing every panel, choose one of two methods:

*   **Method A: Character LoRA (Best Quality)**
    1.  Collect 15–30 clean, varied images of your character (different angles, expressions, and lighting).
    2.  Caption each image using a tagger (e.g., WD14 Tagger) and add a unique trigger word (e.g., `mychar_alex`).
    3.  Train an SDXL LoRA using **Kohya_ss** or **OneTrainer** (takes ~20–45 minutes on a 12GB+ GPU).
    4.  Load the `.safetensors` LoRA file in ComfyUI for every scene featuring that character.
*   **Method B: Zero-Shot Reference (Fastest)**
    1.  Use your character's turnaround sheet as input into an **IP-Adapter** node in ComfyUI.
        *   For noobIPA, wire `IPAdapterModelLoader` (noobIPA file) + `CLIPVisionLoader` (ViT-bigG) into `IPAdapterAdvanced`. The `IPAdapterUnifiedLoader` presets don't include noobIPA.
        *   Use the full character image as the reference to keep the outfit too, or a face crop when the prompt describes new clothes.
    2.  Adjust the weight (`0.6 – 0.8`) to balance facial likeness with prompt flexibility. Higher weights copy more of the reference but can soften the background.

### Phase 3: Panel & Keyframe Generation (ComfyUI)
1.  **Set the Stage:** Load your Base Checkpoint and Character LoRA(s).
2.  **Pose Control:** Feed a reference photo or a 3D mannequin pose (from MagicPoser or Blender) into a **ControlNet OpenPose** preprocessor and node.
3.  **Prompting:** Use structured Danbooru tags for precision:
    *   *Format:* `[Quality Tags], [Subject & Trigger Word], [Action/Pose], [Clothing], [Background/Setting], [Lighting/Camera Angle]`
    *   *Example:* `masterpiece, best quality, 1boy, mychar_alex, sitting at a cafe table, holding coffee cup, looking at viewer, warm afternoon sunlight, cozy interior, medium shot`
4.  **Multi-Character Scenes:** Use **Regional Prompting** (Attention Couple / Conditioning Set Mask) to assign different prompts and LoRAs to the left and right sides of the canvas so character traits don't bleed together.
5.  **Detail & Fix (Inpainting):** Run the generated image through **FaceDetailer** (from Impact Pack) to automatically detect and re-render small faces at high resolution. Use manual inpainting for fixing hands or props.

### Phase 4: Upscaling & Comic Assembly
1.  **Upscale:** Pass the finalized panel through an upscaler node (`4x-AnimeSharp`) or a Latent Upscale (Hires Fix) with low denoising (`0.35 – 0.45`) to add crisp details without altering the drawing.
2.  **Layout & Lettering:**
    *   Import panels into Clip Studio Paint, Photoshop, or Canva.
    *   Arrange panels into comic pages or vertical webtoon strips (typically `800px` wide for Webtoon/Tapas).
    *   Add speech bubbles, sound effects (SFX), and color-grade the page for visual cohesion.

### Phase 5: Animation Pipeline (Optional)
Follow a **Keyframe-First** approach for the best results:
1.  Take your finalized, upscaled still image from Phase 4.
2.  Load an **Image-to-Video (I2V)** workflow in ComfyUI (e.g., Wan 2.1 I2V or LTX-Video).
3.  Input the still image as the starting frame and prompt the desired motion (e.g., *"character blinks, hair blowing gently in the wind, slow camera zoom in"*).
4.  Generate 3–5 second clips per shot.
5.  Import all clips into **DaVinci Resolve**, sync with TTS voiceovers, add background music (BGM) and sound effects, and export.

---

## 5. Recommended ComfyUI Directory Structure

Organize your downloaded files cleanly inside your ComfyUI installation folder:

```text
ComfyUI/
├── models/
│   ├── checkpoints/       # Animagine XL, Illustrious XL, Pony V6
│   ├── loras/             # Your custom Character LoRAs & Style LoRAs
│   ├── controlnet/        # OpenPose, Depth, Canny SDXL models
│   ├── ipadapter/         # noobIPAMARK1_mark1 (Illustrious/NoobAI) or IP-Adapter Plus / Plus Face (other SDXL)
│   ├── clip_vision/       # CLIP-ViT-bigG (for noobIPA) or CLIP-ViT-H (for h94 Plus models)
│   ├── upscale_models/    # 4x-AnimeSharp.pth, 4x-UltraSharp.pth
│   └── diffusion_models/  # Video models (Wan 2.1, LTX-Video, etc.)
└── custom_nodes/          # ComfyUI-Manager, Impact-Pack, ControlNet-Aux
```

---

## 6. Pro Tips & Troubleshooting

*   **Consistent Art Style:** Always use the exact same Base Checkpoint, VAE, and negative prompt across all panels in a chapter.
*   **Out of Memory (OOM) Errors:** Launch ComfyUI with the `--lowvram` or `--medvram` flag, or use quantized (`GGUF` / `FP8`) versions of heavy video models.
*   **Fixing "AI Look":** Add a subtle film grain or paper texture overlay during post-processing in Photoshop/Krita to make the artwork feel hand-drawn and cohesive.