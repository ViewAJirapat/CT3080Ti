"""ComfyUI API-format workflow builders. Each returns (workflow, output_node_id).

Model files are the ones installed in E:\\AI\\ComfyUI (see local_ai_cartoon_creation_workflow.md).
"""
from __future__ import annotations

CKPT = "Illustrious-XL-v2.0.safetensors"
IPA = "noobIPAMARK1_mark1.safetensors"
CLIP_VISION = "CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors"
LTXV = "ltxv-2b-0.9.8-distilled.safetensors"
T5 = "t5xxl_fp8_e4m3fn_scaled.safetensors"
ACE = "acestep_v1.5_turbo.safetensors"
ACE_TE1, ACE_TE2, ACE_VAE = "qwen_0.6b_ace15.safetensors", "qwen_1.7b_ace15.safetensors", "ace_1.5_vae.safetensors"
MMA = "mmaudio_large_44k_v2_fp16.safetensors"
MMA_VAE, MMA_SYNC, MMA_CLIP = ("mmaudio_vae_44k_fp16.safetensors", "mmaudio_synchformer_fp16.safetensors",
                               "apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors")
UPSCALER = "4x-AnimeSharp.pth"

REQUIRED_NODES = {"CheckpointLoaderSimple", "IPAdapterAdvanced", "IPAdapterModelLoader", "LTXVImgToVideo",
                  "VHS_VideoCombine", "VHS_LoadVideo", "TextEncodeAceStepAudio1.5", "MMAudioSampler",
                  "ImageUpscaleWithModel", "SaveAudioAdvanced"}

QUALITY = "masterpiece, best quality, "
NEGATIVE = ("worst quality, low quality, lowres, blurry, jpeg artifacts, watermark, text, signature, "
            "extra limbs, deformed, bad anatomy, gore, blood, "
            # anti-clay: keep keyframes flat 2D (see docs/quality.md)
            "3d, 3d render, cgi, realistic, photorealistic, clay, claymation, plastic, glossy skin, airbrushed, "
            "smooth shading, realistic lighting")
PLAIN_BG = "simple background, grey background, white background, plain background"
LTX_SIGMAS = "1.0, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725, 0.4219, 0.0"
LTX_NEG = ("worst quality, inconsistent motion, blurry, jittery, distorted, morphing, extra limbs, watermark, text, "
           "3d render, cgi, clay, plastic, glossy, airbrushed, smooth shading, realistic lighting")
SFX_NEG = "music, speech, talking, voice, singing"
# Anti-clay settings for LTX-Video, picked by an A/B test (docs/quality.md): a flat-2D positive suffix
# (the distilled model runs at cfg 1, so the negative prompt has no effect) and lighter input compression.
LTX_STYLE = (" 2D hand-drawn anime cel animation, flat cel shading, flat colors, crisp clean black lineart, "
             "sharp outlines, traditional animation.")
LTX_IMG_COMPRESSION = 20

# SDXL-friendly sizes (~1 MP) for keyframes; the closest aspect ratio is used.
SDXL_SIZES = [(1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216), (1344, 768), (768, 1344),
              (1536, 640), (640, 1536)]


def sdxl_size(width: int, height: int) -> tuple[int, int]:
    ar = width / height
    return min(SDXL_SIZES, key=lambda s: abs(s[0] / s[1] - ar))


def still(prompt: str, negative: str, width: int, height: int, seed: int, prefix: str,
          ref_image: str | None = None, ref_weight: float = 0.45) -> tuple[dict, str]:
    """Illustrious XL text-to-image, optionally keeping a character on-model with noobIPA."""
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": QUALITY + prompt}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": negative}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
              "latent_image": ["4", 0], "seed": seed, "steps": 28, "cfg": 5.5,
              "sampler_name": "euler_ancestral", "scheduler": "normal", "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": prefix}},
    }
    if ref_image:
        wf.update({
            "40": {"class_type": "LoadImage", "inputs": {"image": ref_image}},
            "41": {"class_type": "PrepImageForClipVision", "inputs": {"image": ["40", 0], "interpolation": "LANCZOS",
                   "crop_position": "center", "sharpening": 0.0}},
            "42": {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": IPA}},
            "43": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}},
            "44": {"class_type": "IPAdapterAdvanced", "inputs": {"model": ["1", 0], "ipadapter": ["42", 0],
                   "image": ["41", 0], "weight": ref_weight, "weight_type": "linear", "combine_embeds": "concat",
                   "start_at": 0.0, "end_at": 1.0, "embeds_scaling": "V only", "clip_vision": ["43", 0]}},
        })
        wf["5"]["inputs"]["model"] = ["44", 0]
    return wf, "7"


def animate(image: str, prompt: str, seed: int, width: int, height: int, frames: int, prefix: str) -> tuple[dict, str]:
    """LTX-Video 2B distilled image-to-video (8 steps)."""
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": LTXV}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": T5, "type": "ltxv"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt + LTX_STYLE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": LTX_NEG}},
        "5": {"class_type": "LoadImage", "inputs": {"image": image}},
        "6": {"class_type": "LTXVPreprocess", "inputs": {"image": ["5", 0], "img_compression": LTX_IMG_COMPRESSION}},
        "7": {"class_type": "LTXVImgToVideo", "inputs": {"positive": ["3", 0], "negative": ["4", 0], "vae": ["1", 2],
              "image": ["6", 0], "width": width, "height": height, "length": frames, "batch_size": 1, "strength": 1.0}},
        "8": {"class_type": "LTXVConditioning", "inputs": {"positive": ["7", 0], "negative": ["7", 1], "frame_rate": 25.0}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {"class_type": "ManualSigmas", "inputs": {"sigmas": LTX_SIGMAS}},
        "11": {"class_type": "SamplerCustom", "inputs": {"model": ["1", 0], "add_noise": True, "noise_seed": seed, "cfg": 1.0,
               "positive": ["8", 0], "negative": ["8", 1], "sampler": ["9", 0], "sigmas": ["10", 0], "latent_image": ["7", 2]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["1", 2]}},
        "13": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["12", 0], "frame_rate": 25, "loop_count": 0,
               "filename_prefix": prefix, "format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": 17,
               "save_metadata": False, "trim_to_audio": False, "pingpong": False, "save_output": True}},
    }
    return wf, "13"


def music_lyrics(n_sections: int = 5) -> str:
    """Instrumental section tags that give ACE-Step a beginning, a build, a climax and an ending."""
    parts = ["[Intro - soft, mysterious]", "[Verse - building wonder]", "[Pre-Chorus - tension rising]",
             "[Chorus - full energy climax]", "[Bridge - triumphant]", "[Chorus - reprise]", "[Outro - warm ending]"]
    return "\n\n".join(f"{p}\n[Instrumental]" for p in parts[:max(3, n_sections)])


def music(tags: str, seconds: float, bpm: int, key: str, seed: int, prefix: str) -> tuple[dict, str]:
    """ACE-Step 1.5 turbo text-to-music (8 steps)."""
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": ACE, "weight_dtype": "default"}},
        "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": ACE_TE1, "clip_name2": ACE_TE2,
              "type": "ace", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": ACE_VAE}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0, "sampling": "flow"}},
        "5": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {"clip": ["2", 0], "tags": tags,
              "lyrics": music_lyrics(7), "seed": seed, "bpm": bpm, "duration": seconds, "timesignature": "4",
              "language": "en", "keyscale": key, "generate_audio_codes": True, "cfg_scale": 2.0,
              "temperature": 0.85, "top_p": 0.9, "top_k": 0, "min_p": 0.0}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": seconds, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
              "latent_image": ["7", 0], "seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "euler",
              "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveAudioAdvanced", "inputs": {"audio": ["9", 0], "filename_prefix": prefix, "format": "flac"}},
    }
    return wf, "10"


def sfx(video: str, prompt: str, seconds: float, seed: int, prefix: str) -> tuple[dict, str]:
    """MMAudio video-to-audio. Run per shot (<= 8 s): the node takes the first 8*seconds frames as CLIP frames."""
    wf = {
        "1": {"class_type": "VHS_LoadVideo", "inputs": {"video": video, "force_rate": 25, "custom_width": 0,
              "custom_height": 0, "frame_load_cap": 0, "skip_first_frames": 0, "select_every_nth": 1, "format": "None"}},
        "2": {"class_type": "MMAudioModelLoader", "inputs": {"mmaudio_model": MMA, "base_precision": "fp16"}},
        "3": {"class_type": "MMAudioFeatureUtilsLoader", "inputs": {"vae_model": MMA_VAE, "synchformer_model": MMA_SYNC,
              "clip_model": MMA_CLIP, "mode": "44k", "precision": "fp16"}},
        "4": {"class_type": "MMAudioSampler", "inputs": {"mmaudio_model": ["2", 0], "feature_utils": ["3", 0],
              "duration": round(seconds, 2), "steps": 25, "cfg": 4.5, "seed": seed, "prompt": prompt,
              "negative_prompt": SFX_NEG, "mask_away_clip": False, "force_offload": True, "images": ["1", 0]}},
        "5": {"class_type": "SaveAudioAdvanced", "inputs": {"audio": ["4", 0], "filename_prefix": prefix, "format": "flac"}},
    }
    return wf, "5"


def upscale_chunk(video: str, start: int, count: int, width: int, height: int, prefix: str) -> tuple[dict, str]:
    """4x-AnimeSharp upscale of a frame range, scaled to (width, height), saved as an mp4 chunk."""
    wf = {
        "1": {"class_type": "VHS_LoadVideo", "inputs": {"video": video, "force_rate": 0, "custom_width": 0,
              "custom_height": 0, "frame_load_cap": count, "skip_first_frames": start, "select_every_nth": 1,
              "format": "None"}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": UPSCALER}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "ImageScale", "inputs": {"image": ["3", 0], "upscale_method": "lanczos",
              "width": width, "height": height, "crop": "disabled"}},
        "5": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["4", 0], "frame_rate": 25, "loop_count": 0,
              "filename_prefix": prefix, "format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": 15,
              "save_metadata": False, "trim_to_audio": False, "pingpong": False, "save_output": True}},
    }
    return wf, "5"
