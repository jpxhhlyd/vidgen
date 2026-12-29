import argparse
import base64
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--space", default="upsampler")
    ap.add_argument("--out", default="out/video.mp4")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from gradio_client import Client, handle_file

    if a.space == "presales":
        c = Client("preSalesAIAutomation/imagetovideo", verbose=False)
        res = c.predict(
            input_image=handle_file(a.image), prompt=a.prompt, steps=6,
            duration_seconds=3.5, guidance_scale=1, guidance_scale_2=1,
            seed=a.seed, randomize_seed=True, api_name="/generate_video_sync")
        v = res[0]
        path = v.get("video") if isinstance(v, dict) else v
    elif a.space == "lightning":
        c = Client("Saravutw/WAN2.2_I2V_LIGHTNING_4-8step_custom", verbose=False)
        res = c.predict(
            input_image=handle_file(a.image), last_image=None, prompt=a.prompt,
            steps=6, negative_prompt="", duration_seconds=3.5, guidance_scale=1,
            guidance_scale_2=1, seed=a.seed, randomize_seed=True, quality=5,
            scheduler="UniPCMultistep", flow_shift=3.0, frame_multiplier=16,
            safe_mode=False, video_component=True, api_name="/generate_video")
        path = res[0]
    elif a.space == "linoyts":
        c = Client("linoyts/wan2-2-i2v-rCM", verbose=False)
        res = c.predict(
            input_image=handle_file(a.image), prompt=a.prompt, steps=6,
            negative_prompt="", duration_seconds=3.5, guidance_scale=1,
            guidance_scale_2=1, seed=a.seed, randomize_seed=True,
            api_name="/generate_video")
        path = res[0] if isinstance(res, (list, tuple)) else res
    elif a.space == "prithiv":
        c = Client("prithivMLmods/Wan2.2-Fast", verbose=False)
        b64 = base64.b64encode(open(a.image, "rb").read()).decode()
        res = c.predict(
            image_b64=b64, prompt=a.prompt, steps=6, negative_prompt="",
            duration_seconds=3.5, guidance_scale=1, guidance_scale_2=1,
            seed=a.seed, randomize_seed=True, api_name="/generate_video")
        path = res if isinstance(res, str) else res[0]
    elif a.space == "lora":
        c = Client("Ridinthatjawn/Wan_2.2_I2V_14B_Custom_Lora", verbose=False)
        res = c.predict(
            input_image=handle_file(a.image), last_image=None, prompt=a.prompt, steps=6,
            negative_prompt="", duration_seconds=3.5, guidance_scale=1, guidance_scale_2=1,
            seed=a.seed, randomize_seed=True, quality=5, scheduler="UniPCMultistep",
            flow_shift=3.0, frame_multiplier=16, api_name="/generate_video")
        path = res[0]
    elif a.space == "ltx":
        c = Client("Lightricks/ltx-video-distilled", verbose=False)
        res = c.predict(
            prompt=a.prompt, negative_prompt="", input_image_filepath=handle_file(a.image),
            input_video_filepath=None, height_ui=704, width_ui=704, mode="image-to-video",
            duration_ui=2, ui_frames_to_use=9, seed_ui=a.seed, randomize_seed=True,
            ui_guidance_scale=1, improve_texture_flag=True, api_name="/image_to_video")
        v = res[0]
        path = v.get("video") if isinstance(v, dict) else v
    elif a.space == "ltx2":
        c = Client("Upsampler/ltx-video", verbose=False)
        res = c.predict(
            input_image=handle_file(a.image), prompt=a.prompt, duration=3.0,
            enhance_prompt=False, seed=a.seed, randomize_seed=True,
            height=1024, width=1024, api_name="/generate_video")
        path = res[0] if isinstance(res, (list, tuple)) else res
    else:
        c = Client("Upsampler/wan-2-2-14b-image-to-video", verbose=False)
        res = c.predict(
            input_image=handle_file(a.image), prompt=a.prompt, steps=6,
            duration_seconds=3.5, guidance_scale=1, guidance_scale_2=1,
            seed=a.seed, randomize_seed=True, end_image=None,
            api_name="/generate_video")
        path = res[0] if isinstance(res, (list, tuple)) else res

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    shutil.copy(path, a.out)
    print("saved", a.out, os.path.getsize(a.out))


if __name__ == "__main__":
    main()
