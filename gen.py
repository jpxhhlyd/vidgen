import argparse, os, shutil, sys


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
