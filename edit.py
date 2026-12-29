import argparse
import base64
import json
import os
import urllib.request


def _pick(res):
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        for k in ("image", "path", "url", "name"):
            v = res.get(k)
            if isinstance(v, str) and v:
                return v
    if isinstance(res, (list, tuple)) and res:
        return _pick(res[0])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", default="out/edit.jpg")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lora", default="Multiple-Angles")
    ap.add_argument("--space", default="fast")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--height", type=int, default=1120)
    ap.add_argument("--width", type=int, default=896)
    a = ap.parse_args()

    from gradio_client import Client, handle_file

    if a.space == "fast":
        c = Client("multimodalart/Qwen-Image-Edit-Fast", verbose=False)
        res = c.predict(image=handle_file(a.image), prompt=a.prompt, seed=a.seed,
                        randomize_seed=False, true_guidance_scale=4.0,
                        num_inference_steps=8, rewrite_prompt=False,
                        api_name="/infer")
        path = _pick(res)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        if isinstance(path, str) and path.startswith("data:"):
            open(a.out, "wb").write(base64.b64decode(path.split(",", 1)[1]))
        elif isinstance(path, str) and path.startswith("http"):
            urllib.request.urlretrieve(path, a.out)
        else:
            import shutil
            shutil.copy(path, a.out)
        print("saved", a.out, os.path.getsize(a.out))
        return

    b64 = "data:image/jpeg;base64," + base64.b64encode(open(a.image, "rb").read()).decode()
    c = Client("prithivMLmods/Qwen-Image-Edit-2511-LoRAs-Fast", verbose=False)
    res = c.predict(
        images_b64_json=json.dumps([b64]),
        prompt=a.prompt,
        lora_adapter=a.lora,
        seed=a.seed,
        randomize_seed=False,
        guidance_scale=a.guidance,
        steps=a.steps,
        api_name="/edit_image",
    )
    print("res keys:", list(res.keys()) if isinstance(res, dict) else type(res))
    if isinstance(res, dict) and res.get("status") == "blocked":
        raise RuntimeError("blocked: " + str(res.get("message"))[:120])
    path = _pick(res)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if isinstance(path, str) and path.startswith("data:"):
        open(a.out, "wb").write(base64.b64decode(path.split(",", 1)[1]))
    elif isinstance(path, str) and path.startswith("http"):
        urllib.request.urlretrieve(path, a.out)
    else:
        import shutil
        shutil.copy(path, a.out)
    print("saved", a.out, os.path.getsize(a.out))


if __name__ == "__main__":
    main()
