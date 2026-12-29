import argparse
import os
import shutil
import urllib.request


def _pick(res):
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        for k in ("path", "url", "image", "name"):
            v = res.get(k)
            if isinstance(v, str):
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
    ap.add_argument("--height", type=int, default=1120)
    ap.add_argument("--width", type=int, default=896)
    a = ap.parse_args()

    from gradio_client import Client, handle_file

    c = Client("Qwen/Qwen-Image-Edit-2511", verbose=False)
    res = c.predict(
        images=[handle_file(a.image)],
        prompt=a.prompt,
        seed=a.seed,
        randomize_seed=False,
        true_guidance_scale=4.0,
        num_inference_steps=30,
        height=a.height,
        width=a.width,
        rewrite_prompt=False,
        api_name="/infer",
    )
    print("res:", str(res)[:200])
    path = _pick(res)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if isinstance(path, str) and path.startswith("http"):
        urllib.request.urlretrieve(path, a.out)
    elif isinstance(path, str) and path.startswith("data:"):
        import base64
        open(a.out, "wb").write(base64.b64decode(path.split(",", 1)[1]))
    else:
        shutil.copy(path, a.out)
    print("saved", a.out, os.path.getsize(a.out))


if __name__ == "__main__":
    main()
