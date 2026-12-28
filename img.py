import argparse, os, sys, time, urllib.parse, urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="flux")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    q = urllib.parse.quote(a.prompt)
    url = (f"https://image.pollinations.ai/prompt/{q}"
           f"?width={a.width}&height={a.height}&nologo=true&model={a.model}&seed={a.seed}")

    for i in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=150).read()
            if data[:2] == b"\xff\xd8" or data[:8] == b"\x89PNG\r\n\x1a\n":
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                open(a.out, "wb").write(data)
                print("saved", a.out, len(data))
                return
            print("bad response:", data[:200], flush=True)
            time.sleep(50)
        except Exception as e:
            print("err:", str(e)[:200], flush=True)
            time.sleep(50)
    sys.exit("image generation failed after retries")


if __name__ == "__main__":
    main()
