"""Download one DL3DV-GS scene folder (SceneSplat-49K) into `datasets/scenesplat/<key>/`.

    python -m thesis_demo.download_scene <NK> <dl3dv key>      e.g. 2K ff592398...

Needs a Hugging Face token with access to the gated dataset (`HF_TOKEN` or the
`~/.cache/huggingface/token` file written by `huggingface-cli login`).
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

from . import REPO_ROOT

REPO = "ShapeSplats/dl3dv_10k_3dgs_new"


def _token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    return (Path.home() / ".cache" / "huggingface" / "token").read_text().strip()


def _get(url: str, token: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}))


def main() -> None:
    folder, key = sys.argv[1], sys.argv[2]
    token = _token()
    tree = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{folder}/{key}?recursive=true"
    files = [f["path"] for f in json.load(_get(tree, token)) if f["type"] == "file"]
    for path in files:
        out = REPO_ROOT / "datasets" / "scenesplat" / key / Path(path).relative_to(f"{folder}/{key}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with _get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}", token) as r, open(out, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        print(f"{out} ({out.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
