"""Download the pretrained weights into models/ and verify their checksums."""

import hashlib
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
WEIGHTS = {
    "yoloe-11l-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11l-seg.pt",
        "a993fb0fc7c8830939ae14e6434a925dd1179428158c2761482eb8a8d8a3699f",
    ),
    "birefnet-lite.onnx": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    for name, (url, expected) in WEIGHTS.items():
        path = MODELS / name
        if path.exists() and sha256(path) == expected:
            print(f"{name}: already there")
            continue
        partial = path.with_name(path.name + ".partial")
        print(f"{name}: downloading {url}")
        urllib.request.urlretrieve(url, partial)
        if sha256(partial) != expected:
            partial.unlink()
            raise SystemExit(f"{name}: checksum mismatch, download rejected")
        partial.replace(path)
    print("MobileCLIP2-S0 is fetched by open_clip on first use.")


if __name__ == "__main__":
    main()
