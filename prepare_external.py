"""Verify the external test pairs, allowing different filenames and lossless encodings."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent


def index_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    index = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"):
            continue
        with Image.open(p) as im:
            key = (*im.size, sha256(im.convert("RGB").tobytes()).hexdigest())
        index.setdefault(key, []).append(p)
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["TNO", "M3FD"])
    ap.add_argument("--ir", required=True, type=Path)
    ap.add_argument("--vi", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="Optional new directory for aligned lossless PNG copies.")
    args = ap.parse_args()
    manifest = ROOT / "splits" / (args.dataset.lower() + "_test.csv")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {"TNO": 44, "M3FD": 300}[args.dataset]
    if len(rows) != expected or {r["fused_png"] for r in rows} != {f"{i}.png" for i in range(1, expected + 1)}:
        raise ValueError("Unexpected test manifest")
    matched = []
    for mod, folder in (("ir", args.ir), ("vi", args.vi)):
        index = index_images(folder)
        missing = []
        for row in rows:
            key = int(row["width"]), int(row["height"]), row[mod + "_rgb_sha256"]
            options = index.get(key, [])
            if not options:
                missing.append(row[mod])
                continue
            matched.append((options[0], mod, row["fused_png"]))
        if missing:
            raise ValueError(f"{mod}: {len(missing)} missing pixel matches, starting with {missing[:5]}")
    print(f"Verified all {expected} {args.dataset} pairs by decoded RGB pixels and size.")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for mod in ("ir", "vi"):
            (args.out / mod).mkdir()
        for src, mod, name in matched:
            with Image.open(src) as im:
                im.convert("RGB").save(args.out / mod / name)
        print(f"Prepared paired PNGs in {args.out}")


if __name__ == "__main__":
    main()
