"""Restore the paper split from a pinned MSRS revision, or a local MSRS tree."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REV = "5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5"
ORIGIN = f"https://raw.githubusercontent.com/Linfeng-Tang/MSRS/{REV}"
DEMOS = {"00196D.png", "00357D.png", "00010N.png"}


def manifest():
    with (ROOT / "splits/msrs_sources.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (ROOT / "msrs_split.csv").open(encoding="utf-8", newline="") as stream:
        expected = list(csv.DictReader(stream))
    names = [(r["split"], r["filename"]) for r in rows]
    if names != [(r["split"], r["filename"]) for r in expected]:
        raise ValueError("The split manifests disagree")
    if len({n for _, n in names}) != 1128 or len(rows) != 1128:
        raise ValueError("Incomplete or overlapping MSRS splits")
    for row in rows:
        if (row["split"] not in ("train", "val", "test")
                or row["upstream_split"] not in ("train", "test")
                or not re.fullmatch(r"[0-9]+[DN]\.png", row["filename"])):
            raise ValueError(f"Unexpected manifest entry: {row['filename']}")
    return rows


def transfer(item):
    source, dest, checksum = item
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Existing file differs, refusing to overwrite: {dest}")
        return
    if isinstance(source, Path):
        data = source.read_bytes()
    else:
        for attempt in range(5):
            try:
                with urlopen(source, timeout=45) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() == checksum:
                    break
                raise ValueError(f"Unexpected bytes for {source}")
            except (HTTPError, URLError, TimeoutError, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Source checksum mismatch: {source}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as stream:
        stream.write(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("examples", "all", "train", "val", "test"),
                    default="examples", help="Download three example pairs by default.")
    ap.add_argument("--source", type=Path, help="Read an extracted upstream MSRS tree offline")
    ap.add_argument("--out", type=Path, help="Output root (examples or data/MSRS_Split)")
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = ap.parse_args(argv)
    demos = args.split == "examples"
    out = args.out or ROOT / ("examples" if demos else "data/MSRS_Split")
    if args.source and args.source.resolve() == out.resolve():
        ap.error("Keep the original dataset and the paper split separate.")
    tasks = []
    for row in manifest():
        name = row["filename"]
        if demos:
            if row["split"] != "test" or name not in DEMOS:
                continue
        elif args.split not in ("all", row["split"]):
            continue
        for mod in ("ir", "vi"):
            rel = Path(row["upstream_split"]) / mod / name
            src = args.source / rel if args.source else f"{ORIGIN}/{rel.as_posix()}"
            target = (out if demos else out / row["split"]) / mod / name
            tasks.append((src, target, row[mod + "_sha256"]))
    count = {"examples": 3, "train": 904, "val": 112, "test": 112, "all": 1128}
    if len(tasks) != 2 * count[args.split]:
        raise ValueError("Incorrect number of files in the requested split.")
    # Extra images would silently change the training or evaluation population.
    folders = {}
    for _, target, _ in tasks:
        folders.setdefault(target.parent, set()).add(target.name)
    for folder, allowed in folders.items():
        if folder.exists():
            for path in folder.iterdir():
                if path.is_file() and path.name not in allowed:
                    raise ValueError(f"Unlisted file in {folder}: {path.name}. Use a clean output.")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(transfer, tasks), 1):
            if i % 100 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} files verified", flush=True)
    print(f"{len(tasks)//2} aligned pairs ready in {out}")


if __name__ == "__main__":
    main()
