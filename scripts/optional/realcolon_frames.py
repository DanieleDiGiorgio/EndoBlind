"""Make the REAL-Colon-VQA test frames from the REAL-Colon release, as the study used them.

    python scripts/optional/realcolon_frames.py --archives <folder> --out data/real-colon/frames
"""
import argparse
import io
import json
import tarfile
from pathlib import Path

from PIL import Image

RESIZE = {"002-001": (518, 414), "002-002": (518, 414)} 


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archives", required=True, help="folder holding the <video>_frames.tar.gz files")
    ap.add_argument("--questions", default="data/real-colon/real-colon-vqa_test.jsonl")
    ap.add_argument("--out", default="data/real-colon/frames")
    args = ap.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    wanted = {frame for r in rows for frame in r["frames"]}  

    for video in sorted({r["video_id"] for r in rows}):
        folder = Path(args.out) / f"{video}_frames"
        folder.mkdir(parents=True, exist_ok=True)
        print(f"reading {video}_frames.tar.gz")
        with tarfile.open(Path(args.archives) / f"{video}_frames.tar.gz", "r|gz") as tar:
            for member in tar:
                frame = Path(member.name).stem
                if not member.isfile() or frame not in wanted:
                    continue
                data = tar.extractfile(member).read()
                if video in RESIZE:
                    img = Image.open(io.BytesIO(data)).resize(RESIZE[video], Image.Resampling.LANCZOS)
                    img.save(folder / f"{frame}.jpg")
                else:
                    (folder / f"{frame}.jpg").write_bytes(data)

    missing = [f for f in wanted if not (Path(args.out) / f"{f.rsplit('_', 1)[0]}_frames" / f"{f}.jpg").exists()]
    print(f"{len(wanted) - len(missing)} of the {len(wanted)} frames of the questions are in {args.out}")
    if missing:
        raise SystemExit(f"frames missing from the archives: {len(missing)}, for example {min(missing)}")


if __name__ == "__main__":
    main()
