"""Download the Kvasir-VQA images of our question set, as the study used them.

    python scripts/optional/download_kvasir.py
"""
import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

KVASIR = "SimulaMet-HOST/Kvasir-VQA"
KVASIR_VERSION = "26df9125b98cbad664e5b1801aac1f70a02689e2"
KVASIR_FILES = 31  # data/00000.parquet to data/00030.parquet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default="data/kvasir/kvasir-vqa-balanced.jsonl")
    ap.add_argument("--out", default="data/kvasir/images")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.questions, encoding="utf-8") as f:
        wanted = {json.loads(line)["img_id"] for line in f if line.strip()}
    for i in range(KVASIR_FILES):
        if not wanted:
            break
        part = hf_hub_download(KVASIR, f"data/{i:05d}.parquet", repo_type="dataset", revision=KVASIR_VERSION)
        for row in pq.read_table(part, columns=["img_id", "image"]).to_pylist():
            if row["img_id"] in wanted:
                Image.open(io.BytesIO(row["image"]["bytes"])).save(out / f"{row['img_id']}.jpg")
                wanted.remove(row["img_id"])
        print(f"file {i + 1} of {KVASIR_FILES}: {len(wanted)} images still to find")

    if wanted:
        raise SystemExit(f"images missing from Kvasir-VQA: {len(wanted)}, for example {min(wanted)}")
    print(f"wrote the images to {out}")


if __name__ == "__main__":
    main()
