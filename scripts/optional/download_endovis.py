"""Download EndoVis18-VQA Out-of-Template, as the study used it.

    python scripts/optional/download_endovis.py
"""
import argparse
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "DennisPolimi/QASNNE"
VERSION = "925ef42d7dba1f9b0fc8e1e0d6ab9d557cd1a6e0"
ZIP = "Endovis18-VQA Out-of-Template.zip"
TEST = {"seq_1", "seq_5", "seq_16"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/endovis18")
    args = ap.parse_args()

    written = 0
    with zipfile.ZipFile(hf_hub_download(REPO, ZIP, repo_type="dataset", revision=VERSION)) as z:
        for m in z.infolist():
            parts = m.filename.split("/")
            if m.is_dir() or len(parts) < 3 or parts[1] not in TEST or parts[-1] == ".DS_Store" or ".." in parts:
                continue
            target = Path(args.out, *parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(m))
            written += 1
    print(f"wrote {written} files of {', '.join(sorted(TEST))} to {args.out}")


if __name__ == "__main__":
    main()
