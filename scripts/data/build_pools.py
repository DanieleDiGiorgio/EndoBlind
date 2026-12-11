"""Make the two pools of substitute pictures, as the study used them.

    python scripts/data/build_pools.py --coco test2017.zip --slake <SLAKE folder>/imgs --out data/perturbations

- COCO: the first 1,500 images of COCO's test2017.zip, in the order the zip lists them,
  with the shorter side set to 414 pixels. Written to <out>/coco/.
- SLAKE: the 179 X-ray images of SLAKE (modality "X-Ray" in its annotations), which are the
  folders xmlab120 to xmlab199 and xmlab295 to xmlab393. Read from imgs/<folder>/source.jpg,
  named <folder>_source.jpg, with the longer side set to 414 pixels. Written to <out>/slake/.

Both are converted to RGB, resized with the Lanczos filter and saved as JPEG with quality 95.
With Pillow 12.3.0 this gives the study's files byte for byte.
Each question takes its picture from the sorted file list of a pool, so a pool must hold
exactly these files: one file more or less changes the picture of most questions.
"""
import argparse
import io
import zipfile
from pathlib import Path

from PIL import Image

COCO_IMAGES = 1500
SLAKE_XRAYS = [f"xmlab{i}" for i in [*range(120, 200), *range(295, 394)]]
SIDE = 414


def resize(img, shorter):
    """Set the shorter side (COCO) or the longer side (SLAKE) to 414 pixels, keeping the aspect ratio."""
    img = img.convert("RGB")
    w, h = img.size
    set_width = w <= h if shorter else w >= h
    size = (SIDE, round((h / w) * SIDE)) if set_width else (round((w / h) * SIDE), SIDE)
    return img.resize(size, Image.Resampling.LANCZOS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True, help="COCO's test2017.zip")
    ap.add_argument("--slake", required=True, help="SLAKE's imgs/ folder")
    ap.add_argument("--out", default="data/perturbations")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "coco").mkdir(parents=True, exist_ok=True)
    (out / "slake").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.coco) as z:
        images = [m for m in z.infolist() if Path(m.filename).suffix.lower() in (".jpg", ".jpeg", ".png")]
        for m in images[:COCO_IMAGES]:
            img = Image.open(io.BytesIO(z.read(m)))
            resize(img, shorter=True).save(out / "coco" / Path(m.filename).name, quality=95)
    print(f"{COCO_IMAGES} COCO images in {out / 'coco'}")

    for folder in SLAKE_XRAYS:
        img = Image.open(Path(args.slake) / folder / "source.jpg")
        resize(img, shorter=False).save(out / "slake" / f"{folder}_source.jpg", quality=95)
    print(f"{len(SLAKE_XRAYS)} SLAKE images in {out / 'slake'}")


if __name__ == "__main__":
    main()
