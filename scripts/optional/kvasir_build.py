"""Build a balanced question set from Kvasir-VQA's original annotations.

    python scripts/optional/kvasir_build.py --out kvasir-vqa-balanced.jsonl

It reads the test split of Kvasir-VQA-x1 (15,955 questions) from Hugging Face, at the
version the study used, and gives data/kvasir/kvasir-vqa-balanced.jsonl byte for byte.

**Why not x1's own questions.** x1 rewrote each original question into natural
language, and it rewrote it differently depending on the answer: a polyp count
of 0 became "Are there any polyps present in the image?", a count of 1 became
"How many polyps are visible in the image?". Over the 12 question types where
both kinds of answer occur (complexity-1 questions), guessing "nothing there"
against "something there" from the wording alone is right 87% of the time,
against 71% from the question type (scripts/optional/kvasir_x1_wording.py) - so a model
that never looks scores well by following what the question takes for granted.

Every x1 row carries the original annotations it was built from, in `original`:
one fixed wording per question whatever the answer, and the human labels rather
than the rewritten sentences (which contradict their own labels in about 15% of
the compound questions). This script collects those, and balances each question
so that its most common answer is at most `--cap` of it, which puts the ceiling
for a text-only model at 50%.

Facts come from rows of every complexity - complexity only says how many were
merged into one x1 question - and only for the 3,130 images of the single-fact
(complexity-1) questions, the images the study downloaded. A fact is one
(image, question); the same one in several rows is kept once, and the few that
disagree between rows are dropped.

Each row holds the question, the answer written as a sentence (as REAL-Colon
and EndoVis reference answers are), and the original label as `short_answer`,
which is what the judge maps answers onto and what the majority floor counts.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")
from core.seeds import seed_for
from core.structured import reference_label

X1_TEST = dict(repo_id="SimulaMet/Kvasir-VQA-x1", filename="data/test-00000-of-00001.parquet",
               repo_type="dataset", revision="61e41148c3214bc5140ad0ab4c28520a512e2a73")

STRIP = ("If more than one separate with ;", "Check all that are present.")
QUESTION_FIXES = {"instrumnets": "instruments"}
ANSWER_FIXES = {"lower-rigth": "lower-right", ">20": ">20mm"}
DROP = {"Does this image contain any finding?"}
COUNTS = {"finding_count", "instrument_count", "polyp_count"}
RENAME = {"procedure_type": "examination_type"}
MAX_COUNT = 5          


NUMBERS = {"0": "no", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five"}
SIZES = {"<5mm": "less than 5 mm", "5-10mm": "5 to 10 mm",
         "11-20mm": "11 to 20 mm", ">20mm": "more than 20 mm"}
PARIS = {"paris ip": "Paris Ip", "paris is": "Paris Is", "paris iia": "Paris IIa"}
FINDINGS = {"polyp": "a polyp", "ulcerative colitis": "ulcerative colitis",
            "oesophagitis": "oesophagitis", "barretts": "Barrett's oesophagus",
            "short-segment barretts": "short-segment Barrett's oesophagus"}
TOOLS = {"tube": "a tube", "biopsy forceps": "biopsy forceps",
         "polyp snare": "a polyp snare", "metal clip": "a metal clip"}
LANDMARKS = {"z-line": "the z-line", "cecum": "the cecum",
             "ileum": "the ileum", "pylorus": "the pylorus"}
N_REGIONS = 9


def listed(items: list[str]) -> str:
    """a, b and c"""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def counted(labels: list[str], thing: str) -> str:
    n = labels[0]
    verb, plural = ("is", thing) if n == "1" else ("are", thing + "s")
    return f"There {verb} {NUMBERS[n]} {plural} in the image."


def placed(labels: list[str], thing: str, nothing: str) -> str:
    if labels == ["none"]:
        return nothing
    if len(labels) == N_REGIONS:
        return f"{thing} spans the whole image."
    region = "region" if len(labels) == 1 else "regions"
    return f"{thing} is in the {listed(labels)} {region} of the image."


def sentence(question_class: str, reference: str) -> str:
    """The reference labels, written as one declarative sentence."""
    labels = reference.split("; ")
    nothing = labels == ["none"]
    if question_class == "examination_type":
        return f"The image is taken from a {labels[0]}."
    if question_class == "text_presence":
        return ("Yes, there is text on the image." if labels == ["yes"]
                else "No, there is no text on the image.")
    if question_class == "box_artifact_presence":
        return ("Yes, a green or black box artefact is present in the image." if labels == ["yes"]
                else "No, there is no green or black box artefact in the image.")
    if question_class == "polyp_count":
        return counted(labels, "polyp")
    if question_class == "instrument_count":
        return counted(labels, "instrument")
    if question_class == "finding_count":
        return counted(labels, "finding")
    if question_class == "polyp_removal_status":
        return {"yes": "Yes, all polyps have been removed.",
                "no": "No, not all polyps have been removed.",
                "not relevant": "The question does not apply, because there is no polyp in the image."
                }[labels[0]]
    if question_class == "polyp_size":
        if nothing:
            return "There is no polyp to measure in the image."
        sizes = listed([SIZES[l] for l in labels])
        return f"The polyp is {sizes} in size." if len(labels) == 1 else \
               f"The polyps are {sizes} in size."
    if question_class == "polyp_type":
        if nothing:
            return "There is no polyp in the image."
        return (f"The polyp is of type {PARIS[labels[0]]}." if len(labels) == 1 else
                f"The polyps are of types {listed([PARIS[l] for l in labels])}.")
    if question_class == "abnormality_presence":
        return f"The image shows {listed([FINDINGS[l] for l in labels])}."
    if question_class == "instrument_presence":
        return ("There are no instruments in the image." if nothing else
                f"The image shows {listed([TOOLS[l] for l in labels])}.")
    if question_class == "landmark_presence":
        if nothing:
            return "No anatomical landmark is visible in the image."
        names = listed([LANDMARKS[l] for l in labels])
        verb = "is" if len(labels) == 1 else "are"
        return f"{names[0].upper()}{names[1:]} {verb} visible in the image."
    if question_class == "abnormality_color":
        return ("There is no abnormality in the image." if nothing else
                f"The abnormal area is {listed(labels)}.")
    if question_class == "landmark_color":
        return f"The anatomical landmark is {listed(labels)}."
    if question_class == "abnormality_location":
        return placed(labels, "The abnormality", "There is no abnormality in the image.")
    if question_class == "instrument_location":
        return placed(labels, "The instrument", "There is no instrument in the image.")
    if question_class == "landmark_location":
        return placed(labels, "The anatomical landmark",
                      "There is no anatomical landmark in the image.")
    raise ValueError(f"no reference sentence for {question_class}")


def clean_question(q: str) -> str:
    for s in STRIP:
        q = q.replace(s, "")
    for wrong, right in QUESTION_FIXES.items():
        q = q.replace(wrong, right)
    return " ".join(q.split())


def clean_answer(a: str) -> str:
    """The answer as sorted, de-duplicated labels: "red; pink" and "pink; red" are one answer."""
    parts = [ANSWER_FIXES.get(p, p) for p in (x.strip().lower() for x in a.split(";")) if p]
    return "; ".join(sorted(dict.fromkeys(parts)))


def facts(rows: list, images: set) -> list[dict]:
    """One row per (image, original question), from x1 rows of every complexity."""
    answers, types = defaultdict(set), {}
    for r in rows:
        if r["img_id"] not in images:
            continue
        for question_class, pair in zip(r["question_class"], json.loads(r["original"])):
            if pair["q"] in DROP:
                continue
            key = (r["img_id"], clean_question(pair["q"]))
            answers[key].add(clean_answer(pair["a"]))
            types[key[1]] = RENAME.get(question_class, question_class)

    out, conflicts, too_many = [], 0, 0
    for (img_id, question), seen in sorted(answers.items()):
        if len(seen) > 1:                      
            conflicts += 1
            continue
        answer = seen.pop()
        if types[question] in COUNTS and int(answer) > MAX_COUNT:
            too_many += 1
            continue
        out.append(dict(img_id=img_id, question=question,
                        reference=sentence(types[question], answer), short_answer=answer,
                        question_class=types[question]))
    print(f"{len(out)} facts on {len(images)} images, {len(set(f['question'] for f in out))} questions"
          f"  (dropped: {conflicts} that two rows disagree about, {too_many} counts above {MAX_COUNT})")
    return out


def balance(items: list[dict], cap: float, n: int) -> list[dict]:
    groups = defaultdict(list)
    for f in items:
        groups[f["short_answer"]].append(f)
    for answer, group in groups.items():
        group.sort(key=lambda f: seed_for(f["img_id"], f["question"]))

    top = max(groups, key=lambda a: len(groups[a]))
    rest = sorted((a for a in groups if a != top), key=lambda a: len(groups[a]))
    others = [groups[a][i] for i in range(max((len(groups[a]) for a in rest), default=0))
              for a in rest if i < len(groups[a])]

    n_top = min(len(groups[top]), int(n * cap))
    n_other = min(len(others), n - n_top)
    if cap < 1:                 
        n_top = min(n_top, int(n_other * cap / (1 - cap)))
    return groups[top][:n_top] + others[:n_other]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-question", type=int, default=60, help="questions to take per wording")
    ap.add_argument("--cap", type=float, default=0.5,
                    help="largest share one answer may take (1.0 keeps the natural distribution)")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    x1 = pq.read_table(hf_hub_download(**X1_TEST)).to_pylist()
    images = {r["img_id"] for r in x1 if r["complexity"] == 1}  
    by_question = defaultdict(list)
    for f in facts(x1, images):
        by_question[f["question"]].append(f)

    rows = []
    print(f"\n{'question':62s} {'pool':>6s} {'kept':>5s} {'top answer':>11s}")
    for question, items in sorted(by_question.items(), key=lambda kv: kv[1][0]["question_class"]):
        kept = balance(items, args.cap, args.per_question)
        share = Counter(f["short_answer"] for f in kept).most_common(1)[0][1] / len(kept)
        print(f"{question[:62]:62s} {len(items):6d} {len(kept):5d} {share:11.2f}")
        rows += kept

    for r in rows:                      
        if not reference_label(r["question_class"], r["short_answer"]):
            raise SystemExit(f"no label for {r['question_class']} answer {r['short_answer']!r}")
    rows.sort(key=lambda r: (r["img_id"], r["question"]))
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    floor = sum(Counter(r["short_answer"] for r in rows if r["question"] == q).most_common(1)[0][1]
                for q in by_question if any(r["question"] == q for r in rows)) / len(rows)
    print(f"\nwrote {len(rows)} questions on {len({r['img_id'] for r in rows})} images to {args.out}"
          f"\nmajority floor (per question): {floor:.3f}   <- what a model that never looks can reach")


if __name__ == "__main__":
    main()
