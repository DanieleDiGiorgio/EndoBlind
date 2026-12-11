"""How much the wording of Kvasir-VQA-x1's questions gives the answer away (Online Resource 1).

    python scripts/optional/kvasir_x1_wording.py

It reads the test split of Kvasir-VQA-x1 from Hugging Face, at the version the study used,
as kvasir_build.py does.

Only the single-fact (complexity-1) questions are used: each was rewritten from one original
Kvasir-VQA question, whose answer label it carries in `original`. The answer means absence if
that label is "none", "0" or "no". Two question types are left out: procedure type, which is
never absent, and polyp removal status, whose "no" means that polyps remain.

Each question gets two guesses of absence or presence:
  type     the more frequent side in its question type;
  wording  the more frequent side among the other questions of its type with exactly the same
           wording (leave-one-out), or the type's guess if there are none or they tie.
The script prints the share of correct guesses per question type, over the types in which both
sides occur, and over all types.
"""
import json
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

X1_TEST = dict(repo_id="SimulaMet/Kvasir-VQA-x1", filename="data/test-00000-of-00001.parquet",
               repo_type="dataset", revision="61e41148c3214bc5140ad0ab4c28520a512e2a73")
ABSENT = {"none", "0", "no"}
LEFT_OUT = {"procedure_type", "polyp_removal_status"}


def main():
    by_type = defaultdict(list) 
    for r in pq.read_table(hf_hub_download(**X1_TEST)).to_pylist():
        if r["complexity"] != 1:
            continue
        (qtype,) = r["question_class"]
        (original,) = json.loads(r["original"])
        if qtype in LEFT_OUT:
            continue
        side = "absent" if original["a"].strip().lower() in ABSENT else "present"
        by_type[qtype].append((r["question"].lower().rstrip("?"), side))

    totals = {"types where both sides occur": Counter(), "all types": Counter()}
    print(f"{'question type':24s} {'questions':>9s} {'absent':>7s} {'type':>6s} {'wording':>8s}")
    for qtype, questions in sorted(by_type.items()):
        sides = Counter(side for _, side in questions)
        type_guess = sides.most_common(1)[0][0]
        per_wording = defaultdict(Counter)
        for wording, side in questions:
            per_wording[wording][side] += 1

        type_hits = wording_hits = 0
        for wording, side in questions:
            others = per_wording[wording].copy()
            others[side] -= 1
            if others["absent"] == others["present"]:
                guess = type_guess
            else:
                guess = "absent" if others["absent"] > others["present"] else "present"
            type_hits += type_guess == side
            wording_hits += guess == side

        n = len(questions)
        both = sides["absent"] > 0 and sides["present"] > 0
        print(f"{qtype:24s} {n:9d} {sides['absent'] / n:7.1%} {type_hits / n:6.1%} {wording_hits / n:8.1%}"
              + ("" if both else "   one side only"))
        for name in totals:
            if both or name == "all types":
                totals[name].update(types=1, n=n, type=type_hits, wording=wording_hits)

    for name, t in totals.items():
        print(f"{name}: {t['types']} types, {t['n']} questions; correct guesses from the type "
              f"{t['type']} ({t['type'] / t['n']:.1%}), from the wording {t['wording']} ({t['wording'] / t['n']:.1%})")


if __name__ == "__main__":
    main()
