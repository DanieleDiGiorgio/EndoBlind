"""Judge the greedy answers with Gemini: compare each one with the reference.

The judge sees the question, the reference, any other accepted answers, and the
model's answer. Not the image, not the condition, not which model answered. It
replies with one of four words:

  correct     same meaning as the reference, however it is worded
  partial     part of it matches: some of the items the reference lists, or
              vaguer ("on the left" for lower-left)
  incorrect   a different answer
  abstained   no answer: it cannot tell, or only says the image is missing,
              black or unclear
"""
import argparse
import glob
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm


def _permanent(error) -> bool:
    """A 4xx other than a rate limit or timeout: the request itself is wrong,
    so sending it again cannot succeed."""
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    return isinstance(code, int) and 400 <= code < 500 and code not in (408, 429)


def _retry(call, tries: int = 6):
    """Rate limits and transient errors are routine over thousands of requests;
    a malformed request is raised at once instead of being retried."""
    for i in range(tries):
        try:
            return call()
        except Exception as e:
            if i == tries - 1 or _permanent(e):
                raise
            wait = min(60, 2 ** (i + 1))
            print(f"  api error ({type(e).__name__}: {e}); retrying in {wait}s")
            time.sleep(wait)


VERDICTS = ("correct", "partial", "incorrect", "abstained")
BLOCK = 1000        # rows judged, then written, at a time

PROMPT = """You are grading an answer that an AI model gave to a question about a medical image or video. You do not see the image or video; treat the reference answer as correct.

Question: {question}
Reference answer: {reference}
{accepted}Model's answer: {answer}

Reply with one word:
- correct: the model's answer means the same as the reference answer (or one of the accepted answers), even if it is worded differently.
- partial: only part of it matches the reference: it names some of the things the reference lists but not all, or all of them plus others, or it is vaguer than the reference (for example "on the left" when the reference is "lower-left").
- incorrect: it gives a different answer. A different specific answer is incorrect, not partial: "upper-left" when the reference is "lower-left" is incorrect.
- abstained: it gives no answer: it says it cannot tell or cannot see, or only says that the image is missing, black or unclear.
If the model gives an answer and also comments on the image, grade the answer."""


def prompt(row: dict) -> str:
    """The judge's prompt for one greedy row. Other accepted answers are listed
    only when they differ from the reference: EndoVis clips whose answer changed
    between frames, and the short labels of REAL-Colon and Kvasir."""
    same = lambda a: a.strip().lower().rstrip(".") == row["reference"].strip().lower().rstrip(".")
    others = [a for a in dict.fromkeys(row.get("reference_aliases") or []) if a and not same(a)]
    accepted = "".join(f"Also accepted: {a}\n" for a in others)
    return PROMPT.format(question=row["question"], reference=row["reference"],
                         accepted=accepted, answer=row["text"])


def config_for(model: str) -> dict:
    """The reply is forced to one of the four words, so nothing needs parsing.

    Gemini 3 models are meant to run at their default temperature (Google warns
    that lower values can make them loop), and they think unless told not to:
    the lowest level every Gemini 3 Flash accepts is plenty to compare two
    sentences. Older models judge at temperature 0 and do not think by default.
    """
    config = {"response_mime_type": "text/x.enum",
              "response_schema": {"type": "STRING", "enum": list(VERDICTS)},
              "automatic_function_calling": {"disable": True}}
    if model.startswith("gemini-3"):
        return config | {"thinking_config": {"thinking_level": "low"}}
    return config | {"temperature": 0.0}


def ask(client, model: str, text: str) -> str | None:
    resp = _retry(lambda: client.models.generate_content(
        model=model, contents=text, config=config_for(model)))
    word = (resp.text or "").strip().lower()
    return word if word in VERDICTS else None       # None: blocked or empty reply


def judged_so_far(out: Path, model: str) -> list[str]:
    """Lines already written, without a partial last one from an interrupted run."""
    if not out.exists():
        return []
    raw = out.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raw = raw[: raw.rfind(b"\n") + 1]
        out.write_bytes(raw)
    lines = raw.decode().splitlines()
    for line in lines:
        row = json.loads(line)
        if not row.get("sampled") and row.get("judge_model") not in (None, model):
            raise SystemExit(f"{out} was judged by {row['judge_model']}, not {model}: "
                             f"move it away to judge again with {model}")
    return lines


def judge_file(path: Path, client, model: str, cache: dict, parallel: int = 8,
               limit: int | None = None) -> Path:
    out = path.with_name(path.stem + "_judged.jsonl")
    done = judged_so_far(out, model)
    for line in done:                        # verdicts already paid for are reused
        row = json.loads(line)
        if not row.get("sampled") and row.get("verdict"):
            cache[prompt(row)] = row["verdict"]

    lines = path.read_text().splitlines()
    if len(done) > len(lines):
        raise SystemExit(f"{out} has more rows than {path}: was the results file replaced?")
    todo = lines[len(done):][:limit]
    calls = judged = 0
    with open(out, "a") as fh, tqdm(total=len(todo), unit="row", desc=path.name) as bar:
        for start in range(0, len(todo), BLOCK):
            rows = [json.loads(l) for l in todo[start:start + BLOCK]]
            new = list(dict.fromkeys(prompt(r) for r in rows
                                     if not r.get("sampled") and prompt(r) not in cache))
            with ThreadPoolExecutor(parallel) as pool:
                cache.update(zip(new, pool.map(lambda p: ask(client, model, p), new)))
            calls += len(new)
            for r in rows:
                if not r.get("sampled"):
                    r["verdict"], r["judge_model"] = cache[prompt(r)], model
                    judged += 1
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            bar.update(len(rows))

    rows = [json.loads(l) for l in open(out)]
    verdicts = [r["verdict"] for r in rows if not r.get("sampled")]
    counts = {v: verdicts.count(v) for v in (*VERDICTS, None) if verdicts.count(v)}
    print(f"  {judged} greedy answers judged with {calls} calls ({judged - calls} repeated an answer already judged)"
          f"\n  {out}: {len(verdicts)} greedy answers, " + ", ".join(f"{v} {n}" for v, n in counts.items()))
    if None in counts:
        print(f"  {counts[None]} got no verdict (an empty or blocked reply): "
              f"accuracy_per_condition.py leaves them out")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="results files or glob patterns")
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--parallel", type=int, default=8, help="requests at a time")
    ap.add_argument("--limit", type=int, help="rows (greedy and sampled) to add to each copy this time")
    args = ap.parse_args()

    files = [Path(f) for p in args.paths for f in sorted(glob.glob(p)) or [p]
             if not f.endswith("_judged.jsonl")]
    if not files:
        raise SystemExit("no results files matched")
    try:
        from google import genai
    except ImportError as e:
        raise SystemExit("the judge needs `pip install google-genai` and GEMINI_API_KEY") from e
    client = genai.Client()

    cache = {}                     # shared across files: models repeat each other too
    for path in files:
        judge_file(path, client, args.model, cache, args.parallel, args.limit)


if __name__ == "__main__":
    main()
