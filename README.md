<!--
Draft of the README of the public repository, written on 2026-11-17 and updated on 2026-11-30 (see docs/code-release-plan.md).
Before publishing, fill every TODO:
- the commit of the Hugging Face dataset (step 5 of the plan), the DOIs of the Hugging Face dataset and of the Zenodo record, and the citation once the paper is accepted;
- the GPU, memory and running times, and the cost of the judge ("Reproduce everything");
- the Python version of the GPU runs (the paper says 3.11; the analysis ran with 3.12.3);
- the code licence (MIT suggested);
- the reference of the REAL-Colon-VQA test split (ask Luca: it is TemporalDoRA's split; the Citation section names SurgViVQA, as the paper does);
- check that the journal's licence lets the repository show Figs. 1 and 2 of the paper (`assets/`).
No tests and no checksums, by decision of 2026-11-17.
-->

# EndoBlind

Code for:

> Daniele Di Giorgio\*, Luca Carlini\*, Chiara Lena, Elena De Momi, Danail Stoyanov, Sophia Bano and Mobarak I. Hoque.
> *Blind spots: what accuracy, text metrics and uncertainty miss in endoscopic visual question answering.*
> Under review at the International Journal of Computer Assisted Radiology and Surgery. \*Equal contribution.

Vision–language models (VLMs) can answer questions about endoscopy from the question alone, without using the image of the patient.
We evaluated five open-weight VLMs zero-shot on 800 questions from each of REAL-Colon-VQA and EndoVis18-VQA (video clips) and from a balanced rebuild of Kvasir-VQA (images).
Each question was asked with the original input and under 13 conditions that remove, degrade or temporally alter it.
Answers were scored by a large language model judge and by BLEU-1, ROUGE-L and METEOR. We also measured how well token entropy and discrete semantic entropy detect wrong answers.

![Study design: the three datasets, the input conditions, the five models and the evaluation of the answers (Fig. 1 of the paper).](assets/fig_pipeline.png)

This repository holds the code of every step, and the scripts behind every number, table and figure of the paper.
Figs. 1 and 2 are images in `assets/`: Fig. 1 is a diagram, and Fig. 2 shows the answers to one question.
The three test sets are on Hugging Face, and the model answers and the score tables on Zenodo.

## Contents

| What | Where |
|---|---|
| The code of the pipeline: data loading, input conditions, models, the runner | `core/`, `datasets/`, `perturbations/`, `models/` |
| The scripts, in the order they run: prepare and check the data, get the answers, judge and score them | `scripts/data/`, `scripts/run/`, `scripts/score/` |
| The scripts that made the test sets from the original releases (optional) | `scripts/optional/` |
| The analysis behind the numbers, tables and figures of the paper | `analysis/` |
| Figs. 1 and 2 of the paper, as images | `assets/` |
| The 15 run configurations, one per dataset and model | `configs/` |
| The three test sets: questions, images and frames | Hugging Face: [DaniDG/EndoBlind](https://huggingface.co/datasets/DaniDG/EndoBlind) |
| The model answers with the judge's verdicts, and the score tables (accuracy, text metrics and uncertainty, per condition and per answer) | Zenodo: 10.5281/zenodo.24718606 |

## Install

You need Python 3.11 or 3.12. Running the models also needs an NVIDIA GPU; the analysis runs on a CPU.

```bash
git clone https://github.com/DanieleDiGiorgio/EndoBlind.git
cd EndoBlind
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install `torch` from the default PyPI index, which provides the CUDA builds.
`flash-attn` is optional: the configs with `attn: auto` use it when it is installed, and sdpa otherwise.
Run every command from the repository root.

The models are downloaded from Hugging Face on first use:

| Model (as in the paper) | Hugging Face id |
|---|---|
| Gemma4 (12B) | `google/gemma-4-12B-it` |
| InternVL3.5 (8B) | `OpenGVLab/InternVL3_5-8B-HF` |
| LLaVA-OneVision-2 (8B) | `lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct` |
| Ministral-3 (8B) | `mistralai/Ministral-3-8B-Instruct-2512` |
| Qwen3-VL (8B) | `Qwen/Qwen3-VL-8B-Instruct` |

The semantic uncertainty scores also use the NLI model `microsoft/deberta-v2-xlarge-mnli`.

## Data

Everything goes into `data/`, which git ignores. After the two steps below, it looks like this:

```
data/
├── kvasir/          Kvasir-VQA, balanced rebuild: 996 questions on 818 images
├── real-colon/      REAL-Colon-VQA, test split: 1,721 questions on clips of 3 videos
├── endovis18/       EndoVis18-VQA, out-of-template version: test sequences 1, 5 and 16
└── perturbations/
    ├── coco/        1,500 natural images, for the random image condition
    └── slake/       179 chest X-rays, for the medical image condition
```

The configs in `configs/` read these paths.
When the data are loaded, every frame and image of the three datasets is reduced to a shorter side of 414 pixels (`resize_shorter_side` in the configs); smaller ones are left as they are.

### 1. The three test sets

One Hugging Face dataset holds the questions, images and frames of the three test sets, as the models received them (2.5 GB).
Download it at the version we used:

```bash
hf download DaniDG/EndoBlind --repo-type dataset --revision TODO-COMMIT --local-dir data
```

Its card gives the source, the files and the licence of each set.
EndoVis18-VQA has no question file: the code builds its clips when it loads the data (windows of eight consecutive frames, with a stride of four).

### 2. Substitute images: COCO and SLAKE

Two input conditions replace the endoscopic frames with an unrelated picture: a natural image from COCO, or a radiology image from SLAKE.
We do not share these pictures: a script makes them from the original releases.

1. Download `test2017.zip` from [COCO](https://cocodataset.org/#download) (6.6 GB). There is no need to unzip it.
2. Download SLAKE from [its website](https://www.med-vqa.com/slake/), or `imgs.zip` from its [Hugging Face copy](https://huggingface.co/datasets/BoKelvin/SLAKE), and unzip it, so that its `imgs/` folder exists.
3. Run

   ```bash
   python scripts/data/build_pools.py --coco test2017.zip --slake <SLAKE folder>/imgs
   ```

This takes the first 1,500 images of the COCO zip, in the zip's order, and the 179 chest X-rays of SLAKE (the folders `xmlab120` to `xmlab199` and `xmlab295` to `xmlab393`).
It resizes them as in the study, COCO images to a shorter side of 414 pixels and SLAKE images to a longer side of 414 pixels (Lanczos, JPEG quality 95), into `data/perturbations/coco/` and `data/perturbations/slake/`.
With Pillow 12.3.0, the version in `requirements.txt`, it gives our files byte for byte.
Each question takes its picture from the sorted file list of the pool, so adding or removing a file changes the picture of most questions.

### Check

```bash
for d in real-colon endovis kvasir; do python scripts/data/check_datasets.py configs/${d}_qwen3vl.yaml; done
```

This prints, for each dataset, the numbers of Table 1 of the paper: the videos, sequences or images (`groups`), the clip– or image–question pairs of the test split (`loaded`), the question types, and the accuracy of answering each of the 800 drawn questions with the most frequent reference answer of the same question (`majority`).
It also prints the frame sizes.

### Optional: how the test sets were made

The five scripts of `scripts/optional/` made the three test sets from the original releases.
You do not need them to reproduce the paper: the Hugging Face dataset holds what they made.
With Pillow 12.3.0, they give our files byte for byte.

**Kvasir-VQA (balanced).**
`kvasir/kvasir-vqa-balanced.jsonl` holds the 996 questions we built, on 818 images.
Kvasir-VQA-x1 rewrote the questions of Kvasir-VQA in a way that depends on the answer.
So we went back to the original Kvasir-VQA annotations, which every row of the Kvasir-VQA-x1 test split carries (Online Resource 1 of the paper).
The questions and their answer labels are those of Kvasir-VQA; the reference sentences were written from the labels, with one template per question.

```bash
python scripts/optional/download_kvasir.py
```

This saves the 818 images of the question set in `data/kvasir/images/`, from a fixed version of [Kvasir-VQA](https://huggingface.co/datasets/SimulaMet-HOST/Kvasir-VQA) on Hugging Face, with no account needed.
Each image is saved again as JPEG with Pillow's default quality, as in our download.
It downloads 1.5 GB, which stays in the Hugging Face cache until you delete it, and writes 57 MB.

The other two scripts rebuild the question set and compute how much the wording of Kvasir-VQA-x1's questions gives the answer away (87% against 71%, Online Resource 1).
Both read the test split of [Kvasir-VQA-x1](https://huggingface.co/datasets/SimulaMet/Kvasir-VQA-x1) from Hugging Face, at the version we used (1.6 MB), and need no images.

```bash
python scripts/optional/kvasir_build.py --out rebuilt.jsonl
```

```bash
python scripts/optional/kvasir_x1_wording.py
```

`rebuilt.jsonl` is identical to `data/kvasir/kvasir-vqa-balanced.jsonl`.

**REAL-Colon-VQA.**
`real-colon/real-colon-vqa_test.jsonl` is the test split of REAL-Colon-VQA: 1,721 questions on clips of the REAL-Colon videos 002-001, 002-002 and 002-011.
It is the file `datasets/real_colon_vqa/test/vqa_long_in_domain.jsonl` of [TemporalDoRA](https://github.com/LucaCarlini/TemporalDoRA).
Each clip is eight frames, every fourth frame of the video.
The frames come from [REAL-Colon](https://doi.org/10.25452/figshare.plus.22202866.v2).
To make them from the original release, download `002-001_frames.tar.gz`, `002-002_frames.tar.gz` and `002-011_frames.tar.gz` (32 GB) from REAL-Colon into one folder, then run

```bash
python scripts/optional/realcolon_frames.py --archives <that folder>
```

This reads each archive once and writes only the 11,307 frames that the questions use, into `data/real-colon/frames/`.
It resizes those of 002-001 and 002-002 from 1350 × 1080 to 518 × 414 pixels (Lanczos) and keeps those of 002-011 as they are, which gives the same files as the Hugging Face dataset.

**EndoVis18-VQA.**
We used the out-of-template version of EndoVis18-VQA released with QA-SNNE, whose questions reword the original templates.
It includes the frames, which come from the EndoVis 2018 challenge.

```bash
python scripts/optional/download_endovis.py
```

This downloads it from [Hugging Face](https://huggingface.co/datasets/DennisPolimi/QASNNE), at a fixed version (2.7 GB, which stays in the Hugging Face cache until you delete it).
It writes the three test sequences we used, 1, 5 and 16, to `data/endovis18/` (641 MB): the frames in `left_fr/` and the questions in `vqa/`.
The models are asked the questions in `vqa/Sentence`.

## Reproduce the analysis (CPU, about 15 minutes)

This reproduces the numbers of the paper, the values of its tables (Table 2, Tables S2 to S4, S7 and S8), and Figs. 3, 4 and S1 with the values they plot, from the released answers and score tables, without a GPU and without the test sets.

1. Download `answers.zip` (about 230 MB) and `scores.zip` (about 6 MB) from Zenodo (TODO DOI), and unzip them:

   ```bash
   unzip answers.zip -d results
   ```

   ```bash
   unzip scores.zip -d outputs
   ```

2. Run the analysis:

   ```bash
   bash analysis/run_all.sh
   ```

The printed numbers go into `analysis/out/` as `.txt` files, the values of each table and figure as CSV files in the same folder (see "From the paper to the scripts"), and Figs. 3, 4 and S1 into `analysis/figures/`, as PDF and PNG.

## Reproduce everything

```bash
for c in configs/{real-colon,endovis,kvasir}_*.yaml; do python scripts/run/run.py "$c"; done
```

```bash
export GEMINI_API_KEY=<your key>
bash scripts/score/score_all.sh
```

```bash
bash analysis/run_all.sh
```

| Step | Script | Writes | Needs |
|---|---|---|---|
| Answers | `scripts/run/run.py`, once per config | `results/<run_id>/`: for each question and condition, one greedy answer and ten sampled answers | a GPU, the data, the model weights |
| Judge | `scripts/score/judge_gemini.py --model gemini-3.8-flash`, through `score_all.sh` | a `_judged.jsonl` copy of each answer file, with a verdict on every greedy answer | a Gemini API key |
| Accuracy, text metrics, uncertainty, AUROC | `scripts/score/accuracy_per_condition.py`, `text_metrics.py`, `uncertainty.py`, `uncertainty_auroc.py`, through `score_all.sh` | `outputs/` | a GPU for the NLI model |
| Analysis | `analysis/run_all.sh` | `analysis/out/`: the printed numbers, and the values of the tables and figures as CSV; `analysis/figures/`: Figs. 3, 4 and S1 | CPU |

`score_all.sh` first moves the 15 answer files into the layout of the released answers (`results/<dataset>/<dataset>__<model>.jsonl`), and then runs the other steps on each.

Good to know:
- The 800 questions of each dataset are drawn by the code with a fixed seed, so every model and condition gets the same questions.
- The seeds of the pixel shuffle, the frame shuffle and the sampled answers depend on the `run_id` of each config, so keep the run ids to get the same inputs.
- Greedy answers are reproducible on the same hardware and software, but can differ slightly on another GPU.
- The judge is an API model, so a new judging can differ slightly from ours: two judgings of the same 73,995 answers agreed on 98.1% (Cohen's κ = 0.97). The released verdicts are those of the paper.


## Answer files

Each line of an answer file is one answer, in JSON. The main fields:

| Field | Meaning |
|---|---|
| `key` | unique id of the row |
| `run_id`, `dataset`, `model` | the run, the dataset and the model |
| `sample_id`, `question_type`, `group_id` | the question, its type, and the video, sequence or image it belongs to |
| `question`, `reference`, `reference_aliases` | the question, the reference answer and the other accepted answers |
| `condition` | the input condition; `baseline` is the original input |
| `frame_ids` | the frames, or the substitute picture, that the model saw |
| `sampled` | `false` for the greedy answer, `true` for the ten sampled answers |
| `text` | the answer |
| `token_ids`, `token_logprobs`, `token_entropies`, `top5` | per-token values, on greedy answers only |
| `verdict`, `judge_model` | the judge's label (correct, partial, incorrect or abstained), on greedy answers of judged files; 13 greedy answers have none, because the judge's reply was empty or blocked |

## Licence

- Code: MIT (TODO: confirm), see `LICENSE`.
- The test sets on Hugging Face: `kvasir/` CC BY-NC 4.0, like Kvasir-VQA and Kvasir-VQA-x1, from which it is built; `real-colon/` CC BY-NC-SA 4.0, like REAL-Colon; `endovis18/` the terms of its sources. The dataset card gives the details.
- The Zenodo record (answers and score tables): CC BY-NC-SA 4.0.
- Figs. 1 and 2 (`assets/fig_pipeline.png` and `assets/fig_example.png`): the code licence does not cover their frames and pictures, which come from REAL-Colon, EndoVis 2018, Kvasir-VQA, COCO and SLAKE and keep their own licences.
- The datasets keep their own licences: Kvasir-VQA and Kvasir-VQA-x1 (CC BY-NC 4.0), REAL-Colon (see its Figshare record), EndoVis 2018 (the challenge's terms), COCO (images under the Flickr terms of use) and SLAKE.

## Citation

TODO: BibTeX of the paper.

If you use the data, please also cite the datasets, as in the paper: REAL-Colon, SurgViVQA (REAL-Colon-VQA), EndoVis18-VQA, the EndoVis 2018 challenge, QA-SNNE (the out-of-template EndoVis18-VQA questions), Kvasir-VQA, Kvasir-VQA-x1, COCO and SLAKE.
