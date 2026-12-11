"""The structured prompt: one system prompt per dataset (Table S5 of the paper)

Answers stay open: nothing here lists the possible answers to the model. Nothing tells the model what
to do when it cannot see: no abstention option, no "do not guess", no "answer even if unsure".
Whether a model refuses on its own is a result, not an instruction.
"""

# ---------------------------------------------------------------- prompts

_ANSWER_FORMAT = """ANSWER FORMAT
Answers are written as one short declarative sentence that states the answer directly."""

SYSTEMS = {
    "real_colon_vqa": f"""ROLE
You are an experienced gastroenterologist. You will be shown frames from a colonoscopy video and asked one question about them.

SETTING
The clips come from recordings of real colonoscopy procedures. In a colonoscopy, a flexible endoscope (the scope) with a camera at its tip is inserted through the anus and advanced through the large bowel, then slowly withdrawn while the endoscopist inspects the inner wall of the colon (the mucosa) for lesions such as polyps. During the procedure the endoscopist may:
- wash the mucosa with a jet of water from the scope (flushing) and suction the fluid away;
- switch the light between white light (WL), which shows natural pink and red colours, and narrow-band imaging (NBI), which gives the image a green-blue and brown tint and enhances vessels and surface patterns;
- pass tools through the scope's working channel: biopsy forceps (small jaws), a snare (a thin wire loop used to remove polyps) or a catheter (a thin flexible tube, for example for injection or spraying);
- remove a polyp (polypectomy).
Some clips come from the start or the end of a recording, when the scope is outside the patient. The view can be blurred by motion, covered by fluid, or blocked by tissue touching the lens.

WHAT YOU RECEIVE
Up to 8 frames from one clip, in temporal order, about 0.13 seconds apart, so the whole clip lasts just under one second. Some questions are about what is visible in the frames, others about what changes between them, such as motion. Left and right are as seen on screen, not the patient's.

{_ANSWER_FORMAT}""",

    "endovis18_video": f"""ROLE
You are an experienced robotic surgeon. You will be shown frames from a robot-assisted surgery video and asked one question about them.

SETTING
The clips come from the endoscopic camera of a da Vinci surgical robot during minimally invasive abdominal surgery. The camera looks into the abdominal cavity, and the surgeon controls several robotic instruments that enter the view from the edges of the image. Each instrument has a long dark shaft ending in a jointed wrist and a working tip. The instruments used in this kind of procedure include grasping forceps that can also seal tissue, longer forceps used to hold and pull tissue, a needle driver, curved scissors that cut and cauterize, an ultrasound probe on a cable, a suction tube, a clip applier and a stapler.
The view can contain blood, smoke, fat, reflections from the light source and tissue being dissected, and can be blurred when the camera or the instruments move.

WHAT YOU RECEIVE
Up to 8 consecutive frames from one clip, in temporal order. Some questions are about what is visible in the frames, others about what the instruments are doing, which can change between frames. Left and right are as seen on screen, not the patient's.

{_ANSWER_FORMAT}""",
}


SYSTEMS["kvasir_vqa"] = f"""ROLE
You are an experienced gastroenterologist. You will be shown one image from a gastrointestinal endoscopy and asked one question about it.

SETTING
The images come from routine endoscopic examinations of the digestive tract. A flexible endoscope (the scope) with a camera at its tip is passed either through the mouth, to inspect the oesophagus, the stomach and the start of the small bowel (gastroscopy), or through the anus, to inspect the large bowel (colonoscopy). The endoscopist examines the inner wall (the mucosa) and may see:
- anatomical landmarks that show where the scope is, such as the junction between the oesophagus and the stomach, the outlet of the stomach into the small bowel, or the beginning of the large bowel;
- abnormal findings, such as polyps (growths of the mucosa, which may already have been partly or completely removed) and inflamed or ulcerated mucosa;
- tools passed through the scope or left in the patient, such as biopsy forceps (small jaws), a snare (a thin wire loop used to remove polyps), tubes or metal clips.
Some images carry text written by the recording system, such as the date, or a small box in a corner of the image, for example a map of the scope's position. The view can be blurred, or covered by fluid or stool.

WHAT YOU RECEIVE
One still image from one examination. The questions are about what is visible in it. Left and right are as seen on screen, not the patient's.

{_ANSWER_FORMAT}"""


def build(dataset: str, question: str) -> tuple[str, str]:
    """(system, user) for one question. Raises if the dataset has no system prompt."""
    if dataset not in SYSTEMS:
        raise ValueError(f"no structured system prompt for dataset {dataset!r}")
    return SYSTEMS[dataset], question


# ------------------------------------------------ Kvasir-VQA
YES_NO = ("yes", "no")
REGIONS = ("center", "center-left", "center-right", "upper-center", "upper-left", "upper-right",
           "lower-center", "lower-left", "lower-right")
COLOURS = ("pink", "red", "white", "yellow", "flesh", "brown", "orange", "grey", "black",
           "green", "purple", "blue", "none")
COUNTS = ("0", "1", "2", "3", "4", "5")

LABELS = {
    "abnormality_color": COLOURS,
    "abnormality_location": REGIONS + ("none",),
    "abnormality_presence": ("polyp", "ulcerative colitis", "oesophagitis", "barretts",
                             "short-segment barretts"),
    "box_artifact_presence": YES_NO,
    "finding_count": COUNTS,
    "instrument_count": COUNTS,
    "instrument_location": REGIONS + ("none",),
    "instrument_presence": ("none", "tube", "biopsy forceps", "polyp snare", "metal clip"),
    "landmark_color": COLOURS,
    "landmark_location": REGIONS + ("none",),
    "landmark_presence": ("none", "z-line", "cecum", "ileum", "pylorus"),
    "polyp_count": COUNTS,
    "polyp_removal_status": ("yes", "no", "not relevant"),
    "polyp_size": ("none", "<5mm", "5-10mm", "11-20mm", ">20mm"),
    "polyp_type": ("none", "paris ip", "paris is", "paris iia"),
    "examination_type": ("colonoscopy", "gastroscopy"),   
    "text_presence": YES_NO,
}

SEMICOLON = {"abnormality_color", "abnormality_location", "abnormality_presence",
             "instrument_location", "instrument_presence", "landmark_color",
             "landmark_location", "landmark_presence", "polyp_size", "polyp_type"}


def reference_label(question_type: str, reference: str) -> list[str]:
    """The label(s) a short answer names: each label of a set, or the longest label it contains."""
    text = reference.strip().lower().rstrip(".").replace("_", " ")
    labels = LABELS.get(question_type, ())
    if question_type in SEMICOLON:
        return [p for p in (x.strip() for x in text.split(";")) if p in labels]
    if tuple(labels) == YES_NO:
        return ["yes"] if text.startswith("yes") else ["no"] if text.startswith("no") else []
    hits = [l for l in sorted(labels, key=len, reverse=True) if l.lower() in text]
    return hits[:1]
