"""
common/odir_labels.py
Per-eye label derivation for ODIR-5K.

The N/D/G/C/A/H/M/O columns of ODIR-5K (and of the Kaggle `full_df.csv`) are PATIENT-level:
both eye images of a patient carry the same vector, so a healthy eye of a diabetic patient is
labelled "Diabetes". For an image-level benchmark each image must be labelled from its OWN
diagnostic keywords (`Left-Diagnostic Keywords` / `Right-Diagnostic Keywords`).

Keyword -> category rules follow the ODIR-5K annotation scheme:
  N  normal fundus
  D  any diabetic / (non)proliferative retinopathy
  G  glaucoma (incl. suspected glaucoma)
  C  cataract
  A  age-related macular degeneration (dry / wet)
  H  hypertensive retinopathy
  M  pathological myopia / myopic retinopathy / myopic maculopathy
  O  every other abnormal finding
Non-diagnostic image-quality tokens are ignored. Images whose keywords map to exactly ONE
category are kept (single-label multiclass benchmark); images with 0 or >1 categories, or that
are not fundus images, are dropped.
"""

from __future__ import annotations

CATEGORIES = ["N", "D", "G", "C", "A", "H", "M", "O"]
CLASS_NAMES = ["Normal", "Diabetes", "Glaucoma", "Cataract", "AMD", "Hypertension", "Myopia", "Other"]

IGNORE_TOKENS = {
    "lens dust", "low image quality", "image offset", "optic disk photographically invisible",
}
REJECT_TOKENS = {"no fundus image", "anterior segment image"}


def keyword_to_category(token: str) -> str | None:
    t = token.strip().lower()
    if not t or t in IGNORE_TOKENS:
        return None
    if t == "normal fundus":
        return "N"
    if "hypertensive retinopathy" in t:
        return "H"
    if ("diabetic retinopathy" in t or "proliferative retinopathy" in t
            or "nonproliferative retinopathy" in t or "non proliferative retinopathy" in t):
        return "D"
    if "glaucoma" in t:
        return "G"
    if "cataract" in t:
        return "C"
    if "age-related macular degeneration" in t:
        return "A"
    if "pathological myopia" in t or "myopia retinopathy" in t or "myopic maculopathy" in t:
        return "M"
    return "O"


def eye_label(keywords: str) -> tuple[int | None, str]:
    """
    Returns (class_index or None, reason). reason in {"ok", "rejected", "no_category", "multi_category"}.
    """
    tokens = [t.strip() for t in str(keywords).replace("，", ",").split(",")]
    if any(t.lower() in REJECT_TOKENS for t in tokens):
        return None, "rejected"
    cats = {c for c in (keyword_to_category(t) for t in tokens) if c is not None}
    if len(cats) == 0:
        return None, "no_category"
    if len(cats) > 1:
        return None, "multi_category"
    return CATEGORIES.index(cats.pop()), "ok"


def row_keywords(row) -> str:
    """Selects the keyword column matching the eye of this full_df.csv row."""
    fname = str(row["filename"]).lower()
    return row["Left-Diagnostic Keywords"] if "left" in fname else row["Right-Diagnostic Keywords"]
