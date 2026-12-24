"""Build notebooks/food101_dl_summary.ipynb from cell sources (keeps the notebook diff-friendly)."""

import csv
import sys
from pathlib import Path

import nbformat as nbf

# Human-review decisions from the run-3 pilot (notebooks/pilot_clean_train.ipynb):
# the user looked at every candidate grid and decided remove / relabel / keep.
_P3 = Path(__file__).resolve().parents[1] / "outputs" / "pilot3"
with open(_P3 / "review_candidates.csv", encoding="utf-8") as f:
    _CAND = {r["review_id"]: r for r in csv.DictReader(f)}
with open(_P3 / "human_review.csv", encoding="utf-8") as f:
    HUMAN_REVIEW = [(_CAND[r["review_id"]]["rel"], r["decision"], r["new_label"])
                    for r in csv.DictReader(f)]
with open(_P3 / "color_candidates.csv", encoding="utf-8") as f:
    COLOR_RELS = [r["rel"] for r in csv.DictReader(f)]

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ---------------------------------------------------------------- 0. Title
md(r"""
# זיהוי מנה מתמונה — מטלת סיכום Deep Learning (Food-101, 10 מנות)

<a href="https://colab.research.google.com/github/ABERsara/food101-dl-summary/blob/main/notebooks/food101_dl_summary.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

**המשימה:** סיווג תמונה של מנה ל-1 מתוך 10 מנות שנראות דומות מאוד זו לזו.
**הערך המוצרי:** רכיב "זהה את המנה מתמונה" לאפליקציית תזונה / משלוחים / מתכונים.

**הדאטהסט:** Food-101 (Bossard et al., ECCV 2014) — ב-Kaggle: https://www.kaggle.com/datasets/kmader/food41 .
ההורדה כאן דרך `torchvision.datasets.Food101` (אותו דאטהסט, אותו פיצול רשמי, בלי טוקן).
לפי מחברי הדאטהסט, סט ה-Train **לא נוקה בכוונה** (צבעים קיצוניים ותיוגים שגויים) — זה ה"לכלוך" האמיתי שמנקים כאן.

**מבנה (Ablation של 4 שלבים מצטברים):** 1 Baseline (נתונים גולמיים, backbone קפוא) → 2 אחרי ניקוי → 3 אחרי Augmentation → 4 Fine-Tuning מלא.
הרצה: ב-Colab עם GPU (T4) — `Runtime → Run all`. זמן משוער: ~70–90 דקות.
""")

# ---------------------------------------------------------------- 1. Setup
md("""
## 1. Setup — סביבה, חבילות וגרסאות
ב-Colab לא מתקינים מחדש את torch/torchvision (משתמשים במותקנים); מתקינים רק את מה שחסר, בגרסאות נעוצות.
""")
code(r"""
import os
import subprocess
import sys

SMOKE = os.environ.get("SMOKE") == "1"  # tiny synthetic run for CI / local checks
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "imagehash==5.0.3"],
        check=True,
    )
print("SMOKE =", SMOKE, "| IN_COLAB =", IN_COLAB)
""")
code(r"""
import copy
import hashlib
import io
import json
import math
import platform
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import torch
import torchvision
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms as T
from torchvision.models import EfficientNet_B2_Weights, efficientnet_b2
from torchvision.transforms import v2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
VERSIONS = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "imagehash": imagehash.__version__,
    "scikit-learn": sklearn.__version__,
    "seaborn": sns.__version__,
    "matplotlib": matplotlib.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
}
for k, v in VERSIONS.items():
    print(f"{k:>13}: {v}")
if IN_COLAB and DEVICE.type != "cuda":
    print("⚠️ אין GPU! Runtime → Change runtime type → T4 GPU, ואז Run all מחדש.")
""")

# ---------------------------------------------------------------- 2. Config
md("""
## 2. Config — כל הקבועים במקום אחד
`SHOW_DIRTY_IDX` / `SHOW_ERROR_IDX` — בחירה **ידנית** של תמונות לשקפים מתוך גריד המועמדים (אוכל בלבד, בלי אנשים).
""")
code(r"""
CLASSES = [
    "steak", "filet_mignon", "prime_rib",
    "pancakes", "french_toast", "waffles",
    "chocolate_cake", "chocolate_mousse",
    "cheesecake", "strawberry_shortcake",
]
NUM_CLASSES = len(CLASSES)
SEED = 42
# Run 3 (21.12, user-approved after the pilot): EfficientNet-B2 at 288 in ALL four stages.
IMG_SIZE = 96 if SMOKE else 288  # SMOKE: small, CPU-friendly
BATCH_SIZE = 16 if SMOKE else 64
EPOCHS_PROBE = 1 if SMOKE else 15  # stages 1-3 (frozen backbone)
EPOCHS_FT = 1 if SMOKE else 25  # stage 4 (full fine-tuning)
LR_HEAD = 1e-3
LR_BACKBONE_TOP = 3e-4  # stage 4: layer-wise LR, top block; each lower block x LLRD
LLRD = 0.8
WEIGHT_DECAY = 1e-4  # stages 1-3
WEIGHT_DECAY_FT = 0.02  # stage 4
MIX_P = 0.5  # stage 4: share of batches that get MixUp or CutMix
LABEL_SMOOTHING_FT = 0.1
WARMUP_EPOCHS_FT = 1
N_TRAIN_PER_CLASS = 9 if SMOKE else 600  # rest of the official train -> Val

# cleaning thresholds (SPEC §4)
MIN_SIDE = 64
MAX_ASPECT = 3.0
MIN_PIX_STD = 5.0
PHASH_MAX_DIST = 4
OUTLIER_Z = 3.0

USE_DRIVE = True  # Colab: keep outputs + checkpoints on Google Drive (survives disconnects)
RESUME = True  # skip a stage whose results already exist
SHOW_DIRTY_IDX = None  # e.g. [0, 3, 5, 7, 9, 12] after looking at cleaning_review_candidates.png
SHOW_ERROR_IDX = [0, 6, 14]  # picked by hand from run 3 error_candidates.png (food only)
NUM_WORKERS = min(4, os.cpu_count() or 2) if DEVICE.type == "cuda" else 0

if IN_COLAB:
    if USE_DRIVE:
        from google.colab import drive

        drive.mount("/content/drive")
        PROJECT_DIR = Path("/content/drive/MyDrive/food101-dl-summary-run3")
    else:
        PROJECT_DIR = Path("/content/food101-dl-summary")
    DATA_DIR = Path("/content/data")  # local disk: much faster than Drive
else:
    PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    DATA_DIR = PROJECT_DIR / "data"
OUT = PROJECT_DIR / "outputs" / "smoke" if SMOKE else PROJECT_DIR / "outputs"
FIG = OUT / "figures"
CKPT = OUT / "checkpoints"
for d in (DATA_DIR, FIG, CKPT):
    d.mkdir(parents=True, exist_ok=True)
print("outputs ->", OUT)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


set_seed()
sns.set_theme(style="whitegrid")
""")

# ---------------------------------------------------------------- 2b. human review
md("""
## 2b. החלטות הבדיקה האנושית (מה-Pilot, ריצה 3)
כל שורה: `(קובץ, פעולה, תווית חדשה)`. נבחרו **ידנית** מתוך גרידי המועמדים — ראו `outputs/pilot3/` ו-`logs/phase-2-pilot.md`.
`COLOR_RELS` — מועמדי צבע קיצוני שנבדקו בעין והוחלט **להשאיר**.
""")
code("HUMAN_REVIEW = [\n" + "".join(f"    {t!r},\n" for t in HUMAN_REVIEW) + "]\n"
     + "COLOR_RELS = [\n" + "".join(f"    {r!r},\n" for r in COLOR_RELS) + "]\n"
     + 'print(len(HUMAN_REVIEW), "human decisions |", len(COLOR_RELS), "colour candidates kept")')

# ---------------------------------------------------------------- 3. Data
md("""
## 3. Data — הורדה, 10 המנות, ופיצול Train / Val / Test
- Test = ה-Test הרשמי (נוקה ידנית ע"י המחברים) — **לא נוגעים בו**, זהה בכל 4 השלבים.
- מתוך ה-Train הרשמי: 600 לכל מנה ל-Train ו-150 ל-Val (stratified, `seed=42`). הפיצול נעשה **פעם אחת לפני הניקוי** ונשמר ל-`splits.csv`.
- במצב SMOKE נוצר דאטהסט סינתטי קטן עם "לכלוך" מכוון (קובץ פגום, כפיל, גווני אפור, תמונה חד-גונית, תמונה זעירה, תיוג שגוי).
""")
code(r"""
def make_smoke_data(root):
    # Synthetic stand-in for Food-101 with the same folder layout + deliberate dirt.
    base = root / "food-101"
    if (base / "meta" / "train.json").exists():
        return base
    rng = np.random.default_rng(SEED)
    colors = rng.integers(30, 225, size=(NUM_CLASSES, 3))
    meta = {"train": {}, "test": {}}
    for split, n in (("train", 12), ("test", 4)):
        for c, name in enumerate(CLASSES):
            (base / "images" / name).mkdir(parents=True, exist_ok=True)
            meta[split][name] = []
            for i in range(n):
                noise = rng.normal(0, 40, (80, 96, 3))
                arr = np.clip(colors[c] + noise, 0, 255).astype(np.uint8)
                rel = f"{name}/{split}_{i}"
                Image.fromarray(arr).save(base / "images" / f"{rel}.jpg", quality=90)
                meta[split][name].append(rel)
    img = base / "images"
    (img / CLASSES[0] / "train_0.jpg").write_bytes(b"")  # corrupted (0 bytes)
    Image.open(img / CLASSES[1] / "train_0.jpg").convert("L").save(img / CLASSES[1] / "train_0.jpg")
    # exact Train<->Test duplicate
    shutil.copy(img / CLASSES[2] / "test_0.jpg", img / CLASSES[2] / "train_0.jpg")
    Image.new("RGB", (96, 80), (120, 120, 120)).save(img / CLASSES[3] / "train_0.jpg")  # flat
    Image.new("RGB", (40, 40), (10, 200, 10)).save(img / CLASSES[4] / "train_0.jpg")  # too small
    wrong = np.clip(colors[6] + rng.normal(0, 40, (80, 96, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(wrong).save(img / CLASSES[5] / "train_0.jpg")  # looks like class 6
    (base / "meta").mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        (base / "meta" / f"{split}.json").write_text(json.dumps(meta[split]))
    return base


if SMOKE:
    BASE = make_smoke_data(DATA_DIR)
else:
    torchvision.datasets.Food101(root=DATA_DIR, split="train", download=True)  # ~5GB, once
    BASE = DATA_DIR / "food-101"


def load_meta(split):
    meta = json.loads((BASE / "meta" / f"{split}.json").read_text())
    return {c: meta[c] for c in CLASSES}


rng = np.random.default_rng(SEED)
rows = []
for c_idx, c in enumerate(CLASSES):
    rels = sorted(load_meta("train")[c])
    perm = rng.permutation(len(rels))
    for k, j in enumerate(perm):
        rows.append((rels[j], "train" if k < N_TRAIN_PER_CLASS else "val", c_idx))
    for rel in sorted(load_meta("test")[c]):
        rows.append((rel, "test", c_idx))
df = pd.DataFrame(rows, columns=["rel", "split", "label_raw"])
df["path"] = [str(BASE / "images" / f"{r}.jpg") for r in df["rel"]]
df["class_raw"] = [CLASSES[i] for i in df["label_raw"]]
print(df.groupby("split").size().to_string())
""")

# ---------------------------------------------------------------- 4. EDA
md("""
## 4. EDA — סטטיסטיקת תמונות (מעבר יחיד על כל הקבצים)
לכל תמונה: האם נפתחת, מצב צבע, רוחב/גובה, יחס גובה-רוחב, בהירות, סטיית תקן של פיקסלים, MD5 ו-perceptual hash (לכפילויות).
""")
code(r"""
def img_stats(path):
    r = {"path": path}
    try:
        b = Path(path).read_bytes()
        r["md5"] = hashlib.md5(b).hexdigest()
        r["bytes"] = len(b)
        with Image.open(io.BytesIO(b)) as im:
            im.verify()
        with Image.open(io.BytesIO(b)) as im:
            r["mode"] = im.mode
            r["width"], r["height"] = im.size
            rgb = im.convert("RGB")
        small = rgb.copy()
        small.thumbnail((128, 128))
        a = np.asarray(small, dtype=np.float32)
        r["brightness"] = float(a.mean())
        r["pix_std"] = float(a.std())
        r["phash"] = str(imagehash.phash(rgb))
        r["ok"] = True
    except Exception as e:  # unreadable / truncated / empty file
        r["ok"] = False
        r["error"] = type(e).__name__
    return r


stats_csv = OUT / "image_stats.csv"
if RESUME and stats_csv.exists():
    stats = pd.read_csv(stats_csv, dtype={"phash": str})
else:
    with ThreadPoolExecutor(max_workers=8) as ex:
        stats = pd.DataFrame(list(ex.map(img_stats, df["path"])))
    stats.to_csv(stats_csv, index=False)
df = df.merge(stats, on="path", how="left")
df["aspect"] = df[["width", "height"]].max(axis=1) / df[["width", "height"]].min(axis=1)
print("unreadable files:", int((~df["ok"].astype(bool)).sum()))
print(df.groupby("split")["mode"].value_counts().to_string())

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
d_train = df[(df["split"] == "train") & df["ok"].astype(bool)]
for ax, col, title in zip(
    axes.ravel(),
    ["width", "height", "aspect", "brightness"],
    ["Width (px)", "Height (px)", "Aspect ratio (long/short)", "Mean brightness (0-255)"],
):
    sns.histplot(d_train[col], bins=40, ax=ax, color="#4C72B0")
    ax.set_title(title)
fig.suptitle("Raw Train — image statistics (F3)")
fig.tight_layout()
fig.savefig(FIG / "eda_image_stats.png", dpi=150)
plt.show()
plt.close(fig)
""")

# ---------------------------------------------------------------- 5. Utilities
md("""
## 5. Utilities — Dataset, מודל, לולאת אימון והערכה
- **מודל:** EfficientNet-B2 עם משקולות ImageNet (`EfficientNet_B2_Weights.IMAGENET1K_V1`), head חדש: `Linear(1408, 10)`, קלט 288×288 (הרזולוציה של המשקולות).
  נבחר אחרי ה-Pilot (ריצה 3): על ה-Val, B2 עם המתכון החזק נתן 83.1% מול 81.5% ל-B0 באותו מתכון. ~9.1M פרמטרים — עדיין מתאים ל-GPU חינמי ולטלפון.
  **אותו מודל ואותה רזולוציה בכל 4 השלבים**, כולל ה-Baseline — כך ההשוואה הוגנת.
- **Augmentation — רק ל-Train:** `RandomResizedCrop(scale=0.35–1)`, `HorizontalFlip`, `TrivialAugmentWide` (בלי שינוי גוון חזק). בשלב 4 גם MixUp/CutMix בחצי מה-batches.
  Val/Test: רק Resize + CenterCrop + Normalize.
- בשלבים 1–2 (backbone קפוא, בלי augmentation) ה-backbone מחשב לכל תמונה אותו וקטור בכל epoch, ולכן מחשבים את ה-features **פעם אחת** ומאמנים עליהם את ה-head — זה שקול מתמטית ל-linear probe, ופשוט מהיר הרבה יותר.
""")
code(r"""
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
eval_tf = T.Compose([
    T.Resize(IMG_SIZE * 256 // 224),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
train_aug_tf = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.35, 1.0)),
    T.RandomHorizontalFlip(),
    T.TrivialAugmentWide(),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


FEAT_DIM = 1408  # EfficientNet-B2 embedding size
MIXER = v2.RandomChoice([v2.CutMix(num_classes=NUM_CLASSES), v2.MixUp(num_classes=NUM_CLASSES)])


class ImageDS(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = list(paths), list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, int(self.labels[i])


def loader(paths, labels, tf, shuffle):
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(ImageDS(paths, labels, tf), batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda", generator=g)


def build_model():
    weights = None if SMOKE else EfficientNet_B2_Weights.IMAGENET1K_V1
    m = efficientnet_b2(weights=weights)
    m.classifier[1] = nn.Linear(FEAT_DIM, NUM_CLASSES)  # keeps the original Dropout(0.3)
    return m.to(DEVICE)


@torch.no_grad()
def extract_features(model, paths):
    model.eval()
    feats = []
    for x, _ in loader(paths, [0] * len(paths), eval_tf, shuffle=False):
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            f = model.avgpool(model.features(x.to(DEVICE))).flatten(1)
        feats.append(f.float().cpu())
    return torch.cat(feats).numpy()


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    loss, ys, probs = 0.0, [], []
    for x, y in dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            out = model(x)
        loss += crit(out.float(), y).item()
        ys.append(y.cpu())
        probs.append(out.float().softmax(1).cpu())
    y_true, p = torch.cat(ys).numpy(), torch.cat(probs).numpy()
    y_pred = p.argmax(1)
    return {
        "loss": loss / len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "y_true": y_true, "y_pred": y_pred, "probs": p,
    }


def fit(model, train_dl, val_dl, param_groups, epochs, set_train_mode,
        label_smoothing=0.0, warmup_epochs=0, tag="", weight_decay=WEIGHT_DECAY, mix_p=0.0):
    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    total, warm = epochs * len(train_dl), warmup_epochs * len(train_dl)

    def lr_lambda(step):
        if warm and step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_f1")}
    best = (-1.0, 0, None)
    for ep in range(epochs):
        set_train_mode(model)
        tl, tc, n = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            if mix_p and random.random() < mix_p:
                x, y = MIXER(x, y)  # soft labels (batch, NUM_CLASSES)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                out = model(x)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == (y.argmax(1) if y.ndim > 1 else y)).sum().item()
            n += len(y)
        ev = evaluate(model, val_dl)
        for k, v in (("train_loss", tl / n), ("train_acc", tc / n), ("val_loss", ev["loss"]),
                     ("val_acc", ev["accuracy"]), ("val_f1", ev["macro_f1"])):
            hist[k].append(float(v))
        if ev["macro_f1"] > best[0]:
            best = (ev["macro_f1"], ep + 1, copy.deepcopy(model.state_dict()))
        print(f"[{tag}] epoch {ep + 1:>2}/{epochs} train_loss={tl / n:.3f} acc={tc / n:.3f} | "
              f"val_loss={ev['loss']:.3f} acc={ev['accuracy']:.3f} f1={ev['macro_f1']:.3f}")
    model.load_state_dict(best[2])
    print(f"[{tag}] best epoch by Val macro-F1: {best[1]} (F1={best[0]:.3f})")
    return hist, best[1]


def head_only():
    return nn.Sequential(nn.Dropout(0.3), nn.Linear(FEAT_DIM, NUM_CLASSES)).to(DEVICE)


def feat_loader(X, y, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, generator=g)


def save_stage(k, name, hist, best_epoch, ev, test_paths):
    res = {
        "stage": k, "name": name, "best_epoch": best_epoch, "history": hist,
        "test": {
            "accuracy": float(ev["accuracy"]), "macro_f1": float(ev["macro_f1"]),
            "report": classification_report(ev["y_true"], ev["y_pred"], target_names=CLASSES,
                                            output_dict=True, zero_division=0),
            "confusion_norm": confusion_matrix(ev["y_true"], ev["y_pred"], normalize="true",
                                               labels=list(range(NUM_CLASSES))).tolist(),
        },
        "y_true": ev["y_true"].tolist(), "y_pred": ev["y_pred"].tolist(),
        "conf": ev["probs"].max(1).tolist(), "test_paths": list(test_paths),
    }
    (OUT / f"stage{k}.json").write_text(json.dumps(res))
    print(f"Stage {k} ({name}) — TEST accuracy={res['test']['accuracy']:.4f} "
          f"macro-F1={res['test']['macro_f1']:.4f}")
    return res


def load_stage(k):
    p = OUT / f"stage{k}.json"
    return json.loads(p.read_text()) if RESUME and p.exists() else None


def plot_curves(res):
    h = res["history"]
    ep = range(1, len(h["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ep, h["train_loss"], "o-", label="Train")
    axes[0].plot(ep, h["val_loss"], "o-", label="Val")
    axes[0].set(title="Loss", xlabel="Epoch")
    axes[1].plot(ep, h["train_acc"], "o-", label="Train")
    axes[1].plot(ep, h["val_acc"], "o-", label="Val")
    axes[1].set(title="Accuracy", xlabel="Epoch")
    for ax in axes:
        ax.legend()
    fig.suptitle(f"Stage {res['stage']} — {res['name']} (learning curves)")
    fig.tight_layout()
    fig.savefig(FIG / f"learning_curves_stage{res['stage']}.png", dpi=150)
    plt.show()
    plt.close(fig)


def show_grid(items, path, title, ncols=6):
    # items: list of (image_path, caption). Food images only — checked by eye before slides.
    if not items:
        print("no images to show for", path.name)
        return
    nrows = math.ceil(len(items) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.2 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (p, cap) in zip(axes.ravel(), items):
        with Image.open(p) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(cap, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
""")

# ---------------------------------------------------------------- features + stage 1
md("""
## 6. Stage 1 — Baseline (נתונים גולמיים, backbone קפוא, בלי augmentation)
"התוצאות הראשוניות לפני שעשינו ניקוי": המודל ה-Pre-trained + head מאומן על ה-Train הגולמי.
(קבצים שלא נפתחים בכלל לא יכולים להיכנס לרשת — רק הם לא נכללים כאן.)
""")
code(r"""
set_seed()
backbone = build_model()
readable = df[df["ok"].astype(bool)].reset_index(drop=True)
feat_file = CKPT / "features.npz"
if RESUME and feat_file.exists():
    z = np.load(feat_file, allow_pickle=True)
    FEATS = dict(zip(z["paths"], z["X"]))
else:
    X_all = extract_features(backbone, readable["path"])
    np.savez(feat_file, paths=np.array(readable["path"]), X=X_all)
    FEATS = dict(zip(readable["path"], X_all))
print("features:", len(FEATS), "x", next(iter(FEATS.values())).shape[0])

test_df = readable[readable["split"] == "test"]
X_te = np.stack([FEATS[p] for p in test_df["path"]])
y_te = test_df["label_raw"].to_numpy()


def run_feature_stage(k, name, tr, va):
    res = load_stage(k)
    if res:
        print(f"Stage {k} loaded from disk (RESUME).")
        return res
    set_seed()
    head = head_only()
    X_tr = np.stack([FEATS[p] for p in tr["path"]])
    X_va = np.stack([FEATS[p] for p in va["path"]])
    hist, best_ep = fit(head, feat_loader(X_tr, tr["label"].to_numpy(), True),
                        feat_loader(X_va, va["label"].to_numpy(), False),
                        [{"params": head.parameters(), "lr": LR_HEAD}], EPOCHS_PROBE,
                        set_train_mode=lambda m: m.train(), tag=f"stage{k}")
    ev = evaluate(head, feat_loader(X_te, y_te, False))
    torch.save(head.state_dict(), CKPT / f"stage{k}_head.pt")
    return save_stage(k, name, hist, best_ep, ev, test_df["path"])


raw = readable.assign(label=readable["label_raw"])
R1 = run_feature_stage(1, "Baseline (raw data)", raw[raw["split"] == "train"],
                       raw[raw["split"] == "val"])
plot_curves(R1)
""")

# ---------------------------------------------------------------- cleaning
md("""
## 7. ניקוי נתונים (Train + Val בלבד — Test לא נוגעים)
1. **פגומים:** לא נפתח / 0 bytes / צלע קצרה < 64px → הסרה. **מצב צבע** שאינו RGB → המרה (לא הסרה).
2. **חריגים סטטיסטיים:** יחס גובה-רוחב > 3 או תמונה כמעט חד-גונית (std < 5) → הסרה.
3. **כפילויות:** MD5 (זהות מלאה) + perceptual hash (Hamming ≤ 4). Train↔Val/Test → מוסר מה-Train; Val↔Test → מוסר מה-Val. בתוך אותה קבוצה נשאר עותק אחד.
4. **תיוג שגוי — מכונה מציעה, אדם מחליט (ריצה 3):** ב-Pilot (`notebooks/pilot_clean_train.ipynb`) מודל עזר — Fine-Tuning קצר של EfficientNet-B0, 5-fold, הסתברויות **out-of-fold** — ו-`cleanlab` סימנו מועמדים (819 = 13.7% מה-Train). 240 החשודים ביותר עברו **בדיקה אנושית** בגרידים; רק מה שהבודקת סימנה מוסר (לא אוכל / לא אחת מ-10 המנות) או מתויג מחדש (ברור שזו מנה אחרת מה-10). תמונה לא ברורה — נשארת. Val ו-Test לא מתויגים מחדש.
   הסיבה: בריצות 1–2 cleanlab על LogReg סימן 22%–28% מהנתונים, כמעט הכל בין זוגות דומים (סטייק↔פילה) — תמונות תקינות. המחיקה האוטומטית פגעה בדיוק.
4b. **צבעים קיצוניים** (הרעש שמחברי Food-101 תיארו): מדדי HSV/RGB, z עמיד > 3.5 → 48 מועמדים. בבדיקה: כמעט כולם צילומי תאורה חמה במסעדה, והאוכל מזוהה → **נשארים בכוונה** (נרשמים בלבד) — המודל צריך לעבוד גם בתאורה כזו.
5. **חריגים סמנטיים:** מרחק cosine ממרכז המחלקה, z > 3 → נרשם כמועמד בלבד (לא מוחקים תמונה לגיטימית שצולמה מזווית חריגה).

הכל נרשם ל-`cleaning_report.csv`.
""")
code(r"""
report = []


def log(row, issue, action, new_label=None, score=None):
    report.append({
        "path": row["path"], "split": row["split"], "issue": issue, "action": action,
        "old_label": CLASSES[row["label_raw"]],
        "new_label": CLASSES[new_label] if new_label is not None else "",
        "score": score,
    })


pool = df[df["split"].isin(["train", "val"])].copy()
removed = set()

# 1. corrupted + colour mode
for _, r in pool.iterrows():
    if not r["ok"] or r["bytes"] == 0:
        log(r, "corrupted", "remove")
        removed.add(r["path"])
    elif min(r["width"], r["height"]) < MIN_SIDE:
        log(r, "corrupted_too_small", "remove", score=min(r["width"], r["height"]))
        removed.add(r["path"])
    elif r["mode"] != "RGB":
        log(r, f"color_mode_{r['mode']}", "convert_rgb")

# 2. statistical outliers
for _, r in pool[~pool["path"].isin(removed)].iterrows():
    if r["aspect"] > MAX_ASPECT:
        log(r, "outlier_aspect", "remove", score=r["aspect"])
        removed.add(r["path"])
    elif r["pix_std"] < MIN_PIX_STD:
        log(r, "outlier_flat_image", "remove", score=r["pix_std"])
        removed.add(r["path"])

# 3. duplicates (exact MD5 + near phash) across ALL splits, incl. Test
cand = df[df["ok"].astype(bool) & ~df["path"].isin(removed)].reset_index(drop=True)
parent = list(range(len(cand)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def union(i, j):
    parent[find(i)] = find(j)


for _, grp in cand.groupby("md5"):
    idx = grp.index.tolist()
    for j in idx[1:]:
        union(idx[0], j)
H = np.array([int(h, 16) for h in cand["phash"]], dtype=np.uint64)
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
near_pairs = 0
for i0 in range(0, len(H), 256):
    x = (H[i0:i0 + 256, None] ^ H[None, :]).view(np.uint8).reshape(-1, len(H), 8)
    dist = POP[x].sum(-1)
    for a, b in zip(*np.nonzero(dist <= PHASH_MAX_DIST)):
        if i0 + a < b:
            union(i0 + a, b)
            near_pairs += 1
comps = {}
for i in range(len(cand)):
    comps.setdefault(find(i), []).append(i)
rank = {"test": 0, "val": 1, "train": 2}
for members in comps.values():
    if len(members) < 2:
        continue
    members = sorted(members, key=lambda i: (rank[cand.loc[i, "split"]], cand.loc[i, "path"]))
    keeper = cand.loc[members[0]]
    for i in members[1:]:
        r = cand.loc[i]
        if r["split"] == "test":
            continue  # Test is never modified
        exact = r["md5"] == keeper["md5"]
        log(r, f"duplicate_{'exact' if exact else 'near'}_of_{keeper['split']}", "remove")
        removed.add(r["path"])
print("near-duplicate pairs (phash):", near_pairs)

# 4. mislabeled — human decisions on the pilot's candidates (Train only)
keep = pool[~pool["path"].isin(removed)].reset_index(drop=True)
Xk = np.stack([FEATS[p] for p in keep["path"]])
yk = keep["label_raw"].to_numpy()
new_label = yk.copy()
review, color_rels = HUMAN_REVIEW, COLOR_RELS
if SMOKE:  # synthetic data: exercise the same code path on two Train images
    tr0 = keep[keep["split"] == "train"]
    review = [(tr0["rel"].iloc[0], "relabel",
               CLASSES[(int(tr0["label_raw"].iloc[0]) + 1) % NUM_CLASSES]),
              (tr0["rel"].iloc[1], "remove", "")]
    color_rels = [tr0["rel"].iloc[2]]
pos = {rel: i for i, rel in enumerate(keep["rel"])}
skipped = 0
for rel, action, new in review:
    i = pos.get(rel)
    if i is None or keep.loc[i, "split"] != "train":
        skipped += 1  # already removed above (e.g. a duplicate)
        continue
    r = keep.loc[i]
    if action == "relabel":
        new_label[i] = CLASSES.index(new)
        log(r, "mislabeled_human_review", "relabel", new_label=new_label[i])
    else:
        log(r, "not_one_of_10_human_review", "remove")
        removed.add(r["path"])
print(f"human review: {len(review) - skipped} applied, {skipped} skipped (already removed)")

# 4b. extreme colours — reviewed by eye, kept on purpose (logged only)
for rel in color_rels:
    i = pos.get(rel)
    if i is not None and keep.loc[i, "path"] not in removed:
        log(keep.loc[i], "extreme_color_reviewed", "keep_logged")

# 5. semantic outliers — logged only
Fn = Xk / np.linalg.norm(Xk, axis=1, keepdims=True)
for c in range(NUM_CLASSES):
    m = yk == c
    if m.sum() < 3:
        continue
    cen = Fn[m].mean(0)
    dist = 1 - Fn[m] @ (cen / np.linalg.norm(cen))
    zs = (dist - dist.mean()) / (dist.std() + 1e-9)
    for i, zv in zip(np.nonzero(m)[0], zs):
        if zv > OUTLIER_Z and keep.loc[i, "path"] not in removed:
            log(keep.loc[i], "semantic_outlier_candidate", "keep_logged", score=float(zv))

rep = pd.DataFrame(report, columns=["path", "split", "issue", "action", "old_label",
                                    "new_label", "score"])
rep.to_csv(OUT / "cleaning_report.csv", index=False)

label_map = dict(zip(keep["path"], new_label))
df["kept"] = ~df["path"].isin(removed)
df["label_clean"] = [label_map.get(p, lr) for p, lr in zip(df["path"], df["label_raw"])]
df[["rel", "split", "label_raw", "label_clean", "kept"]].to_csv(OUT / "splits.csv", index=False)

n_pool = len(pool)
n_changed = int(rep["action"].isin(["remove", "relabel"]).sum())
pct = 100 * n_changed / n_pool
print(rep.groupby(["issue", "action"]).size().to_string())
print(f"\nremoved or relabeled: {n_changed}/{n_pool} = {pct:.1f}% of Train+Val")
if not SMOKE and not 2 <= pct <= 8:
    print("⚠️ מחוץ לטווח הצפוי 2%–8% (SPEC §4.4) — לבדוק ידנית את cleaning_review_candidates.png")
""")
code(r"""
# F1 — class distribution before / after cleaning (Train)
tr_before = df[df["split"] == "train"].assign(version="before cleaning",
                                              cls=lambda d: d["label_raw"].map(CLASSES.__getitem__))
tr_after = df[(df["split"] == "train") & df["kept"]].assign(
    version="after cleaning", cls=lambda d: d["label_clean"].map(CLASSES.__getitem__))
fig, ax = plt.subplots(figsize=(13, 5))
sns.countplot(data=pd.concat([tr_before, tr_after]), x="cls", hue="version", order=CLASSES, ax=ax)
ax.set(title="Train class distribution before / after cleaning (F1)", xlabel="", ylabel="images")
ax.tick_params(axis="x", rotation=30)
fig.tight_layout()
fig.savefig(FIG / "class_distribution_before_after.png", dpi=150)
plt.show()
plt.close(fig)

# F4 — what was found and what was done
summary = rep.groupby(["issue", "action"]).size().reset_index(name="count")
fig, ax = plt.subplots(figsize=(11, 5))
sns.barplot(data=summary, y="issue", x="count", hue="action", ax=ax)
ax.set(title="Cleaning summary by issue type (F4)", xlabel="images", ylabel="")
fig.tight_layout()
fig.savefig(FIG / "cleaning_summary.png", dpi=150)
plt.show()
plt.close(fig)

# F2 — dirty-data candidates (manual pick for the slide via SHOW_DIRTY_IDX)
vis = rep[rep["action"].isin(["remove", "relabel", "convert_rgb"])]
vis = vis[vis["path"].isin(df.loc[df["ok"].astype(bool), "path"])].reset_index(drop=True)
items = [(r["path"], f"#{i} {r['issue']}\n{r['old_label']}"
          + (f" → {r['new_label']}" if r["new_label"] else ""))
         for i, r in vis.head(24).iterrows()]
show_grid(items, FIG / "cleaning_review_candidates.png", "Cleaning candidates — manual review")
pick = SHOW_DIRTY_IDX if SHOW_DIRTY_IDX is not None else list(range(min(8, len(items))))
show_grid([items[i] for i in pick if i < len(items)], FIG / "dirty_examples.png",
          "Examples of dirty data found in Food-101 Train (F2)", ncols=4)
""")

# ---------------------------------------------------------------- stage 2
md("""
## 8. Stage 2 — אחרי ניקוי (אותו מודל ואותה שיטה; השתנו רק הנתונים)
""")
code(r"""
clean = df[df["kept"] & df["ok"].astype(bool)].assign(label=lambda d: d["label_clean"])
clean_tr, clean_va = clean[clean["split"] == "train"], clean[clean["split"] == "val"]
R2 = run_feature_stage(2, "After cleaning", clean_tr, clean_va)
plot_curves(R2)
""")

# ---------------------------------------------------------------- stage 3
md("""
## 9. Stage 3 — אחרי Augmentation (backbone עדיין קפוא; נוספה רק הרחבה על Train)
צלחת מצולמת מכל זווית, כיוון ותאורה — אלה בדיוק השינויים שהמודל צריך להיות עמיד אליהם. לא משנים גוון (hue) — הצבע מבחין בין מנות.
""")
code(r"""
test_dl = loader(test_df["path"], y_te, eval_tf, shuffle=False)
val_dl = loader(clean_va["path"], clean_va["label"], eval_tf, shuffle=False)
train_aug_dl = loader(clean_tr["path"], clean_tr["label"], train_aug_tf, shuffle=True)

R3 = load_stage(3)
if R3 is None or not (CKPT / "stage3.pt").exists():
    set_seed()
    m3 = build_model()
    for p in m3.features.parameters():
        p.requires_grad = False

    def frozen_mode(m):
        m.train()
        m.features.eval()  # frozen BatchNorm statistics too

    hist, best_ep = fit(m3, train_aug_dl, val_dl, [{"params": m3.classifier.parameters(),
                                                    "lr": LR_HEAD}],
                        EPOCHS_PROBE, frozen_mode, tag="stage3")
    torch.save(m3.state_dict(), CKPT / "stage3.pt")
    R3 = save_stage(3, "After augmentation", hist, best_ep, evaluate(m3, test_dl),
                    test_df["path"])
plot_curves(R3)
""")

# ---------------------------------------------------------------- stage 4
md("""
## 10. Stage 4 — Fine-Tuning מלא
**טכניקה: "head-first, then unfreeze all" עם discriminative learning rates.**
מתחילים מה-checkpoint של שלב 3 (ה-head כבר מאומן, כך שה-gradients של head אקראי לא הורסים את ה-backbone),
משחררים את כל השכבות עם **layer-wise LR**: הבלוק העליון 3e-4 וכל בלוק מתחתיו ×0.8 (השכבות הבסיסיות כמעט לא זזות), head 1e-3.
AdamW (weight decay 0.02), warmup של epoch אחד + Cosine, label smoothing 0.1, MixUp/CutMix בחצי מה-batches, **25 epochs**.
המתכון נבחר ב-Pilot לפי ה-Val בלבד (B0 באותה רזולוציה: 78.4% במתכון הישן מול 81.5% בחזק).
""")
code(r"""
R4 = load_stage(4)
if R4 is None:
    set_seed()
    m4 = build_model()
    m4.load_state_dict(torch.load(CKPT / "stage3.pt", map_location=DEVICE))
    for p in m4.parameters():
        p.requires_grad = True
    blocks = list(m4.features)
    groups = [{"params": b.parameters(), "lr": LR_BACKBONE_TOP * LLRD ** (len(blocks) - 1 - i)}
              for i, b in enumerate(blocks)]
    groups.append({"params": m4.classifier.parameters(), "lr": LR_HEAD})
    hist, best_ep = fit(m4, train_aug_dl, val_dl, groups, EPOCHS_FT, lambda m: m.train(),
                        label_smoothing=LABEL_SMOOTHING_FT, warmup_epochs=WARMUP_EPOCHS_FT,
                        tag="stage4", weight_decay=WEIGHT_DECAY_FT, mix_p=MIX_P)
    torch.save(m4.state_dict(), CKPT / "stage4.pt")
    R4 = save_stage(4, "Full fine-tuning", hist, best_ep, evaluate(m4, test_dl), test_df["path"])
plot_curves(R4)
""")

# ---------------------------------------------------------------- results
md("""
## 11. Results — טבלת 4 השלבים ויעד ה-15%
`relative = (M4 − M1) / M1 × 100%` · `absolute = (M4 − M1) × 100` נקודות אחוז. היעד (ריצה 3): ≥ 15% **יחסי** ב-Accuracy או ב-macro-F1; מוצגים שני החישובים.
""")
code(r"""
R = [R1, R2, R3, R4]
table = pd.DataFrame([{"stage": r["stage"], "name": r["name"], "best_epoch": r["best_epoch"],
                       "accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"]}
                      for r in R])
print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def gain(metric):
    m1, m4 = R1["test"][metric], R4["test"][metric]
    rel, ab = (m4 - m1) / m1 * 100, (m4 - m1) * 100
    return {"stage1": m1, "stage4": m4, "relative_pct": rel, "absolute_pp": ab,
            "relative_ok": rel >= 15, "absolute_ok": ab >= 15}


GAIN = {m: gain(m) for m in ("accuracy", "macro_f1")}
for m, g in GAIN.items():
    print(f"\n{m}: stage1={g['stage1']:.4f} -> stage4={g['stage4']:.4f}")
    print(f"  (a) relative = ({g['stage4']:.4f} - {g['stage1']:.4f}) / {g['stage1']:.4f} = "
          f"{g['relative_pct']:+.1f}%  {'✅' if g['relative_ok'] else '❌'} (>= 15%)")
    print(f"  (b) absolute = {g['absolute_pp']:+.1f} percentage points  "
          f"{'✅' if g['absolute_ok'] else '❌'} (>= 15 pp)")
SUCCESS = any(g["relative_ok"] for g in GAIN.values())
print("\n15% target (Accuracy or F1, relative):", "✅ met" if SUCCESS else "❌ not met")

# F5 — all stages together
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for r in R:
    h, ep = r["history"], range(1, len(r["history"]["val_acc"]) + 1)
    axes[0].plot(ep, h["val_loss"], "o-", label=f"S{r['stage']} val")
    axes[1].plot(ep, h["val_acc"], "o-", label=f"S{r['stage']} val")
axes[0].set(title="Val loss per stage", xlabel="Epoch")
axes[1].set(title="Val accuracy per stage", xlabel="Epoch")
for ax in axes:
    ax.legend()
fig.tight_layout()
fig.savefig(FIG / "learning_curves_all.png", dpi=150)
plt.show()
plt.close(fig)

# F6 — normalized confusion matrix, final model
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(np.array(R4["test"]["confusion_norm"]), annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES, vmin=0, vmax=1, ax=ax)
ax.set(title="Stage 4 — normalized confusion matrix on Test (F6)", xlabel="Predicted",
       ylabel="True")
fig.tight_layout()
fig.savefig(FIG / "confusion_matrix_stage4.png", dpi=150)
plt.show()
plt.close(fig)

# F7 — ablation bar plot
long = table.melt(id_vars=["stage", "name"], value_vars=["accuracy", "macro_f1"],
                  var_name="metric", value_name="score")
long["stage_label"] = [f"{s}. {n}" for s, n in zip(long["stage"], long["name"])]
fig, ax = plt.subplots(figsize=(11, 5))
sns.barplot(data=long, x="stage_label", y="score", hue="metric", ax=ax)
ax.axhline(R1["test"]["accuracy"] * 1.15, ls="--", c="gray", label="Baseline acc × 1.15")
for cont in ax.containers:
    ax.bar_label(cont, fmt="%.3f", fontsize=8)
ax.set(title="Ablation — Test accuracy & macro-F1 across 4 stages (F7)", xlabel="", ylim=(0, 1.05))
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "ablation_barplot.png", dpi=150)
plt.show()
plt.close(fig)

# F9 — per-class F1, stage 1 vs stage 4
pc = pd.DataFrame([{"class": c, "stage": f"Stage {r['stage']}",
                    "f1": r["test"]["report"][c]["f1-score"]}
                   for r in (R1, R4) for c in CLASSES])
fig, ax = plt.subplots(figsize=(13, 5))
sns.barplot(data=pc, x="class", y="f1", hue="stage", ax=ax)
ax.set(title="Per-class F1 — Baseline vs Fine-tuned (F9)", xlabel="", ylim=(0, 1.05))
ax.tick_params(axis="x", rotation=30)
fig.tight_layout()
fig.savefig(FIG / "per_class_f1.png", dpi=150)
plt.show()
plt.close(fig)

results = {
    "smoke": SMOKE, "versions": VERSIONS, "classes": CLASSES,
    "data": {"train_raw": int((df["split"] == "train").sum()),
             "val_raw": int((df["split"] == "val").sum()),
             "test": int(len(test_df)),
             "train_clean": int(len(clean_tr)), "val_clean": int(len(clean_va)),
             "cleaning_counts": rep.groupby(["issue", "action"]).size().rename("n")
             .reset_index().to_dict("records"),
             "removed_or_relabeled_pct": pct},
    "stages": [{k: r[k] for k in ("stage", "name", "best_epoch", "history")}
               | {"accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"]}
               for r in R],
    "gain": GAIN, "target_met": SUCCESS,
    "final_report": R4["test"]["report"],
}
(OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
print("saved", OUT / "results.json")
""")

# ---------------------------------------------------------------- error analysis
md("""
## 12. Error Analysis — איפה המודל הסופי עדיין טועה
גריד של 24 מועמדים (טעויות בביטחון הגבוה ביותר) → בוחרים ידנית 2–3 ל-`SHOW_ERROR_IDX` (אוכל בלבד) ומריצים שוב את התא.
""")
code(r"""
yt, yp, cf = np.array(R4["y_true"]), np.array(R4["y_pred"]), np.array(R4["conf"])
wrong = np.nonzero(yt != yp)[0]
wrong = wrong[np.argsort(-cf[wrong])][:24]
err_items = [(R4["test_paths"][i], f"#{n} true: {CLASSES[yt[i]]}\npred: {CLASSES[yp[i]]} "
              f"({cf[i]:.2f})") for n, i in enumerate(wrong)]
show_grid(err_items, FIG / "error_candidates.png", "Stage 4 errors — candidates")
pick = SHOW_ERROR_IDX if SHOW_ERROR_IDX is not None else list(range(min(3, len(err_items))))
show_grid([err_items[i] for i in pick if i < len(err_items)], FIG / "error_analysis.png",
          "Error analysis — final model (F8)", ncols=3)
pairs = pd.Series([f"{CLASSES[a]} → {CLASSES[b]}" for a, b in zip(yt[yt != yp], yp[yt != yp])])
print("most common confusions (true → predicted):")
print(pairs.value_counts().head(8).to_string())
""")
md("""
**הסבר הטעויות (ריצה 3, לפי התמונות שנבחרו ב-`SHOW_ERROR_IDX`):**
1. **סטייק → פילה מיניון (ביטחון 0.96):** נתח בקר כהה וצלוי בתאורה עמומה. ההבדל בין הנתחים הוא בעובי ובצורה, וכמעט לא נראה מלמעלה. זה הבלבול הנפוץ ביותר (63 תמונות), ולכן ל-steak יש רק 68% F1.
2. **פנקייק → פרנץ' טוסט (0.91):** בתמונה יש קרפים מקופלים עם אבקת סוכר, שתויגו בדאטהסט כפנקייק. המרקם המטוגן והסוכר דומים לפרנץ' טוסט. כאן גם התווית עצמה גבולית.
3. **מוס שוקולד → עוגת שוקולד (0.88):** פרוסה משולשת של עוגת מוס. בצורה היא עוגה ובחומר היא מוס, כך שגם אדם היה מהסס. עוגת שוקולד ומוס מתבלבלות 33+24 פעמים.

**המשותף:** הטעויות הן בין מנות שנבחרו בכוונה כדומות, ובחלקן התווית עצמה שנויה במחלוקת. זה גם הגבול שמנע להגיע ל-15%: מ-Baseline של 79.8% נדרש 91.8%.
""")

# ---------------------------------------------------------------- summary + download
md("""
## 13. סיכום ומסקנות
- **תוצאה (ריצה 3):** Test Accuracy עלה מ-79.84% (Baseline) ל-86.40% (Fine-Tuning) — שיפור יחסי של 8.2%. **יעד ה-15% לא הושג** (נדרש 91.8%); לא הוחלש Baseline ולא הוחלפו מנות.
- **ניקוי:** ניקוי אוטומטי (ריצות 1–2) שינה 22%–28% מהנתונים ופגע. ניקוי עם בדיקה אנושית (ריצה 3) שינה 1.4% והקטין את הפגיעה ל-0.8 נקודה. המודל המאומן מראש עמיד לרעש קטן.
- **העיקר:** הקפיצה הגדולה באה מה-Fine-Tuning המלא עם המתכון החזק (שלב 4).
- מגבלות: ריצה אחת לכל שלב (seed אחד), 10 מחלקות בלבד, תוויות גבוליות בחלק מה-Test.
- צעד הבא: זיהוי בשני שלבים (קבוצה ← מנה) ולולאת משוב מהמשתמשים על התמונות הקשות.
""")
code(r"""
if IN_COLAB:
    from google.colab import files

    pack = Path("/content/food101_outputs")
    shutil.rmtree(pack, ignore_errors=True)
    shutil.copytree(OUT, pack, ignore=shutil.ignore_patterns("checkpoints"))  # no model weights
    archive = shutil.make_archive(str(pack), "zip", pack)
    print("outputs zip:", archive)
    files.download(archive)
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
