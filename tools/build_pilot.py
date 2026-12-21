"""Build notebooks/pilot_clean_train.ipynb (run 3 pilot: better cleaning candidates + stronger training).

The pilot never touches the Test set: every decision it supports is taken on Train/Val only.
"""

import sys

import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Pilot (ריצה 3) — ניקוי טוב יותר + אימון חזק יותר · Food-101, 10 מנות

המחברת הזו **לא** מחליפה את המחברת הראשית. היא מכינה את ההחלטות לריצה המלאה הבאה:

- **חלק א — מועמדים לתיוג שגוי:** הסתברויות out-of-fold מ-**Fine-Tuning קצר** של EfficientNet-B0 (5-fold על ה-Train),
  במקום Logistic Regression על features קפואים. אחר כך `cleanlab` מסמן מועמדים. **שום תמונה לא נמחקת כאן.**
- **חלק ב — צבעים קיצוניים** (הרעש שמחברי Food-101 תיארו): מדדי רוויה, בהירות, ניגודיות וגוון חריג (HSV/RGB) לכל תמונת Train.
- **חלק ג — גרידים לבדיקה אנושית:** כל מועמד מקבל מספר; המשתמשת מסמנת אילו באמת בעייתיים.
- **חלק ד — Pilot אימון:** שלב 1 (Baseline) ושלב 4 (Fine-Tuning) על הנתונים **הגולמיים**, ברזולוציה 288 ועם מתכון חזק,
  ל-B0 ול-B2. **ההשוואה רק על Val** — ה-Test לא נטען בכלל במחברת הזו (אסור לבחור הגדרות לפי ה-Test).

הרצה: Colab עם GPU T4 → `Runtime → Run all` → אישור Drive. זמן משוער: ~80–100 דקות.
אחרי ניתוק: Run all שוב — מה שהסתיים נטען מ-Drive (`MyDrive/food101-dl-summary-pilot3`).
""")

code(r"""
import os
import subprocess
import sys

SMOKE = os.environ.get("SMOKE") == "1"
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cleanlab==2.9.0"], check=True)
print("SMOKE =", SMOKE, "| IN_COLAB =", IN_COLAB)
""")
code(r"""
import copy
import json
import math
import platform
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cleanlab
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torchvision
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms as T
from torchvision.models import (
    EfficientNet_B0_Weights,
    EfficientNet_B2_Weights,
    efficientnet_b0,
    efficientnet_b2,
)
from torchvision.transforms import v2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
VERSIONS = {
    "python": platform.python_version(), "torch": torch.__version__,
    "torchvision": torchvision.__version__, "cleanlab": cleanlab.__version__,
    "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
    "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
}
for k, v in VERSIONS.items():
    print(f"{k:>12}: {v}")
if IN_COLAB and DEVICE.type != "cuda":
    print("⚠️ אין GPU! Runtime → Change runtime type → T4 GPU, ואז Run all מחדש.")
""")

md("""
## Config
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
N_TRAIN_PER_CLASS = 9 if SMOKE else 600  # identical split procedure to the main notebook
BATCH_SIZE = 8 if SMOKE else 64

# Part A — out-of-fold probabilities from short fine-tuning
KFOLD = 3 if SMOKE else 5
OOF_EPOCHS = 1 if SMOKE else 5
OOF_IMG = 64 if SMOKE else 224
REMOVE_MAX_GIVEN_PROB = 0.10  # run 2 rule, kept only for the comparison print
REVIEW_MAX = 240  # at most this many label-issue candidates in the review grids
REVIEW_PER_PAGE = 40

# Part B — extreme colours: robust z-score (median / MAD) above this -> review candidate
COLOR_Z = 3.5
COLOR_REVIEW_MAX = 48

# Part D — training pilot (raw data, Val only)
EPOCHS_PROBE = 1 if SMOKE else 15
EPOCHS_OLD = 1 if SMOKE else 15
EPOCHS_STRONG = 1 if SMOKE else 25
LR_HEAD = 1e-3
LR_BACKBONE_OLD = 1e-4
LR_BACKBONE_TOP = 3e-4  # strong recipe: top block; lower blocks decay by LLRD per block
LLRD = 0.8
WD_OLD, WD_STRONG = 1e-4, 0.02
LABEL_SMOOTHING = 0.1
MIX_P = 0.5  # probability that a batch gets MixUp or CutMix
PILOT_RUNS = [  # run in this order; the last one can be skipped if Colab time runs out
    {"name": "b0_288_strong", "arch": "b0", "img": 288, "recipe": "strong"},
    {"name": "b2_288_strong", "arch": "b2", "img": 288, "recipe": "strong"},
    {"name": "b0_288_old", "arch": "b0", "img": 288, "recipe": "old"},
]
if SMOKE:
    for r in PILOT_RUNS:
        r["img"] = 64

USE_DRIVE = True
RESUME = True
NUM_WORKERS = min(4, os.cpu_count() or 2) if DEVICE.type == "cuda" else 0

if IN_COLAB:
    if USE_DRIVE:
        from google.colab import drive

        drive.mount("/content/drive")
        PROJECT_DIR = Path("/content/drive/MyDrive/food101-dl-summary-pilot3")
    else:
        PROJECT_DIR = Path("/content/food101-dl-summary-pilot3")
    DATA_DIR = Path("/content/data")
else:
    PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    DATA_DIR = PROJECT_DIR / "data" / ("smoke_pilot" if SMOKE else "")  # own synthetic set
OUT = PROJECT_DIR / "outputs" / ("smoke_pilot" if SMOKE else "pilot3")
FIG = OUT / "figures"
CKPT = OUT / "checkpoints"
for d in (DATA_DIR, FIG, CKPT, OUT / "oof"):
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

md("""
## Data — אותו פיצול בדיוק כמו במחברת הראשית (600 Train / 150 Val לכל מנה, `seed=42`)
ה-Test **לא נטען** במחברת הזו.
""")
code(r"""
def make_smoke_data(root):
    # Same synthetic stand-in as the main notebook (folder layout of Food-101 + deliberate dirt).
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
                arr = np.clip(colors[c] + rng.normal(0, 40, (80, 96, 3)), 0, 255).astype(np.uint8)
                rel = f"{name}/{split}_{i}"
                Image.fromarray(arr).save(base / "images" / f"{rel}.jpg", quality=90)
                meta[split][name].append(rel)
    img = base / "images"
    Image.new("RGB", (96, 80), (250, 0, 250)).save(img / CLASSES[3] / "train_1.jpg")  # extreme
    (base / "meta").mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        (base / "meta" / f"{split}.json").write_text(json.dumps(meta[split]))
    return base


if SMOKE:
    BASE = make_smoke_data(DATA_DIR)
else:
    torchvision.datasets.Food101(root=DATA_DIR, split="train", download=True)  # ~5GB, once
    BASE = DATA_DIR / "food-101"

meta = json.loads((BASE / "meta" / "train.json").read_text())
rng = np.random.default_rng(SEED)
rows = []
for c_idx, c in enumerate(CLASSES):
    rels = sorted(meta[c])
    perm = rng.permutation(len(rels))
    for k, j in enumerate(perm):
        rows.append((rels[j], "train" if k < N_TRAIN_PER_CLASS else "val", c_idx))
df = pd.DataFrame(rows, columns=["rel", "split", "label"])
df["path"] = [str(BASE / "images" / f"{r}.jpg") for r in df["rel"]]
df[["rel", "split", "label"]].to_csv(OUT / "pilot_splits.csv", index=False)
tr = df[df["split"] == "train"].reset_index(drop=True)
va = df[df["split"] == "val"].reset_index(drop=True)
print(df.groupby("split").size().to_string())
""")

md("""
## Utilities
""")
code(r"""
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def eval_tf(size):
    return T.Compose([T.Resize(size * 256 // 224), T.CenterCrop(size), T.ToTensor(),
                      T.Normalize(MEAN, STD)])


def old_aug_tf(size):  # = SPEC §5.3 (main notebook)
    return T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                      T.RandomRotation(15), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(),
                      T.Normalize(MEAN, STD)])


def strong_aug_tf(size):
    return T.Compose([T.RandomResizedCrop(size, scale=(0.35, 1.0)), T.RandomHorizontalFlip(),
                      T.TrivialAugmentWide(), T.ToTensor(), T.Normalize(MEAN, STD)])


def light_aug_tf(size):  # part A: short fine-tuning for out-of-fold probabilities
    return T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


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
                      num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda", generator=g,
                      persistent_workers=NUM_WORKERS > 0, drop_last=shuffle and not SMOKE)


def build_model(arch):
    fn, w = {"b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1),
             "b2": (efficientnet_b2, EfficientNet_B2_Weights.IMAGENET1K_V1)}[arch]
    m = fn(weights=None if SMOKE else w)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)  # keeps its Dropout
    return m.to(DEVICE)


@torch.no_grad()
def predict(model, dl):
    model.eval()
    ys, probs = [], []
    for x, y in dl:
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            out = model(x.to(DEVICE))
        ys.append(y)
        probs.append(out.float().softmax(1).cpu())
    return torch.cat(ys).numpy(), torch.cat(probs).numpy()


def scores(y, p):
    yp = p.argmax(1)
    return {"accuracy": float(accuracy_score(y, yp)),
            "macro_f1": float(f1_score(y, yp, average="macro"))}


MIXER = v2.RandomChoice([v2.CutMix(num_classes=NUM_CLASSES), v2.MixUp(num_classes=NUM_CLASSES)])


def train(model, train_dl, param_groups, epochs, weight_decay, label_smoothing=0.0,
          warmup_epochs=0, mix_p=0.0, val_dl=None, tag="", train_mode=None):
    # AdamW + (warmup) + cosine; optional MixUp/CutMix; keeps the best Val macro-F1 epoch.
    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    total, warm = epochs * len(train_dl), warmup_epochs * len(train_dl)

    def lr_lambda(step):
        if warm and step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    hist = {"train_loss": [], "val_acc": [], "val_f1": []}
    best = (-1.0, 0, None)
    for ep in range(epochs):
        t0 = time.time()
        (train_mode or (lambda m: m.train()))(model)
        tl, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            if mix_p and random.random() < mix_p:
                x, y = MIXER(x, y)  # y becomes soft labels (batch, NUM_CLASSES)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(x)
            n += len(x)
        hist["train_loss"].append(tl / n)
        msg = f"[{tag}] epoch {ep + 1:>2}/{epochs} train_loss={tl / n:.3f}"
        if val_dl is not None:
            s = scores(*predict(model, val_dl))
            hist["val_acc"].append(s["accuracy"])
            hist["val_f1"].append(s["macro_f1"])
            msg += f" | val acc={s['accuracy']:.4f} f1={s['macro_f1']:.4f}"
            if s["macro_f1"] > best[0]:
                best = (s["macro_f1"], ep + 1, copy.deepcopy(model.state_dict()))
        print(msg + f" ({time.time() - t0:.0f}s)")
    if val_dl is not None:
        model.load_state_dict(best[2])
    return hist, best[1]


def show_grid(items, path, title, ncols=8):
    # items: list of (image_path, caption). For the user's manual review only (not for slides).
    if not items:
        print("no images for", path.name)
        return
    nrows = math.ceil(len(items) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.9 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (p, cap) in zip(axes.ravel(), items):
        with Image.open(p) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(cap, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.show()
    plt.close(fig)
""")

md("""
## חלק א — הסתברויות out-of-fold מ-Fine-Tuning קצר (5-fold על ה-Train בלבד)
כל תמונה נשפטת ע"י מודל **שלא ראה אותה** באימון. B0 מלא (backbone 1e-4, head 1e-3), 5 epochs, augmentation קל, בלי label smoothing
(כדי שההסתברויות יישארו "כנות" ל-cleanlab). Val לא משתתף — התוויות שלו לא משתנות.
""")
code(r"""
y_tr = tr["label"].to_numpy()
P_oof = np.zeros((len(tr), NUM_CLASSES), dtype=np.float32)
skf = StratifiedKFold(KFOLD, shuffle=True, random_state=SEED)
for f, (fit_idx, hold_idx) in enumerate(skf.split(tr["path"], y_tr)):
    fp = OUT / "oof" / f"fold{f}.npy"
    if RESUME and fp.exists():
        P_oof[hold_idx] = np.load(fp)
        print(f"fold {f}: loaded")
        continue
    set_seed(SEED + f)
    m = build_model("b0")
    groups = [{"params": m.features.parameters(), "lr": LR_BACKBONE_OLD},
              {"params": m.classifier.parameters(), "lr": LR_HEAD}]
    train(m, loader(tr["path"].iloc[fit_idx], y_tr[fit_idx], light_aug_tf(OOF_IMG), True), groups,
          OOF_EPOCHS, WD_OLD, warmup_epochs=1 if OOF_EPOCHS > 1 else 0, tag=f"oof fold {f}")
    _, p = predict(m, loader(tr["path"].iloc[hold_idx], y_tr[hold_idx], eval_tf(OOF_IMG), False))
    np.save(fp, p)
    P_oof[hold_idx] = p
    del m
    torch.cuda.empty_cache()

oof_acc = accuracy_score(y_tr, P_oof.argmax(1))
issues = find_label_issues(labels=y_tr, pred_probs=P_oof, filter_by="prune_by_noise_rate")
quality = get_label_quality_scores(labels=y_tr, pred_probs=P_oof)
p_given = P_oof[np.arange(len(tr)), y_tr]
oof = tr[["rel", "label"]].assign(
    given=[CLASSES[i] for i in y_tr], pred=[CLASSES[i] for i in P_oof.argmax(1)],
    p_given=p_given, p_pred=P_oof.max(1), label_quality=quality, cleanlab_issue=issues)
oof.to_csv(OUT / "oof_probs.csv", index=False)
n_low = int((issues & (p_given < REMOVE_MAX_GIVEN_PROB)).sum())
A_SUMMARY = {"oof_accuracy": float(oof_acc), "flagged": int(issues.sum()),
             "flagged_pct_train": float(100 * issues.mean()), "flagged_and_p_given_lt_0.10": n_low,
             "run2_logreg_reference": {"flagged": 1639, "removed_p_given_lt_0.10": 1354}}
print(json.dumps(A_SUMMARY, indent=2))
pairs = oof[oof["cleanlab_issue"]].apply(lambda r: f"{r['given']} → {r['pred']}", axis=1)
print("\nmost common flagged pairs (given → predicted):")
print(pairs.value_counts().head(10).to_string())
""")

md("""
## חלק ב — צבעים קיצוניים (HSV / RGB)
לכל תמונת Train: רוויה ממוצעת (S), בהירות (V), ניגודיות (סטיית תקן של V), והטיית צבע (פער בין ממוצע הערוץ החזק לחלש).
לכל מדד — z-score עמיד (חציון ו-MAD). |z| > 3.5 במדד כלשהו → **מועמד לבדיקה** (לא נמחק אוטומטית).
הסף הסופי ייקבע אחרי שהמשתמשת תעבור על הגריד `color_review.png`.
""")
code(r"""
def color_stats(path):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    rgb.thumbnail((128, 128))
    a = np.asarray(rgb, dtype=np.float32)
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    ch = a.reshape(-1, 3).mean(0)
    return {"sat_mean": hsv[..., 1].mean(), "val_mean": hsv[..., 2].mean(),
            "val_std": hsv[..., 2].std(), "cast": ch.max() - ch.min()}


with ThreadPoolExecutor(max_workers=8) as ex:
    cs = pd.DataFrame(list(ex.map(color_stats, tr["path"])))
COLOR_COLS = list(cs.columns)
for c in COLOR_COLS:
    med = cs[c].median()
    mad = (cs[c] - med).abs().median() * 1.4826 + 1e-6
    cs[f"z_{c}"] = (cs[c] - med) / mad
cs["z_max"] = cs[[f"z_{c}" for c in COLOR_COLS]].abs().max(axis=1)
cs["z_metric"] = cs[[f"z_{c}" for c in COLOR_COLS]].abs().idxmax(axis=1).str[2:]
cs = pd.concat([tr[["rel", "label"]], cs], axis=1)
cs.to_csv(OUT / "color_stats.csv", index=False)
print("colour candidates (|z| >", COLOR_Z, "):", int((cs["z_max"] > COLOR_Z).sum()), "of", len(cs))
print(cs.loc[cs["z_max"] > COLOR_Z, "z_metric"].value_counts().to_string())

fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
for ax, c in zip(axes, COLOR_COLS):
    sns.histplot(cs[c], bins=50, ax=ax)
    ax.set_title(c)
fig.suptitle("Train — colour statistics (extreme colours = review candidates)")
fig.tight_layout()
fig.savefig(FIG / "color_stats_hist.png", dpi=150)
plt.show()
plt.close(fig)
""")

md("""
## חלק ג — גרידים לבדיקה אנושית
- `review_page_N.png` — מועמדי תיוג שגוי, מהחשוד ביותר (label quality נמוך) והלאה. כיתוב: `#מספר  תווית נתונה → מה שהמודל חושב (הסתברות לתווית הנתונה)`.
- `color_review.png` — מועמדי צבע קיצוני, מהקיצוני ביותר והלאה.
- הרשימות עם המספרים: `review_candidates.csv`, `color_candidates.csv`. המשתמשת מחזירה את המספרים של מה שבאמת בעייתי.
""")
code(r"""
cand = oof[oof["cleanlab_issue"]].sort_values("label_quality").head(REVIEW_MAX).reset_index()
cand = cand.rename(columns={"index": "train_idx"})
cand.insert(0, "review_id", range(len(cand)))
cand.to_csv(OUT / "review_candidates.csv", index=False)
paths = dict(zip(tr["rel"], tr["path"]))
for page in range(math.ceil(len(cand) / REVIEW_PER_PAGE)):
    chunk = cand.iloc[page * REVIEW_PER_PAGE:(page + 1) * REVIEW_PER_PAGE]
    items = [(paths[r["rel"]],
              f"#{r['review_id']} {r['given']}\n→ {r['pred']} ({r['p_given']:.2f})")
             for _, r in chunk.iterrows()]
    show_grid(items, FIG / f"review_page_{page + 1}.png",
              f"Label-issue candidates — page {page + 1} (#given → predicted (P given))")

ccand = cs[cs["z_max"] > COLOR_Z].sort_values("z_max", ascending=False).head(COLOR_REVIEW_MAX)
ccand = ccand.reset_index().rename(columns={"index": "train_idx"})
ccand.insert(0, "color_id", range(len(ccand)))
ccand.to_csv(OUT / "color_candidates.csv", index=False)
show_grid([(paths[r["rel"]], f"#C{r['color_id']} {CLASSES[r['label']]}\n{r['z_metric']} "
            f"z={r['z_max']:.1f}") for _, r in ccand.iterrows()],
          FIG / "color_review.png", "Extreme-colour candidates (#C id, metric, robust z)")
""")

md("""
## חלק ד — Pilot אימון על הנתונים הגולמיים (Val בלבד)
לכל ריצה: **שלב 1** = backbone קפוא + head (על features מחושבים מראש, כמו במחברת הראשית) ו-**שלב 4** = Fine-Tuning מלא שמתחיל מה-head של שלב 1.
- מתכון `old` = מה שרץ בריצות 1–2 (15 epochs, augmentation של SPEC §5.3), רק ברזולוציה 288.
- מתכון `strong` = 25 epochs, `TrivialAugmentWide`, MixUp/CutMix (בחצי מה-batches), layer-wise LR (מהשכבה העליונה 3e-4 ויורד ×0.8 בכל בלוק), weight decay 0.02.
- אותה רזולוציה לשלב 1 ולשלב 4 — הוגן.
""")
code(r"""
@torch.no_grad()
def extract_features(model, paths, size):
    model.eval()
    out = []
    for x, _ in loader(paths, [0] * len(paths), eval_tf(size), False):
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            out.append(model.avgpool(model.features(x.to(DEVICE))).flatten(1).float().cpu())
    return torch.cat(out)


def feat_dl(X, y, shuffle):
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(X, torch.tensor(y)), batch_size=BATCH_SIZE, shuffle=shuffle,
                      generator=g)


def layerwise_groups(m):
    blocks = list(m.features)
    groups = [{"params": b.parameters(), "lr": LR_BACKBONE_TOP * LLRD ** (len(blocks) - 1 - i)}
              for i, b in enumerate(blocks)]
    return groups + [{"params": m.classifier.parameters(), "lr": LR_HEAD}]


y_va = va["label"].to_numpy()
PILOT = {}
for run in PILOT_RUNS:
    fp = OUT / f"pilot_{run['name']}.json"
    if RESUME and fp.exists():
        PILOT[run["name"]] = json.loads(fp.read_text())
        print(run["name"], "loaded")
        continue
    t_start = time.time()
    size = run["img"]
    # stage 1 — frozen backbone, head on precomputed features
    set_seed()
    m = build_model(run["arch"])
    X_tr, X_va = extract_features(m, tr["path"], size), extract_features(m, va["path"], size)
    head = m.classifier
    h1, ep1 = train(head, feat_dl(X_tr, y_tr, True),
                    [{"params": head.parameters(), "lr": LR_HEAD}], EPOCHS_PROBE, WD_OLD,
                    val_dl=feat_dl(X_va, y_va, False), tag=f"{run['name']} stage1")
    s1 = scores(*predict(head, feat_dl(X_va, y_va, False)))
    # stage 4 — unfreeze everything, start from the stage-1 head
    set_seed()
    for p in m.parameters():
        p.requires_grad = True
    val_dl = loader(va["path"], y_va, eval_tf(size), False)
    if run["recipe"] == "strong":
        h4, ep4 = train(m, loader(tr["path"], y_tr, strong_aug_tf(size), True), layerwise_groups(m),
                        EPOCHS_STRONG, WD_STRONG, LABEL_SMOOTHING, warmup_epochs=1, mix_p=MIX_P,
                        val_dl=val_dl, tag=f"{run['name']} stage4")
    else:
        groups = [{"params": m.features.parameters(), "lr": LR_BACKBONE_OLD},
                  {"params": m.classifier.parameters(), "lr": LR_HEAD}]
        h4, ep4 = train(m, loader(tr["path"], y_tr, old_aug_tf(size), True), groups, EPOCHS_OLD,
                        WD_OLD, LABEL_SMOOTHING, warmup_epochs=1, val_dl=val_dl,
                        tag=f"{run['name']} stage4")
    s4 = scores(*predict(m, val_dl))
    res = run | {"stage1_val": s1, "stage1_best_epoch": ep1, "stage1_hist": h1,
                 "stage4_val": s4, "stage4_best_epoch": ep4, "stage4_hist": h4,
                 "val_relative_gain_acc_pct": 100 * (s4["accuracy"] - s1["accuracy"])
                 / s1["accuracy"],
                 "val_relative_gain_f1_pct": 100 * (s4["macro_f1"] - s1["macro_f1"])
                 / s1["macro_f1"],
                 "minutes": (time.time() - t_start) / 60}
    fp.write_text(json.dumps(res, indent=2))
    PILOT[run["name"]] = res
    print(f"== {run['name']}: VAL stage1 acc={s1['accuracy']:.4f} -> "
          f"stage4 acc={s4['accuracy']:.4f} ({res['val_relative_gain_acc_pct']:+.1f}%), "
          f"{res['minutes']:.0f} min")
    del m
    torch.cuda.empty_cache()
""")

md("""
## סיכום ה-Pilot + קובץ zip להורדה
""")
code(r"""
table = pd.DataFrame([{"run": k, "arch": v["arch"], "img": v["img"], "recipe": v["recipe"],
                       "S1 val acc": v["stage1_val"]["accuracy"],
                       "S4 val acc": v["stage4_val"]["accuracy"],
                       "S1 val F1": v["stage1_val"]["macro_f1"],
                       "S4 val F1": v["stage4_val"]["macro_f1"],
                       "gain acc %": v["val_relative_gain_acc_pct"], "min": v["minutes"]}
                      for k, v in PILOT.items()])
print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
summary = {"smoke": SMOKE, "versions": VERSIONS, "part_a": A_SUMMARY,
           "color_candidates": int(len(ccand)), "review_candidates": int(len(cand)),
           "pilot": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_hist")}
                     for k, v in PILOT.items()}}
(OUT / "pilot_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print("saved", OUT / "pilot_summary.json")

if IN_COLAB:
    from google.colab import files

    pack = Path("/content/pilot3_outputs")
    shutil.rmtree(pack, ignore_errors=True)
    shutil.copytree(OUT, pack, ignore=shutil.ignore_patterns("checkpoints"))
    files.download(shutil.make_archive(str(pack), "zip", pack))
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
