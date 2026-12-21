# שלב 2 (Pilot, ריצה 3) — הכנה · דוח

> ענף: `feat/full-pipeline` · תאריך: 20.12.2026 · מבצע: Claude
> החלטת המשתמשת (20.12, 21:11): לאחד הכנת ניקוי + Pilot אימון לריצת Colab אחת, ולבדוק גם EfficientNet-B2.
> בקשה נדחתה (20.12, 21:09): החלפת המנות לקלות יותר — אסור (CLAUDE.md כלל 11, SPEC §2.2/§7), וגם לא היה עוזר: Baseline גבוה יותר משאיר פחות מקום לשיפור של 15%.

## מה נעשה
1. `tools/build_pilot.py` → `notebooks/pilot_clean_train.ipynb` — מחברת נפרדת (לא נוגעת במחברת הראשית):
   - **חלק א:** הסתברויות out-of-fold מ-Fine-Tuning קצר של B0 (5-fold, 5 epochs, 224, augmentation קל, בלי label smoothing) על ה-Train בלבד → `cleanlab.find_label_issues` + `get_label_quality_scores`. מדפיס השוואה לריצה 2 (LogReg: 1,639 סומנו, 1,354 הוסרו). **לא מוחק כלום.**
   - **חלק ב:** צבעים קיצוניים — sat_mean, val_mean, val_std (HSV), cast (פער ערוצי RGB); z-score עמיד (חציון/MAD), |z|>3.5 → מועמד.
   - **חלק ג:** גרידים ממוספרים לבדיקה אנושית: `review_page_N.png` (עד 240 מועמדים, 40 בעמוד) ו-`color_review.png` (עד 48), עם `review_candidates.csv` / `color_candidates.csv`.
   - **חלק ד:** Pilot אימון על נתונים גולמיים, **Val בלבד (ה-Test לא נטען בכלל)**: שלב 1 + שלב 4 לשלוש ריצות — `b0_288_strong`, `b2_288_strong`, `b0_288_old` (האחרונה מפרידה את השפעת הרזולוציה מהשפעת המתכון).
     מתכון strong: 25 epochs, RandomResizedCrop(0.35–1) + TrivialAugmentWide, MixUp/CutMix ב-50% מה-batches, label smoothing 0.1, layer-wise LR (3e-4 בבלוק העליון, ×0.8 לכל בלוק מטה; head 1e-3), AdamW wd=0.02, warmup 1 + cosine.
   - פלט ל-Drive: `MyDrive/food101-dl-summary-pilot3/outputs/pilot3`, RESUME לכל fold ולכל ריצה. zip בסוף: `pilot3_outputs.zip`.
2. `tests/test_pilot_smoke.py` — מריץ את ה-Pilot ב-SMOKE ובודק שכל הקבצים נוצרו, שהתמונה הסגולה המכוונת נתפסה כצבע קיצוני, ושה-Test לא נטען.
3. `pyproject.toml` — `per-file-ignores` ל-E501 ב-`tools/*.py` (שורות עברית ארוכות בטקסט ה-Markdown; `build_nb.py` כבר נכשל על זה קודם).

## תיעוד שנבדק (כלל 6, 20.12)
- `torchvision.transforms.v2.CutMix(num_classes=...)`, `v2.MixUp(num_classes=...)`, שילוב ב-`v2.RandomChoice` על ה-batch אחרי ה-DataLoader; התוויות הופכות ל-(batch, num_classes) ועוברות ישר ל-cross_entropy — docs.pytorch.org (דוגמת cutmix/mixup).
- `EfficientNet_B2_Weights.IMAGENET1K_V1` — inference ב-288 (לכן הרזולוציה 288 לשני המודלים); classifier = Dropout(0.3)+Linear(1408) (נבדק בקוד).
- `nn.CrossEntropyLoss(label_smoothing=0.1)` עם תוויות רכות — רץ בפועל.

## פקודות שהורצו (Linux, Python 3.13, CPU, torch 2.15.0, torchvision 0.29.2)
- `python tools/build_pilot.py notebooks/pilot_clean_train.ipynb` → wrote.
- `pytest -q tests/test_pilot_smoke.py` → `1 passed` (11 שניות).
- `ruff check tools tests notebooks/pilot_clean_train.ipynb` → `All checks passed!`
- אזהרה היחידה בפלט: TqdmWarning של cleanlab (IProgress) — קוסמטית.
- מספרי SMOKE (10% accuracy) אינם תוצאות.

## ⚠️ DISCREPANCY / פתוח
- **יעד 15%:** SPEC §7 מגדיר יעד של 15 **נקודות** (94.3% — לא מציאותי); `NEXT_SESSION_PROMPT.md` מגדיר 15% **יחסי** (91.2%). עובדים לפי היחסי; לעדכן את SPEC §7 אחרי ה-Pilot.
- ה-Pilot משווה רק על Val, שמכיל רעש תיוג (בריצה 2: Val 72.5% מול Test 79.3% ב-Baseline). השיפור היחסי על Val הוא אינדיקציה בלבד.
- ב-Pilot שלב 4 מתחיל מה-head של שלב 1 (לא משלב 3 כמו במחברת הראשית) — פישוט לצורך זמן.
- לא בודקים כל רכיב במתכון ה-strong בנפרד (אין זמן Colab); `b0_288_old` מפריד רק רזולוציה מול מתכון.
- `git commit` לא בוצע: בתיקייה המקומית אין הרשאת מחיקה, ו-git משאיר קובצי lock בלעדיה.
