# שלב 1 (מאוחד: 1+3+4) — Notebook מלא · דוח

> ענף: `feat/full-pipeline` · תאריך: 14.12.2026 · מבצע: Claude
> החלטת המשתמשת (14.12, 13:27): ההצגה היום ב-20:30 → "להריץ את כל השלבים", ואחר כך ריצה ב-Colab. לכן אוחדו שלבי המסירה 1, 3, 4 (SPEC §13 עודכן).

## החלטת GPU
- **Colab.** נטפרי אישרו את colab.research.google.com ב-13.12 **לשבועיים** (לפי מייל נטפרי). Kaggle (SMS לא מגיע) ו-CPU — נפסלו. SPEC §11 עודכן.

## מה נעשה
1. `notebooks/food101_dl_summary.ipynb` — Notebook אחד לפי SPEC §9: Setup (הדפסת גרסאות + בדיקת GPU), Config, Data (Food101 דרך torchvision + פיצול 600/150 + Test רשמי → `splits.csv`), EDA (F3), Utilities, שלב 1, ניקוי (§4.1–4.3 + חריגים סמנטיים, `cleaning_report.csv`, F1, F2, F4, גריד בדיקה ידנית), שלב 2, שלב 3, שלב 4, Results (טבלה, חישוב 15% בשתי הדרכים, F5–F7, F9, `results.json`), Error Analysis (F8 + גריד מועמדים).
2. **האצה בשלבים 1–2:** ה-backbone קפוא ובלי augmentation, לכן ה-features מחושבים פעם אחת ומאמנים עליהם את ה-head (Dropout 0.2 + Linear) — שקול מתמטית ל-linear probe. אותם features משמשים גם לניקוי (cleanlab + חריגים סמנטיים).
3. **Colab + Drive + RESUME:** outputs ו-checkpoints ב-`MyDrive/food101-dl-summary/outputs`; אחרי ניתוק — Run all שוב, ושלבים שהסתיימו נטענים מהדיסק.
4. `tests/test_smoke.py` — מריץ את ה-Notebook ב-SMOKE ובודק שכל קובצי §8 נוצרו + שהניקוי מצא קובץ פגום, כפיל Train↔Test ותמונה חד-גונית.
5. `requirements.txt` (נעוץ `==`), CI: `ruff check .` מכסה גם את ה-Notebook (ruff תומך ב-ipynb באופן מובנה) — שלב `nbqa` הוסר, כי nbqa מחבר את התאים לקובץ אחד ומדווח E402 על imports שבראש תא.
6. `slides/speech.md` — טקסט דיבור ל-10 דקות לפי 6 הדגשים במייל של רחלי אפרתי, עם `[[...]]` במקום מספרים (ממלאים מ-`results.json` בלבד).
7. SPEC: תיקון שם המתרגלת (רחלי אפרתי), §11 (Colab), §13 (איחוד שלבים), §15.1 (מועד ההצגה נסגר).

## תיעוד שנבדק (כלל 6)
- `torchvision.datasets.Food101(root, split, transform, target_transform, download, loader)` — docs.pytorch.org (14.12). מבנה התיקיות `food-101/meta/{train,test}.json`, `food-101/images/<class>/<id>.jpg` — נבדק בקוד המקור של torchvision 0.29.2.
- `cleanlab.filter.find_label_issues(labels, pred_probs, *, filter_by='prune_by_noise_rate', ...)` מחזיר מסכה בוליאנית — docs.cleanlab.ai (14.12).
- `EfficientNet_B0_Weights.IMAGENET1K_V1`, `torch.amp.GradScaler("cuda")`, `torch.autocast` — רצו בפועל ב-SMOKE בלי deprecation warnings.

## פקודות שהורצו + פלט (סביבת בדיקה: Linux, Python 3.13, CPU, torch 2.15.0, torchvision 0.29.2)
- הרצת ה-Notebook עם `SMOKE=1` → רץ מקצה לקצה ב-17 שניות; כל F1–F9 + `results.json` + `cleaning_report.csv` + `splits.csv` נוצרו.
- דוח הניקוי ב-SMOKE מצא את כל סוגי הלכלוך המכוון: `corrupted`, `corrupted_too_small`, `color_mode_L → convert_rgb`, `outlier_flat_image`, `duplicate_exact_of_test`, `mislabeled → relabel`.
- `pytest -q tests` → `1 passed`. `ruff check .` → `All checks passed!`
- המספרים של SMOKE (≈10% accuracy, משקולות אקראיות + epoch אחד) **אינם תוצאות** ולא מוצגים בשום מקום.

## ⚠️ DISCREPANCY / פתוח
- **ה-Notebook לא רץ עדיין על Food-101 האמיתי** — ההורדה מ-ETH, זמני הריצה וכל המספרים — רק בריצת Colab של המשתמשת.
- ה-SMOKE רץ ב-Python 3.13 (סביבת הבדיקה), לא 3.12; ה-CI ירוץ ב-3.12.
- גרסאות torch/torchvision של Colab — ייקבעו מההדפסה בתא Setup; אם שונות מ-2.15.0/0.29.2 → לעדכן `requirements.txt`.
- ב-SMOKE `IMG_SIZE=96`, `BATCH_SIZE=16` (אחרת CPU נגמר זיכרון בשלב 4). בריצה המלאה: 224 / 64 לפי ה-SPEC.
- Pilot (שלב 2 במסירה) דולג בגלל לוח הזמנים.
- push / PR — לא בוצעו (אין הרשאות GitHub בסביבה הזו; וכלל 8 דורש אישור).

## שורות CHECKLIST
לא סומנו — הוכחות דורשות ריצה מלאה ב-Colab (כלל 4/5).
