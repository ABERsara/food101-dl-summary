# פרומפט לסשן הבא — food101-dl-summary (שלב השיפור: ניקוי + יעד 15%)

ממשיכים את פרויקט food101-dl-summary. התיקייה:
`C:\Users\User\Desktop\שונות\חומרי לימוד שונות\קורס AI\DL_PROJECT\food101-dl-summary` (ענף `feat/full-pipeline`, לא נדחף ל-GitHub).
ההנחיות המקוריות (קריאה בלבד): `...\קורס AI\מטלת סיכום בכיר\מטלת סיכום בכיר\` (שני PDF).

## לקרוא קודם (רק אלה — לחסוך טוקנים)
1. `CLAUDE.md` (כללי עבודה) · 2. `docs/SPEC.md` §4–§7, §11, §13 · 3. `logs/phase-1.md` · 4. `outputs/results.json` ו-`outputs/run2/results.json` (רק השדות stages, gain, data).
**לא** לקרוא את ה-`.ipynb` כולו. ה-Notebook נבנה מ-`tools/build_nb.py` (מקור האמת לקוד): עורכים את הקובץ הזה ומריצים
`python tools/build_nb.py notebooks/food101_dl_summary.ipynb`, ואז SMOKE + `ruff check .` + `pytest -q`.

## איפה עומדים
- ה-Notebook המלא רץ פעמיים ב-Colab (T4). Test = 2,500 תמונות, זהה בכל השלבים. Accuracy על ה-Test:

| שלב | ריצה 1 (cleanlab + החלפת תוויות, Train+Val) | ריצה 2 (בלי החלפה, רק Train, הסרה אם P(תווית)<0.10) |
|---|---|---|
| 1 Baseline (EfficientNet-B0 קפוא + head, נתונים גולמיים) | 79.28% | 79.28% |
| 2 אחרי ניקוי | 77.92% | 78.32% |
| 3 אחרי Augmentation | 77.00% | 77.64% |
| 4 Fine-Tuning מלא | 80.28% | 82.12% |
| שיפור יחסי | +1.3% | +3.6% |

- **ממצא מרכזי:** הניקוי פוגע. בריצה 1 שונו 27.5% מה-Train+Val, ובריצה 2 הוסרו 1,354 תמונות (כ-22% מה-Train). כמעט הכול בין הזוגות הדומים (steak↔filet_mignon, chocolate_cake↔chocolate_mousse, prime_rib↔steak, cheesecake↔strawberry_shortcake). כלומר ה-pred_probs של מודל העזר (LogReg על features קפואים) מבולבלים, ו-cleanlab מסמן תמונות תקינות.
- **היעד:** ≥15% שיפור יחסי ב-Accuracy או ב-Macro-F1 מול Baseline (פריט חובה). Baseline 79.28% → צריך **≥91.2%** בשלב 4 (או Macro-F1 ≥91.07%).
- המתרגלת (רחלי אפרתי) המליצה להשקיע בשלב הניקוי. שאלה שנשלחה אליה על הגדרת ה-Baseline — **טרם נענתה**. אם תענה, פועלים לפי ההגדרה שלה ומעדכנים את SPEC.
- גישה ל-Colab (נטפרי) עד בערך 26.12 — כל ריצות ה-GPU חייבות להסתיים עד אז.
- מצגת (Claude Slides, 10 שקפים, עברית, נתוני ריצה 1): https://claude.ai/artifact/B3PgQgrBwGiVryFWEkN6ch . טקסט דיבור: `slides/speech.md`.

## מה לעשות (לפי הסדר, לעצור ולדווח בין שלב לשלב)
**א. ניקוי טוב יותר (העיקר):**
1. pred_probs טובים יותר ל-cleanlab: K-fold (5) **fine-tuning** קצר של EfficientNet-B0 על ה-Train (out-of-fold), במקום LogReg על features קפואים. להשוות כמה תמונות מסומנות מול ריצה 2.
2. לטפל ברעש שהמחברים תיארו במפורש — **צבעים קיצוניים**: מדד רוויה/ניגודיות (HSV) + סף שנקבע על דגימה ידנית, ולתעד.
3. **בדיקה אנושית:** גריד של המועמדים (אוכל בלבד, בלי אנשים) → המשתמשת מסמנת אינדקסים; רק הם מוסרים או מתויגים מחדש. Val ו-Test לא נוגעים בתוויות שלהם (Val — רק כפילויות/פגומים).
4. יעד סביר לניקוי: 2%–8% מה-Train. שלב 2 צריך להיות ≥ שלב 1, אחרת לחקור לפני שממשיכים.

**ב. אימון חזק יותר — חל באותה מידה על כל 4 השלבים (הוגנות):**
- רזולוציה גבוהה יותר (למשל 300 או 384) — בכל השלבים, כולל ה-Baseline.
- שלב 4: 25–30 epochs, `TrivialAugmentWide` או RandAugment, MixUp/CutMix, layer-wise LR. לבדוק כל שינוי בנפרד ב-Pilot קצר (שלב 1 + שלב 4 בלבד) לפני ריצה מלאה.
- החלפת ארכיטקטורה (למשל EfficientNet-B2 / EfficientNetV2-S) — רק באישור המשתמשת, ואז ב**כל** השלבים ומעודכן ב-SPEC.

**ג. אסור בכל מקרה (CLAUDE.md כלל 11, SPEC §7):** להחליש את ה-Baseline בכוונה (פחות epochs, רזולוציה נמוכה רק בשלב 1, lr גרוע), להחליף מחלקות, לגעת ב-Test, או לבחור hyper-parameters לפי ה-Test. אם 15% לא מושג גם אחרי א'+ב' — מציגים בכנות עם הנימוק המתמטי (Baseline 79% → 91%).

**ד. בסוף:** לעדכן את המצגת (אותו artifact) עם התוצאות החדשות, Speaker notes מפורטים לכל שקף (60–120 מילים), את `slides/speech.md`, `logs/phase-N.md` ו-CHECKLIST. שקף ניתוח טעויות — בלי תמונות עם בשר חזיר.

## איך לעבוד
- שפה: עברית למשתמשת, הסברים פשוטים (היא לא מומחית DL), צעד-צעד ל-Colab.
- ריצות GPU = המשתמשת ב-Colab (Upload notebook → Runtime ▸ T4 → Run all → אישור Drive). כל ריצה — תיקיית Drive נפרדת (`food101-dl-summary-runN`) כדי לא לדרוס.
- תוצאות: היא שולחת את ה-zip מ-Downloads (`food101_outputs (N).zip`) — לקרוא רק `results.json`.
- Commits מקומיים מותר; push / PR רק באישור מפורש.
