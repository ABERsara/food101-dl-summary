# CLAUDE.md — food101-dl-summary (מטלת סיכום Deep Learning, קורס AI בכיר)

## מה בונים
Notebook אחד שרץ מקצה לקצה ב-Google Colab: זיהוי מנה מתמונה (10 מנות מתוך Food-101),
ניקוי הרעש האמיתי בסט ה-Train, Augmentation, ו-Fine-Tuning של EfficientNet-B0 — עם Ablation של 4 שלבים
ושיפור ≥15% מול ה-Baseline. בסוף: מצגת 8–10 שקפים.
**מקור האמת: `docs/SPEC.md`.** דרישות המטלה + הוכחות: `CHECKLIST.md`.
ההנחיות המקוריות (קריאה בלבד): `..\..\מטלת סיכום בכיר\מטלת סיכום בכיר\` (שני PDF + סרטון).
המטרה: לסגור מהר, פשוט, ולעמוד בכל הדרישות. MVP שעובד ומכסה את הצ'קליסט עדיף על כל תוספת.

## כללי עבודה (מחייבים)
1. **שלב אחד בכל פעם** לפי SPEC §13. בסוף שלב — לעצור. לא מתחילים את הבא בלי "המשך" מהמשתמשת.
2. **דוח לכל שלב** ב-`logs/phase-N.md`, **בעברית פשוטה**: מה נעשה, קבצים שנוצרו/שונו, פקודות שהורצו + פלט מקוצר,
   מה לא הצליח, החלטות ולמה, ו-⚠️ DISCREPANCY לכל פער מול ה-SPEC.
3. **"עובד" = רץ.** כל שלב נבדק בהרצה אמיתית (`SMOKE=1` מקומית + pytest). אסור לדווח הצלחה בלי הרצה.
   אין GPU מקומי — **לא** מנסים לאמן על Food-101 האמיתי במחשב. ריצות אמיתיות = Colab, ע"י המשתמשת.
4. **אסור להמציא מספרים.** כל מספר ב-README, ב-logs או בשקפים מגיע מ-`outputs/results.json` / `cleaning_report.csv`
   של ריצת Colab מלאה. מספרים מ-SMOKE לעולם לא מוצגים כתוצאות.
5. **CHECKLIST.md**: מסמנים `[x]` רק אחרי אימות בפועל, עם שורת `— הוכחה: ...` (קובץ / תא / פקודה+פלט / גרף).
6. **תיעוד עדכני לפני API:** לפני שימוש ב-torchvision (models/weights/transforms/datasets), cleanlab, imagehash,
   scikit-learn metrics, seaborn — לבדוק בתיעוד הרשמי העדכני (pytorch.org/vision, docs.cleanlab.ai, scikit-learn.org,
   seaborn.pydata.org). לא לסמוך על זיכרון. deprecation warning → לתקן. לרשום ב-log מה נבדק.
7. **גרסאות נעוצות:** `requirements.txt` / `requirements-dev.txt` עם `==` בלבד. ב-Colab לא מתקינים מחדש torch/torchvision;
   ה-Notebook מדפיס את כל הגרסאות, וה-log של כל ריצת Colab רושם אותן.
8. **לעצור לפני כל `git push`, `gh repo create`, `gh pr merge` ו-`gh release`** — להציג מה עומד לקרות ולחכות לאישור מפורש.
   (commits מקומיים ופתיחת ענפים — מותר בלי לשאול.)
9. **פשטות:** Notebook אחד עצמאי. לא מוסיפים מודולים, מחלקות, CLI או תלויות שה-SPEC לא דורש.
   שינוי בהחלטה מה-SPEC (מחלקות, מודל, ספים, epochs) — רק באישור המשתמשת, ומעדכנים את ה-SPEC באותו PR.
10. **תמונות:** בכל גרף/grid שמציג תמונות — רק אוכל, בלי אנשים. הקוד מייצר מועמדים; את התמונות לשקפים בוחרים ידנית
    (`SHOW_DIRTY_IDX`, `SHOW_ERROR_IDX` בתא ה-Config). לא בוחרים אוטומטית לשקף.
11. **שקיפות מדעית:** Test קבוע ולא נוגעים בו (לא מנקים, לא מכווננים עליו). אם יעד ה-15% לא מושג — לא מחלישים את ה-Baseline
    ולא מחליפים מחלקות; עוצרים ומדווחים (SPEC §7).

## Git ו-PRs
- ריפו: `food101-dl-summary` (ציבורי) תחת חשבון GitHub של המשתמשת. תיקייה מקומית:
  `C:\Users\User\Desktop\שונות\חומרי לימוד שונות\קורס AI\DL_PROJECT\food101-dl-summary`
  (נתיב עם עברית ורווחים — תמיד במרכאות).
- **ענף + PR לכל שלב** (שמות ב-SPEC §13). `main` לא מקבל commits ישירים אחרי ה-commit הראשון.
- **Conventional Commits באנגלית:** `feat(notebook): add baseline stage`, `fix(cleaning): ...`, `test(smoke): ...`,
  `docs(readme): ...`, `chore(ci): ...`. commit לכל יחידה לוגית; אין commit עם SMOKE/CI שבור.
- **PR** עם `gh pr create`, באנגלית, לפי `.github/pull_request_template.md`: מה נעשה, קבצים, איך נבדק (פקודות + תוצאה),
  סעיפי SPEC/CHECKLIST שנסגרו, מה פתוח. מיזוג `gh pr merge --squash --delete-branch` רק אחרי CI ירוק **ואישור** (כלל 8).
- README, PRs, commits, הערות קוד — באנגלית. logs/ ותאי ה-Markdown ב-Notebook — בעברית.

## CI — `.github/workflows/ci.yml`
על כל PR ו-push ל-main: ubuntu-latest, Python בגרסת Colab הנוכחית, התקנת `requirements*.txt` (torch CPU),
`nbqa ruff` על ה-Notebook + `ruff check` על `tests/`, ואז `pytest` שמריץ את ה-Notebook במצב `SMOKE=1`
(nbclient / `jupyter nbconvert --execute`) ובודק שכל קובצי `outputs/` לפי SPEC §8 נוצרו. בלי רשת חיצונית מעבר להתקנת חבילות,
בלי טוקנים.

## .gitignore (מהרגע הראשון)
`data/`, `*.pt`, `*.pth`, `*.ckpt`, `.ipynb_checkpoints/`, `.venv/`, `venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`,
`.ruff_cache/`, `.env`, `kaggle.json`, `outputs/smoke/`, `.DS_Store`, `.vscode/`, `.idea/`.
**כן** בגיט: `outputs/figures/*.png`, `outputs/results.json`, `outputs/cleaning_report.csv`, `outputs/splits.csv` (מהריצה המלאה בלבד).
מצב SMOKE כותב ל-`outputs/smoke/` כדי לא לדרוס תוצאות אמת.

## דאטה וסודות
הורדה רק דרך `torchvision.datasets.Food101` — **בלי Kaggle API ובלי טוקנים** (החלטה 10.12). קישור Kaggle
(https://www.kaggle.com/datasets/kmader/food41) רק כהפניה ב-README, ב-Notebook ובשקף 2. אם בכל זאת יידרש טוקן כלשהו —
לעצור ולשאול; טוקן לעולם לא מודפס ולא נכתב לקובץ שנכנס לגיט.
לפני כל push: `git status` + `git ls-files` נקיים מ-`kaggle.json`/`.env`/דאטה/checkpoints.

## סוף כל שלב — פורמט ההודעה למשתמשת
1. מה נעשה (3–6 שורות) · 2. איך נבדק (פקודה + תוצאה) · 3. קישור ל-PR (או "מוכן ל-push — מחכה לאישור") ·
4. שורות CHECKLIST שנסגרו · 5. מה המשתמשת צריכה לעשות עכשיו (למשל: להריץ ב-Colab ולהחזיר את ה-log).
