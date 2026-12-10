# שלב 0 — Bootstrap · דוח

> ענף: `chore/bootstrap` · תאריך: 11.12.2026 · מבצע: Claude Code
> מקור האמת: `docs/SPEC.md` §10, §11, §13. מטרת השלב: שלד ריפו + CI ירוק על PR חסר-לוגיקה.

## מה נעשה
1. **git init** על ענף `main`. קומיט ראשון עם שלושת המסמכים בלבד (CLAUDE.md, CHECKLIST.md, docs/SPEC.md):
   `docs: add spec, checklist and working rules`. כל שאר הקבצים נוצרו על ענף `chore/bootstrap`.
2. **זהות git** (לוקאלית לריפו): שם `שרה`, אימייל `sara.aber675@gmail.com` — לפי בחירת המשתמשת (הקומיטים נכנסים לריפו ציבורי והאימייל גלוי).
3. **`.gitignore`** בדיוק לפי CLAUDE.md: `data/`, `*.pt`, `*.pth`, `*.ckpt`, `.ipynb_checkpoints/`, `.venv/`, `venv/`,
   `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, `.env`, `kaggle.json`, `outputs/smoke/`, `.DS_Store`, `.vscode/`, `.idea/`.
   נבדק ש-`outputs/figures`, `outputs/results.json`, `outputs/cleaning_report.csv`, `outputs/splits.csv` **לא** מוחרגים (אין להם כלל שמחריג). נוצר `outputs/figures/.gitkeep`.
4. **`.gitattributes`** (הוספה קטנה, היגיינה): `* text=auto eol=lf` + `*.png/*.pt/*.pth` כבינארי — כדי שסיומות השורות יהיו עקביות בין Windows (פיתוח) ל-Linux (CI). ראו "החלטות".
5. **שלד תיקיות** לפי §10: `notebooks/` (+.gitkeep), `outputs/figures/` (+.gitkeep), `slides/` (+.gitkeep), `logs/`, `tests/`, `.github/workflows/`.
   ללא Notebook — הוא נוצר בשלב 1.
6. **`.github/pull_request_template.md`** (אנגלית): Description (task / what changed / decisions / how to test) + Self-review checklist
   עם שורת Evidence לכל סעיף (SPEC match + DISCREPANCY · no invented numbers · Train-only aug & untouched Test · food-only images · CI green · CHECKLIST+logs) + Open items / Discrepancies.
7. **`requirements-dev.txt`** עם `==` בלבד: `ruff`, `pytest`, `nbqa`, `nbclient`, `ipykernel`, `nbformat`. `requirements.txt` (torch/torchvision CPU ושאר) — בשלב 1.
8. **`pyproject.toml`**: ruff, `line-length = 100`, `target-version = "py312"`, `lint.select = ["E","F","W","I"]`.
9. **`.github/workflows/ci.yml`**: `on: pull_request` + `push` ל-main; `ubuntu-latest`; Python 3.12; `cache: pip`;
   התקנת `requirements-dev.txt` (+ `requirements.txt` אם קיים, torch מ-`--extra-index-url https://download.pytorch.org/whl/cpu`);
   `ruff check .` ; `nbqa ruff notebooks/` רק אם יש `*.ipynb` ; `pytest -q`.
10. **`tests/test_smoke.py`**: מריץ את ה-Notebook עם `SMOKE=1` (nbclient). בשלב זה `skipif` כי ה-Notebook עדיין לא קיים (הודעה ברורה) — כדי שה-CI ירוק כבר עכשיו.
11. **`README.md`** stub (אנגלית): שם, משפט פרויקט, "Work in progress", קישור Kaggle, ציטוט Food-101 (Bossard et al., ECCV 2014), מקום ל-Open in Colab.

## גרסאות — מאיפה נלקחו (לא מהזיכרון)
- **Python ב-Colab:** targeting **3.12** ב-CI. מקורות שנבדקו 11.12.2026:
  - Colab Enterprise release notes (Google Cloud) — Python 3.13 הפך ל"latest" ב-Colab **Enterprise** בלבד (9.11.2026); לא על Colab הצרכני החינמי.
  - חיפוש + issues של `googlecolab/colabtools`: Colab הצרכני על **Python 3.12** לאורך 2025–2026 (למשל ריצת 2026.07 = Python 3.12.13).
  - ⚠️ **DISCREPANCY (קטן):** לא מצאתי אישור רשמי חד-משמעי לגרסת ה-Python המדויקת של Colab החינמי בדצמבר 2026 ממקור יחיד. 3.12 הוא הערכה מבוססת-מקורות. **לאמת בשלב 1** עם `!python --version` בפועל ב-Colab; אם שונה — לעדכן `pyproject.toml` (target) ו-`ci.yml` (python-version).
- **torch / torchvision ב-Colab:** לא נדרשים לשלב זה (הם נכנסים ל-`requirements.txt` בשלב 1). מה שנמצא ב-`colabtools`:
  - Issue #6191 (torch 2.15.0 / torchvision 0.29.2 / torchaudio 2.11.1) — **OPEN**, טרם הוטמע (תגובת מתחזק 29.10.2026: "hopefully in 1-2 weeks"). תומך Python 3.11–3.15; 3.10 כבר לא נתמך.
  - Issue #6093 (torch 2.14.0 / torchvision 0.29.0) — **CLOSED כ-"not planned"**, מפנה ל-#6191.
  - מסקנה: לקבוע torch/torchvision בשלב 1 **אחרי** בדיקת `!pip show torch torchvision` בפועל ב-Colab — לא להסתמך על ה-issues.
- **גרסאות כלי ה-dev** (נלקחו מ-PyPI JSON API ב-11.12.2026, הגרסה היציבה האחרונה):
  `ruff==0.17.7`, `pytest==9.2.0`, `nbqa==1.10.0`, `nbclient==0.11.0`, `ipykernel==7.4.0`, `nbformat==5.11.1`.
- Python מקומי (פיתוח/בדיקה): ה-venv נבנה מחדש עם **Python 3.12.10** (`py -3.12`) כדי להתאים ל-Colab ול-CI (לבקשת המשתמשת). הבדיקות (`ruff`, `pytest`) ירוקות גם ב-3.12.10.

## פקודות שהורצו + פלט (מקוצר)
- `git init -b main` → `Initialized empty Git repository`.
- קומיט ראשון → `6a9b7dd docs: add spec, checklist and working rules`.
- `git checkout -b chore/bootstrap` → `Switched to a new branch 'chore/bootstrap'`.
- התקנת `requirements-dev.txt` ל-venv מקומי — ראו להלן.
- `ruff check .` → `All checks passed!` (exit 0).
- `pytest -q` → `1 skipped in 1.36s` (exit 0) — ה-Notebook עדיין לא קיים, הטסט מדלג כמצופה.
- התקנה ל-venv: כל שש החבילות הותקנו בגרסאות הנעוצות (`ruff 0.17.7`, `pytest 9.2.0`, `nbqa 1.10.0`, `nbclient 0.11.0`, `ipykernel 7.4.0`, `nbformat 5.11.1`).

## החלטות ולמה
- **Python 3.12 ב-CI:** הערכה הטובה ביותר ל-Colab הצרכני לפי מקורות עדכניים (ראו "גרסאות"). מתועד כ-DISCREPANCY לאימות בשלב 1. נבחר ליישר קו בין CI ל-Colab, כי התנהגות ה-Notebook צריכה להיות זהה.
- **`.gitattributes` (תוספת מעבר ל-SPEC):** נוצרו אזהרות `LF will be replaced by CRLF` בקומיט הראשון ב-Windows. כדי שה-CI ב-Linux וה-nbqa/ruff יעבדו על אותם קבצים בדיוק, נעצו `eol=lf`. תוספת היגיינה קטנה, לא שינוי החלטה מה-SPEC; מתועדת כאן לשקיפות.
- **`test_smoke.py` עם `skipif`:** §13 דורש CI ירוק על "PR חסר-לוגיקה" כשאין עדיין Notebook. skip מפורש עם סיבה קריא עדיף על טסט ריק.
- **requirements.txt לא נוצר עכשיו:** לפי הוראת השלב — torch/torchvision ושאר הספריות בשלב 1, אחרי בדיקת גרסאות Colab בפועל.

## מה לא הצליח / פתוח
- אימות גרסת Python/torch של Colab ממקור רשמי יחיד — ראו ⚠️ DISCREPANCY לעיל. יושלם בשלב 1 מתוך Colab עצמו.
- `colab.research.google.com/notebooks/relnotes.ipynb` החזיר HTTP 418 ל-fetch אוטומטי; לכן הסתמכתי על release notes של Cloud + issues של colabtools + חיפוש.

## שורות CHECKLIST שנסגרו בשלב זה
- **יא. תהליך עבודה:** `requirements` עם גרסאות נעוצות (`==`) + גרסאות Colab מתועדות — חלקית (dev-only; runtime בשלב 1).
- שאר השורות של CHECKLIST שייכות לשלבים הבאים; לא מסומנות.

## חסם פתוח לשלב 1 — GPU
- Google Colab חסום אצל המשתמשת ע"י סינון NetFree. נשלחה/תישלח בקשה לנטפרי לפתוח את colab.research.google.com — ממתינים לתשובה.
- Kaggle Notebooks נפתח, אבל אימות הטלפון (נדרש ל-GPU ולאינטרנט) נכשל — קוד ה-SMS לא מגיע.
- אפשרויות להמשך: (1) Colab אם נטפרי יאשרו; (2) Kaggle עם אימות ממספר אחר; (3) אימון על CPU מקומי.
- ההחלטה תתקבל בתחילת הסשן הבא, ורק אחריה מעדכנים את SPEC §11 ונועצים גרסאות torch/torchvision. לא לשנות את SPEC עכשיו.
