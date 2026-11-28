"""
evaluate.py — оцінка якості моделі HairVision (завдання №2: Data & QA)

Працює з model.py з репозиторію (predict_hairstyle повертає dict).
Структура тестових фото: назви папок = id класу з model.py:

    test_data/
        sleek_straight/   (Вирівнювання)
        bun/              (Пучок)
        braid/            (Плетіння / коси)
        curls/            (Локони)
        blowout/          (Укладка на браш)
        other/            (необов'язково: фото без зачіски — пейзаж, предмет, волосся під шапкою)

Запуск:
    python evaluate.py                 # папка test_data/
    python evaluate.py my_folder       # інша папка
    HAIRVISION_STUB=1 python evaluate.py   # перевірка скрипта без завантаження CLIP

Результат у папці report/:
    metrics.txt, confusion_matrix.png, predictions.csv
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from model import CLASS_IDS, CLASS_NAMES, CONFIDENCE_THRESHOLD, predict_hairstyle

TEST_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("test_data")
REPORT_DIR = Path("report")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NAME_TO_ID = {v: k for k, v in CLASS_NAMES.items()}


def label_from_folder(name):
    key = name.strip().lower()
    for cid in CLASS_IDS:
        if key == cid or key == CLASS_NAMES[cid].lower():
            return cid
    return None


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    rows = []
    for d in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        cid = label_from_folder(d.name)
        if cid is None:
            print(f"! папку '{d.name}' пропущено. Дозволені назви: {', '.join(CLASS_IDS)}")
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in EXTENSIONS:
                continue
            r = predict_hairstyle(Image.open(f).convert("RGB"))
            rows.append({
                "file": str(f),
                "true": cid,
                "pred": NAME_TO_ID[r["best_guess"]],   # найімовірніший клас моделі
                "confidence": round(r["confidence"], 3),
                "status": r["status"],                 # ok / not_recognized (з урахуванням порогу)
            })
    if not rows:
        raise SystemExit("У тестовій папці немає фото у підпапках-класах.")

    df = pd.DataFrame(rows)
    df["correct"] = df["true"] == df["pred"]
    df.to_csv(REPORT_DIR / "predictions.csv", index=False, encoding="utf-8-sig")

    labels = [c for c in CLASS_IDS if c in set(df["true"]) | set(df["pred"])]
    names = [CLASS_NAMES[c] for c in labels]
    acc = accuracy_score(df["true"], df["pred"])
    report = classification_report(df["true"], df["pred"], labels=labels,
                                   target_names=names, zero_division=0, digits=3)

    lines = [f"Кількість фото: {len(df)}", f"Accuracy: {acc:.3f}", "", report,
             f"Поріг впевненості (зараз {CONFIDENCE_THRESHOLD:.0%}): охоплення / accuracy на прийнятих фото"]
    for t in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        m = df["confidence"] >= t
        a = df.loc[m, "correct"].mean() if m.any() else float("nan")
        lines.append(f"  T={t:.1f}: охоплення {m.mean():.0%}, accuracy {a:.3f}")
    text = "\n".join(lines)
    (REPORT_DIR / "metrics.txt").write_text(text, encoding="utf-8")
    print(text)

    cm = confusion_matrix(df["true"], df["pred"], labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Передбачено моделлю")
    ax.set_ylabel("Справжня зачіска")
    ax.set_title("Матриця невідповідностей (HairVision)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=200)

    wrong = df[~df["correct"]].groupby(["true", "pred"]).size().sort_values(ascending=False)
    if not wrong.empty:
        print("\nНайчастіші помилки (справжній → передбачений), для учасниці №1:")
        print(wrong.head(5).to_string())


if __name__ == "__main__":
    main()