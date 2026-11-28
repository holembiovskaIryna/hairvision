from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_NAME = "openai/clip-vit-base-patch32"

CONFIDENCE_THRESHOLD = 0.5
NOT_RECOGNIZED_MESSAGE = "Зачіску не розпізнано"

HAIRSTYLES = {
    "sleek_straight": {
        "name": "Вирівнювання",
        "prompts": [
            "a photo of a woman with sleek straight hair",
            "perfectly straightened long hair",
            "smooth glossy straight hair",
        ],
    },
    "bun": {
        "name": "Пучок",
        "prompts": [
            "a photo of a woman with a hair bun",
            "an updo hairstyle with a bun on top of the head",
            "a low bun hairstyle",
            "a messy bun hairstyle",
        ],
    },
    "braid": {
        "name": "Плетіння / коси",
        "prompts": [
            "a photo of a woman with a braided hairstyle",
            "a long braid hairstyle",
            "a french braid hairstyle",
            "a side braid hairstyle",
        ],
    },
    "curls": {
        "name": "Локони",
        "prompts": [
            "a photo of a woman with curled hair",
            "loose wavy curls hairstyle",
            "hollywood waves curls",
            "long hair styled in soft curls",
            "hair with defined spiral curls and a distinct curl pattern",
            "long hair curled with a curling iron, visible ringlet curls",
            "curly hair with tight bouncy curls from mid-length to the ends",
            "wavy curly hair with clearly separated curls",
        ],
    },
    "blowout": {
        "name": "Укладка на браш",
        "prompts": [
            "a photo of a woman with a voluminous blowout hairstyle",
            "bouncy blow-dried hair with volume",
            "hair styled with a round brush blow dry",
            "a salon blowout hairstyle",
            "smooth glossy voluminous layered hair with big soft bends and no distinct curls",
            "a salon blowout with smooth brushed layers and volume at the roots",
            "long layered hair with a bouncy rounded blow-dry finish",
        ],
    },
}

OTHER_ID = "other"
OTHER_NAME = "Інше / не зачіска"
OTHER_PROMPTS = [
    "a photo without any hairstyle",
    "a photo of a landscape",
    "a photo of an object",
    "a blurry photo of a face",
    "a photo of a person with hair hidden under a hat",
]

CLASS_IDS = list(HAIRSTYLES) + [OTHER_ID]
CLASS_NAMES = {**{k: v["name"] for k, v in HAIRSTYLES.items()}, OTHER_ID: OTHER_NAME}
_PROMPTS = {**{k: v["prompts"] for k, v in HAIRSTYLES.items()}, OTHER_ID: OTHER_PROMPTS}

_IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_STUB_DIM = 64


def _stub() -> bool:
    return os.getenv("HAIRVISION_STUB") == "1"


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _features(out):
    pooled = getattr(out, "pooler_output", None)
    return pooled if pooled is not None else out


_load_lock = threading.Lock()
_loaded = {}


def _load():
    with _load_lock:
        if "model" not in _loaded:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            _loaded["model"] = (
                torch,
                CLIPModel.from_pretrained(MODEL_NAME).eval(),
                CLIPProcessor.from_pretrained(MODEL_NAME),
            )
        return _loaded["model"]


def _stub_vec(seed_text: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.md5(seed_text.encode()).digest()[:4], "little")
    return _normalize(np.random.default_rng(seed).normal(size=_STUB_DIM)).astype(np.float32)


def _embed_texts(texts: list[str]) -> np.ndarray:
    if _stub():
        return np.stack([_stub_vec(t) for t in texts])
    torch, model, processor = _load()
    with torch.inference_mode():
        feats = _features(model.get_text_features(**processor(text=texts, return_tensors="pt", padding=True)))
    return _normalize(feats.cpu().numpy())


def _embed_images(images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
    if _stub():
        out = []
        for im in images:
            h = hashlib.md5(im.tobytes()).hexdigest()
            idx = int(h, 16) % len(HAIRSTYLES)
            base = _text_matrix(True)[idx]
            noise = np.random.default_rng(int(h[:8], 16)).normal(scale=0.05, size=base.shape)
            out.append(_normalize(base + noise))
        return np.stack(out).astype(np.float32)
    torch, model, processor = _load()
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            inputs = processor(images=images[i : i + batch_size], return_tensors="pt")
            chunks.append(_features(model.get_image_features(**inputs)).cpu().numpy())
    return _normalize(np.concatenate(chunks))


@lru_cache(maxsize=2)
def _text_matrix(ensemble: bool) -> np.ndarray:
    rows = []
    for cid in CLASS_IDS:
        prompts = _PROMPTS[cid] if ensemble else _PROMPTS[cid][:1]
        mean = _embed_texts(prompts).mean(axis=0)
        rows.append(mean / np.linalg.norm(mean))
    return np.stack(rows).astype(np.float32)


def _scale() -> float:
    if _stub():
        return 100.0
    _, model, _ = _load()
    return float(model.logit_scale.detach().exp().item())


def _probabilities(images: list[Image.Image], ensemble: bool = True) -> np.ndarray:
    logits = _scale() * _embed_images(images) @ _text_matrix(ensemble).T
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _to_pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as im:
            return im.convert("RGB")
    raise TypeError("image має бути шляхом до файлу, PIL.Image або bytes")


def preload() -> None:
    _text_matrix(True)
    _text_matrix(False)


def predict_hairstyle(image, threshold: float | None = None, ensemble: bool = True) -> dict:
    threshold = CONFIDENCE_THRESHOLD if threshold is None else threshold
    probs = _probabilities([_to_pil(image)], ensemble)[0]
    order = np.argsort(-probs)
    best = CLASS_IDS[int(order[0])]
    confidence = float(probs[order[0]])
    ok = best != OTHER_ID and confidence >= threshold
    return {
        "status": "ok" if ok else "not_recognized",
        "class_id": best if ok else None,
        "name": CLASS_NAMES[best] if ok else None,
        "confidence": confidence,
        "best_guess": CLASS_NAMES[best],
        "message": "" if ok else NOT_RECOGNIZED_MESSAGE,
        "probabilities": {CLASS_NAMES[CLASS_IDS[int(i)]]: float(probs[i]) for i in order},
    }


def _label_from_folder(name: str) -> str | None:
    key = name.strip().lower()
    for cid in CLASS_IDS:
        if key == cid or key == CLASS_NAMES[cid].lower():
            return cid
    return None


def evaluate_folder(folder, ensemble: bool = True, threshold: float | None = None, batch_size: int = 16) -> dict | None:
    threshold = CONFIDENCE_THRESHOLD if threshold is None else threshold
    items = []
    for d in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        cid = _label_from_folder(d.name)
        if cid is None:
            print(f"! папку '{d.name}' пропущено: такого класу нема ({', '.join(CLASS_IDS)})")
            continue
        items += [(f, cid) for f in sorted(d.iterdir()) if f.suffix.lower() in _IMG_EXT]
    if not items:
        print("Не знайдено зображень у папках-класах.")
        return None

    probs = np.concatenate([
        _probabilities([_to_pil(f) for f, _ in items[i : i + batch_size]], ensemble)
        for i in range(0, len(items), batch_size)
    ])
    n = len(CLASS_IDS)
    y_true = np.array([CLASS_IDS.index(c) for _, c in items])
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = float((y_true == y_pred).mean())

    print(f"\nФото: {len(items)} | промпти: {'усереднення' if ensemble else 'один на клас'} | "
          f"accuracy: {acc:.3f} ({int((y_true == y_pred).sum())}/{len(items)})")
    print("\nПо класах (правильно / всього):")
    for i, cid in enumerate(CLASS_IDS):
        total = int(cm[i].sum())
        if total:
            print(f"  {cid:<16} {cm[i, i]:>3}/{total:<3} ({cm[i, i] / total:.0%})")
    print("\nМатриця помилок (рядок = справжній клас, стовпець = передбачений):")
    print(" " * 19 + "".join(f"{j:>4}" for j in range(n)))
    for i, cid in enumerate(CLASS_IDS):
        print(f"{i:>2} {cid:<16}" + "".join(f"{cm[i, j]:>4}" for j in range(n)))
    print("   (номери стовпців = номери рядків)")

    wrong = [(items[k][0], CLASS_IDS[y_true[k]], CLASS_IDS[y_pred[k]], conf[k])
             for k in range(len(items)) if y_true[k] != y_pred[k]]
    if wrong:
        print(f"\nПомилки ({len(wrong)}), щоб бачити, що плутає модель і які промпти покращувати:")
        for path, true_id, pred_id, c in wrong:
            print(f"  {path}: справжній {true_id} → передбачено {pred_id} ({c:.0%})")

    print("\nПоріг впевненості → частка фото, яку система бере на себе / точність на ній:")
    for t in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        mask = conf >= t
        a = float((y_true[mask] == y_pred[mask]).mean()) if mask.any() else float("nan")
        mark = "  ← зараз" if abs(t - threshold) < 1e-9 else ""
        print(f"  T={t:.1f}: охоплення {mask.mean():.0%}, accuracy {a:.3f}{mark}")
    return {"accuracy": acc, "confusion": cm, "n": len(items)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Розпізнавання зачіски (CLIP). Дивіться докладніше на початку model.py.")
    ap.add_argument("photo", nargs="?", help="шлях до одного фото")
    ap.add_argument("--folder", help="папка виду <папка>/<клас>/*.jpg для перевірки точності")
    ap.add_argument("--single", action="store_true", help="лише перший промпт на клас (для порівняння)")
    ap.add_argument("--threshold", type=float, help=f"поріг впевненості (за замовчуванням {CONFIDENCE_THRESHOLD})")
    args = ap.parse_args(argv)

    if args.folder:
        evaluate_folder(args.folder, ensemble=not args.single, threshold=args.threshold)
    elif args.photo:
        r = predict_hairstyle(args.photo, threshold=args.threshold, ensemble=not args.single)
        print(f"Статус: {r['status']} | {r['name'] or r['message']} | впевненість {r['confidence']:.0%}")
        for name, p in list(r["probabilities"].items())[:3]:
            print(f"  {name:<22} {p:.0%}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main(sys.argv[1:])