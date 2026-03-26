#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Test upscaling strategies combined with light preprocessing for PaddleOCR.

Key known issues:
  img1 - пункт "1" lost with raw (faint glyph)
  img3 - "скпадской" → "складской" fixed by raw, want to keep it
  img4 - "кондитерскорго" (scan artefact, may be unfixable)
"""
import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from paddleocr import PaddleOCR

reader = PaddleOCR(
    text_detection_model_name='PP-OCRv5_mobile_det',
    text_recognition_model_name='eslav_PP-OCRv5_mobile_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)


def ocr(img_array):
    results = list(reader.predict(img_array))
    items = []
    seen = set()
    for res in results:
        for bbox, text, score in zip(
            res.get('dt_polys', []),
            res.get('rec_texts', []),
            res.get('rec_scores', []),
        ):
            key = (int(bbox[0][0]), int(bbox[0][1]), text)
            if key not in seen:
                seen.add(key)
                items.append((int(bbox[0][1]), text, score))
    items.sort()
    return items


# ─── Preprocessing variants ───────────────────────────────────────────────────

def raw(path):
    """Baseline: no preprocessing."""
    return np.array(Image.open(path).convert('RGB'))


def up(path, scale, interp=Image.LANCZOS, post=None):
    """Upscale by `scale` with `interp`, optionally apply `post` callback."""
    img = Image.open(path).convert('RGB')
    w, h = img.size
    img = img.resize((int(w * scale), int(h * scale)), interp)
    if post:
        img = post(img)
    return np.array(img)


def _sharpen(img, amount=1.5):
    return ImageEnhance.Sharpness(img).enhance(amount)

def _contrast(img, amount=1.3):
    return ImageEnhance.Contrast(img).enhance(amount)

def _contrast_sharpen(img, c=1.3, s=1.5):
    img = ImageEnhance.Contrast(img).enhance(c)
    return ImageEnhance.Sharpness(img).enhance(s)

def _unsharp(img):
    return img.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=2))


VARIANTS = {
    # ── baseline ──────────────────────────────────────────────────────────────
    'raw':                  lambda p: raw(p),

    # ── scale 1.5x ────────────────────────────────────────────────────────────
    'up1.5_lanczos':        lambda p: up(p, 1.5),
    'up1.5_bicubic':        lambda p: up(p, 1.5, Image.BICUBIC),
    'up1.5_sharp':          lambda p: up(p, 1.5, post=_sharpen),
    'up1.5_contrast':       lambda p: up(p, 1.5, post=_contrast),
    'up1.5_c+s':            lambda p: up(p, 1.5, post=_contrast_sharpen),
    'up1.5_unsharp':        lambda p: up(p, 1.5, post=_unsharp),

    # ── scale 2x ──────────────────────────────────────────────────────────────
    'up2_lanczos':          lambda p: up(p, 2.0),
    'up2_bicubic':          lambda p: up(p, 2.0, Image.BICUBIC),
    'up2_bilinear':         lambda p: up(p, 2.0, Image.BILINEAR),
    'up2_sharp':            lambda p: up(p, 2.0, post=_sharpen),
    'up2_contrast':         lambda p: up(p, 2.0, post=_contrast),
    'up2_c+s':              lambda p: up(p, 2.0, post=_contrast_sharpen),
    'up2_unsharp':          lambda p: up(p, 2.0, post=_unsharp),

    # ── scale 3x ──────────────────────────────────────────────────────────────
    'up3_lanczos':          lambda p: up(p, 3.0),
    'up3_sharp':            lambda p: up(p, 3.0, post=_sharpen),
    'up3_c+s':              lambda p: up(p, 3.0, post=_contrast_sharpen),

    # ── grayscale + upscale ───────────────────────────────────────────────────
    'gray_up2_lanczos':     lambda p: up(p, 2.0, post=lambda img: img.convert('L').convert('RGB')),
    'gray_up2_c+s':         lambda p: up(p, 2.0, post=lambda img: _contrast_sharpen(img.convert('L').convert('RGB'))),
}

# ─── Watch words per image ────────────────────────────────────────────────────
WATCH = {
    'cv/1.jpg': ['пункт', '№', 'Генеральная', 'Генерельная',
                 'Застройщик', 'Застрсйщик'],
    'cv/2.jpg': ['ЗАО', '3A0', 'Застройщик', 'Застройщин',
                 'организация', 'органлзация', 'Наименование', 'Нанменование'],
    'cv/3.jpg': ['складской', 'скпадской', 'скпадскои'],
    'cv/4.jpg': ['кондитерского', 'кондитерскорго', 'мини-кондитер'],
}


def score_result(items, watch):
    """Return dict of found watch words → (text, conf)."""
    found = {}
    for y, text, conf in items:
        for w in watch:
            if w.lower() in text.lower() and w not in found:
                found[w] = (text, conf)
    return found


if __name__ == '__main__':
    import sys
    images = sys.argv[1:] if len(sys.argv) > 1 else list(WATCH.keys())

    for img_path in images:
        watch = WATCH.get(img_path, [])
        print(f'\n{"=" * 80}')
        print(f'IMAGE: {img_path}  |  watch: {watch}')
        print('=' * 80)

        results_by_variant = {}
        for name, func in VARIANTS.items():
            arr = func(img_path)
            items = ocr(arr)
            hits = score_result(items, watch)
            results_by_variant[name] = (items, hits)

        # ── Per-variant compact summary ────────────────────────────────────────
        for name, (items, hits) in results_by_variant.items():
            hit_strs = [f'{w}→"{t}"({c:.2f})' for w, (t, c) in hits.items()]
            print(f'  {name:<22} | {", ".join(hit_strs) if hit_strs else "(no watch words found)"}')

        # ── Full output for best-scoring variant (most watch words hit) ────────
        best = max(results_by_variant, key=lambda n: len(results_by_variant[n][1]))
        print(f'\n  Best variant: {best}')
        print(f'  Full OCR output:')
        for y, text, conf in results_by_variant[best][0]:
            print(f'    y={y:4d} [{conf:.2f}] {text}')
