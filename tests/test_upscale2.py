#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Quick check: up2 + light contrast on images 1 and 3."""
import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'

import numpy as np
from PIL import Image, ImageEnhance
from paddleocr import PaddleOCR

r = PaddleOCR(
    text_detection_model_name='PP-OCRv5_mobile_det',
    text_recognition_model_name='eslav_PP-OCRv5_mobile_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

def ocr_full(arr):
    items = []
    seen = set()
    for res in r.predict(arr):
        for bbox, text, score in zip(
            res.get('dt_polys', []),
            res.get('rec_texts', []),
            res.get('rec_scores', []),
        ):
            k = (int(bbox[0][0]), int(bbox[0][1]), text)
            if k not in seen:
                seen.add(k)
                items.append((int(bbox[0][1]), text, score))
    items.sort()
    return items

for contrast in [1.0, 1.2, 1.4, 1.6]:
    label = f'up2_lanczos + contrast {contrast:.1f}'

    # Image 1 — look for пункт + "1" digit
    img = Image.open('cv/1.jpg').convert('RGB')
    w, h = img.size
    img = img.resize((w * 2, h * 2), Image.LANCZOS)
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    items1 = ocr_full(np.array(img))

    # Image 3 — look for складской
    img3 = Image.open('cv/3.jpg').convert('RGB')
    w3, h3 = img3.size
    img3 = img3.resize((w3 * 2, h3 * 2), Image.LANCZOS)
    if contrast != 1.0:
        img3 = ImageEnhance.Contrast(img3).enhance(contrast)
    items3 = ocr_full(np.array(img3))

    print(f'\n{"─"*70}')
    print(f'{label}')
    print(f'{"─"*70}')

    # Print пункт / номер area (image 1)
    print('  [img1] date/num/punkt line:')
    for y, t, c in items1:
        if any(kw in t.lower() for kw in ['пункт', 'дата', 'дата']) or \
           t.strip() in ['1', '11', 'No:', 'N:', '№:', '№o:'] or \
           (200 <= y <= 520):
            print(f'    y={y:4d} [{c:.2f}] {t}')

    # Print складской result (image 3)
    складской_hits = [(y, t, c) for y, t, c in items3
                      if 'складской' in t.lower() or 'скпадской' in t.lower()]
    if складской_hits:
        for y, t, c in складской_hits:
            print(f'  [img3] складской: "{t}" conf={c:.2f}')
    else:
        print('  [img3] складской: NOT FOUND')
