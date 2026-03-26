#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fine-tuned preprocessing comparison - focused on the tradeoff."""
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


def pp_raw(path):
    return np.array(Image.open(path).convert('RGB'))

def pp_contrast_1_3(path):
    img = Image.open(path).convert('L')
    img = ImageEnhance.Contrast(img).enhance(1.3)
    return np.array(img.convert('RGB'))

def pp_contrast_1_5(path):
    img = Image.open(path).convert('L')
    img = ImageEnhance.Contrast(img).enhance(1.5)
    return np.array(img.convert('RGB'))

def pp_contrast_1_5_sharp_1_5(path):
    img = Image.open(path).convert('L')
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img = ImageEnhance.Sharpness(img).enhance(1.5)
    return np.array(img.convert('RGB'))

def pp_current(path):
    """Current: gray + contrast 2.0 + sharpness 2.0"""
    img = Image.open(path).convert('L')
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    return np.array(img.convert('RGB'))

def pp_rgb_contrast_1_3(path):
    """RGB (no grayscale) + contrast 1.3"""
    img = Image.open(path)
    img = ImageEnhance.Contrast(img).enhance(1.3)
    return np.array(img.convert('RGB'))

def pp_rgb_contrast_1_5(path):
    """RGB (no grayscale) + contrast 1.5"""
    img = Image.open(path)
    img = ImageEnhance.Contrast(img).enhance(1.5)
    return np.array(img.convert('RGB'))

def pp_rgb_contrast_1_5_sharp_1_3(path):
    """RGB + contrast 1.5 + sharpness 1.3"""
    img = Image.open(path)
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img = ImageEnhance.Sharpness(img).enhance(1.3)
    return np.array(img.convert('RGB'))

PREPROCESS = {
    'raw':                pp_raw,
    'gray_c1.3':          pp_contrast_1_3,
    'gray_c1.5':          pp_contrast_1_5,
    'gray_c1.5_s1.5':    pp_contrast_1_5_sharp_1_5,
    'current_c2_s2':     pp_current,
    'rgb_c1.3':           pp_rgb_contrast_1_3,
    'rgb_c1.5':           pp_rgb_contrast_1_5,
    'rgb_c1.5_s1.3':     pp_rgb_contrast_1_5_sharp_1_3,
}

# Focus on the problem words
WATCH = {
    'cv/1.jpg': ['пункт', '№', 'Генеральная', 'Генерельная', 'Застройщик', 'Застрсйщик'],
    'cv/2.jpg': ['ЗАО', '3A0', 'Застройщик', 'Застройщин', 'организация', 'органлзация', 'Наименование', 'Нанменование'],
    'cv/3.jpg': ['складской', 'скпадской'],
}

if __name__ == '__main__':
    for img_path in ['cv/1.jpg', 'cv/2.jpg', 'cv/3.jpg']:
        print(f'\n{"=" * 80}')
        print(f'IMAGE: {img_path}')
        print('=' * 80)
        watch = WATCH[img_path]

        for name, func in PREPROCESS.items():
            arr = func(img_path)
            items = ocr(arr)
            # Only print lines containing watch words
            matched = []
            for y, text, conf in items:
                for w in watch:
                    if w.lower() in text.lower():
                        matched.append(f'  y={y:4d} [{conf:.2f}] {text}')
                        break
            print(f'\n--- {name} ---')
            for m in matched:
                print(m)
