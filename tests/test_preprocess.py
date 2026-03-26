#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Test different image preprocessing strategies for PaddleOCR."""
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
    """Run OCR and return sorted (y, text, conf) list."""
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


def preprocess_current(path):
    """Current: grayscale + contrast 2.0 + sharpness 2.0"""
    img = Image.open(path).convert('L')
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    return np.array(img.convert('RGB'))


def preprocess_raw(path):
    """Raw: no preprocessing at all"""
    return np.array(Image.open(path).convert('RGB'))


def preprocess_gray_only(path):
    """Grayscale only, no enhancement"""
    img = Image.open(path).convert('L')
    return np.array(img.convert('RGB'))


def preprocess_adaptive_thresh(path):
    """Grayscale + adaptive-like binarization via high contrast"""
    img = Image.open(path).convert('L')
    # Strong contrast to push toward binary
    img = ImageEnhance.Contrast(img).enhance(4.0)
    return np.array(img.convert('RGB'))


def preprocess_sharpen_more(path):
    """Grayscale + contrast 2.0 + sharpness 4.0"""
    img = Image.open(path).convert('L')
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = ImageEnhance.Sharpness(img).enhance(4.0)
    return np.array(img.convert('RGB'))


def preprocess_denoise_sharpen(path):
    """Grayscale + median filter (denoise) + contrast 2.0 + sharpness 2.0"""
    img = Image.open(path).convert('L')
    img = img.filter(ImageFilter.MedianFilter(3))
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    return np.array(img.convert('RGB'))


def preprocess_bilateral_like(path):
    """Grayscale + slight blur + strong contrast (simulates bilateral)"""
    img = Image.open(path).convert('L')
    img = img.filter(ImageFilter.GaussianBlur(1))
    img = ImageEnhance.Contrast(img).enhance(3.0)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    return np.array(img.convert('RGB'))


def preprocess_unsharp_mask(path):
    """Grayscale + UnsharpMask + contrast 2.0"""
    img = Image.open(path).convert('L')
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    img = ImageEnhance.Contrast(img).enhance(2.0)
    return np.array(img.convert('RGB'))


def preprocess_brightness_contrast(path):
    """Grayscale + brightness 1.3 + contrast 2.5 + sharpness 2.0"""
    img = Image.open(path).convert('L')
    img = ImageEnhance.Brightness(img).enhance(1.3)
    img = ImageEnhance.Contrast(img).enhance(2.5)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    return np.array(img.convert('RGB'))


def preprocess_threshold_binary(path):
    """Grayscale + simple threshold binarization at 128"""
    img = Image.open(path).convert('L')
    img = img.point(lambda x: 255 if x > 128 else 0, '1')
    return np.array(img.convert('RGB'))


def preprocess_upscale2x(path):
    """Grayscale + 2x upscale + contrast 2.0 + sharpness 2.0"""
    img = Image.open(path).convert('L')
    w, h = img.size
    img = img.resize((w * 2, h * 2), Image.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    return np.array(img.convert('RGB'))


PREPROCESS = {
    'current':        preprocess_current,
    'raw':            preprocess_raw,
    'gray_only':      preprocess_gray_only,
    'high_contrast':  preprocess_adaptive_thresh,
    'sharpen_more':   preprocess_sharpen_more,
    'denoise_sharp':  preprocess_denoise_sharpen,
    'bilateral':      preprocess_bilateral_like,
    'unsharp_mask':   preprocess_unsharp_mask,
    'bright_contr':   preprocess_brightness_contrast,
    'binary_128':     preprocess_threshold_binary,
    'upscale_2x':     preprocess_upscale2x,
}

# Known problem words we want to track
WATCH_WORDS = [
    'складской',   'скпадской',   'скпадскои',    # image 3
    'кондитерского','кондитерскорго',               # image 4
    'Зайцев',      'Зайцых',                       # image 1
    'Генеральная',  'Генерельная',                  # image 1
    'Застройщик',   'Застрсйщик', 'Застрсйщию',   # image 1
]

if __name__ == '__main__':
    import sys
    images = sys.argv[1:] if len(sys.argv) > 1 else ['cv/1.jpg', 'cv/3.jpg', 'cv/4.jpg']

    for img_path in images:
        print(f'\n{"=" * 80}')
        print(f'IMAGE: {img_path}')
        print('=' * 80)

        for name, func in PREPROCESS.items():
            arr = func(img_path)
            items = ocr(arr)
            # Find watch words in results
            found = []
            for y, text, conf in items:
                for w in WATCH_WORDS:
                    if w.lower() in text.lower():
                        found.append(f'  "{text}" (conf={conf:.2f})')
            # Print compact results
            print(f'\n--- {name} ---')
            for y, text, conf in items:
                print(f'  y={y:4d} [{conf:.2f}] {text}')
            if found:
                print(f'  ** Watch words: {"; ".join(found)}')
