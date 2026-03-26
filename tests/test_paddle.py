"""Test PaddleOCR on image 1 — compare with EasyOCR results."""
import os
os.environ['FLAGS_use_mkldnn'] = '0'
os.environ['FLAGS_enable_pir_in_executor'] = '0'
os.environ['FLAGS_pir_apply_inplace_pass'] = '0'

import paddle
paddle.set_flags({'FLAGS_use_mkldnn': 0})

from paddleocr import PaddleOCR
from PIL import Image, ImageEnhance
import numpy as np

print("Loading PaddleOCR (Russian)...")
# PP-OCRv5 detection crashes on this CPU (OneDNN/PIR bug).
# Use PP-OCRv3 detection + PP-OCRv5 eslav recognition.
ocr = PaddleOCR(
    text_detection_model_name='PP-OCRv5_server_det',
    text_recognition_model_name='eslav_PP-OCRv5_mobile_rec',
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

print("Processing image 1...")
img = Image.open('cv/1.jpg').convert('L')
img = ImageEnhance.Contrast(img).enhance(2.0)
img = ImageEnhance.Sharpness(img).enhance(2.0)
img_rgb = img.convert('RGB')
img_array = np.array(img_rgb)

results = list(ocr.predict(img_array))

print("\nPaddleOCR results (sorted by Y):")
print("-" * 70)
for res in results:
    if res is None:
        continue
    boxes = res.get('dt_polys', [])
    texts = res.get('rec_texts', [])
    scores = res.get('rec_scores', [])
    if not boxes:
        # Try alternative keys
        print("Keys:", list(res.keys()) if hasattr(res, 'keys') else type(res))
        continue
    pairs = list(zip(boxes, texts, scores))
    pairs.sort(key=lambda p: p[0][0][1])
    for bbox, text, score in pairs:
        y = int(bbox[0][1])
        x = int(bbox[0][0])
        print("y={:4d} x={:4d} conf={:.2f}  {}".format(y, x, score, text))
