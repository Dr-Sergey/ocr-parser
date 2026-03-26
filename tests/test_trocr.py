"""Test TrOCR Russian model on a sample crop from image 1."""
import easyocr
import numpy as np
from PIL import Image, ImageEnhance
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

print("Loading EasyOCR detector...")
reader = easyocr.Reader(['ru'], gpu=False)

print("Loading TrOCR Russian model...")
processor = TrOCRProcessor.from_pretrained('raxtemur/trocr-base-ru')
model = VisionEncoderDecoderModel.from_pretrained('raxtemur/trocr-base-ru')

print("Processing image 1...")
img = Image.open('cv/1.jpg').convert('L')
img = ImageEnhance.Contrast(img).enhance(2.0)
img = ImageEnhance.Sharpness(img).enhance(2.0)
img_rgb = img.convert('RGB')
img_array = np.array(img)

# Get bounding boxes from EasyOCR
results = reader.readtext(img_array)
results.sort(key=lambda r: r[0][0][1])

print("\nComparing EasyOCR vs TrOCR recognition:")
print("-" * 70)
for bbox, easyocr_text, conf in results:
    # Crop region for TrOCR
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    x1, x2 = max(0, int(min(xs)) - 5), int(max(xs)) + 5
    y1, y2 = max(0, int(min(ys)) - 5), int(max(ys)) + 5
    crop = img_rgb.crop((x1, y1, x2, y2))

    # TrOCR recognition
    pixel_values = processor(crop, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    trocr_text = processor.batch_decode(
        generated_ids, skip_special_tokens=True
    )[0]

    y = int(bbox[0][1])
    print("y={:4d} EasyOCR: {:40s} TrOCR: {}".format(
        y, easyocr_text, trocr_text
    ))
