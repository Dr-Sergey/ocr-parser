# Document Entity Extractor

Extracts structured fields from scanned protocol document images using PaddleOCR.

Designed for Russian-language architectural committee protocol extracts (*Выписка из протокола*). Given a directory of scanned page images, the tool recognises text via OCR and parses key fields into a structured JSON output.

## Extracted Fields

| Field | Description |
|---|---|
| Выписка из протокола | Protocol title / committee name |
| дата | Date |
| номер | Protocol number |
| пункт | Agenda item number |
| Наименование объекта | Object name |
| Авторы проекта | Project authors |
| Генеральная проектная организация | General design organisation |
| Застройщик | Developer / client |
| Рассмотрение на рабочей комиссии | Working committee review date |
| Референт | Referent |
| Докладчик | Speaker |
| Выступили | Those who spoke |

## Project Structure

```
.
├── extract_entities.py      # CLI entry point
├── document_extractor.py    # OCREngine, DocumentParser, DocumentExtractor classes
├── requirements.txt
├── tests/                   # Exploratory / smoke test scripts
│   ├── test_paddle.py
│   ├── test_preprocess.py
│   ├── test_preprocess2.py
│   ├── test_trocr.py
│   ├── test_upscale.py
│   └── test_upscale2.py
└── cv/                      # Input images (not tracked in git)
```

## Requirements

- Python 3.8+
- [PaddlePaddle](https://www.paddlepaddle.org.cn/en) ≥ 3.0
- PaddleOCR ≥ 3.4 with the `eslav_PP-OCRv5_mobile_rec` recognition model

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** The `eslav_PP-OCRv5_mobile_rec` model (Slavic/Cyrillic-optimised) is downloaded automatically by PaddleOCR on first run.

## Usage

### Command line

```bash
# Process images in the default ./cv directory, write result.json
python extract_entities.py

# Custom input directory and output file
python extract_entities.py path/to/images output.json
```

### Python API

```python
from document_extractor import DocumentExtractor

extractor = DocumentExtractor()
entities = extractor.extract_entities("path/to/scan.jpg")
print(entities)
```

### Output format

```json
{
  "1.jpg": {
    "Выписка из протокола": "Комиссии Архитектурного совета ...",
    "дата": "11.07.00",
    "номер": "11",
    "пункт": " ",
    "Наименование объекта": "ТЭО строительства ...",
    "Авторы проекта": "Иванов И.И., Петров П.П.",
    "Генеральная проектная организация": "ООО \"МосПроект\"",
    "Застройщик": "ЗАО \"Строй\"",
    "Рассмотрение на рабочей комиссии": " ",
    "Референт": "Сидоров С.С.",
    "Докладчик": " ",
    "Выступили": " "
  }
}
```

## How It Works

1. **`OCREngine`** — loads PaddleOCR lazily, upscales the input image 2× (Lanczos) for better glyph detection, runs inference, groups bounding boxes into text lines by Y-coordinate.
2. **`DocumentParser`** — walks lines top-to-bottom, matches each line against regex field detectors, accumulates multi-line values, applies OCR error corrections (Latin/Cyrillic substitutions, abbreviation fixes, etc.).
3. **`DocumentExtractor`** — thin facade combining both steps for single-call usage.

## Supported Image Formats

`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`
