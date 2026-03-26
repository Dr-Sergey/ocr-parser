#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Скрипт для распознавания сущностей из изображений документов.
Использует DocumentExtractor из document_extractor.py.

Зависимости: paddlepaddle, paddleocr, Pillow
"""

import glob
import json
import os
import sys

from document_extractor import DocumentExtractor


def process_directory(extractor, input_dir, output_file):
    """Обработка всех изображений в директории."""
    image_extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff')
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, ext)))

    image_files.sort()

    if not image_files:
        print('Изображения не найдены в директории: {}'.format(input_dir))
        sys.exit(1)

    results = {}
    for image_path in image_files:
        filename = os.path.basename(image_path)
        print('Обработка: {}'.format(filename))
        entities = extractor.extract_entities(image_path)
        results[filename] = entities

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print('Результат сохранён в: {}'.format(output_file))
    return results


def main():
    """Точка входа."""
    input_dir = 'cv'
    output_file = 'result.json'

    if len(sys.argv) > 1:
        input_dir = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]

    if not os.path.isdir(input_dir):
        print('Директория не найдена: {}'.format(input_dir))
        sys.exit(1)

    extractor = DocumentExtractor()
    results = process_directory(extractor, input_dir, output_file)

    for filename, entities in results.items():
        print('\n--- {} ---'.format(filename))
        for key, value in entities.items():
            print('  {}: {}'.format(key, value))


if __name__ == '__main__':
    main()
