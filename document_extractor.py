#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Модуль для распознавания сущностей из изображений документов.
Содержит классы OCREngine и DocumentParser.
"""

import re

import numpy as np
from paddleocr import PaddleOCR
from PIL import Image


class OCREngine:
    """Обёртка над PaddleOCR: предобработка изображений и извлечение текста."""

    def __init__(self):
        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            self._reader = PaddleOCR(
                text_detection_model_name='PP-OCRv5_mobile_det',
                text_recognition_model_name='eslav_PP-OCRv5_mobile_rec',
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return self._reader

    def preprocess_image(self, image_path):
        """Предобработка изображения для улучшения качества OCR.

        2× upscale (Lanczos) повышает уверенность детектора на мелких глифах.
        """
        img = Image.open(image_path).convert('RGB')
        w, h = img.size
        return img.resize((w * 2, h * 2), Image.LANCZOS)

    def ocr_image(self, img):
        """Распознавание текста из изображения через PaddleOCR."""
        img_rgb = img.convert('RGB')
        img_array = np.array(img_rgb)
        reader = self._get_reader()
        results = list(reader.predict(img_array))

        items = []
        seen = set()
        for res in results:
            boxes = res.get('dt_polys', [])
            texts = res.get('rec_texts', [])
            scores = res.get('rec_scores', [])
            for bbox, text, score in zip(boxes, texts, scores):
                key = (int(bbox[0][0]), int(bbox[0][1]), text)
                if key not in seen:
                    seen.add(key)
                    items.append((bbox, text, score))

        items.sort(key=lambda r: r[0][0][1])

        img_h = img_array.shape[0]
        line_y_threshold = max(20, int(img_h * 0.035))

        lines = []
        current_line = []
        line_start_y = None
        for bbox, text, conf in items:
            top_y = (bbox[0][1] + bbox[3][1]) / 2
            if line_start_y is not None and abs(top_y - line_start_y) > line_y_threshold:
                line_text = ' '.join(
                    t for _, t, _ in sorted(
                        current_line, key=lambda r: r[0][0][0]
                    )
                )
                lines.append(line_text)
                current_line = []
                line_start_y = None
            current_line.append((bbox, text, conf))
            if line_start_y is None:
                line_start_y = top_y
        if current_line:
            line_text = ' '.join(
                t for _, t, _ in sorted(
                    current_line, key=lambda r: r[0][0][0]
                )
            )
            lines.append(line_text)
        return '\n'.join(lines)

    def extract_text(self, image_path):
        """Предобработка + OCR: возвращает распознанный текст."""
        img = self.preprocess_image(image_path)
        return self.ocr_image(img)


class DocumentParser:
    """Парсинг OCR-текста в структурированный словарь полей документа."""

    FIELD_DETECTORS = [
        ('title', r'ВЫПИСКА\s+ИЗ\s+ПРОТОКОЛ'),
        ('Наименование объекта',
         r'[НнH]а.{2,12}[ваo].{0,5}[нН].{0,5}бъ.{0,5}[а-яА-Я]*\s*[:;]'),
        ('Авторы проекта',
         r'[АAа.Л]*[воп]тор.{0,5}пр[а-яА-ЯёЁ]{1,8}[:;]'),
        ('gen_proj',
         r'[ГгG]ен.{4,12}пр[а-яА-ЯёЁ]{3,10}'),
        ('org_cont',
         r'^\s*[оаО0].{0,2}ган.{1,3}заци'),
        ('Застройщик',
         r'[ЗзZ3].{0,2}стр.{0,4}[щш].{0,3}[:;]?'),
        ('Рассмотрение на рабочей комиссии',
         r'[РрR]ас.{3,12}[нН].+на\s+раб'),
        ('Референт',
         r'[РрR].{1,3}ферент'),
        ('Докладчик',
         r'[ДдD].{1,4}[лп]адчи[кн]|[ДдD]окладчик'),
        ('Выступили',
         r'[ВвVЕе].{0,3}[стц]упил[иы]'),
    ]

    RESULT_FIELDS = [
        'Выписка из протокола',
        'дата',
        'номер',
        'пункт',
        'Наименование объекта',
        'Авторы проекта',
        'Генеральная проектная организация',
        'Застройщик',
        'Рассмотрение на рабочей комиссии',
        'Референт',
        'Докладчик',
        'Выступили',
    ]

    @staticmethod
    def clean_value(text):
        """Очистка значения поля от артефактов OCR."""
        text = text.replace(u'\u201c', '"').replace(u'\u201d', '"')
        text = text.replace(u'\u201e', '"')
        text = text.replace(u'\u2018', "'").replace(u'\u2019', "'")
        text = re.sub(r"[|`\[\]{}]", '', text)
        text = re.sub(u'[«»]', '', text)
        text = re.sub(r'^[\s:;,.*_—\-]+', '', text)
        text = re.sub(r'[\s:;,.*_—\-]+$', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    @staticmethod
    def fix_ocr_errors(text):
        """Исправление типичных ошибок OCR в значениях."""
        text = re.sub(r'\b000\b', 'ООО', text)
        text = re.sub(r'\b3[AА][O0О]\b', 'ЗАО', text)
        text = re.sub(r'\bТэО\b', 'ТЭО', text)
        text = re.sub(r'(?<![А-ЯЁ\w])[А-ЯЁ]\s+(?=[А-ЯЁ][а-яё]{2,})', '', text)
        text = re.sub(r'\s*_\s*', ' ', text)
        text = re.sub(u'\u2014\\s*', '', text)
        text = re.sub(
            r'([\u0410-\u042f\u0430-\u044f]):([\u0410-\u042f\u0430-\u044f])',
            r'\1.\2', text
        )
        text = re.sub(r'(?<=[.\s])B(?=[.,\s]|$)', 'В', text)
        text = re.sub(r"^['\"]\s*$", '', text)
        text = re.sub(r"^['\"]\s+", '', text)
        text = re.sub(r"\s+['\"]$", '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def detect_field(self, line):
        """Определяет поле по строке. Возвращает (имя, match) или None."""
        for name, pattern in self.FIELD_DETECTORS:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                return name, match
        return None, None

    def extract_value_after_colon(self, line, match):
        """Извлекает значение после разделителя в строке."""
        matched = match.group()
        if matched and matched[-1] in ':;':
            return self.clean_value(line[match.end():])
        rest = line[match.end():]
        sep_pos = -1
        for i, c in enumerate(rest):
            if c in ':;':
                sep_pos = i
                break
        if sep_pos != -1:
            return self.clean_value(rest[sep_pos + 1:])
        return self.clean_value(rest)

    def _flush_field(self, result, field_name, value_parts):
        """Записывает накопленное значение в результат."""
        if not field_name:
            return
        value = ' '.join(p for p in value_parts if p)
        value = self.clean_value(value)
        if field_name in result:
            result[field_name] = value if value else ' '

    def _parse_date_line(self, line, result):
        """Извлекает дату, номер и пункт из строки."""
        date_match = re.search(r'(\d{2})[.,](\d{2})[.,](\d{2,4})', line)
        if not date_match:
            date_match = re.search(r'(\d{2})[.,](\d{4})', line)
            if date_match:
                full = date_match.group(2)
                m, y = full[:2], full[2:]
                result['дата'] = '{}.{}.{}'.format(
                    date_match.group(1), m, y
                )
                self._extract_num_punkt(
                    line[date_match.end():], result
                )
                return
        if date_match:
            d = date_match.group(1)
            m = date_match.group(2)
            y = date_match.group(3)
            result['дата'] = '{}.{}.{}'.format(d, m, y)
            self._extract_num_punkt(
                line[date_match.end():], result
            )

    @staticmethod
    def _extract_num_punkt(text, result):
        """Извлечение номера и пункта из текста после даты."""
        tokens = text.split()
        punkt_re = r'п.{0,4}нк|ПНКТ|пункт'
        punkt_idx = len(tokens)
        for i, t in enumerate(tokens):
            if re.search(punkt_re, t, re.IGNORECASE):
                punkt_idx = i
                break
        nom = [t for t in tokens[:punkt_idx]
               if re.fullmatch(r'\d+', t)]
        pkt = [t for t in tokens[punkt_idx:]
               if re.fullmatch(r'\d+', t)]
        if nom:
            result['номер'] = nom[0]
        if pkt:
            result['пункт'] = pkt[0]

    def parse_lines(self, lines):
        """Построчный парсинг OCR-текста в структурированный словарь."""
        result = {field: ' ' for field in self.RESULT_FIELDS}

        title_lines = []
        title_started = False
        current_field = None
        current_value_parts = []
        gen_proj_value = ''

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            field_name, match = self.detect_field(stripped)

            # --- Заголовок ---
            if field_name == 'title':
                title_started = True
                after = stripped[match.end():]
                after = re.sub(r'^[АAа\s]*', '', after)
                after = self.clean_value(after)
                if after:
                    title_lines.append(after)
                continue

            if title_started and field_name is None:
                date_re = r'\d{2}[.,]\d{2}[.,]\d{2,4}|\d{2}[.,]\d{4}'
                if re.search(date_re, stripped):
                    title_started = False
                    self._parse_date_line(stripped, result)
                    continue
                title_lines.append(self.clean_value(stripped))
                continue

            if title_started and field_name is not None:
                title_started = False

            if field_name is None and re.search(
                    r'\d{2}[.,]\d{2}[.,]\d{2,4}', stripped):
                self._parse_date_line(stripped, result)
                continue

            if field_name == 'org_cont':
                continue

            if field_name == 'gen_proj':
                self._flush_field(result, current_field, current_value_parts)
                rest = stripped[match.end():]
                rest = re.sub(r'^[а-яА-Я]*\s*', '', rest)
                rest = re.sub(
                    r'\s*[оа].{0,2}ган.{1,3}заци[яий]?\s*:?\s*',
                    '', rest, flags=re.IGNORECASE
                )
                value = self.clean_value(rest)
                gen_proj_value = value
                current_field = 'Генеральная проектная организация'
                current_value_parts = [gen_proj_value] if gen_proj_value else []
                continue

            if field_name is not None:
                self._flush_field(result, current_field, current_value_parts)

                current_field = field_name
                if field_name == 'Рассмотрение на рабочей комиссии':
                    sep_pos = -1
                    for i, c in enumerate(stripped):
                        if c in ':;':
                            sep_pos = i
                            break
                    if sep_pos != -1:
                        value = self.clean_value(stripped[sep_pos + 1:])
                    else:
                        value = ''
                    current_value_parts = [value] if value else []
                elif field_name == 'Застройщик':
                    rest = stripped[match.end():]
                    colon_pos = rest.find(':')
                    semi_pos = rest.find(';')
                    sep = -1
                    if colon_pos != -1:
                        sep = colon_pos
                    elif semi_pos != -1:
                        sep = semi_pos
                    if sep != -1:
                        value = self.clean_value(rest[sep + 1:])
                    else:
                        rest = re.sub(
                            r'^[а-яА-Я]{0,3}\s+(?:[А-Я]\s+)?', '', rest
                        )
                        value = self.clean_value(rest)
                    current_value_parts = [value] if value else []
                else:
                    value = self.extract_value_after_colon(stripped, match)
                    current_value_parts = [value] if value else []
                continue

            if current_field:
                current_value_parts.append(self.clean_value(stripped))

        self._flush_field(result, current_field, current_value_parts)

        if title_lines:
            result['Выписка из протокола'] = ' '.join(title_lines)

        for key in result:
            if result[key] and result[key] != ' ':
                result[key] = self.fix_ocr_errors(result[key])

        return result

    def parse_text(self, text):
        """Парсинг OCR-текста (строки через \\n) в словарь."""
        return self.parse_lines(text.split('\n'))


class DocumentExtractor:
    """Высокоуровневый класс: OCR + парсинг документа."""

    def __init__(self):
        self.ocr_engine = OCREngine()
        self.parser = DocumentParser()

    def extract_entities(self, image_path):
        """Извлечение всех сущностей из изображения документа."""
        text = self.ocr_engine.extract_text(image_path)
        return self.parser.parse_text(text)
