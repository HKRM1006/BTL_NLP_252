import re
import json
import os

INPUT_FILE  = "../output/clauses.txt"
OUTPUT_FILE = "../output/ner_results.json"

NER_PATTERNS = [
    # LAW
    ('LAW', re.compile(
        r'(Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|Quyết\s+định)'
        r'[^,;.\n]{3,60}'
        r'(?:\d{4}|\d{2}/\d{4}/\w+)',
        re.IGNORECASE
    )),
    ('LAW', re.compile(
        r'(quy\s+định\s+của\s+)?pháp\s+luật(\s+Việt\s+Nam)?',
        re.IGNORECASE
    )),

    # PARTY 
    ('PARTY', re.compile(
        r'\b(Bên\s+[AB]|Hai\s+Bên|Các\s+Bên'
        r'|bên\s+cho\s+thuê|bên\s+thuê'
        r'|hai\s+bên|các\s+bên)\b',
        re.IGNORECASE
    )),

    # MONEY — số + đơn vị tiền
    ('MONEY', re.compile(
        r'[\d][\d.,]*'
        r'\s*(VNĐ|đồng|VND)'
        r'(/tháng|/năm|/ngày)?',
        re.IGNORECASE
    )),
    # MONEY — cụm danh từ chỉ khoản tiền
    ('MONEY', re.compile(
        r'\b('
        r'tiền\s+(?:đặt\s+cọc|thuê(?:\s+nhà)?|điện|nước|vệ\s+sinh|bồi\s+thường|phạt)'
        r'|một\s+khoản\s+tiền(?:\s+thuê)?'
        r'|khoản\s+tiền(?:\s+chi\s+phí|\s+thuê)?'
        r'|số\s+tiền(?:\s+đặt\s+cọc|này)?'
        r')\b',
        re.IGNORECASE
    )),

    # DATE — ngày/tháng/năm cụ thể
    ('DATE', re.compile(
        r'(ngày\s+\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}'
        r'|ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}'
        r'|ngày\s+\d{1,2}\s+hàng\s+tháng'
        r'|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})',
        re.IGNORECASE
    )),

    # DURATION — khoảng thời gian
    ('DURATION', re.compile(
        r'(\d+\s*(?:\([^)]+\))?\s*(?:ngày|tháng|năm)'
        r'|thời\s+hạn\s+\d+\s*(?:ngày|tháng|năm))',
        re.IGNORECASE
    )),

    # RATE — tỷ lệ phần trăm 
    ('RATE', re.compile(
        r'[\d]+[.,]?[\d]*\s*%'
        r'\s*(/ngày|/tháng|/năm|mỗi\s+ngày|mỗi\s+tháng)?',
        re.IGNORECASE
    )),

    # PENALTY — phạt / bồi thường
    ('PENALTY', re.compile(
        r'\b(phạt|bồi\s+thường|khấu\s+trừ|tiền\s+phạt|mức\s+phạt'
        r'|không\s+hoàn\s+trả|chịu\s+trách\s+nhiệm)\b',
        re.IGNORECASE
    )),
]

"""
Trích xuất thực thể từ 1 mệnh đề.
Trả về list[dict] với keys: text, label, start, end.
"""
def extract_entities(clause: str) -> list:
    entities: list[dict] = []
    covered: set[int] = set()

    for label, pattern in NER_PATTERNS:
        for m in pattern.finditer(clause):
            span = set(range(m.start(), m.end()))
            if span & covered:
                continue          
            entities.append({
                'text':  m.group().strip(),
                'label': label,
                'start': m.start(),
                'end':   m.end(),
            })
            covered |= span

    entities.sort(key=lambda e: e['start'])
    return entities

def ner_process(input_path: str, output_path: str):
    with open(input_path, encoding='utf-8') as f:
        clauses = [l.strip() for l in f if l.strip() and len(l.strip()) > 10]

    results = []
    label_counts: dict[str, int] = {}
    for clause in clauses:
        ents = extract_entities(clause)
        results.append({'clause': clause, 'entities': ents})
        for e in ents:
            label_counts[e['label']] = label_counts.get(e['label'], 0) + 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


    return results

