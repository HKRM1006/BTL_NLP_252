import re
import json
import os

INPUT_NER   = "../output/ner_results.json"
OUTPUT_FILE = "../output/srl_results.json"

# Từ điển
CONTRACT_VERBS = {
    'đồng ý', 'cam kết', 'bàn giao', 'thanh toán', 'hoàn trả',
    'bồi thường', 'yêu cầu', 'sửa chữa', 'tuân thủ', 'đảm bảo',
    'thực hiện', 'chấm dứt', 'thông báo', 'ký kết', 'vi phạm',
    'khấu trừ', 'hoàn lại', 'tháo dỡ', 'lắp đặt', 'cải tạo',
    'chịu', 'giữ', 'trả', 'nhận', 'giao', 'sử dụng', 'ưu tiên',
    'lập thành', 'quy định', 'tính',
}

PARTY_RE = re.compile(
    r'\b(Bên\s+[AB]|Hai\s+Bên|Các\s+Bên|bên\s+[ab]|hai\s+bên|các\s+bên)\b',
    re.IGNORECASE
)
RECIP_RE = re.compile(
    r'\bcho\s+(Bên\s+[AB]|bên\s+[ab])\b',
    re.IGNORECASE
)

TIME_RE = re.compile(
    r'(trước\s+\d+\s*(?:\([^)]+\))?\s*(?:ngày|tháng)'   # "trước 30 (ba mươi) ngày"
    r'|ngày\s+[\d/\-]+'                                   # "ngày 05/4"
    r'|trước\s+ngày(?:\s+\d+)?'                           # "trước ngày 5"
    r'|kể\s+từ\s+(?:ngày|thời\s+điểm)'                   # "kể từ ngày"
    r'|vào\s+ngày\s+\d+'                                  # "vào ngày 5"
    r'|hàng\s+tháng'                                      # "hàng tháng"
    r'|\d+\s*(?:\([^)]+\))?\s*(?:ngày|tháng)(?!\s+\d))', # "30 (ba mươi) ngày"
    re.IGNORECASE
)

COND_RE = re.compile(
    r'^(nếu|trong\s+trường\s+hợp|trừ\s+trường\s+hợp|khi\b)',
    re.IGNORECASE
)

NEGATION_RE = re.compile(
    r'\b(không\s+được|sẽ\s+không\s+(?:được|phải)|không\s+phải|cấm|không\s+được\s+phép)\b',
    re.IGNORECASE
)

PASSIVE_RE = re.compile(
    r'\b(phải\s+được|sẽ\s+được|được\s+(?:lập|thực hiện|tính|quy định))\b',
    re.IGNORECASE
)

MODALS = sorted([
    'sẽ không được ', 'sẽ không phải ', 'không được ',
    'phải được ', 'sẽ được ',
    'sẽ ', 'phải ', 'được ', 'có quyền ',
], key=len, reverse=True)

def extract_predicate(clause: str) -> tuple:
    cl = clause.lower()
    is_negated = bool(NEGATION_RE.search(clause))
    is_passive = bool(PASSIVE_RE.search(clause))

    pm = PASSIVE_RE.search(cl)
    if pm:
        rest = cl[pm.end():].lstrip()
        for verb in sorted(CONTRACT_VERBS, key=len, reverse=True):
            if rest.startswith(verb):
                return pm.group().strip() + ' ' + verb, is_negated, is_passive

    # Modal + verb
    for modal in MODALS:
        idx = cl.find(modal)
        if idx != -1:
            rest = cl[idx + len(modal):]
            for verb in sorted(CONTRACT_VERBS, key=len, reverse=True):
                if rest.startswith(verb):
                    return modal.strip() + ' ' + verb, is_negated, is_passive

    # Fallback: verb trực tiếp
    for verb in sorted(CONTRACT_VERBS, key=len, reverse=True):
        if verb in cl:
            return verb, is_negated, is_passive

    return None, is_negated, is_passive


def _find_agent(clause: str, condition_part: str | None,
                parties: list, recipient: str | None) -> str | None:
    search_scope = clause
    if condition_part and 'thì' in clause:
        search_scope = clause[clause.index('thì') + len('thì'):].strip()

    scope_lower = search_scope.lower()
    for p in parties:
        if (p.lower() in scope_lower
                and p.lower() != (recipient or '').lower()):
            return p
    return None

"""
Gán vai trò ngữ nghĩa cho 1 mệnh đề.
Input : clause (str), entities (list[dict]) từ NER.
Output: {'clause', 'predicate', 'roles'} với roles gồm:
        Predicate, Agent, Recipient, Theme, Time, Condition, Negation(bool)
"""
def extract_srl(clause: str, entities: list) -> dict:
    roles: dict = {}

    predicate, is_negated, is_passive = extract_predicate(clause)
    if predicate:
        roles['Predicate'] = predicate
    if is_negated:
        roles['Negation'] = True      # flag cho intent classifier downstream

    # Condition — toàn bộ mệnh đề phụ đến 'thì'
    condition_part = None
    if COND_RE.match(clause):
        condition_part = (clause[:clause.index('thì')].strip()
                         if 'thì' in clause else clause[:80].strip())
        roles['Condition'] = condition_part

    parties = [m.group() for m in PARTY_RE.finditer(clause)]
    recip_m = RECIP_RE.search(clause)
    recipient = recip_m.group(1) if recip_m else None
    if recipient:
        roles['Recipient'] = recipient

    agent = _find_agent(clause, condition_part, parties, recipient)
    if agent:
        roles['Agent'] = agent

    for e in entities:
        if e['label'] == 'MONEY':
            roles['Theme'] = e['text']
            break
    if 'Theme' not in roles and predicate:
        verb_word = predicate.split()[-1]
        idx = clause.lower().find(verb_word)
        if idx != -1:
            after = clause[idx + len(verb_word):].strip().lstrip(',').strip()
            if after and not PARTY_RE.match(after):
                roles['Theme'] = after.split('.')[0].strip()

    for e in entities:
        if e['label'] == 'DURATION':
            roles['Time'] = e['text']
            break
    if 'Time' not in roles:
        time_m = TIME_RE.search(clause)
        if time_m:
            roles['Time'] = time_m.group().strip()

    return {'clause': clause, 'predicate': predicate, 'roles': roles}


def srl_process(ner_path: str, output_path: str):
    ner_data = json.load(open(ner_path, encoding='utf-8'))
    results = []
    stats = {'predicate': 0, 'agent': 0, 'condition': 0, 'negation': 0}
    for item in ner_data:
        srl = extract_srl(item['clause'], item['entities'])
        results.append(srl)
        if srl['predicate']:             stats['predicate'] += 1
        if 'Agent'     in srl['roles']: stats['agent']     += 1
        if 'Condition' in srl['roles']: stats['condition'] += 1
        if srl['roles'].get('Negation'):stats['negation']  += 1
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    n = len(results)
    print(f"   SRL hoàn tất: {n} mệnh đề → {output_path}")
    print(f"   Predicate : {stats['predicate']}/{n} ({stats['predicate']/n:.0%})")
    print(f"   Agent     : {stats['agent']}/{n} ({stats['agent']/n:.0%})")
    print(f"   Condition : {stats['condition']}/{n} ({stats['condition']/n:.0%})")
    print(f"   Negation  : {stats['negation']}/{n} ({stats['negation']/n:.0%})")
    return results

INTENT_RULES = {
    'Obligation': {
        'high':   ['phải', 'có nghĩa vụ', 'cam kết', 'có trách nhiệm'],
        'medium': ['sẽ', 'cần', 'theo quy định', 'tuân thủ', 'thanh toán',
                   'bàn giao', 'thực hiện', 'đảm bảo'],
    },
    'Prohibition': {
        'high':   ['không được', 'cấm', 'không xâm phạm', 'không phải'],
        'medium': ['tự ý', 'không có sự đồng ý', 'không thực hiện'],
    },
    'Right': {
        'high':   ['có quyền', 'được quyền', 'quyền lợi', 'quyền sử dụng'],
        'medium': ['được', 'có thể', 'nhận', 'yêu cầu'],
    },
    'Termination': {
        'high':   ['chấm dứt hợp đồng', 'đơn phương chấm dứt', 'hết thời hạn thuê'],
        'medium': ['kết thúc', 'chấm dứt', 'hết hạn', 'không tách rời'],
    },
}


