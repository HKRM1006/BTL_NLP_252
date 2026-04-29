import re, os, json
from pathlib import Path
import unicodedata
from underthesea import pos_tag, sent_tokenize, dependency_parse
import pandas as pd
Path("../output").mkdir(exist_ok=True)
Path("../input").mkdir(exist_ok=True)
INPUT_FILE  = "../input/raw_contracts.txt"
CLAUSES_FILE = "../output/clauses.txt"
CHUNKS_FILE  = "../output/chunks.txt"
DEP_FILE     = "../output/dependency.json"
INPUT_FILE = 'input/raw_contracts.txt'
CLAUSES_FILE = 'output/clauses.txt'

SUBORD_KEYWORDS = [
    'nếu', 'trong trường hợp', 'trừ trường hợp', 'trừ khi', 
    'khi', 'sau khi', 'kể từ khi', 'cho đến khi', 'mặc dù'
]
"""
Các danh từ thường dùng trong hợp đồng
"""
PRONOUN_NP = {
    'bên a', 'bên b', 'hai bên', 'các bên', 'bên cho thuê', 'bên thuê',
    'người lao động', 'người sử dụng lao động', 'bên mua', 'bên bán'
}
NOUN_WORDS = {
    'hợp đồng', 'tài sản', 'tiền thuê', 'tiền đặt cọc', 'diện tích', 
    'quyền sử dụng đất', 'quyền sở hữu nhà ở', 'thời hạn thuê', 
    'nghĩa vụ', 'chi phí', 'trang thiết bị', 'địa chỉ', 'căn nhà'
}
SUBJECT_PATTERN = r'\b(Bên A|Bên B|Hai Bên|Các Bên|Bên thuê|Bên cho thuê|Người lao động)\b'

"""
Chuyển về utf-8
"""
def utf8_normalize(text):
    if not isinstance(text, str):
        return text
    return unicodedata.normalize("NFC", text)

"""
Hàm tiền xử lí dữ liệu
"""
def preprocess(text):
    start_match = re.search(r'Điều\s+1', text, re.IGNORECASE)
    if start_match:
        text = text[start_match.start():]
    lines = text.splitlines()
    cleaned_lines = []
    buffer = ""
    
    for line in lines:
        line = line.strip()
        if not line: continue
        if re.match(r'^(\d+\.|[a-z]\)|-)', line):
            if buffer: cleaned_lines.append(buffer)
            buffer = line
        else:
            buffer = f"{buffer} {line}" if buffer else line
            
    if buffer: cleaned_lines.append(buffer)
    return cleaned_lines

def segment_into_clauses(sentence):
    sub_regex = r'(?i)\b(' + '|'.join(SUBORD_KEYWORDS) + r')\b'
    parts = []
    start = 0
    for match in re.finditer(sub_regex, sentence):
        if match.start() > 20:
            parts.append(sentence[start:match.start()].strip().rstrip(','))
            start = match.start()
    parts.append(sentence[start:])
    final_clauses = []
    for p in parts:
        coord_split = re.split(f',?\s+(?:và|hoặc)\s+(?={SUBJECT_PATTERN})', p, flags=re.IGNORECASE)
        final_clauses.extend(coord_split)
    return [c.strip() for c in final_clauses if len(c.strip()) > 10]

def clause_splitting(input_file = INPUT_FILE, output_file = CLAUSES_FILE):
    with open(input_file, 'r', encoding='utf-8') as f:
        raw_content = f.read()
    processed_lines = preprocess(raw_content)
    all_clauses = []
    for line in processed_lines:
        sentences = sent_tokenize(line)
        for sent in sentences:
            clauses = segment_into_clauses(sent)
            for cl in clauses:
                cl = cl[0].upper() + cl[1:]
                if not cl.endswith('.'): cl += '.'
                all_clauses.append(cl)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_clauses))
    print(f"Thành công! Đã trích xuất {len(all_clauses)} mệnh đề.")

def iob_chunking(input_file=CLAUSES_FILE, output_file=CHUNKS_FILE):
    # 1. Mở rộng danh mục từ khóa và xử lý lỗi chính tả thường gặp trong hợp đồng
    # Thêm các biến thể lỗi vào để model vẫn nhận diện được
    TYPOS = {'sử sụng': 'sử dụng', 'đông': 'đồng', 'đảm bảm': 'đảm bảo'}
    all_special = sorted(list(PRONOUN_NP) + list(NOUN_WORDS) + list(TYPOS.keys()), 
                         key=len, reverse=True)
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    chunk_lines = []
    
    # Danh mục POS nòng cốt của cụm danh từ
    NP_POS_TAGS = {'N', 'Nc', 'Np', 'Nu', 'M', 'Ny', 'Nu'}
    # "Sticky words": Các từ thường là động từ/giới từ nhưng đóng vai trò bổ ngữ dính liền trong NP pháp lý
    STICKY_MODIFIERS = {
        'thuê', 'quy định', 'kèm', 'theo', 'gắn', 'liền', 'trên', 
        'tại', 'với', 'cho', 'hợp pháp', 'phát sinh'
    }

    for line in lines:
        sentence = utf8_normalize(line)
        
        # BƯỚC 1: Gộp thực thể chuyên ngành (MWE)
        temp_sent = sentence
        for mwe in all_special:
            mwe_norm = utf8_normalize(mwe)
            pattern = re.compile(r'\b' + re.escape(mwe_norm) + r'\b', re.IGNORECASE)
            temp_sent = pattern.sub(lambda m: m.group(0).replace(' ', '_'), temp_sent)

        # BƯỚC 2: POS Tagging
        try:
            raw_tags = pos_tag(temp_sent)
        except:
            raw_tags = [(w, 'N') for w in temp_sent.split()]

        # BƯỚC 3: Gán nhãn IOB với logic thông minh
        in_np = False
        for i, (word_raw, pos) in enumerate(raw_tags):
            word = word_raw.replace('_', ' ')
            word_lower = word.lower()

            # A. Xử lý dấu câu và các ký hiệu ngắt
            if pos == 'CH' or re.match(r'^[.,;:!]$', word):
                # Ngoại lệ: Nếu là dấu ngoặc đơn đang chứa số tiền/chữ (ví dụ: (một)) 
                # thì có thể giữ NP nếu từ trước và sau đều là NP. 
                # Ở đây ta ưu tiên ngắt để đảm bảo an toàn pháp lý.
                chunk_lines.append(f"{word}\tO")
                in_np = False
                continue

            # B. Xác định thực thể
            is_legal_term = word_lower in [item.lower() for item in all_special]
            
            # C. Logic quyết định nhãn
            # 1. Là thực thể chuyên ngành hoặc danh từ/số lượng
            if is_legal_term or pos in NP_POS_TAGS:
                if not in_np:
                    chunk_lines.append(f"{word}\tB-NP")
                    in_np = True
                else:
                    chunk_lines.append(f"{word}\tI-NP")
            
            # 2. Là "Sticky word" bổ nghĩa cho NP phía trước
            elif in_np and (pos in {'A', 'V', 'E'} and word_lower in STICKY_MODIFIERS):
                chunk_lines.append(f"{word}\tI-NP")
            
            # 3. Xử lý số liệu và đơn vị (ví dụ: "5 tầng", "100 m2")
            elif in_np and (re.match(r'^\d+([.,]\d+)?$', word) or word_lower in {'m2', 'vnđ', 'tầng'}):
                chunk_lines.append(f"{word}\tI-NP")

            # 4. Các trường hợp còn lại
            else:
                chunk_lines.append(f"{word}\tO")
                in_np = False

        chunk_lines.append("") # Kết thúc một câu bằng dòng trống

    # Lưu kết quả
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(chunk_lines))
    

def process_dependency_parsing(input_file = CLAUSES_FILE, output_file = CHUNKS_FILE):
    with open(input_file, 'r', encoding='utf-8') as f:
        clauses = [line.strip() for line in f if line.strip()]
    all_parsed_results = []
    for clause in clauses:
        try:
            parsed_clause = dependency_parse(clause)
            all_parsed_results.append(parsed_clause)
        except Exception as e:
            print(f"Lỗi khi xử lý mệnh đề: {clause[:30]}... - {e}")
            continue
    with open(output_file, 'w', encoding='utf-8') as f:
        for parsed in all_parsed_results:
            f.write(f"Mệnh đề: { ' '.join([t[0] for t in parsed]) }\n")
            f.write(f"{'ID':<5}{'Token':<25}{'Head':<10}{'Rel':<15}\n")
            f.write("-" * 55 + "\n")
            for i, (token, head, rel) in enumerate(parsed, 1):
                f.write(f"{i:<5}{token:<25}{head:<10}{rel:<15}\n")
            f.write("\n" + "="*55 + "\n\n")
