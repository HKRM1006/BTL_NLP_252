import json
import torch
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer, CrossEncoder
import os
import google.generativeai as genai
API_KEY = "YOUR_API_KEY_HERE" 
genai.configure(api_key=API_KEY)
gemini_model = genai.GenerativeModel('gemini-3.1-flash-lite-preview')
CLAUSES_FILE = "output/clauses.txt"
NER_FILE = "output/ner_results.json"
SRL_FILE = "output/srl_results.json"
INTENT_FILE = "output/intent_classification.txt"
device = "cuda" if torch.cuda.is_available() else "cpu"
with open(CLAUSES_FILE, 'r', encoding='utf-8') as f:
    clause_list = [l.strip() for l in f if l.strip()]
with open(NER_FILE, 'r', encoding='utf-8') as f:
    ner_data = json.load(f)
with open(SRL_FILE, 'r', encoding='utf-8') as f:
    srl_data = json.load(f)
with open(INTENT_FILE, 'r', encoding='utf-8') as f:
    intent_data = {}
    for line in f:
        parts = line.strip().rsplit(' ', 1)
        if len(parts) == 2:
            intent_data[parts[0].strip()] = parts[1].strip()

BI_ENCODER_NAME = "keepitreal/vietnamese-sbert" 
CROSS_ENCODER_NAME = "itdainb/PhoRanker"

print("Đang tải các models... !")
bi_encoder = SentenceTransformer(BI_ENCODER_NAME)
cross_encoder = CrossEncoder(CROSS_ENCODER_NAME)

def setup_vector_db(clause_list, intent_data, ner_data, srl_data):
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=BI_ENCODER_NAME, device=device
    )
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="legal_clauses", embedding_function=emb_fn)

    unique_data = {}
    for i, clause in enumerate(clause_list):
        if clause not in unique_data:
            ner_entry = next((r for r in ner_data if r['clause'] == clause), None)
            srl_entry = next((r for r in srl_data if r['clause'] == clause), None)
            unique_data[clause] = {
                "id": f"id_{i}",
                "metadata": {
                    "intent": intent_data.get(clause, 'Unknown'),
                    "entities": json.dumps(ner_entry['entities'] if ner_entry else []),
                    "srl": json.dumps(srl_entry['roles'] if srl_entry else {})
                }
            }

    collection.add(
        documents=list(unique_data.keys()),
        metadatas=[v['metadata'] for v in unique_data.values()],
        ids=[v['id'] for v in unique_data.values()]
    )
    return collection

def retrieve_and_rerank(query, collection, top_k=10, top_n=3, threshold=-2.0):
    results = collection.query(query_texts=[query], n_results=top_k)
    if not results['documents'][0]: return []

    docs = results['documents'][0]
    metas = results['metadatas'][0]

    pairs = [[query, doc] for doc in docs]
    scores = cross_encoder.predict(pairs)
    
    reranked_results = []
    for i in range(len(docs)):
        if scores[i] < threshold: continue
        
        reranked_results.append({
            "clause": docs[i],
            "score": float(scores[i]),
            "intent": metas[i]['intent'],
            "entities": json.loads(metas[i]['entities']),
            "srl": json.loads(metas[i]['srl'])
        })

    return sorted(reranked_results, key=lambda x: x['score'], reverse=True)[:top_n]

def generate_answer(query, retrieved_docs):
    if not retrieved_docs:
        return "Xin lỗi, tôi không tìm thấy dữ liệu liên quan trong hợp đồng."
    context_text = "\n".join([f"- {d['clause']}" for d in retrieved_docs])
    prompt = f"""
    Dựa trên các điều khoản hợp đồng được cung cấp dưới đây, hãy trả lời câu hỏi của người dùng một cách chính xác, khách quan và dễ hiểu.
    
    ĐIỀU KHOẢN HỢP ĐỒNG:
    {context_text}
    
    CÂU HỎI: {query}
    
    LƯU Ý:
    - Chỉ trả lời dựa trên thông tin được cung cấp. 
    - Nếu thông tin không có trong điều khoản, hãy nói bạn không biết.
    - Trình bày câu trả lời ngắn gọn, có gạch đầu dòng nếu cần.
    - TRẢ LỜI BẰNG TIẾNG VIỆT.
    """

    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Lỗi khi gọi Gemini API: {str(e)}"


def chat_loop(collection):
    os.system('cls' if os.name == 'nt' else 'clear')
    print("="*50)
    print("PHÁP LÝ AI - HỆ THỐNG TRUY VẤN HỢP ĐỒNG")
    print("Gõ 'exit' để thoát chương trình")
    print("="*50)

    while True:
        query = input("\nNgười dùng: ").strip()
        if not query: continue
        if query.lower() in ['exit', 'quit']: break
        print("Đang suy nghĩ...")
        best_docs = retrieve_and_rerank(query, collection)
        answer = generate_answer(query, best_docs)
        print(f"\nChatbot: {answer}")
        if best_docs:
            print("-" * 20)
            print("Trích dẫn:")
            for i, d in enumerate(best_docs):
                print(f"{i+1}. {d['clause']} (Độ liên quan: {round(d['score'], 2)})")
        print("-" * 50)

if __name__ == "__main__":
    collection = setup_vector_db(clause_list, intent_data, ner_data, srl_data)
    chat_loop(collection)