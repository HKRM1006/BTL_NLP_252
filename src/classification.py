import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from underthesea import word_tokenize
import os

model_path = './phobert_finetune_best'
input_path = r"C:\Users\minhh\Downloads\NLP\output\clauses.txt"
output_path = r"C:\Users\minhh\Downloads\NLP\output\intent_classification.txt"

tokenizer = AutoTokenizer.from_pretrained('vinai/phobert-base')
model = AutoModelForSequenceClassification.from_pretrained(model_path)

id2label = model.config.id2label

clf = pipeline("text-classification", model=model, tokenizer=tokenizer, device=-1)

def predict(text):
    text = text.strip('- ').strip()
    if not text:
        return None, 0
    
    segmented_text = word_tokenize(text, format='fixed')
    result = clf(segmented_text)[0]
    
    label_raw = result['label']
    if label_raw.startswith('LABEL_'):
        label_id = int(label_raw.split('_')[-1])
        label_name = id2label[label_id]
    else:
        label_name = label_raw
        
    return label_name, result['score']

with open(input_path, mode="r", encoding="utf-8") as f:
    clauses = [line.strip() for line in f.readlines() if line.strip()]

with open(output_path, mode="w", encoding="utf-8") as out_f:
    for clause in clauses:
        label, score = predict(clause)
        if label:
            out_f.write(f"{clause} {label}\n")