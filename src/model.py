import pandas as pd
from underthesea import word_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset
from datasets import ClassLabel
import pandas as pd
import evaluate
import random
model_name = 'vinai/phobert-base'
tokenizer  = AutoTokenizer.from_pretrained(model_name)
subjects = ["Bên A", "Bên B", "Bên cho thuê", "Bên thuê", "Các bên"]
objects = ["nhà ở", "diện tích thuê", "tài sản", "tiền đặt cọc", "mặt bằng", "hợp đồng"]
time_conditions = ["trong vòng 30 ngày", "trước ngày 05 hàng tháng", "ngay khi ký hợp đồng", "theo thỏa thuận"]

templates = {
    "Obligation": [
        "{sub} có nghĩa vụ bàn giao {obj} {cond}.",
        "{sub} cam kết thanh toán {obj} đúng hạn {cond}.",
        "Việc bảo trì {obj} là trách nhiệm của {sub}.",
        "{sub} phải thực hiện chuyển nhượng {obj} {cond}."
    ],
    "Right": [
        "{sub} có quyền sử dụng {obj} theo quy định.",
        "{sub} được phép yêu cầu sửa chữa {obj}.",
        "{sub} toàn quyền quyết định đối với {obj} {cond}.",
        "Quyền sở hữu {obj} thuộc về {sub}."
    ],
    "Prohibition": [
        "{sub} không được phép tự ý thay đổi {obj}.",
        "Nghiêm cấm {sub} sử dụng {obj} sai mục đích.",
        "{sub} không được chuyển nhượng {obj} cho bên thứ ba.",
        "{sub} không có quyền can thiệp vào {obj} của bên kia."
    ],
    "Termination": [
        "Hợp đồng sẽ chấm dứt nếu {sub} không bàn giao {obj}.",
        "Trường hợp {sub} vi phạm {cond}, hợp đồng sẽ bị hủy bỏ.",
        "Hết thời hạn thuê, {sub} phải hoàn trả {obj}.",
        "Việc đơn phương chấm dứt hợp đồng bởi {sub} sẽ dẫn đến bồi thường."
    ],
    "Information": [
        "Diện tích {obj} là 150m2.",
        "Địa chỉ của {obj} đặt tại xxx.",
        "{obj} bao gồm các trang thiết bị đi kèm.",
        "Giá thuê {obj} được ấn định là 10 triệu đồng/tháng."
    ]
}

def generate_clauses(n_samples_per_label=200):
    data = []
    for label, temp_list in templates.items():
        for _ in range(n_samples_per_label):
            template = random.choice(temp_list)
            clause = template.format(
                sub=random.choice(subjects),
                obj=random.choice(objects),
                cond=random.choice(time_conditions)
            )
            data.append({"clause": clause, "label": label})
    return pd.DataFrame(data)

df = generate_clauses(250)
def tokenize(batch):
    texts = [str(word_tokenize(t, format='fixed')) for t in batch['clause']]
    return tokenizer(texts, truncation=True, padding='max_length', max_length=128)
ds = Dataset.from_pandas(df[['clause', 'label']].rename(columns={'label': 'labels'}))

unique_labels = sorted(df['label'].unique())
label2id = {l: i for i, l in enumerate(unique_labels)}
id2label = {i: l for l, i in label2id.items()}

class_names = ClassLabel(names=unique_labels)
ds = Dataset.from_pandas(df[['clause', 'label']].rename(columns={'label': 'labels'}))

ds = ds.map(lambda x: {'labels': label2id[x['labels']]})
ds = ds.cast_column("labels", class_names)


ds = ds.map(tokenize, batched=True)
ds = ds.train_test_split(test_size=0.2, stratify_by_column='labels')
 
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, 
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id 
)
 
args = TrainingArguments(
    output_dir='./phobert_finetune',
    num_train_epochs=10,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    eval_strategy='epoch',
    save_strategy='best',
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    learning_rate=2e-5,
    warmup_ratio=0.1,
    weight_decay=0.01,
)
 
metric = evaluate.load('f1')
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return metric.compute(predictions=preds, references=labels, average='macro')
 
trainer = Trainer(model=model, args=args,
                  train_dataset=ds['train'], eval_dataset=ds['test'],
                  compute_metrics=compute_metrics)
trainer.train()
trainer.save_model('./phobert_finetune_best')
