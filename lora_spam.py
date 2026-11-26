# LoRA 微調 LLM 做垃圾簡訊分類：訓練前測一次 → LoRA 訓練 → 訓練後再測一次
# 安裝（一次就好）：
#   pip install torch --index-url https://download.pytorch.org/whl/cu121
#   pip install transformers peft datasets
# 執行：python lora_spam.py
import json, random, time
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # 想試大一點可改 "Qwen/Qwen2.5-1.5B-Instruct"
SEED, N_TEST, N_TRAIN, EPOCHS, LR = 42, 100, 500, 2, 2e-4   # 測試/訓練各類別筆數
random.seed(SEED); torch.manual_seed(SEED)

# ---------- 資料：UCI SMS Spam（label 0=ham 正常, 1=spam 垃圾）----------
ds = load_dataset("ucirvine/sms_spam", split="train")
spam = [r["sms"] for r in ds if r["label"] == 1]
ham  = [r["sms"] for r in ds if r["label"] == 0]
random.shuffle(spam); random.shuffle(ham)
# 測試集與訓練集不重疊，兩類數量相同（避免全猜 ham 也有高分）
test  = [(t, "spam") for t in spam[:N_TEST]] + [(t, "ham") for t in ham[:N_TEST]]
n_tr = min(N_TRAIN, len(spam) - N_TEST)
train = [(t, "spam") for t in spam[N_TEST:N_TEST + n_tr]] + \
        [(t, "ham")  for t in ham[N_TEST:N_TEST + n_tr]]
random.shuffle(train)
print(f"訓練 {len(train)} 筆，測試 {len(test)} 筆")

# ---------- 模型 ----------
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda()

def prompt_of(sms):
    q = ("Classify this SMS as spam or ham. Answer with only one word: spam or ham.\n\n"
         f"SMS: {sms}")
    return tok.apply_chat_template([{"role": "user", "content": q}],
                                   tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def evaluate(name):
    model.eval()
    tp = fp = fn = correct = 0
    for sms, gold in test:
        x = tok(prompt_of(sms), return_tensors="pt").to("cuda")
        out = model.generate(**x, max_new_tokens=4, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][x.input_ids.shape[1]:], skip_special_tokens=True).strip().lower()
        pred = "spam" if ans.startswith("spam") else "ham" if ans.startswith("ham") else "?"
        correct += pred == gold
        tp += pred == "spam" and gold == "spam"
        fp += pred == "spam" and gold == "ham"
        fn += pred != "spam" and gold == "spam"
    acc = correct / len(test)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"[{name}] 準確率 {acc:.1%}  精確率 {prec:.1%}  召回率 {rec:.1%}  F1 {f1:.3f}")
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

before = evaluate("訓練前")

# ---------- LoRA：凍結原本權重，只訓練插在 attention 旁的小矩陣 ----------
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

def encode(sms, label):
    p = tok(prompt_of(sms), add_special_tokens=False).input_ids[-480:]
    r = tok(label + tok.eos_token, add_special_tokens=False).input_ids
    ids = torch.tensor([p + r]).cuda()
    labels = torch.tensor([[-100] * len(p) + r]).cuda()   # 只對答案算 loss
    return ids, labels

t0 = time.time()
model.train()
step, running = 0, 0.0
for ep in range(EPOCHS):
    random.shuffle(train)
    for sms, label in train:
        ids, labels = encode(sms, label)
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward(); opt.step(); opt.zero_grad()
        running += loss.item(); step += 1
        if step % 100 == 0:
            print(f"epoch {ep + 1}  step {step}  loss {running / 100:.4f}")
            running = 0.0
train_min = (time.time() - t0) / 60

after = evaluate("訓練後")
model.save_pretrained("lora_spam_out")

result = {"model": MODEL, "train_size": len(train), "test_size": len(test),
          "epochs": EPOCHS, "lr": LR, "lora_r": 8, "train_minutes": round(train_min, 1),
          "before": before, "after": after}
with open("result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(f"訓練花了 {train_min:.1f} 分鐘，結果已存到 result.json，LoRA 權重在 lora_spam_out/")
