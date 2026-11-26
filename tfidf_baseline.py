# 傳統方法 baseline：TF-IDF + 邏輯迴歸，用跟 lora_spam.py 完全相同的訓練／測試切分
# 安裝：pip install scikit-learn
# 執行：python tfidf_baseline.py
import json, random, time
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

SEED, N_TEST, N_TRAIN = 42, 100, 500   # 跟 lora_spam.py 一樣
random.seed(SEED)

# ---------- 資料：切分方式與 lora_spam.py 相同 ----------
ds = load_dataset("ucirvine/sms_spam", split="train")
spam = [r["sms"] for r in ds if r["label"] == 1]
ham  = [r["sms"] for r in ds if r["label"] == 0]
random.shuffle(spam); random.shuffle(ham)
test  = [(t, 1) for t in spam[:N_TEST]] + [(t, 0) for t in ham[:N_TEST]]
n_tr = min(N_TRAIN, len(spam) - N_TEST)
train = [(t, 1) for t in spam[N_TEST:N_TEST + n_tr]] + \
        [(t, 0) for t in ham[N_TEST:N_TEST + n_tr]]
print(f"訓練 {len(train)} 筆，測試 {len(test)} 筆")

# ---------- TF-IDF + 邏輯迴歸 ----------
t0 = time.time()
vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
X_tr = vec.fit_transform([t for t, _ in train])   # 只用訓練集建立詞表
X_te = vec.transform([t for t, _ in test])
y_tr = [y for _, y in train]
y_te = [y for _, y in test]

clf = LogisticRegression(max_iter=1000)
clf.fit(X_tr, y_tr)
pred = clf.predict(X_te)
sec = time.time() - t0

res = {"accuracy": accuracy_score(y_te, pred),
       "precision": precision_score(y_te, pred),
       "recall": recall_score(y_te, pred),
       "f1": f1_score(y_te, pred)}
print(f"[TF-IDF + LR] 準確率 {res['accuracy']:.1%}  精確率 {res['precision']:.1%}  "
      f"召回率 {res['recall']:.1%}  F1 {res['f1']:.3f}  （{sec:.1f} 秒）")

# 印出分錯的簡訊，方便跟 LoRA 的錯誤比較
wrong = [(t, y) for (t, y), p in zip(test, pred) if p != y]
print(f"分錯 {len(wrong)} 則：")
for t, y in wrong:
    print(f"  正確答案 {'spam' if y else 'ham'}：{t[:80]}")

with open("tfidf_result.json", "w", encoding="utf-8") as f:
    json.dump({"method": "TF-IDF (1-2 gram) + LogisticRegression",
               "train_size": len(train), "test_size": len(test),
               "seconds": round(sec, 2), "result": res}, f, ensure_ascii=False, indent=2)
print("結果已存到 tfidf_result.json")
