# LoRA 微調小型 LLM：垃圾簡訊分類

之前用 Ollama＋AnythingLLM 做過本機問答，但那是 RAG，模型權重完全沒有改變。這次想實際動手微調一次，看看一個 0.5B 的小模型，經過幾分鐘的 LoRA 訓練能進步多少。

## 方法

- 模型：Qwen2.5-0.5B-Instruct。
- 資料：UCI SMS Spam Collection（Hugging Face `ucirvine/sms_spam`）。
  - 測試集 spam、ham 各 100 筆，訓練集各 500 筆，兩者不重疊。
  - 兩類數量取一樣多，避免模型全部猜 ham 也能拿到高分。
- 提示：要求模型只回答一個字（spam 或 ham），用 greedy decoding 產生答案。
- LoRA：凍結原模型權重，只在 attention 的 `q/k/v/o_proj` 旁加入低秩矩陣（r = 8、alpha = 16、dropout 0.05）。
  - 可訓練參數約 108 萬，占整個模型的 0.22%。
- 訓練：只對答案的 token 算 loss（prompt 部分設為 -100）。
  - AdamW、lr 2e-4、2 個 epoch、batch size 1。

## 結果（測試集 200 筆）

| | 準確率 | 精確率 | 召回率 | F1 |
|---|---|---|---|---|
| 微調前 | 74.0% | 75.5% | 71.0% | 0.732 |
| LoRA 微調後 | 99.0% | 99.0% | 99.0% | 0.990 |
| TF-IDF＋邏輯迴歸（對照組） | 95.5% | 95.0% | 96.0% | 0.955 |

- LoRA 在 RTX 4060 Laptop（8 GB）上訓練約 3.5 分鐘。同樣設定跑了兩次，結果一樣。
- 對照組使用相同的訓練集與測試集（`tfidf_baseline.py`），在 CPU 上 0.1 秒就訓練完。
- 完整數值見 `result.json`、`tfidf_result.json`。

觀察：
- 傳統方法已經有 95.5%。LoRA 在同一個測試集上錯 2 則，傳統方法錯 9 則。
- 傳統方法分錯的多半是用字很口語、不像廣告的垃圾簡訊；另外有幾則正常簡訊，因為含有 call、please、sensitive information 這類常出現在廣告裡的詞，被誤判成垃圾簡訊。
- LLM 看得懂整句話的意思，這類情況處理得比較好；但訓練和推論的成本都高出很多。如果只是要分辨垃圾簡訊，傳統方法已經夠用。

限制：
- 測試集只有 200 筆，兩者差 7 則，還需要更大的測試集確認；spam 比例（50%）也比真實簡訊高。
- 還沒列出 LoRA 分錯的那 2 則簡訊來分析。

## 遇到的問題

- **torch 下載一直斷線**：CUDA 版的 torch 約 2.3 GB，用 pip 下載到一半就逾時，而且 pip 不會續傳。最後改用 `curl -C -` 下載 whl 檔，可以斷點續傳，再從本機安裝。
- **CUDA 版 torch 被換回 CPU 版**：裝好 CUDA 版之後再 `pip install transformers`，pip 為了配合新版 transformers，自動裝了 PyPI 上的 CPU 版 torch，`torch.cuda.is_available()` 變回 False。解法是把 torch 和其他套件放在同一行安裝，並固定版本（見下方）。
- **模型下載卡住**：Hugging Face 預設的 Xet 下載方式在我的網路下會停住，設定 `HF_HUB_DISABLE_XET=1` 之後就正常了。
- **顯示卡記憶體被占用**：訓練前要先關掉 AnythingLLM 和 Ollama，它們會占用顯示卡記憶體。

## 執行（Windows、Python 3.11、CUDA 12.1）

```
python -m venv venv
venv\Scripts\activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python lora_spam.py
python tfidf_baseline.py
```

倒數第二行要印出 `2.5.1+cu121 True`。執行後會輸出 `result.json`，LoRA 權重存在 `lora_spam_out/`。
