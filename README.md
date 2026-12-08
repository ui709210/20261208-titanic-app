# 鐵達尼號生存預測

以 seaborn 的 Titanic 範例資料練習資料清理、視覺化與二元分類。上半部提供性別、艙等和年齡分組的生存率，下半部可填寫乘客條件並預測生存機率。

## 本機執行

建議使用 Python 3.12。在解壓後的資料夾執行：

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 部署至 Streamlit Community Cloud

1. 將解壓後的檔案放到 GitHub 儲存庫根目錄，並提交至要部署的分支。
2. 開啟 [Streamlit Community Cloud](https://share.streamlit.io/)，選擇 **Create app**，連結 GitHub 儲存庫和分支。
3. 主檔路徑填入 `app.py`。可在進階設定選 Python 3.12，然後按 **Deploy**。平台會安裝 `requirements.txt` 中的依賴。

## 資料與模型

- 使用 `seaborn.load_dataset("titanic")` 讀取範例資料。隨附的 `titanic.csv` 來自 [seaborn-data](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)，放在程式同一層即可由 seaborn 當作本機快取使用。
- 選取登船前可取得的乘客欄位。家庭人數等於同行兄弟姊妹與配偶人數、同行父母與子女人數，再加上乘客本人。
- 以分層抽樣切分 80% 訓練資料與 20% 測試資料。訓練流程對數值欄位用中位數補值再標準化，對類別欄位用眾數補值再進行獨熱編碼，最後訓練邏輯斯迴歸。預測表單沿用同一套欄位轉換。
- 頁面上的群組生存率來自完整資料集，準確率和 ROC AUC 則由保留的測試集計算。模型以 50% 為生存分類門檻。
