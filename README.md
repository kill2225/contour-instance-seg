# Contour-based Instance Segmentation

數位影像處理期末專題，第 1 題：
**Contour-based Instance Segmentation: A More Efficient Alternative to Region-based Instance Segmentation?**

要回答的問題：只預測輪廓，會不會比直接預測整張遮罩更有效率？

## 目前狀態

- Part I（12/16）已報告：重現上屆程式並檢討問題。
- Part II：**不沿用上屆的射線做法，改以邊界圖為核心重新設計。** 細節討論中。

## 老師在 Part I 給的意見

1. 輪廓、邊界圖：考慮換架構。
2. 損失函數：邊界像素很少，邊界輪廓的權重需要放大；前景的權重也要考慮。
3. 消融實驗：比較四鄰域和八鄰域的邊界定義。
4. Instance：目前只是單純的 segmentation。模型要能在一張圖裡抓到多個物件，也要處理物件重疊時的計數問題。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `codes/` | 我們的程式，最後繳交的就是這個資料夾 |
| `codes/model.py` | 模型架構 |
| `codes/train.py` | 訓練，記錄訓練與驗證損失 |
| `codes/eval.py` | 在驗證集、測試集上推論與評估 |
| `codes/ablation_study.py` | 消融實驗 |
| `docs/part1_findings.md` | Part I 重現上屆程式時發現的問題 |

資料集（COCO 2017）和模型檔不放進這個專案，已在 `.gitignore` 排除。

## 待辦事項

- [ ] 決定新架構：怎麼從邊界圖得到每個物件的輪廓
- [ ] 決定怎麼分開、計數多個物件（包含重疊的情況）
- [ ] 資料：訓練至少 10,000 張，另有驗證集和測試集；每張圖保留所有物件
- [ ] 產生邊界圖的程式（四鄰域、八鄰域兩種）
- [ ] 損失函數：邊界權重
- [ ] Region-based 的對照模型
- [ ] 評估指標：分割品質、邊界品質、物件數量、推論時間
- [ ] 消融實驗

## 期限

| 項目 | 期限 |
|---|---|
| Part II 簡報 `presentation-<groups>.pdf` | 12/22 00:00 |
| Part II 回饋 `feedback-<groups>.pdf` | 12/24 00:00 |
| 期末繳交 `final.zip`（`codes/`、`content.pdf`、`process.pdf`） | 2027/1/6 00:00 |

## 怎麼一起改程式

第一次：

```bash
git clone https://github.com/kill2225/contour-instance-seg.git
```

每次開始寫之前先更新：

```bash
git pull
```

改完之後上傳：

```bash
git add .
git commit -m "簡短說明改了什麼"
git push
```

兩個人同時改同一個檔案容易衝突，動工前先在群組說一聲要改哪個檔案。

## 期末報告要留的紀錄

`process.pdf` 需要下面這些，邊做邊記，不要最後才補：

- 工作分配表：每項工作的說明、期限、實作者和審查者（兩者必須是不同人）
- 會議紀錄：討論了什麼、結論、參與的人
- 工時：每項工作花了多久，特別久的要說明卡在哪
- 遇到的問題：問 AI 或老師「之前」的結論和「之後」的結論
