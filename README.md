# Contour-based Instance Segmentation

數位影像處理期末專題，第 1 題：
**Contour-based Instance Segmentation: A More Efficient Alternative to Region-based Instance Segmentation?**

要回答的問題：只預測輪廓，會不會比直接預測整張遮罩更有效率？

## 目前狀態（12/18）

- Part I（12/16）已報告：重現上屆程式並檢討問題，見 `docs/part1_findings.md`。
- Part II：上屆的射線做法整個不用，**改以邊界圖為核心重做**。設計已定案，程式已寫好，
  在假資料上從訓練跑到評估都通過。COCO 的正式訓練還沒跑。

## 我們的做法（一句話）

模型一次輸出兩張圖：**前景圖**（這格是不是物件）和**邊界圖**（這格是不是某個物件的邊）。
把前景挖掉邊界，剩下一塊一塊的「內部」，**一塊就是一個物件**。

### 小例子：兩個貼在一起的物件

```
前景圖              邊界圖              內部＝前景去掉邊界
0 0 0 0 0 0 0 0     0 0 0 0 0 0 0 0     0 0 0 0 0 0 0 0
0 1 1 1 1 1 1 0     0 1 1 1 1 1 1 0     0 0 0 0 0 0 0 0
0 1 1 1 1 1 1 0     0 1 0 1 1 0 1 0     0 0 1 0 0 1 0 0
0 1 1 1 1 1 1 0     0 1 0 1 1 0 1 0     0 0 1 0 0 1 0 0
0 1 1 1 1 1 1 0     0 1 1 1 1 1 1 0     0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0     0 0 0 0 0 0 0 0     0 0 0 0 0 0 0 0
```

- 只看前景圖：24 格連成一塊，數到 1 個。這是 region 對照組會犯的錯。
- 邊界的定義是「鄰居裡有一格不屬於同一個物件」，鄰居是另一個物件也算，
  所以兩個物件中間有一條邊界線。挖掉之後剩兩塊，數到 2 個。

### 流程

1. **模型**（`model.py`）：ResNet 把圖縮小抽特徵，再一步步放大回原圖大小，每個像素輸出分數。
2. **分開物件**（`postprocess.py`）：內部做連通元件標號，幾塊就是幾個物件。
3. **長回去**：每一塊同時往外長，只能長進前景裡，把剛才挖掉的邊界還給各自的物件。
4. **取輪廓**：沿著每個物件的外圍走一圈，得到封閉輪廓。
5. **損失**（`loss.py`）：邊界像素很少，所以 BCE 裡把「答案是邊界」的格子乘上權重（預設 10）；
   前景也有自己的權重。

**Region 對照組**：同一個模型骨幹，只輸出前景圖，直接對前景做連通元件。
兩邊只差「有沒有邊界圖」。

### 怎麼回應老師在 Part I 的四點意見

| 老師的意見 | 我們的做法 |
|---|---|
| 1. 輪廓、邊界圖：考慮換架構 | 邊界圖是模型的直接輸出，也是分開物件的依據 |
| 2. 損失：邊界權重要放大，前景權重也要考慮 | `--w_bd`、`--w_fg` 兩個正樣本權重，都做消融 |
| 3. 消融：四鄰域、八鄰域 | `--neigh 4/8` 決定邊界圖怎麼定義；連通元件的四／八連通也比 |
| 4. 一張圖多個物件、重疊時的計數 | 每張圖保留所有物件；用「內部有幾塊」計數；評估有計數誤差 |

### 已知的弱點

- 邊界線斷一格，兩個物件就黏成一個（少算）。
- 物件被擋成兩塊，會算成兩個（多算）。
- 很小的物件挖掉邊界後沒有內部。縮圖後不到 64 像素的物件，訓練和評估都不計分。
- 第一版不分類別：只分出每個物件，不判斷它是什麼。

## 資料

COCO 2017，全部縮成 512×512，每張圖保留所有物件。

| 份 | 來源 | 張數 | 用途 |
|---|---|---|---|
| train | train2017 隨機抽 | 10,000 | 訓練 |
| val | train2017 另外抽（不重複） | 2,000 | 挑模型、調門檻、消融 |
| test | val2017 所有有物件的圖 | 約 4,950 | 最後才用，只報一次 |

抽到的圖片編號會存在 `codes/splits/`，所以大家拿到的三份都一樣。

## 怎麼跑

需要的套件在 `requirements.txt`。以下都在 `codes/` 裡執行。

```bash
# 0. 不需要資料的檢查：邊界定義的小例子、模型輸出形狀
python boundary.py
python model.py

# 1. 假資料：確認整條流程跑得通（幾分鐘）
python make_toy_data.py --root ../data/toy
python train.py --data_root ../data/toy --out ../runs/toy_contour --backbone resnet18 --epochs 6
python eval.py  --ckpt ../runs/toy_contour/best.pt --data_root ../data/toy --split val --vis 6

# 2. COCO：下載需要的圖並做成快取
python prepare_data.py --root <資料夾>

# 3. 訓練兩個模型
python train.py --data_root <資料夾> --mode contour --out ../runs/contour
python train.py --data_root <資料夾> --mode region  --out ../runs/region

# 4. 評估（測試集最後才跑）
python eval.py --ckpt ../runs/contour/best.pt --data_root <資料夾> --split val --vis 30
python eval.py --ckpt ../runs/contour/best.pt --data_root <資料夾> --split test

# 5. 消融實驗
python ablation_study.py --data_root <資料夾> --out ../runs/ablation --epochs 12
```

## 資料夾

| 路徑 | 內容 |
|---|---|
| `codes/model.py` | 模型架構；直接執行會驗證輸出形狀和梯度 |
| `codes/train.py` | 訓練，記錄訓練與驗證損失，畫損失曲線 |
| `codes/eval.py` | 在驗證集、測試集上推論與評估，量推論時間，存示意圖 |
| `codes/ablation_study.py` | 消融實驗，自動整理成表格 |
| `codes/boundary.py` | 邊界圖的定義（四／八鄰域）；直接執行會印小例子 |
| `codes/dataset.py` | COCO 標註 → 物件編號圖；訓練用的資料讀取 |
| `codes/loss.py` | 加權 BCE（邊界、前景權重），可選 Dice |
| `codes/postprocess.py` | 模型輸出 → 一個一個物件 → 輪廓 |
| `codes/metrics.py` | 評估指標（最上面有每個指標的白話說明） |
| `codes/visualize.py` | 原圖 → 邊界圖 → 輪廓疊回原圖 的三連圖 |
| `codes/prepare_data.py` | 下載 COCO、切三份、做快取 |
| `codes/make_toy_data.py` | 產生假資料 |
| `docs/part1_findings.md` | Part I 重現上屆程式時發現的問題 |
| `docs/design_decisions.md` | Part II 的設計決定、理由、驗證結果（寫 process.pdf 用） |

資料集（COCO 2017）和模型檔不放進這個專案，已在 `.gitignore` 排除。

## 待辦事項

- [x] 決定新架構：前景圖＋邊界圖，內部連通塊當物件
- [x] 產生邊界圖的程式（四鄰域、八鄰域）
- [x] 損失函數：邊界、前景權重
- [x] Region-based 對照模型
- [x] 評估指標：分割品質、邊界品質、物件數量、推論時間
- [x] 消融實驗的程式
- [x] 假資料上整條流程跑通
- [ ] 下載 COCO，做資料統計（每張圖幾個物件、邊界佔比、相黏的比例）
- [ ] COCO 一萬張訓練 contour 和 region
- [ ] 跑消融實驗
- [ ] 測試集最終結果
- [ ] （有時間再做）拿預訓練的 Mask R-CNN 當 region-based 的參考
- [ ] （有時間再做）加中心點輸出，解決邊界斷掉造成的相黏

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
