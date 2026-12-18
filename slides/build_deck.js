// build_deck.js — 產生 Part II 簡報草稿（presentation_partII.pptx）
// 用法（在 slides/ 裡）：python collect_numbers.py && node build_deck.js
// 數字全部從 numbers.json 讀；圖在 fig/（make_figures.py 產生）。
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers.json"), "utf8"));
const FIG = (f) => path.join(__dirname, "fig", f);
const OUT = path.join(__dirname, "presentation_partII.pptx");

// ---------------------------------------------------------------- 主題（沿用 Part I 的深藍＋藍／橘）
const THEME = {
  name: "PartII",
  headFontFace: "Microsoft JhengHei",
  bodyFontFace: "Microsoft JhengHei",
  colors: {
    dk1: "172540", lt1: "FFFFFF", dk2: "4A5568", lt2: "F3F5F9",
    accent1: "2F6FD6", accent2: "B5400F", accent3: "A8A399", accent4: "2E7D5B",
    accent5: "7A869A", accent6: "E3E9F3", hlink: "2F6FD6", folHlink: "6B4FA0",
  },
};
const HEX = THEME.colors;
const NAVY = HEX.dk1, BLUE = HEX.accent1, ORANGE = HEX.accent2, GRAY = HEX.accent3, GREEN = HEX.accent4;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 × 7.5 吋，和 Part I 一樣是 16:9
pres.title = "Contour-based Instance Segmentation — Part II";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------------------------------------------------------------- 版面
pres.defineSlideMaster({
  title: "DARK",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.9, y: 2.75, w: 11, h: 0.5, fontSize: 16, bold: true, color: "9DB8F0", charSpacing: 2 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 3.25, w: 11.5, h: 1.9, fontSize: 44, bold: true, color: "FFFFFF", valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 5.2, w: 11, h: 1.4, fontSize: 20, color: "DCE3F0", valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 11.4, h: 0.85, fontSize: 30, bold: true, color: NAVY, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.25, y: 0.5, w: 0.6, h: 0.4, fontSize: 14, color: "7A869A", align: "right" },
});

// ---------------------------------------------------------------- 小工具
const f3 = (v) => (v === undefined || v === null ? "—" : Number(v).toFixed(3));
const f2 = (v) => (v === undefined || v === null ? "—" : Number(v).toFixed(2));
const f1 = (v) => (v === undefined || v === null ? "—" : Number(v).toFixed(1));
const pct = (v, d = 0) => (v === undefined || v === null ? "—" : (100 * v).toFixed(d) + "%");
const signed = (v) => (v === undefined || v === null ? "—" : Math.abs(v) < 0.05 ? "約 0" : (v > 0 ? "多 " : "少 ") + Math.abs(v).toFixed(1));
const get = (o, ...ks) => ks.reduce((a, k) => (a == null ? undefined : a[k]), o);

const A = N.ablation, F = N.final, O = N.oracle, D = N.data;
const best = F.base;          // 主比較：和 region 只差有沒有邊界圖
const bestName = "contour";
const regionBest = F.region;
const B = N.before_fix || {};
const OG = N.old_grid || {};          // 修正後、種子格點上限 32 的舊數字
const SO = N.smallobj || {}, SD = N.small_diag || {}, P1 = N.part1_iou || {}, PS = N.pq_by_min_seed || {};

function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function textBox(s, runs, o) {
  s.addText(runs, Object.assign({ isTextBox: true, fontSize: 16, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 6 }, o));
}
function card(s, x, y, w, h, head, body, color, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background1 }, line: { color: "D5DCE8", width: 1 }, objectName: name });
  s.addText(head, { isTextBox: true, x: x + 0.25, y: y + 0.18, w: w - 0.5, h: 0.45, fontSize: 18, bold: true, color, margin: 0 });
  s.addText(body, { isTextBox: true, x: x + 0.25, y: y + 0.68, w: w - 0.5, h: h - 0.85, fontSize: 16, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 4 });
}
const tableStyle = { fontSize: 14, color: NAVY, fontFace: THEME.bodyFontFace, border: { type: "solid", color: "D5DCE8", pt: 1 }, valign: "middle", margin: [4, 8, 4, 8] };
const head = (t) => ({ text: t, options: { bold: true, fill: { color: "E3E9F3" } } });
const chartBase = {
  catAxisLabelColor: "4A5568", valAxisLabelColor: "4A5568", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelFontSize: 13, valAxisLabelFontSize: 11,
  dataLabelFontSize: 13, dataLabelColor: "172540", valGridLine: { color: "E1E6EF", size: 0.75 }, catGridLine: { style: "none" },
  showLegend: false, showValue: true, titleFontSize: 15, titleColor: "172540", showTitle: true,
};

// ================================================================ 1 封面
pres.addSection({ title: "開場" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "開場" });
  s.addText("數位影像處理期末專題　Part II 進度", { placeholder: "kicker" });
  s.addText("Contour-based\nInstance Segmentation", { placeholder: "title" });
  s.addText("改用邊界圖當核心：一張圖分出多個物件，並數對幾個\nTopic 1", { placeholder: "body" });
  s.addNotes("我們這組做第一題。Part I 我們說射線法不合理、要改用邊界圖當核心；今天報告改完的架構、在 COCO 一萬張上的結果，以及實作和實驗遇到的問題。");
}

// ================================================================ 2 回應老師
{
  const s = content("回應 Part I 老師的四點意見", "開場");
  const wk = (k) => get(A, k, "count_bias");
  const rows = [
    [head("老師的意見"), head("我們的做法"), head("結果")],
    ["① 用輪廓、邊界圖當架構核心", "模型直接輸出邊界圖，用它把前景切成一個一個物件", "第 3–4 頁"],
    ["② 邊界權重要放大，前景權重也要考慮", `邊界只佔 ${pct(get(D, "train", "boundary4_ratio"), 1)}（非邊界：邊界 ≈ ${Math.round(get(D, "train", "neg_pos_ratio_boundary4"))}:1）\n邊界權重 1／5／10／20、前景權重 1／2／3 都做消融`, "第 11 頁：不放大會少算 4 個；10 附近最好"],
    ["③ 消融：四鄰域、八鄰域", "邊界圖用兩種定義各訓練一次", `第 12 頁：四鄰域 PQ ${f3(get(A, "base", "PQ"))}、八鄰域 ${f3(get(A, "neigh8", "PQ"))}，差不多`],
    ["④ 一張圖多個物件、重疊時的計數", `每張圖保留所有物件（平均 ${f1(get(D, "train", "objects_per_image_mean"))} 個）\n數「前景挖掉邊界後剩幾塊」`, `第 8 頁：每張平均 ${signed(get(regionBest, "count_bias"))} → ${signed(get(best, "count_bias"))} 個`],
  ];
  s.addTable(rows, Object.assign({}, tableStyle, { x: 0.6, y: 1.45, w: 12.1, colW: [3.4, 5.2, 3.5], rowH: [0.5, 0.95, 1.15, 0.95, 1.15] }));
  textBox(s, [{ text: "上屆的射線法和「每張只取最大物件」整個不用，重新設計。", options: { bold: true, color: C.accent1 } }], { x: 0.6, y: 6.55, w: 12, h: 0.5 });
  s.addNotes("老師在 Part I 給了四點意見，這頁是對照表。重點是第一點：我們把上屆找中心、射線的做法整個丟掉，改成模型直接輸出邊界圖。後面每一頁會講到對應的結果。");
}

// ================================================================ 3 核心想法
pres.addSection({ title: "方法" });
{
  const s = content("核心想法：前景挖掉邊界，剩幾塊就是幾個物件", "方法");
  s.addImage({ path: FIG("boundary_demo.png"), x: 0.6, y: 1.4, w: 8.1, h: 2.95, objectName: "boundary demo" });
  card(s, 8.95, 1.4, 3.8, 2.95, "邊界的定義（課本）", [
    { text: "前景像素的鄰居裡，有一格不屬於同一個物件", options: { breakLine: true } },
    { text: "鄰居是背景、或是別的物件都算", options: { bold: true, color: C.accent1 } },
  ], BLUE, "definition card");
  card(s, 0.6, 4.7, 3.9, 2.1, "只有前景圖（region）", "兩個物件黏在一起就分不開，只能數到 1 個", ORANGE, "region card");
  card(s, 4.75, 4.7, 3.95, 2.1, "前景圖＋邊界圖（contour）", "邊界線把它們切開，內部剩 2 塊，數到 2 個", BLUE, "contour card");
  card(s, 8.95, 4.7, 3.8, 2.1, "四鄰域／八鄰域", `八鄰域連斜角也看，邊界比較厚（COCO 上多 ${Math.round(100 * (get(D, "train", "boundary8_ratio") / get(D, "train", "boundary4_ratio") - 1))}%）`, NAVY, "neighbor card");
  s.addNotes("一句話：模型輸出兩張圖，前景圖和邊界圖。前景挖掉邊界，剩下一塊一塊的內部，一塊就是一個物件。\n左邊例子：兩個 3×4 的物件黏在一起，只看前景是 24 格一整塊，數到 1 個；邊界的定義我們照課本，但『鄰居是別的物件』也算，所以中間多一條線，挖掉後剩兩塊。\n四鄰域、八鄰域就是邊界定義看不看斜角。");
}

// ================================================================ 4 流程
{
  const s = content("從邊界圖到每個物件的輪廓", "方法");
  s.addImage({ path: FIG("pipeline.png"), x: 0.6, y: 1.3, w: 7.33, h: 5.5, objectName: "pipeline figure" });
  const steps = [
    ["模型", "輸出前景圖、邊界圖"],
    ["挖掉", "內部 = 前景 且 不是邊界"],
    ["連通元件", "連在一起的算一塊，一塊一個物件"],
    ["長回去", "每塊同時往外長，把挖掉的邊界分回去"],
    ["取輪廓", "沿外圍走一圈 → 封閉輪廓"],
  ];
  steps.forEach(([h, b], i) => {
    const y = 1.45 + i * 1.08;
    s.addShape(pres.shapes.OVAL, { x: 8.6, y: y + 0.05, w: 0.55, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `step ${i + 1} dot` });
    s.addText(String(i + 1), { isTextBox: true, x: 8.6, y: y + 0.05, w: 0.55, h: 0.55, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
    s.addText([{ text: h, options: { bold: true, fontSize: 17, breakLine: true } }, { text: b, options: { fontSize: 14.5, color: C.text2 } }],
      { isTextBox: true, x: 9.35, y, w: 3.5, h: 0.95, color: C.text1, valign: "top", margin: 0 });
  });
  s.addNotes("這是驗證集一張真實的圖。②③是模型輸出；④前景挖掉邊界，前景圖上連成一片的幾張長椅，被邊界圖切成 4 塊；⑤每塊往外長，把挖掉的邊界還回去；⑥沿外圍走一圈就是輪廓。整個後處理都是課本的影像處理：門檻、連通元件、膨脹、輪廓追蹤，不讀任何標註。");
}

// ================================================================ 5 模型與損失
{
  const s = content("模型與損失函數", "方法");
  s.addImage({ path: FIG("forward.png"), x: 1.6, y: 1.3, w: 10.12, h: 3.6, objectName: "forward diagram" });
  card(s, 0.6, 5.1, 6.6, 1.85, "損失 = 前景 BCE ＋ 邊界 BCE（＋邊界 Dice）", [
    { text: "BCE 裡「答案是 1 的格子」乘上權重：邊界 ×10、前景 ×1", options: { breakLine: true } },
    { text: "Dice 直接看預測的邊界和答案重疊多少，不受背景多寡影響" },
  ], NAVY, "loss card");
  card(s, 7.45, 5.1, 5.25, 1.85, "為什麼要放大邊界權重", [
    { text: `邊界只佔 ${pct(get(D, "train", "boundary4_ratio"), 1)}：全猜「不是邊界」也有 ${pct(1 - get(D, "train", "boundary4_ratio"), 0)} 正確率`, options: { breakLine: true } },
    { text: "和 Part I 找中心的 BCE 是同一種問題" },
  ], ORANGE, "why weight card");
  s.addNotes("模型是 ResNet-34 編碼器加 U-Net 式解碼器，輸出和輸入一樣大。contour 輸出兩張圖，region 對照組只輸出前景圖，其他完全一樣，所以兩者的差距就是邊界圖的貢獻。\n損失：邊界像素只佔 1.1%，全部猜不是邊界也有 99% 正確率，所以把邊界的正樣本乘上權重，這就是老師說的放大邊界權重。");
}

// ================================================================ 6 資料
pres.addSection({ title: "資料" });
{
  const s = content("資料：COCO 2017，每張圖保留所有物件", "資料");
  s.addImage({ path: FIG("data_samples.png"), x: 0.6, y: 1.35, w: 7.2, h: 5.04, objectName: "data samples" });
  const sp = ["train", "val", "test"];
  const rows = [[head(""), head("train"), head("val"), head("test")],
    ["來源", "train2017", "train2017", "val2017"],
    ["張數", ...sp.map((k) => get(D, k, "images").toLocaleString())],
    ["每張平均物件", ...sp.map((k) => f2(get(D, k, "objects_per_image_mean")))],
    ["有相黏物件的圖", ...sp.map((k) => pct(get(D, k, "touching_image_ratio"), 0))],
    ["邊界佔比", ...sp.map((k) => pct(get(D, k, "boundary4_ratio"), 2))],
    ["小物件（< 32²）", ...sp.map((k) => pct(get(D, k, "size_small"), 0))]];
  s.addTable(rows, Object.assign({}, tableStyle, { x: 8.0, y: 1.35, w: 4.75, colW: [1.6, 1.05, 1.05, 1.05], fontSize: 12.5, rowH: 0.42 }));
  textBox(s, [
    { text: "觀察", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "三份分佈幾乎一樣，切分沒有偏", options: { bullet: true, breakLine: true } },
    { text: "四張有三張有相黏物件：只靠前景一定數錯", options: { bullet: true, breakLine: true } },
    { text: "COCO 沒標所有東西（中間那盤菜沒標）", options: { bullet: true } },
  ], { x: 8.0, y: 4.55, w: 4.75, h: 2.2, fontSize: 14.5 });
  s.addNotes("訓練一萬張、驗證兩千張，都從 train2017 抽，不重複；測試用官方 val2017，最後才跑。和 Part I 簡報寫的切分不同，因為 Part I 那份清單找不到，我們重切並把清單放進 GitHub。\n左邊每份挑一張少物件、一張多物件的圖。觀察：平均每張 7 個物件，77% 的圖有相黏物件；另外 COCO 不是每樣東西都標，像中間那盤菜就沒標，模型抓到它會被算成誤報。\n縮成 512 後小於 64 像素的物件和 crowd 不計分，兩個模型同一個標準。");
}

// ================================================================ 7 上限檢查
pres.addSection({ title: "結果" });
{
  const s = content("上限檢查：如果模型完全答對，方法本身最多到多少", "結果");
  const labels = ["region\n只有前景圖", "region\n＋距離轉換分水嶺", "contour\n四鄰域邊界", "contour\n八鄰域邊界"];
  const vals = [get(O, "region", "PQ"), get(O, "region_ws", "PQ"), get(O, "contour4_seed1", "PQ"), get(O, "contour8_seed1", "PQ")].map((v) => (v == null ? 0 : v));
  s.addChart(pres.charts.BAR, [{ name: "PQ", labels, values: vals }], Object.assign({}, chartBase, {
    x: 0.6, y: 1.35, w: 7.4, h: 5.4, barDir: "col", title: "把標註直接當成模型輸出（驗證集 2,000 張）",
    chartColors: [ORANGE, "D98B5F", BLUE, "8FB0E8"], valAxisMaxVal: 1, valAxisMinVal: 0, dataLabelFormatCode: "0.00", valAxisLabelFormatCode: "0.0",
  }));
  card(s, 8.3, 1.35, 4.45, 2.55, "region 最多 " + f2(vals[0]), [
    { text: `就算前景一格都沒錯，每張還是${signed(get(O, "region", "count_bias"))}個`, options: { breakLine: true } },
    { text: "相黏的物件分不開" },
  ], ORANGE, "region ceiling");
  card(s, 8.3, 4.2, 4.45, 2.55, "contour 最多 " + f2(vals[2]), [
    { text: `剩下的誤差是${signed(get(O, "contour4_seed1", "count_bias"))}個`, options: { breakLine: true } },
    { text: "被擋成兩段的物件會算成兩個：方法本身的限制" },
  ], BLUE, "contour ceiling");
  s.addNotes("訓練前先問：假如模型完全答對，這套後處理最多能到多好？做法是把標註的前景圖、邊界圖直接丟進後處理。\nregion 就算前景完全正確也只有 0.48，因為相黏的分不開。contour 上限 0.88，剩下的誤差是被擋成兩段的物件算成兩個，這是方法本身的限制。Part I 射線法同樣的檢查上限是 IoU 0.87。");
}

// ================================================================ 8 主結果
{
  const s = content("主結果：contour 分得開，但沒有比較快", "結果");
  const models = [["region", F.region, ORANGE], ["region\n＋分水嶺", F.region_ws, "D98B5F"], ["contour", F.base, BLUE]];
  if (F.aug_dice) models.push(["contour\n＋增強", F.aug_dice, NAVY]);
  if (F.res640) models.push(["contour\n640", F.res640, "5B8DE0"]);
  const ok = models.filter((m) => m[1]);
  s.addChart(pres.charts.BAR, [{ name: "PQ", labels: ok.map((m) => m[0]), values: ok.map((m) => m[1].PQ) }], Object.assign({}, chartBase, {
    x: 0.6, y: 1.35, w: 5.2, h: 5.45, barDir: "col", title: "PQ（驗證集，越高越好）", chartColors: ok.map((m) => m[2]),
    valAxisMinVal: 0, dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00", catAxisLabelFontSize: 12, catAxisLabelRotate: 0,
  }));
  const r = [[head(""), ...ok.map((m) => head(m[0]))],
    ["PQ", ...ok.map((m) => f3(m[1].PQ))],
    ["找到幾 %", ...ok.map((m) => pct(m[1]["R@0.5"], 0))],
    ["邊界 F1", ...ok.map((m) => f3(m[1].bF1))],
    ["每張多／少算", ...ok.map((m) => signed(m[1].count_bias))],
    ["相黏圖計數誤差", ...ok.map((m) => f2(m[1].count_mae_touch))],
    ["不相黏圖計數誤差", ...ok.map((m) => f2(m[1].count_mae_apart))],
    ["模型＋後處理 (ms)", ...ok.map((m) => (m[1].net_ms == null ? "—" : `${f1(m[1].net_ms)}＋${f1(m[1].post_ms)}`))]];
  const cw = 6.75 / (ok.length + 1);
  s.addTable(r, Object.assign({}, tableStyle, { x: 6.0, y: 1.35, w: 6.75, colW: [cw * 1.35, ...ok.map(() => (6.75 - cw * 1.35) / ok.length)], fontSize: 12.5, rowH: 0.5 }));
  const skip = get(F, "base", "skipped_first");
  textBox(s, [{ text: skip ? `報分用驗證集後 ${(2000 - skip).toLocaleString()} 張（前 ${skip} 張只用來挑輪、調門檻）` : "注意：這版的門檻和報分用了同一批驗證圖（修正中）", options: { color: C.text2 } }], { x: 6.0, y: 5.6, w: 6.75, h: 0.4, fontSize: 12 });
  textBox(s, [{ text: "contour 的優勢在「分得開」，不在「快」：模型時間差不多，多花在後處理", options: { bold: true, color: C.accent1 } }], { x: 6.0, y: 6.05, w: 6.75, h: 0.75, fontSize: 15 });
  s.addNotes("主結果。PQ 是一個同時看『找不找得到』和『畫得準不準』的分數。contour 比 region 高，找到的物件也多很多。\n計數：region 每張少算 4 個以上，相黏的分不開；contour 少算約 2 個：門檻是照 PQ 調的，會把內部小於 16×16 的塊丟掉（第 14 頁會講為什麼）。\n我們也加了課本的傳統做法：前景做距離轉換再分水嶺，當第二個對照組。它的總數接近正確，但切的位置不對（一個物件切成好幾塊、相黏的又沒切開），PQ 反而比 region 更低，而且最慢。這說明學出來的邊界比手工切法好。\n最右邊是用原圖解析度 640 訓練的版本，PQ 最高，但慢約一半。\n速度要老實講：兩個模型本身時間差不多，contour 的後處理比較久，所以總時間沒有比較快。題目問的『更有效率』，在我們的設計裡答案是：分割品質比較好，但不是比較快。");
}

// ================================================================ 9 和 Part I 比 IoU
{
  const s = content("和 Part I 比：同一種 IoU，從 0.15 到 0.62", "結果");
  const labels = ["Part I\ncontour", "Part I\nregion", "上屆\ncontour", "上屆\nregion", "這次\nregion", "這次\ncontour"];
  const vals = [P1.part1_contour, P1.part1_region, P1.prev_contour, P1.prev_region, get(F, "region", "mIoU_largest"), get(F, "base", "mIoU_largest")];
  s.addChart(pres.charts.BAR, [{ name: "IoU", labels, values: vals }], Object.assign({}, chartBase, {
    x: 0.6, y: 1.35, w: 7.4, h: 5.45, barDir: "col", title: "每張圖最大物件的平均 IoU（越高越好）",
    chartColors: ["B8C2D3", "B8C2D3", "8E9AB0", "8E9AB0", ORANGE, BLUE], valAxisMaxVal: 1, valAxisMinVal: 0,
    dataLabelFormatCode: "0.00", valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 12,
  }));
  card(s, 8.3, 1.35, 4.45, 2.15, "這個數字在量什麼", [
    { text: "每張圖只看最大的物件：模型畫的範圍和標註重疊多少（交集 ÷ 聯集）", options: { breakLine: true } },
    { text: "完全重合是 1，沒找到算 0" },
  ], NAVY, "iou meaning");
  card(s, 8.3, 3.7, 4.45, 2.15, "每個物件都算，就低很多", [
    { text: `contour ${f2(get(F, "base", "mIoU_obj"))}、region ${f2(get(F, "region", "mIoU_obj"))}`, options: { breakLine: true } },
    { text: "小物件大多沒找到，被算成 0" },
  ], ORANGE, "all objects");
  textBox(s, [{ text: "Part I 和上屆的測試圖跟這次不同，只能比量級", options: { color: C.text2 } }], { x: 8.3, y: 6.05, w: 4.45, h: 0.7, fontSize: 12 });
  s.addNotes("Part I 我們報的是 IoU：每張圖只看最大的那個物件，模型畫的範圍和標註重疊多少，沒找到就算 0。這次用同一種算法量。\nPart I 我們最好的是 region 0.19、contour 0.15；上屆是 0.44 和 0.25。這次 contour 0.62、region 0.56，大約是 Part I 的三到四倍。\n如果每個物件都算，contour 是 0.29、region 0.18，低很多，因為小物件大多沒找到。\n要注意 Part I 和上屆的測試圖跟這次不同，所以只能比量級。");
}

// ================================================================ 10 示意圖
{
  const s = content("同一張圖：標註、region、contour", "結果");
  s.addImage({ path: FIG("examples.png"), x: 0.6, y: 1.3, w: 7.66, h: 5.5, objectName: "examples figure" });
  card(s, 8.55, 1.35, 4.2, 1.7, "region：黏在一起就當成一個", "疊起來的兩台微波爐連桌子圈成一塊；牛和手也連成一塊", ORANGE, "region note");
  card(s, 8.55, 3.25, 4.2, 1.7, "contour：邊界線切開它們", "三台微波爐各自分開；牛和手分開，但杯子併進了手", BLUE, "contour note");
  card(s, 8.55, 5.15, 4.2, 1.7, "還沒解決的", `小物件只找到 ${pct(get(best, "R@0.5_small"), 0)}，主因是模型沒看到（第 13 頁）`, NAVY, "remaining note");
  s.addNotes("挑圖的規則寫在 slides/fig/picked.json：驗證集後段、有相黏物件、contour 數對或只差一個的圖裡，選兩邊差最多的。所以這三張是 contour 表現好的例子，不是平均。\n上面：疊起來的微波爐，region 連桌子圈成一塊，contour 三台都分開。下面：region 把牛和手連成一塊；contour 分開了，但杯子被併進手裡，這是後面講的「黏到旁邊」。\n共同的問題是小物件，後面兩頁專門講。");
}

// ================================================================ 10 消融：邊界權重
pres.addSection({ title: "消融" });
{
  const s = content("消融 1：邊界權重要放大，但 10 就夠", "消融");
  const ks = ["wbd1", "wbd5", "base", "wbd20"];
  const lab = ["1", "5", "10", "20"];
  const bias = ks.map((k) => get(A, k, "count_bias"));
  const pq = ks.map((k) => get(A, k, "PQ"));
  s.addChart(pres.charts.BAR, [{ name: "每張多算（正）／少算（負）", labels: lab, values: bias }], Object.assign({}, chartBase, {
    x: 0.6, y: 1.35, w: 6.0, h: 4.2, barDir: "col", title: "邊界權重 → 每張平均多算／少算幾個", chartColors: [ORANGE, ORANGE, BLUE, BLUE],
    invertedColors: [ORANGE], dataLabelFormatCode: "+0.0;-0.0", valAxisLabelFormatCode: "0", valAxisMajorUnit: 1, catAxisTitle: "邊界權重", showCatAxisTitle: true,
    catAxisTitleColor: "4A5568", catAxisTitleFontSize: 12, catAxisTitleFontFace: "+mn-lt",
  }));
  s.addChart(pres.charts.BAR, [{ name: "PQ", labels: lab, values: pq }], Object.assign({}, chartBase, {
    x: 6.75, y: 1.35, w: 6.0, h: 4.2, barDir: "col", title: "邊界權重 → PQ", chartColors: [GRAY, GRAY, BLUE, GRAY], valAxisMinVal: 0,
    dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00", catAxisTitle: "邊界權重", showCatAxisTitle: true,
    catAxisTitleColor: "4A5568", catAxisTitleFontSize: 12, catAxisTitleFontFace: "+mn-lt",
  }));
  textBox(s, [
    { text: `權重 1（不放大）：邊界畫不出來，相黏的分不開 → 每張${signed(bias[0])}個，和 region（${signed(get(A, "region", "count_bias"))}）幾乎一樣`, options: { bullet: true, breakLine: true } },
    { text: `權重 5、10、20：邊界都畫得出來，少算降到 ${f1(-Math.max(bias[1], bias[2], bias[3]))}～${f1(-Math.min(bias[1], bias[2], bias[3]))} 個；PQ 在 10 最高`, options: { bullet: true, breakLine: true } },
    { text: "回應老師：邊界權重一定要放大，但 20 沒有更好（PQ 反而下降）", options: { bullet: true, bold: true, color: C.accent1 } },
  ], { x: 0.6, y: 5.75, w: 12.1, h: 1.3, fontSize: 15 });
  s.addNotes("老師說邊界權重要放大，這頁是證據。權重 1 等於沒放大，模型幾乎畫不出邊界，結果和 region 一樣每張少算 4 個；放大到 5、10、20，邊界都畫得出來，少算降到 0.4 到 2.2 個；這三組之間的差別主要來自各自調到的門檻，不直接比。PQ 在 10 最高，5 和 20 都比較低。所以要放大，但不是越大越好。\n每組都用驗證集前 500 張各自調門檻，再用後 1,500 張報分，避免『只是剛好對準 0.5 門檻』。");
}

// ================================================================ 11 消融：其他
{
  const s = content("消融 2：鄰域、前景權重、損失、資料增強", "消融");
  const row = (k, name, what) => [name, what, f3(get(A, k, "PQ")), f3(get(A, k, "bF1")), signed(get(A, k, "count_bias"))];
  const rows = [[head("組別"), head("改了什麼"), head("PQ"), head("邊界 F1"), head("每張多／少算")],
    row("base", "基準", "四鄰域、邊界 ×10、前景 ×1"),
    row("neigh8", "八鄰域", "邊界定義連斜角也看"),
    row("width2", "邊界加粗", "邊界線 2 格粗"),
    row("wfg2", "前景權重 2", "前景正樣本 ×2"),
    row("wfg3", "前景權重 3", "前景正樣本 ×3"),
    row("dice", "加 Dice", "邊界多一項 Dice 損失"),
    row("base+conn8", "八連通", "內部做連通元件用八連通（不用重訓）")];
  if (A.aug_dice) rows.push(row("aug_dice", "增強＋Dice", "隨機縮放裁切＋顏色抖動"));
  s.addTable(rows, Object.assign({}, tableStyle, { x: 0.6, y: 1.35, w: 8.0, colW: [1.5, 2.85, 0.95, 1.1, 1.6], fontSize: 13, rowH: 0.48 }));
  card(s, 8.9, 1.35, 3.85, 1.7, "四鄰域、八鄰域差不多", `PQ ${f3(get(A, "base", "PQ"))} 對 ${f3(get(A, "neigh8", "PQ"))}，差距在誤差內；上限檢查四鄰域略高`, BLUE, "neighbor finding");
  card(s, 8.9, 3.25, 3.85, 1.7, "前景權重放大反而變差", "前景佔 30%，本來就不少；放大只讓物件長胖、黏在一起", ORANGE, "fg finding");
  card(s, 8.9, 5.15, 3.85, 1.7, "加粗、Dice 略好；增強沒幫助", `高 ${f3(get(A, "width2", "PQ") - get(A, "base", "PQ"))}～${f3(get(A, "dice", "PQ") - get(A, "base", "PQ"))}；加了資料增強是 ${f3(get(A, "aug_dice", "PQ"))}`, NAVY, "dice finding");
  textBox(s, [{ text: "每組只訓練一次，差距小於約 0.01 的不一定是真的差別", options: { color: C.text2 } }], { x: 0.6, y: 6.6, w: 8, h: 0.4, fontSize: 12 });
  s.addNotes("老師要的四鄰域對八鄰域：兩者差不多，差距在一次訓練的誤差內。上限檢查四鄰域略高一點，因為八鄰域邊界比較厚，小物件容易被吃掉。\n前景權重：老師也提醒要考慮，我們試了 2 和 3，反而變差。前景佔整張圖 30%，不像邊界那麼少，不需要放大。\n邊界加粗、加 Dice 略好，資料增強沒有幫助。每組只跑一次，差距小於 0.01 的我們不下結論。");
}

// ================================================================ 13 小物件診斷
pres.addSection({ title: "小物件" });
{
  const s = content("小物件抓不到：主因是模型沒看到，不是邊界太粗", "小物件");
  const cats = [["找到", SD.found, BLUE], ["模型沒看到", SD.unseen, ORANGE], ["黏到旁邊的物件", SD.merged, ORANGE],
    ["形狀不準、被切碎", SD.shape, GRAY], ["內部太小被丟掉", SD.seed, GRAY], ["被邊界吃光", SD.eaten, GRAY]];
  s.addChart(pres.charts.BAR, [{ name: "比例", labels: cats.map((c) => c[0]), values: cats.map((c) => c[1]) }], Object.assign({}, chartBase, {
    x: 0.6, y: 1.35, w: 7.4, h: 5.0, barDir: "bar", title: "小物件（< 32×32）每一個卡在哪一步", chartColors: cats.map((c) => c[2]),
    valAxisMinVal: 0, valAxisMaxVal: 0.6, dataLabelFormatCode: "0.0%", valAxisLabelFormatCode: "0%", catAxisOrientation: "maxMin",
  }));
  textBox(s, [{ text: "驗證集後 1,500 張、4,081 個小物件；這頁用舊門檻（內部至少 32 格）", options: { color: C.text2 } }], { x: 0.6, y: 6.45, w: 7.4, h: 0.4, fontSize: 12 });
  card(s, 8.3, 1.35, 4.45, 2.45, "原本的猜測不成立", [
    { text: "猜「邊界線太粗，把小物件挖空」", options: { breakLine: true } },
    { text: `實際：被邊界吃光＋內部太小，合計只有 ${pct(SD.eaten + SD.seed, 1)}`, options: { bold: true, color: C.accent1 } },
  ], BLUE, "guess wrong");
  card(s, 8.3, 4.0, 4.45, 2.85, "只改推論：放大 2 倍再分", [
    { text: `小物件找到 ${pct(SD.orig_small, 0)} → ${pct(SD.zoom2_small, 0)}`, options: { breakLine: true } },
    { text: `大物件反而 ${pct(SD.orig_large, 0)} → ${pct(SD.zoom2_large, 0)}`, options: { breakLine: true } },
    { text: "模型對物件的像素大小很敏感", options: { bold: true, color: C.accent1 } },
  ], ORANGE, "zoom");
  s.addNotes("小物件只找到一成多，我們一開始猜是邊界線太粗，把小物件挖空了。所以做了一個實驗：對每個沒找到的小物件，看它卡在哪一步。\n結果一半以上是模型根本沒看到，也就是前景圖在那個物件上沒亮起來；兩成多是被併進旁邊的大物件，例如桌上的杯子被算進桌子。被邊界吃光的只有 0.3%，原本的猜測不成立。\n右下是只改推論的實驗：把圖放大 2 倍再丟進模型，小物件從 13% 變 19%，但大物件從 54% 掉到 44%。代表模型習慣某個像素大小的物件，問題在模型，不在後處理。");
}

// ================================================================ 14 小物件重訓
{
  const s = content("重訓三個方向：加權找回小物件，但假物件更多", "小物件");
  const ms = [["基準", "base"], ["小物件加權", "sizew"], ["相黏處加權", "contact"], ["兩者合併", "both"], ["640 解析度", "res640"]];
  const rows = [[head("模型"), head("做法"), head("PQ"), head("小物件找到"), head("精確率"), head("總時間 ms")],
    ...ms.map(([n, k]) => [n, { base: "512、不加權", sizew: "小物件每格損失放大，最多 ×10", contact: "兩物件交界處放大（U-Net 權重圖）", both: "上面兩種相乘", res640: "用原圖解析度訓練" }[k],
      f3(get(SO, k, "PQ")), pct(get(SO, k, "R@0.5_small"), 1), pct(get(SO, k, "P@0.5"), 0), f1(get(SO, k, "so_total_ms"))])];
  s.addTable(rows, Object.assign({}, tableStyle, { x: 0.6, y: 1.35, w: 12.15, colW: [1.7, 4.25, 1.2, 1.7, 1.4, 1.9], fontSize: 13, rowH: 0.42 }));
  const seeds = ["4", "8", "16", "32", "64", "128", "256"];
  s.addChart(pres.charts.LINE, [
    { name: "基準", labels: seeds, values: seeds.map((k) => get(PS, "base", k)) },
    { name: "兩者合併", labels: seeds, values: seeds.map((k) => get(PS, "both", k)) },
  ], Object.assign({}, chartBase, {
    x: 0.6, y: 4.15, w: 6.6, h: 2.75, title: "內部至少幾格才算物件 → PQ", chartColors: [BLUE, ORANGE], showValue: false,
    showLegend: true, legendPos: "r", legendFontSize: 12, legendFontFace: "+mn-lt", valAxisMinVal: 0.18, valAxisMaxVal: 0.27,
    valAxisLabelFormatCode: "0.00", lineSize: 2.5, lineDataSymbolSize: 7, catAxisLabelFontSize: 12,
  }));
  card(s, 7.45, 4.15, 5.3, 2.75, "PQ 會鼓勵放棄小物件", [
    { text: "門檻越嚴、丟掉越多小塊，PQ 越高：小塊裡假的比真的多", options: { breakLine: true } },
    { text: `640 解析度 PQ 最高，但總時間是 ${f1(get(SO, "res640", "so_total_ms") / get(SO, "base", "so_total_ms"))} 倍`, options: { bold: true, color: C.accent1 } },
  ], NAVY, "pq drops small");
  s.addNotes("既然是模型的問題，就重新訓練。三個方向：小物件加權，讓杯子這種小東西在損失裡分量變大；相黏處加權，是 U-Net 原論文的做法，讓兩個物件交界的地方分量變大；還有直接用原圖解析度 640 訓練。\n加權確實多找回小物件，兩者合併從 9% 變 14%，但同時冒出更多假物件，精確率從 41% 掉到 31%，PQ 反而下降。\n左下這張圖是一個重要的發現：『內部至少幾格才算物件』這個門檻越嚴，PQ 越高，每個模型都一樣。因為小塊裡假的比真的多，整個丟掉分數反而好。所以只看 PQ 會鼓勵放棄小物件，小物件要另外看找到幾 %。\n640 解析度 PQ 最高，但總時間多約一半。");
}

// ================================================================ 15 遇到的問題
pres.addSection({ title: "問題與下一步" });
{
  const s = content("實作與實驗上遇到的問題", "問題與下一步");
  const items = [
    ["後處理的 bug", `「長回去」原本最多 64 步，長不滿的前景被多算成新物件。兩個外部 AI 交叉審查時都抓到。修正後 PQ ${f3(get(B, "base", "PQ"))} → ${f3(OG.PQ)}，每張從${signed(get(B, "base", "count_bias"))} 個變成${signed(OG.count_bias)} 個。`, BLUE],
    ["評分公不公平", `原本調門檻和報分用同一批圖、消融用固定門檻。改成前 500 張調、後 1,500 張報分。門檻的候選值原本太窄，放寬後 contour ${f3(OG.PQ)} → ${f3(get(F, "base", "PQ"))}。`, BLUE],
    ["過擬合", `驗證損失第 6 輪後就上升。加了縮放裁切和顏色抖動重訓，PQ 沒有變好（${f3(get(A, "dice", "PQ"))} → ${f3(get(A, "aug_dice", "PQ"))}），還要找別的原因。`, ORANGE],
    ["沒有比較快", `模型都約 ${Math.round(get(F, "base", "net_ms"))} ms；後處理 contour ${f1(get(F, "base", "post_ms"))} ms、region ${f1(get(F, "region", "post_ms"))} ms。題目問的「更有效率」，我們的答案是分割更好、不是更快。`, ORANGE],
  ];
  items.forEach(([h, b, col], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.4 + Math.floor(i / 2) * 2.75;
    card(s, x, y, 5.95, 2.45, h, b, col, `issue ${i + 1}`);
  });
  s.addNotes("Part II 要報告實作和實驗上的問題，這是四個主要的。\n第一個是真的 bug：把挖掉的邊界長回去時，我們原本限制最多長 64 步，邊界帶寬的地方長不滿，剩下的前景被當成新物件，造成多算。這是我們把程式交給兩個不同的外部 AI 模型交叉審查時，兩邊都獨立抓到的。\n第二是公平性：門檻要用驗證集調，但調和報分不能用同一批圖。另外「內部至少幾格才算物件」這個門檻，原本只試到 32，剛好選在最大值，代表還沒試夠；放寬到 256 後 contour 從 0.231 升到 0.252，模型完全沒重訓。\n修正後 contour 從多算變成略為少算，PQ 也提高，前一版的「多算」主要是這個 bug 造成的。\n第三是過擬合，加了資料增強沒有改善；第四是速度，老實說沒有比較快。");
}

// ================================================================ 13 結論
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "問題與下一步" });
  s.addText("結論與下一步", { placeholder: "kicker" });
  s.addText("邊界圖讓模型分得開相黏的物件", { placeholder: "title" });
  s.addText([
    { text: `PQ：region ${f3(get(regionBest, "PQ"))} → ${bestName} ${f3(get(best, "PQ"))}；每張${signed(get(regionBest, "count_bias"))}個 → ${signed(get(best, "count_bias"))}個`, options: { bullet: true, breakLine: true } },
    { text: `和 Part I 同一種 IoU：${f2(P1.part1_contour)} → ${f2(get(best, "mIoU_largest"))}`, options: { bullet: true, breakLine: true } },
    { text: "下一步：測試集最終結果、小物件（640 或多尺度推論）、後處理加速", options: { bullet: true } },
  ], { placeholder: "body" });
  s.addNotes("結論：邊界圖讓模型分得開相黏的物件，這是只有前景圖做不到的；代價是後處理多幾毫秒。\n和 Part I 同一種算法的 IoU，從 0.15 升到 0.62。\n1/6 之前：跑一次測試集當最終成績；小物件的問題在模型看不到，考慮用 640 解析度，或大物件用原尺寸、小物件用放大後的結果合併；後處理改成一次到位，把時間壓下來。以上，謝謝。");
}

pres.writeFile({ fileName: OUT }).then(async () => {
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
});
