# inside-transfer-learning — 転移学習の「中身」を観る

![verify](https://github.com/Kenty-1030/inside-transfer-learning/actions/workflows/verify.yml/badge.svg)

事前学習した重みを別のドメインに持ち込むと何が起き、ファインチューニングは何を直しているのか。フレームワークなし・素のJavaScriptだけで、小さなニューラルネット（1→16→16→1）を**ブラウザ内でその場で本当に学習させながら**観察する可視化集です。

**デモページ:** https://kenty-1030.github.io/inside-transfer-learning/

ビルド・インストール一切不要。ブラウザで開くだけで動きます。姉妹リポジトリ: [cnn-visualizer（CNNの「中身」を観る）](https://github.com/Kenty-1030/cnn-visualizer)

## 設計の方針

1. **実学習** — 表示される曲線・損失・重み変化はすべて、その場でJSが勾配降下で学習した結果。用意された結果の再生ではない
2. **1概念1ページ** — 各ページは1つの問いに集中し、同じ2つのドメイン（A: データ豊富 / B: データ希少）と同じネットを共通の道具として使い回す
3. **最小のモデルで本質を** — 題材は1入力1出力の回帰。CNNでも大規模モデルでも、転移学習で起きていることの本質はこの最小構成と同じ

## 🔗 ビューア一覧

推奨順路: ① → ② → ③（全ページ ▶ 再生で学習過程がアニメーションします）

| # | ページ | 内容 |
|---|--------|------|
| ① | [`viz/pretraining.html`](viz/pretraining.html) | 事前学習 — ドメインAで学習し、隠れ層が獲得する「汎用部品（基底関数）」の育ち方を観る。学習後にドメインBへ当てて、ドメインシフトによる残差を確かめる |
| ② | [`viz/finetune-vs-scratch.html`](viz/finetune-vs-scratch.html) | ファインチューニング vs スクラッチ — 同じ少量データで両者を同時に学習させて競争。データ数を絞るほど差が開く様子から「必要データ量の削減」というFTの価値を観る |
| ③ | [`viz/freezing.html`](viz/freezing.html) | 層の凍結と忘却 — 凍結する層と学習率を変え、層ごとの重み変化量 ‖ΔW‖/‖W₀‖、転移先の精度、元ドメインの破滅的忘却の連動を観る |

## 構成

```
index.html                     学習の地図（ハブ）
viz/
  pretraining.html             ① 事前学習
  finetune-vs-scratch.html     ② ファインチューニング vs スクラッチ
  freezing.html                ③ 層の凍結と忘却
  mlp.js                       共通エンジン（全結合ネットの順伝播・誤差逆伝播・描画）
  theme.css                    共通テーマ（ライト/ダーク対応）
  nav.js                       共通ページナビ
tools/
  check-pages.mjs              静的健全性チェック（リンク切れ・インラインJS構文）
.github/workflows/
  verify.yml                   CI — push / PR ごとに check-pages.mjs を実行
```

構成は [lutelute/process_nn](https://github.com/lutelute/process_nn) を参考にしています。

### 正しさの検証

```bash
node tools/check-pages.mjs
```

全ページの `href` / `src` のローカル参照が実在するか、インライン `<script>` が構文エラーを含まないかを検証します。CIでも自動実行されます。依存パッケージなし・Node標準のみ。

## ローカルで開く

サーバー不要。`index.html` をダブルクリックするか:

```bash
git clone https://github.com/Kenty-1030/inside-transfer-learning.git
cd inside-transfer-learning
python3 -m http.server 8000
# → http://localhost:8000/        学習の地図ハブ
# → http://localhost:8000/viz/pretraining.html   各ビューア
```

## License

MIT
