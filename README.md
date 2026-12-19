# shogi_ai

**将棋AIの研究と対戦**を目的とした、**C++20 エンジン本体 ＋ Python 実験・対局基盤** のハイブリッド構成プロジェクトです。

- **研究:** 探索アルゴリズム（Alpha-Beta / MCTS / Random）・評価関数（Material / O(1) 差分 PSQT / AVX2 差分 NNUE）・各種枝刈りを USI オプションで差し替え、並列自動対局（SPRT / Elo）・ベンチマーク（NPS / 到達深さ / 戦術正答率）・自己対局学習パイプラインで定量検証できます。
- **対戦:** 標準 **USI プロトコル** に対応しており、ShogiHome・ShogiGUI・将棋所などの外部 GUI で人間と対局できるほか、ターミナル上の CUI 対局や他エンジンとの自動連続対局が可能です。

---

## 主な機能

### C++20 エンジン本体 (`engine/`)
- **高速・正確な盤面 & 合法手生成 (`core/`):**
  - 128-bit Bitboard（筋優先レイアウト）＋ BMI2 `_pext_u64`（非対応 CPU 向けフォールバック付き）による高速利き生成
  - `StateInfo` スタックによるアロケーションゼロの `do_move` / `undo_move`、Zobrist Hash、SFEN 入出力
  - 二歩・打ち歩詰め（ピン考慮）・両王手・ピン・王手放置・行き所のない駒・千日手＆連続王手の千日手を厳密処理
  - 平手 `perft(1..6)` 完全一致および独立ブルートフォース検証済み
- **疎結合な評価部 (`eval/`):**
  - `IEvaluator` 抽象インターフェース＋差分更新フック（`on_set_position` / `on_do_move` / `on_undo_move`）
  - `material`（駒得）、`pst`（O(1) 差分更新 PSQT + 玉囲い）、**`nnue`（終盤強化 HalfKP + 敵玉 + 4フェーズ出力ヘッド NNUE `SHOGINN5`：`81玉位置 × 1,939（金・と金・その他成駒を分離）-> 256x2 -> 4x(32 -> 32 -> 1)`、Lazy Accumulator 遅延差分更新＋4行並列 `int8` AVX-VNNI `_mm256_dpbusd_epi32` 推論、旧 `SHOGINN4` / `SHOGINN3` 形式とも完全後方互換）**
- **疎結合な探索部 (`search/`):**
  - `alphabeta`（**SearchV3（`+125 Elo`）**: O(1) ビットボード合法手検証＋**4段階 Staged MoveGen**・**静止探索 TT＋葉1手詰み**・**Continuation History / Capture History**・**ProbCut**・**ドロップ含む王手延長**・大駒打ち LMP 保護、および **Lazy SMP マルチスレッド探索**・ロックレス XOR 検証 4-way 64B 置換表・**ルート専用 `df-pn` 長手数詰みソルバ**・1手/3手詰み判定・高速王手生成 `generate_checks`・反復深化・Aspiration Windows・PVS・適応 Null Move Pruning・RFP・Razoring・Futility・LMP・履歴連動 LMR・Countermove・History Malus/Gravity・`improving` フラグ・`NetworkDelay`/`ByoyomiMargin` 2段階安全時間管理・`go ponder`/`ponderhit` 対応 — 全手法を USI `setoption` で個別 ON/OFF 可能）
  - `mcts`（PUCT Monte Carlo Tree Search — 24B ブロック型アリーナで ~100万 sims/sec・厳密な `movetime` 制御、任意の `IEvaluator` を Value 関数として利用可能）
  - `random`（ベースライン＆プロトコル検証用）
- **自己対局データ生成 & NNUE 学習 (`learn/`):**
  - `selfplay`: マルチスレッド C++ 自己対局による高速教師データ生成（**浅い探索による最善手近傍候補サンプリング `score_root_candidates`**＋任意の実戦開始局面ミックス＋序盤局面の記録＆比率強化＋静穏局面フィルタ＋探索評価値＋勝敗 `.tsv` 出力）
  - `train-nnue`: 3階層仮想ファクタライザ（`W_global + W_region + W_hkp`）＋**ファクタライズ4フェーズ出力ヘッド（`Head_shared + Head_delta[b]`）**付きマルチスレッド C++ 疎 AdamW トレーナー（436万局面・4,020万パラメータを約40秒/エポックで高速学習）による量子化融合 `.nnue`（`SHOGINN5` 形式・77MB）書き出し
- **USI プロトコル & 審判モード (`usi/`, `main.cpp`):**
  - 非同期探索スレッドによる `stop` 即応、PV / 詰み距離 / `hashfull` 出力、および **USI `go mate <time|infinite>` 詰将棋探索** 対応
  - `arbiter` サブコマンドにより、Python 対局基盤へ C++ コア直結の正確なルール判定を提供

### Python 研究・対局基盤 (`tools/shogi_lab/`)
- **プロジェクト専用 `.venv` で完結**（標準ライブラリのみで全基本機能が動作、PyTorch は任意追加で GPU 学習に対応）
- **並列自動対局 (`match`) & 固定基準相手ガントレット (`gauntlet`):** 先後入替の2局を1組として集計する **Pentanomial 統計**・**Pentanomial GSPRT（最低ペア数下限 `min_pairs=25` 付き）**・固定基準相手（`PST` / `Gen2` / `Gen4`）との一括検証、および Git コミットハッシュ付きログ（JSON / SFEN / UTF-8 KIF）の自動保存
- **開始局面抽出 (`extract-openings` / `extract-csa-openings`) & 序盤精度評価 (`eval-opening`):**
  - 実戦 Floodgate CSA 棋譜パーサ（`csa_parser.py`）＆取得ツール（`fetch-floodgate`）
  - 実戦1〜30手目の **Top-1 / Master-Set 一致率** および **外部 USI 審判（やねうら王＋水匠等 `--referee`）による cp 損失計測** に対応
  - 評価用実戦500開始局面集（`data/openings/floodgate_500.sfen`）および自然序盤自己対局500局面集（`data/openings/natural_500.sfen`）を C++ 審判検証・重複排除して自動生成
- **ベンチマーク (`bench`):** 序盤・中盤・終盤・詰み/戦術局面での NPS・平均深さ・seldepth・正答率計測および過去結果との差分比較
- **自己対局・NNUE 学習 (`selfplay` / `train-nnue`):** C++ 高速 CPU バックエンド（`--backend cpp`）と PyTorch GPU バックエンド（`--backend torch`）を統一インターフェースで切替可能
- **CUI 対局 (`play`):** ターミナル上で手軽に AI と対局可能

---

## ディレクトリ構成

```text
shogi_ai/
├── CMakeLists.txt              # C++20 ビルド & GoogleTest 設定
├── pyproject.toml              # Python ツール定義
├── engine/
│   ├── include/shogi/
│   │   ├── core/               # types, bitboard, zobrist, position, movegen
│   │   ├── eval/               # evaluator (IF), material, pst, nnue
│   │   ├── search/             # searcher (IF), tt, mate_solver (3-ply/df-pn), random, alphabeta, mcts
│   │   ├── learn/              # trainer (selfplay / NNUE training)
│   │   └── usi/                # usi_engine
│   ├── src/                    # 各モジュール実装・main.cpp
│   └── tests/                  # GoogleTest 単体テスト (43テスト全合格)
├── tools/
│   ├── shogi_lab/              # Python USI / 自動対局 / Pentanomial SPRT / 凍結アンカーガントレット / 定跡生成 / 水匠5審判序盤評価 / ベンチ / KIF / CUI
│   └── tests/                  # Python 統計・CSA・定跡・対応のある検定テスト (unittest 10テスト全合格)
├── data/
│   ├── anchors.json            # 凍結アンカーバイナリ＋固定基準相手定義 (PST / Gen2 / Gen4)
│   ├── books/                  # Floodgate 実戦定跡 (floodgate_book.txt, SHOGIBOOK1, 43,198局面 / 49,259手, 2024+2025年11月 100,401局)
│   ├── openings/               # 実戦Floodgate500局面 (floodgate_500.sfen) / 自然自己対局500局面 (natural_500.sfen) / 旧ランダム500局面 (balanced_500.sfen)
│   ├── suites/                 # ベンチマーク・戦術集 (bench_positions.json) / 実戦序盤評価集 (floodgate_opening_eval.json) / 実戦中終盤評価集 (floodgate_midend_eval.json)
│   └── weights/                # 学習済み .nnue 重み配置先（git 管理外）
└── experiments/                # 自動対局ログ・棋譜・自己対局データ・ベンチ結果（git 管理外）
```

---

## セットアップ

### 必要環境
- C++20 対応コンパイラ（`g++` / `clang++`）および `CMake >= 3.20`
- GoogleTest（テストビルド時：`libgtest-dev`）
- Python 3.11+（GPU 学習を使う場合のみ `.venv/bin/pip install torch`）

### 1. C++ エンジンのビルドと単体テスト

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

※ 他マシン向けポータブルビルドにする場合は `-DSHOGI_USE_NATIVE=OFF` を指定してください。

### 2. Python 仮想環境 (`.venv`) の構築

```bash
python3 -m venv .venv
echo "$(pwd)/tools" > "$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/shogi_lab.pth"
```

---

## 使い方

### 外部 GUI（ShogiHome / ShogiGUI / 将棋所）で人間と対戦
ビルドされた `build/shogi_engine` をそのまま USI エンジンとして登録してください（引数なしで USI モード起動）。

主な USI オプション：
| オプション名 | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `Searcher` | combo | `alphabeta` | 探索器 (`alphabeta` / `mcts` / `random`) |
| `Evaluator` | combo | `pst` | 評価関数 (`pst` / `material` / `nnue`) |
| `EvalFile` | string | `<empty>` | `Evaluator=nnue` 時に読み込む `.nnue` ファイルパス |
| `UseBook` / `BookFile` / `BookMaxPly` / `BookDeterministic` | check / string / spin / check | `true` / `<empty>` / `24` / `true` | `SHOGIBOOK1` 定跡ファイル（`data/books/floodgate_book.txt`）の有効化・最大手数・決定論／重み付き選択 |
| `USI_Hash` / `USI_Ponder` | spin / check | `64` / `false` | 置換表サイズ (MB, 1–4096、`isready` で事前確保、`Hash` も互換受付) ／ 先読み（`go ponder` + `ponderhit` 対応） |
| `NetworkDelay` / `ByoyomiMargin` | spin | `120` / `200` | 秒読み・フィッシャー・切れ負けの安全マージン (ms, 0–5000) |
| `Threads` | spin | `1` | Lazy SMP 探索スレッド数 (1–32、対局時は 8〜16 推奨) |
| `UseTT` / `UseQuiescence` / `UsePVS` / `UseNullMove` / `UseLMR` / `UseSEE` / `UseMate1Ply` / `UseMate3Ply` / `UseMateSolver` / `UseFutility` / `UseSearchV2` / `UseSearchV3` | check | `true` (`UseMate3Ply` / `UseSearchV2` は `false`) | 各探索・詰み判定・Search v2/v3 の個別 ON/OFF（アブレーション実験用） |
| `MateSolverNodes` | spin | `15000` | ルート `df-pn` 詰みソルバの1手あたり最大ノード数 (0–500000) |

### CUI で人間 vs AI 対局

```bash
.venv/bin/python -m shogi_lab play --side b --movetime 1000
```

### 自己対局データ生成 → NNUE 学習 → 自動対局評価

```bash
# 1. 自然序盤＋中終盤強化（SearchV3 40,000ノード/手・実戦開始局面50%＋浅探索50%・中終盤保持0.85）で自己対局データ生成
.venv/bin/python -m shogi_lab selfplay \
  --games 20000 --threads 22 --nodes 40000 --opening-mode shallow \
  --opening-margin 55 --opening-depth 3 --opening-temp 30 \
  --start-openings experiments/floodgate_2024_train_20k.sfen --opening-book-prob 0.5 \
  --record-early-plies --early-ply-max 28 --late-sample-prob 0.85 \
  --evaluator nnue --eval-file data/weights/shogi_v13_halfkp.nnue \
  --out experiments/selfplay_gen10_v3deep40k_20k.tsv

# 2. SHOGINN5 量子化 NNUE の学習（全純自然 436万局面・4フェーズファクタライズ出力ヘッド）
.venv/bin/python -m shogi_lab train-nnue \
  --backend cpp --data experiments/train_allnatural_436m.tsv \
  --out data/weights/shogi_v15_shoginn5.nnue --epochs 4 --batch-size 1024 --threads 12 \
  --lr 0.0007 --wd 0.06 --lambda 0.08 --opening-weight 2.5 --opening-ply-max 28

# 3. 水匠5審判（YaneuraOu+Suisho5）による中終盤(41–110手目) / 序盤(1–30手目) 全1,000局面 cp損失＆対応のある統計検定
.venv/bin/python -m shogi_lab eval-opening \
  --suite data/suites/floodgate_midend_eval.json --name SHOGINN5_v15_MidEnd_15k \
  --min-ply 41 --max-ply 110 --max-games 150 --max-positions 1000 --nodes 15000 --concurrency 8 \
  --opt Evaluator=nnue --opt EvalFile=data/weights/shogi_v15_shoginn5.nnue \
  --referee tools/referee/YaneuraOu_suisho5 --referee-opt USI_Hash=64 --referee-opt Threads=1 \
  --referee-opt FV_SCALE=24 --referee-opt USI_OwnBook=false --referee-opt BookFile=no_book \
  --referee-nodes 100000 --referee-cache experiments/referee_cache_suisho5_midend_100k.json \
  --compare experiments/midend_suisho5_HalfKP_v13_15k.json

# 4. 実戦開始局面集 (floodgate_500.sfen) ＆凍結アンカーバイナリに対する Pentanomial ガントレット検証
.venv/bin/python -m shogi_lab gauntlet \
  --name SHOGINN5_v15_SearchV3 --opt Evaluator=nnue --opt EvalFile=data/weights/shogi_v15_shoginn5.nnue \
  --openings data/openings/floodgate_500.sfen --games 200 --movetime 100 --concurrency 12
```

### ベンチマーク（NPS・深さ・戦術正答率）

```bash
.venv/bin/python -m shogi_lab bench --movetime 250 --out experiments/bench_base.json
.venv/bin/python -m shogi_lab bench --movetime 250 --opt Evaluator=nnue --opt EvalFile=data/weights/shogi_v1.nnue --compare experiments/bench_base.json
```

---

## 計測ベースライン（Intel Core i7-14650HX / Release）

- **合法手生成 (`perft` / シングルスレッド):**
  - `perft(5)` = `19,861,490` nodes（約 0.13秒 / **約 1.57 億 NPS**）
  - `perft(6)` = `547,581,517` nodes（約 3.59秒 / **約 1.52 億 NPS**）
- **探索ベンチマーク（250ms/局面）:**
  - `AlphaBeta`（1T）+ `O(1) 差分 PST`: **約 4.89M NPS** / 平均到達深さ **9.20**（複雑中終盤 +2.0 手） / 戦術・詰み **4/4 (100%)**
  - `AlphaBeta`（1T）+ O(1) 差分駒得/フェーズ＋AVX2 レジスタタイル最適化 **`SHOGINN5` (`shogi_v16_shoginn5.nnue`)**: **約 1.66M NPS（終盤 2.03M NPS）** / 平均到達深さ **8.70（sel 17.70）** / 戦術・詰み **4/4 (100%)**
  - `AlphaBeta`（1T）+ `int8` AVX-VNNI **HalfKP NNUE (`shogi_v9_halfkp.nnue`, `SHOGINN4`)**: **約 2.13M NPS（終盤 2.70M NPS）** / 平均到達深さ **8.90（sel 16.50）** / 戦術・詰み **4/4 (100%)**
  - `AlphaBeta`（**8T Lazy SMP**）+ **HalfKP NNUE (`shogi_v9_halfkp.nnue`)**: **約 11.63M NPS（最大 13.40M NPS）** / 平均到達深さ **9.80（sel 17.10）** / 戦術・詰み **4/4 (100%)**
  - `AlphaBeta`（1T / 8T / 16T）+ 旧 `SHOGINN3` (`shogi_v6_gen4.nnue`): **3.02M / 16.95M / 21.84M NPS**
  - `MCTS (PUCT)` + `O(1) 差分 PST`: **約 100万 sims/sec**（`movetime 1500` → `1495 ms` 厳守）
  - **`df-pn` 詰みソルバ (`go mate`):** 7手詰みを **< 1ms（792ノード）**、13手詰み（二枚飛車追い詰め）を **9ms（9,406ノード / 約 1.04M NPS）** で完全証明
- **序盤精度評価（やねうら王＋水匠5 審判・実戦 Floodgate 120局・1〜30手目 全1,000局面・クリーンコミット・学習非重複）:**
  - 審判条件：`YaneuraOu + Suisho5 (nn.bin, FV_SCALE=24, 100kノード≒depth14, Book OFF)`、候補エンジン `15,000ノード`（全1,000局面を JSON 保存し同一局面ペアで t検定・Wilcoxon検定・McNemar検定を実施）

  | モデル | 施策・条件 | 全体平均 cp損失 | 1〜10手目 | 11〜20手目 | 21〜30手目 | ≥100cp悪手 | 水匠5 Top-1 | 対応のある検定 (`t-p` / `W-p`) | 保存ログ (git) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
  | `Anchor_PST` | 手動 PSQT (15k) | 86.1 ± 7.5 cp | 92.7 cp | 80.2 cp | 84.7 cp | 29.1% | 20.0% | — | `experiments/opening_suisho5_Anchor_PST.json` (`8b0914e`) |
  | `Anchor_Gen4` (`v6`) | 従来ランダム (15k) | 55.9 ± 6.2 cp | 31.5 cp | 64.5 cp | 74.7 cp | 20.5% | 35.7% | — | `experiments/opening_suisho5_Anchor_Gen4.json` (`8b0914e`) |
  | `HalfKP_v9` (Gen6) | 従来ランダム (15k) | 55.9 ± 6.5 cp | 33.4 cp | 57.0 cp | 80.0 cp | 20.8% | 36.8% | 基準 | `experiments/opening_suisho5_HalfKP_v9.json` (`8b0914e`) |
  | `HalfKP_v10` (Gen7) | 自然序盤 `1.0x` (15k) | 51.1 ± 6.5 cp | 25.9 cp | 53.3 cp | 77.3 cp | 17.2% | 39.6% | vs `v9`: `Δ=-4.8 cp` (`0.147` / `0.012`) | `experiments/opening_suisho5_HalfKP_v10.json` (`8b0914e`) |
  | `HalfKP_v11` (Gen7) | 自然序盤＋重み `4.0x` (15k) | 47.0 ± 6.0 cp | 27.8 cp | 52.5 cp | 63.1 cp | 17.2% | 41.8% | vs `v9`: `Δ=-8.9 ± 6.5 cp` (`0.0069` / `0.0004`) | `experiments/opening_suisho5_HalfKP_v11.json` (`14b004f`) |
  | `HalfKP_v12` (Gen8) | 深探索25k 2万局＋`3.5x` (15k) | 42.5 ± 5.3 cp | 23.2 cp | 41.2 cp | 65.5 cp | 15.4% | 44.6% | vs `v11`: `Δ=-4.5 ± 5.6 cp` (`0.116` / `0.096`) | `experiments/opening_suisho5_HalfKP_v12_clean.json` (`3f1add9`) |
  | `HalfKP_v13` (Gen9) | 純自然308万局（Gen7-9・30k）単体 (15k) | 43.0 ± 6.3 cp | 23.3 cp | 41.1 cp | 67.1 cp | 14.1% | 43.2% | vs `v9`: `Δ=-12.9 ± 6.4 cp` (`0.0001` / `<0.0001`) | `experiments/opening_suisho5_HalfKP_v13.json` (`3f1add9`) |
  | `SHOGINN5_v15` (Gen10) | 全純自然436万局＋`SearchV3`・定跡なし (15k) | 39.5 ± 6.0 cp | 20.9 cp | 40.1 cp | 59.8 cp | 13.3% (`1–10: 6.4%`) | 41.7% | vs `v13`: `Δ=-3.5 ± 5.8 cp` (`0.236` / `0.104`) | `experiments/opening_suisho5_v15_all436m_15k.json` (`bf5d522`) |
  | **`SHOGINN5_v16` (Gen11)** | **100% `SearchV3 40–45k` 441万局・定跡なし (15k)** | **38.3 ± 6.0 cp** | **18.9 cp** | **37.3 cp** | 61.2 cp | **12.5%** (`1–10: 6.1%`) | **42.3%** | vs `v15`: `Δ=-1.2 ± 5.3 cp` (`0.664` / `0.909`) | `experiments/opening_suisho5_SHOGINN5_v16_15k.json` (`13915e0`) |
  | `HalfKP_v13 + Big Book` | 上記＋10万局定跡43,198局面 (15k) | 31.5 ± 5.8 cp | 14.0 cp | 28.3 cp | 54.4 cp | 10.0% (`1–10: 4.7%`) | 49.5% | vs `v9`: `Δ=-24.4 ± 6.8 cp` (`<0.0001` / `<0.0001`) | `experiments/opening_suisho5_HalfKP_v13_Book.json` (`3f1add9`) |
  | `HalfKP_v11` (100ms) | 実戦時間条件・定跡なし (100ms) | 41.9 ± 5.1 cp | 25.1 cp | 42.9 cp | 59.9 cp | 14.7% | 38.0% | — | `experiments/opening_suisho5_HalfKP_v11_100ms.json` (`b3d70af`) |
  | `HalfKP_v13` (100ms) | 純自然308万局・定跡なし (100ms) | 36.0 ± 4.8 cp | 21.2 cp | 35.6 cp | 53.1 cp | 12.8% | 39.1% | vs `v11_100ms`: `Δ=-5.9 ± 3.8 cp` (`0.0025` / `0.0022`) | `experiments/opening_suisho5_HalfKP_v13_100ms.json` (`3f1add9`) |
  | `HalfKP_v13 + Big Book` (100ms) | 純自然308万局＋10万局定跡 (100ms) | 25.9 ± 4.2 cp | 11.3 cp | 25.0 cp | 43.2 cp | 8.4% (`1–10: 3.6%`) | 49.0% | vs `v13_100ms`: `Δ=-10.1 ± 3.1 cp` (`<0.0001` / `<0.0001`) | `experiments/opening_suisho5_HalfKP_v13_Book_100ms.json` (`3f1add9`) |
  | `SHOGINN5_v15 + Big Book` (100ms) | 全純自然436万局＋`SearchV3`＋10万局定跡 (100ms) | 26.0 ± 4.2 cp | 11.3 cp | 26.7 cp | 41.8 cp | 9.3% (`1–10: 3.6%`) | 48.1% | vs `v13_Book_100ms`: `Δ=+0.1 ± 4.0 cp` (`0.957` / `0.916`) | `experiments/opening_suisho5_SHOGINN5_v15_Book_100ms.json` (`bf5d522`) |
  | **`SHOGINN5_v16 + Big Book` (100ms)** | **100% `SearchV3 40–45k` 441万局＋10万局定跡 (100ms)** | **25.0 ± 4.8 cp** | 11.7 cp | **21.1 cp** | 44.0 cp | **8.2%** (`1–10: 3.9%`) | **50.3%** | **vs `v15_Book`: `W-p=0.0332` / Exact `+2.7pp` (`p=0.0210`)** | `experiments/opening_suisho5_SHOGINN5_v16_Book_100ms.json` (`13915e0`) |

- **中終盤精度評価（やねうら王＋水匠5 審判・実戦 Floodgate 150局・41〜110手目 全1,000局面・クリーンコミット・学習非重複）:**
  - スイート：`data/suites/floodgate_midend_eval.json`（2025年12月・90手以上の実戦150局から41〜110手目の1,000局面を抽出）

  | モデル | 探索・条件 | 全体平均 cp損失 | 41〜60手目 (中盤) | 61〜85手目 (終盤入口) | 86〜110手目 (終盤寄せ) | ≥100cp悪手 | 水匠5 Top-1 | 対応のある検定 (`t-p` / `W-p`) | 保存ログ (git) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
  | `HalfKP_v13` (Before) | `BaseSearch` (15k) | 155.2 ± 16.6 cp | 105.8 cp | 155.2 cp | 199.2 cp | 35.1% | 40.1% | 基準 (15k) | `experiments/midend_suisho5_HalfKP_v13_15k.json` (`8e8cdb7`) |
  | `HalfKP_v13` + `SearchV3` | `SearchV3` (15k) | 146.2 ± 15.2 cp | 107.0 cp | 149.9 cp | 176.9 cp | 35.1% | 40.2% | vs `v13`: `Δ=-9.0 ± 10.4 cp` (`0.090` / `0.234`) | `experiments/midend_suisho5_HalfKP_v13_SearchV3_15k.json` (`0314d98`) |
  | `SHOGINN5_v15` (Gen10) | `SearchV3` + 436万局 (15k) | 140.1 ± 15.1 cp | 98.7 cp | 143.1 cp | 173.8 cp | 34.5% | 40.5% | vs `v13`: `Δ=-15.0 ± 14.8 cp` (`0.0457` / `0.156`) | `experiments/midend_suisho5_v15_all436m_15k.json` (`bf5d522`) |
  | `SHOGINN5_v16` (Gen11) | 100% `SearchV3 40–45k` 441万局 (15k) | 143.8 ± 15.1 cp | **97.0 cp** | 153.4 cp | 174.5 cp | 35.6% | 39.2% | vs `v15`: `Δ=+3.6 ± 13.6 cp` (`0.600` / `0.405`) | `experiments/midend_suisho5_SHOGINN5_v16_15k.json` (`13915e0`) |
  | `HalfKP_v13` (Before) | `BaseSearch` (100ms) | 117.1 ± 13.3 cp | 70.6 cp | 121.6 cp | 153.5 cp | 30.2% | 46.1% | 基準 (100ms) | `experiments/midend_suisho5_HalfKP_v13_100ms.json` (`8e8cdb7`) |
  | `SHOGINN5_v15` (Gen10) | `SearchV3` + 436万局 (100ms) | 112.0 ± 12.6 cp | 78.6 cp | 114.0 cp | 139.5 cp | 31.2% | 43.6% | 終盤86–110: `Δ=-14.0 cp` (`153.5 -> 139.5 cp`) | `experiments/midend_suisho5_SHOGINN5_v15_100ms.json` (`bf5d522`) |
  | **`SHOGINN5_v16` (Gen11)** | **100% `SearchV3 40–45k` 441万局 (100ms)** | 115.0 ± 12.8 cp | 84.7 cp | 117.7 cp | **139.1 cp** | **31.1%** | **43.7%** | **終盤86–110: `139.1 cp` / 水匠5 Top-1 `44.4%`** | `experiments/midend_suisho5_SHOGINN5_v16_100ms.json` (`13915e0`) |

- **強さ検証（公式 Pentanomial 凍結アンカーガントレット・クリーンコミット・全ログ `experiments/` 保存済み）:**
  - **実戦 Floodgate 500局面集（`data/openings/floodgate_500.sfen`、2025年12月・学習非重複・凍結アンカーバイナリ `tools/anchors/shogi_engine_anchor`・`UseSearchV2=false`・1手100ms・1T）:**

  | 評価対象モデル | vs 凍結 `Anchor_PST` (200局) | vs 凍結 `Anchor_Gen2` (200局) | vs 凍結 `Anchor_Gen4` (400局) | 保存ログ (git) |
  | :--- | :--- | :--- | :--- | :--- |
  | `HalfKP_v11` (`shogi_v11_halfkp.nnue`, `BaseSearch`) | 88.5% (`+354.5 ± 73.3`) `Penta=[0,0,23,0,77]` | 83.0% (`+275.5 ± 68.6`) `Penta=[4,0,26,0,70]` | 71.9% (`+163.0 ± 37.3`, 400局) `Penta=[13,3,82,0,102]` | `experiments/gauntlet_clean_floodgate_HalfKP_v11/`, `experiments/gauntlet_clean_floodgate_HalfKP_v11_vs_gen4/` (`14b004f`) |
  | `HalfKP_v13` (`shogi_v13_halfkp.nnue`, `BaseSearch`, 308万局) | 91.8% (`+418.5 ± 95.5`) `Penta=[1,0,14,1,84]` | 86.8% (`+326.4 ± 77.6`) `Penta=[3,0,20,1,76]` | 81.9% (`+261.9 ± 44.8`, 400局) `Penta=[7,0,57,3,133]` | `experiments/gauntlet_clean_floodgate_HalfKP_v13/`, `experiments/gauntlet_clean_floodgate_HalfKP_v13_vs_gen4/` (`3f1add9`) |
  | `SHOGINN5_v15` (`shogi_v15_shoginn5.nnue`, `SearchV3`, 436万局) | 98.5% (`+726.9`, `+197 -3 =0`) `Penta=[0,0,3,0,97]` | 89.8% (`+376.9 ± 77.7`, `+179 -20 =1`) `Penta=[0,0,20,1,79]` | 86.2% (`+319.0 ± 50.3`, 400局, `+344 -54 =2`) `Penta=[4,0,46,2,148]` | `experiments/gauntlet_clean_floodgate_SHOGINN5_v15/`, `experiments/gauntlet_clean_floodgate_SHOGINN5_v15_vs_gen4/` (`bf5d522`) |
  | **`SHOGINN5_v16` (`shogi_v16_shoginn5.nnue`, `SearchV3`, 100% V3 441万局)** | **98.0%** (`+676.1`, `+196 -4 =0`) `Penta=[0,0,4,0,96]` | **92.5%** (`+436.4 ± 94.4`, `+185 -15 =0`) `Penta=[0,0,15,0,85]` | **92.2%** (`+430.3 ± 62.4`, **400局**, `+368 -30 =2`) `Penta=[0,0,30,2,168]` | `experiments/gauntlet_clean_floodgate_SHOGINN5_v16/`, `experiments/gauntlet_clean_floodgate_SHOGINN5_v16_vs_gen4/` (`13915e0`) |

  - 直接比較（`floodgate_500.sfen` / クリーンコミット / 各200局・100ペア）:
    - **`SHOGINN5_v16` (100% `SearchV3 40–45k` 441万局: `Gen8+9` 再評価＋`Gen10`＋`Gen11` 実戦中盤ミックス) vs `SHOGINN5_v15`（同一探索）**: **63.2%** (`+94.3 ± 52.4`, `+126 -73 =1`, `Penta=[15,1,42,0,42]`) — `experiments/match_clean_floodgate_v16_vs_v15/` (`13915e0`)
    - `SHOGINN5_v16_pre` (`Gen8+9` 40k再評価＋`Gen10`・328万局) vs `SHOGINN5_v15`: **54.8%** (`+33.1 ± 52.2`, `+108 -89 =3`, `Penta=[24,1,40,2,33]`) — `experiments/match_clean_v16pre_vs_v15/` (`13915e0`)
    - **`SearchV3` vs `BaseSearch`（同一 `HalfKP_v13`・探索強化単体）**: **67.2%** (`+125.0 ± 45.7`, `+134 -65 =1`, `Penta=[6,0,53,1,40]`) — `experiments/match_clean_floodgate_search_v3_vs_base/` (`0314d98`)

  - **外部基準キャリブレーション（`SHOGINN5_v16`・1T・100ms・定跡なし vs ノード制限 `YaneuraOu + Suisho5`・`FV_SCALE=24`・定跡なし・`floodgate_500.sfen` 各100局）:**
    - vs `Suisho5 (NodesLimit=300)`: **92.0%** (`+92 -8 =0`, `Penta=[0,0,8,0,42]`, **`+424.3 ± 139.9 Elo`**) — `experiments/match_calib_v16_100ms_vs_suisho5_300/` (`13915e0`)
    - vs `Suisho5 (NodesLimit=1000)`: **76.0%** (`+76 -24 =0`, `Penta=[1,0,22,0,27]`, **`+200.2 ± 72.9 Elo`**) — `experiments/match_calib_v16_100ms_vs_suisho5_1k/` (`13915e0`)
    - vs `Suisho5 (NodesLimit=2000)`: **51.0%** (`+51 -49 =0`, `Penta=[13,0,23,0,14]`, **`+6.9 ± 71.8 Elo`**) — `experiments/match_calib_v16_100ms_vs_suisho5_2k/` (`13915e0`)
    - vs `Suisho5 (NodesLimit=5000)`: **11.0%** (`+11 -89 =0`, `Penta=[39,0,11,0,0]`, **`-363.2 ± 111.8 Elo`**) — `experiments/match_calib_v16_100ms_vs_suisho5_5k/` (`13915e0`)
    - **`SHOGINN5_v15` (Gen10・436万局) vs `HalfKP_v13`（両方 `SearchV3`）**: **52.2%** (`+15.6 ± 45.5`, `+102 -93 =5`, `Penta=[18,5,52,0,25]`) — `experiments/match_clean_floodgate_v15_vs_v13/` (`bf5d522`)
    - **`SHOGINN5_v15 + SearchV3` vs `HalfKP_v13 + BaseSearch`（今回の総合進化）**: **74.5%** (`+186.2 ± 53.3`, `+148 -50 =2`, `Penta=[5,0,40,2,53]`) — `experiments/match_clean_floodgate_v15_v3_vs_v13_base/` (`bf5d522`)
    - `HalfKP_v13` (Gen9・30k 2万局) vs `HalfKP_v12` (Gen8): **59.8%** (`+68.6 ± 45.3`, `Penta=[12,1,55,0,32]`) — `experiments/match_clean_floodgate_v13_vs_v12/` (`3f1add9`)
    - `HalfKP_v12` (Gen8・25k 2万局) vs `HalfKP_v11` (Gen7): **57.0%** (`+49.0 ± 51.2`, `Penta=[21,0,43,2,34]`) — `experiments/match_clean_floodgate_v12_vs_v11/` (`3f1add9`)
    - `HalfKP_v11` (`open_w=4.0`) vs `HalfKP_v10` (`open_w=1.0`): **55.5%** (`+38.4 ± 47.7`, `Penta=[19,0,50,2,29]`) — `experiments/match_clean_floodgate_ow40_vs_v10/` (`30e10b7`)
    - `HalfKP_v13 + Big Book` (43k局面) vs `HalfKP_v13`（定跡なし）: **47.8%** (`-15.6 ± 46.8`, `Penta=[25,2,51,1,21]`, 有意差なし) — `experiments/match_clean_floodgate_v13_bigbook_vs_nobook/` (`3f1add9`)（※ `floodgate_500` は既に8〜24手目開始かつ固定 `movetime 100` で時間節約が効かない条件。初手〜30手目の実戦序盤精度では `36.0 -> 25.9 cp` / `Δ=-10.1 ± 3.1 cp, p<0.0001` と大幅改善）
    - 参考（旧非凍結・`UseSearchV2=true` 時）: `HalfKP_v9` vs `Gen4` = 59.2% (`+65.0 ± 45.6`), `HalfKP_v10` vs `Gen4` = 68.8% (`+137.0 ± 35.6`), `HalfKP_v10` vs `v9` = 55.8% (`+40.1 ± 47.3`)

  - **従来ランダム開始500局面集（`data/openings/balanced_500.sfen`・過去比較用アーカイブ）:**

  | 評価対象モデル | vs `Anchor_PST` (200局) | vs `Anchor_Gen2` (200局) | vs `Anchor_Gen4` (200–400局) | 保存ログ |
  | :--- | :--- | :--- | :--- | :--- |
  | **`Gen4_v6` (`shogi_v6_gen4.nnue`, `SHOGINN3`)** | **81.0%** (`+251.9 ± 61.5`) `Penta=[3,0,32,0,65]` | **70.0%** (`+147.2 ± 47.7`) `Penta=[5,0,50,0,45]` | — | `experiments/gauntlet_official_Gen4_v6/` |
  | **`HalfKP_v8` (`shogi_v8_halfkp.nnue`, `SHOGINN4`)** | **80.0%** (`+240.8 ± 61.5`) `Penta=[4,0,32,0,64]` | **75.2%** (`+193.2 ± 53.0`) `Penta=[4,0,41,1,54]` | **54.8%** (`+33.1 ± 41.6`, 200局) `Penta=[14,0,62,1,23]` | `experiments/gauntlet_official_HalfKP_v8/` |
  | **`HalfKP_v9` (`shogi_v9_halfkp.nnue`, `SHOGINN4`, 3.75M)** | **88.5%** (`+354.5 ± 77.7`) `Penta=[1,0,21,0,78]` | **78.0%** (`+219.9 ± 57.7`) `Penta=[4,0,36,0,60]` | **65.8%** (`+113.3 ± 36.5`, **400局**) `Penta=[24,2,85,2,87]` | `experiments/gauntlet_official_HalfKP_v9/`, `experiments/gauntlet_official_HalfKP_v9_vs_gen4/` |

  - 直接比較（`balanced_500.sfen` / 各200局・ログ保存済み）:
    - `HalfKP_v9` vs `HalfKP_v8`（Gen6 vs Gen5）: **55.0%** (`+34.9 ± 47.7`, `Penta=[19,1,50,1,29]`) — `experiments/match_official_HalfKP_v9_vs_v8/`
    - `UseSearchV2=true` vs `false`（Search v2 アブレーション）: **51.5%** (`+10.4 ± 46.5`, `Penta=[21,2,51,2,24]`) — `experiments/match_official_SearchV2_tuned_ablation/`

---

## 開発ロードマップ

- [x] **Phase 1:** コア盤面・128-bit Bitboard・合法手生成・ルール検証・`perft`
- [x] **Phase 2:** USI プロトコル・探索/評価 IF 分離・基本 AlphaBeta/Random・自動対局 & CUI 対局
- [x] **Phase 3:** 置換表・静止探索・PVS・Null Move・LMR・O(1) 差分 PST・SPRT・ベンチマーク・KIF/CSA 出力
- [x] **Phase 4:** 自己対局データ生成・AVX2 差分 NNUE 評価関数・C++/PyTorch トレーナー・MCTS (PUCT) 探索器

## ライセンス

[MIT License](LICENSE)
