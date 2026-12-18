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
  - `material`（駒得）、`pst`（O(1) 差分更新 PSQT + 玉囲い）、**`nnue`（HalfKP + 敵玉 Dual-Perspective Material-Residual NNUE `SHOGINN4`：`81玉位置 × 1,615 -> 256x2 -> 32 -> 32 -> 1`、Lazy Accumulator 遅延差分更新＋4行並列 `int8` AVX-VNNI `_mm256_dpbusd_epi32` 推論、旧 `SHOGINN3` 形式とも完全後方互換）**
- **疎結合な探索部 (`search/`):**
  - `alphabeta`（**Lazy SMP マルチスレッド探索**・ロックレス XOR 検証 4-way 64B 置換表・**ルート専用 `df-pn` 長手数詰みソルバ**・1手/3手詰み判定・高速王手生成 `generate_checks`・反復深化・Aspiration Windows・静止探索＋SEE・PVS・Null Move Pruning・RFP・Razoring・Futility・LMP・LMR・Killer・History — 全手法を USI `setoption` で個別 ON/OFF 可能）
  - `mcts`（PUCT Monte Carlo Tree Search — 24B ブロック型アリーナで ~100万 sims/sec・厳密な `movetime` 制御、任意の `IEvaluator` を Value 関数として利用可能）
  - `random`（ベースライン＆プロトコル検証用）
- **自己対局データ生成 & NNUE 学習 (`learn/`):**
  - `selfplay`: マルチスレッド C++ 自己対局による高速教師データ生成（序盤ランダム手数ゆらぎ＋静穏局面フィルタ＋探索評価値＋勝敗 `.tsv` 出力）
  - `train-nnue`: 3階層仮想ファクタライザ（`W_global + W_region + W_hkp`）付きマルチスレッド C++ 疎 AdamW トレーナー（188万〜351万局面・3,350万パラメータを約8〜20秒/エポックで高速学習）による量子化融合 `.nnue`（`SHOGINN4` 形式・64MB）書き出し
- **USI プロトコル & 審判モード (`usi/`, `main.cpp`):**
  - 非同期探索スレッドによる `stop` 即応、PV / 詰み距離 / `hashfull` 出力、および **USI `go mate <time|infinite>` 詰将棋探索** 対応
  - `arbiter` サブコマンドにより、Python 対局基盤へ C++ コア直結の正確なルール判定を提供

### Python 研究・対局基盤 (`tools/shogi_lab/`)
- **プロジェクト専用 `.venv` で完結**（標準ライブラリのみで全基本機能が動作、PyTorch は任意追加で GPU 学習に対応）
- **並列自動対局 (`match`):** 先後入替ペア開始局面集、Elo / 95% 信頼区間、**GSPRT 早期終了**、Git コミットハッシュ付きログ（JSON / SFEN / UTF-8 KIF）の自動保存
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
│   └── tests/                  # GoogleTest 単体テスト (38テスト全合格)
├── tools/shogi_lab/            # Python USI / 自動対局 / SPRT / ベンチ / KIF / CUI / PyTorch NNUE
├── data/
│   ├── openings/               # 検証済み12戦型バランス開始局面集 (basic_openings.sfen)
│   ├── suites/                 # ベンチマーク・戦術テスト集 (bench_positions.json)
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
| `Hash` | spin | `64` | 置換表サイズ (MB, 1–4096) |
| `Threads` | spin | `1` | Lazy SMP 探索スレッド数 (1–32、対局時は 8〜16 推奨) |
| `UseTT` / `UseQuiescence` / `UsePVS` / `UseNullMove` / `UseLMR` / `UseSEE` / `UseMate1Ply` / `UseMate3Ply` / `UseMateSolver` / `UseFutility` | check | `true` (`UseMate3Ply` は `false`) | 各探索・詰み判定手法の個別 ON/OFF（アブレーション実験用） |
| `MateSolverNodes` | spin | `15000` | ルート `df-pn` 詰みソルバの1手あたり最大ノード数 (0–500000) |

### CUI で人間 vs AI 対局

```bash
.venv/bin/python -m shogi_lab play --side b --movetime 1000
```

### 自己対局データ生成 → NNUE 学習 → 自動対局評価

```bash
# 1. 20スレッド C++ 自己対局で教師データ生成（10,000局 ≒ 約53.6万局面を約2.3分で生成）
.venv/bin/python -m shogi_lab selfplay \
  --games 10000 --threads 20 --nodes 5000 --evaluator pst \
  --out experiments/selfplay_10k.tsv

# 2. King-Bucketed 量子化 NNUE の学習と SHOGINN3 書き出し（GPU 利用時は --backend torch）
.venv/bin/python -m shogi_lab train-nnue \
  --backend cpp --data experiments/selfplay_10k.tsv \
  --out data/weights/shogi_v3_kb.nnue --epochs 2 --threads 8 --lr 0.001 --wd 0.05 --lambda 0.0

# 3. 学習済み NNUE vs PST の同一実時間ペア開始局面 SPRT 対局
.venv/bin/python -m shogi_lab match \
  --name-a NNUE_v3_KB --opt-a Evaluator=nnue --opt-a EvalFile=data/weights/shogi_v3_kb.nnue \
  --name-b PST --opt-b Evaluator=pst \
  --openings data/openings/basic_openings.sfen \
  --games 48 --movetime 100 --concurrency 12 --sprt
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
  - `AlphaBeta`（1T）+ `int8` AVX-VNNI **HalfKP NNUE (`shogi_v8_halfkp.nnue`, `SHOGINN4`)**: **約 2.04M NPS（終盤 2.49M NPS）** / 平均到達深さ **8.90** / 戦術・詰み **4/4 (100%)**
  - `AlphaBeta`（**8T Lazy SMP**）+ **HalfKP NNUE (`shogi_v8_halfkp.nnue`)**: **約 11.28M NPS（最大 13.37M NPS）** / 平均到達深さ **9.50** / 戦術・詰み **4/4 (100%)**
  - `AlphaBeta`（1T / 8T / 16T）+ 旧 `SHOGINN3` (`shogi_v6_gen4.nnue`): **3.02M / 16.95M / 21.84M NPS**
  - `MCTS (PUCT)` + `O(1) 差分 PST`: **約 100万 sims/sec**（`movetime 1500` → `1495 ms` 厳守）
  - **`df-pn` 詰みソルバ (`go mate`):** 7手詰みを **< 1ms（792ノード）**、13手詰み（二枚飛車追い詰め）を **9ms（9,406ノード / 約 1.04M NPS）** で完全証明
- **強さ検証（12戦型ペア開始局面）:**
  - `Phase 3 Full` vs `Phase 2 素の AlphaBeta`（80ms/手）: **+19 -0 =0（100%、SPRT `H1_ACCEPTED`）**
  - `探索強化パック (SEE + 1手詰み + RFP/Futility/LMP)` ON vs OFF（100ms/手・48局）: **+34 -12 =2（72.9%、+172.0 ± 114.0 Elo）**
  - `NNUE 第1世代 (shogi_v3_kb.nnue, 53万局面)` vs `PST`（100ms/手・48局）: **+29 -19 =0（60.4%、+73.5 Elo）**
  - `NNUE 第2世代 (shogi_v4_gen2.nnue, 126万局面)` vs `NNUE 第1世代`（100ms/手・48局）: **+39 -7 =2（83.3%、+279.6 ± 144.0 Elo、SPRT `H1_ACCEPTED`）**
  - `NNUE 第2世代 (shogi_v4_gen2.nnue)` vs `PST`（100ms/手・24局）: **+17 -7 =0（70.8%、+154.1 Elo）**
  - `NNUE 第3世代 (shogi_v5_gen3.nnue, +1.5万局@7kノード)` vs `NNUE 第2世代`（100ms/手）: **+16 -4 =1（78.6%、+225.7 Elo、開幕10連勝で SPRT `LLR=+2.99` 到達）**
  - `NNUE 第4世代 (shogi_v6_gen4.nnue, SHOGINN3)` vs `NNUE 第3世代`（100ms/手・96局）: **+61 -33 =2（64.6%、+104.4 ± 73.2 Elo）**
  - **`HalfKP NNUE 第5世代 (shogi_v8_halfkp.nnue, SHOGINN4, +1.5万局@8k / 351万局面)` vs `SHOGINN3 第4世代`（100ms/手・96局）: +56 -39 =1（58.9%、+62.2 Elo / Gen5計192局で +111 -78 =3, +60.4 ± 49.5 Elo）**
  - `NNUE 第4世代 (shogi_v6_gen4.nnue)` vs `PST`（100ms/手・24局）: **+22 -2 =0（91.7%、+416.6 Elo）**
  - **`Lazy SMP 8スレッド` vs `1スレッド`（100ms/手）: +9 -0 =0（100%、SPRT `LLR=+4.64 → H1_ACCEPTED`）**

---

## 開発ロードマップ

- [x] **Phase 1:** コア盤面・128-bit Bitboard・合法手生成・ルール検証・`perft`
- [x] **Phase 2:** USI プロトコル・探索/評価 IF 分離・基本 AlphaBeta/Random・自動対局 & CUI 対局
- [x] **Phase 3:** 置換表・静止探索・PVS・Null Move・LMR・O(1) 差分 PST・SPRT・ベンチマーク・KIF/CSA 出力
- [x] **Phase 4:** 自己対局データ生成・AVX2 差分 NNUE 評価関数・C++/PyTorch トレーナー・MCTS (PUCT) 探索器
