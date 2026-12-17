# shogi_ai

**将棋AIの研究と対戦**を目的とした、**C++20 エンジン本体 ＋ Python 実験・対局基盤** のハイブリッド構成プロジェクトです。

- **研究:** 探索アルゴリズム・評価関数・各種枝刈り手法を USI オプションで差し替え、並列自動対局（SPRT / Elo）・ベンチマーク（NPS / 到達深さ / 戦術正答率）で定量検証できます。
- **対戦:** 標準 **USI プロトコル** に対応しており、ShogiHome・ShogiGUI・将棋所などの外部 GUI で人間と対局できるほか、ターミナル上の CUI 対局や他エンジンとの自動連続対局が可能です。

---

## 主な機能

### C++20 エンジン本体 (`engine/`)
- **高速・正確な盤面 & 合法手生成 (`core/`):**
  - 128-bit Bitboard（筋優先レイアウト）＋ BMI2 `_pext_u64`（非対応 CPU 向けフォールバック付き）による高速利き生成
  - `StateInfo` スタックによるアロケーションゼロの `do_move` / `undo_move`、Zobrist Hash、SFEN 入出力
  - 二歩・打ち歩詰め（ピン考慮）・両王手・ピン・王手放置・行き所のない駒・千日手＆連続王手の千日手を厳密処理
  - 平手 `perft(1..6)` 完全一致および独立ブルートフォース検証済み
- **疎結合な探索部・評価部 (`search/`, `eval/`):**
  - `IEvaluator`: `material`（駒得）、`pst`（O(1) 差分更新 PSQT + 玉囲い）。将来の NNUE 向けに `on_do_move` / `on_undo_move` フックを装備
  - `ISearcher`: `random`、`alphabeta`（反復深化・Aspiration Windows・置換表・静止探索・PVS・Null Move Pruning・LMR・Killer・History）
  - 各手法は USI `setoption` で個別に ON/OFF でき、1バイナリでアブレーション比較が可能
- **USI プロトコル & 審判モード (`usi/`, `main.cpp`):**
  - 非同期探索スレッドによる `stop` 即応、PV / 詰み距離 / `hashfull` 出力
  - `arbiter` サブコマンドにより、Python 対局基盤へ C++ コア直結の正確なルール判定を提供

### Python 研究・対局基盤 (`tools/shogi_lab/`)
- **プロジェクト専用 `.venv` で完結**（標準ライブラリのみで動作、外部環境を汚染しません）
- **並列自動対局 (`match`):** 先後入替ペア開始局面集、Elo / 95% 信頼区間、**GSPRT 早期終了**、Git コミットハッシュ付きログ（JSON / SFEN / UTF-8 KIF）の自動保存
- **ベンチマーク (`bench`):** 序盤・中盤・終盤・詰み/戦術局面での NPS・平均深さ・seldepth・正答率計測および過去結果との差分比較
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
│   │   ├── eval/               # evaluator (IF), material, pst
│   │   ├── search/             # searcher (IF), tt, random_searcher, alphabeta_searcher
│   │   └── usi/                # usi_engine
│   ├── src/                    # 各モジュール実装・main.cpp
│   └── tests/                  # GoogleTest 単体テスト (perft / ルール / 探索 / USI)
├── tools/shogi_lab/            # Python USI クライアント・自動対局・統計・ベンチマーク・KIF/CSA・CUI
├── data/
│   ├── openings/               # 検証済みバランス開始局面集 (basic_openings.sfen)
│   ├── suites/                 # ベンチマーク・戦術テスト集 (bench_positions.json)
│   └── weights/                # 学習済み重み配置先（git 管理外）
└── experiments/                # 自動対局ログ・棋譜・ベンチマーク結果（git 管理外）
```

---

## セットアップ

### 必要環境
- C++20 対応コンパイラ（`g++` / `clang++`）および `CMake >= 3.20`
- GoogleTest（テストビルド時：`libgtest-dev`）
- Python 3.11+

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
| `Searcher` | combo | `alphabeta` | 探索器 (`alphabeta` / `random`) |
| `Evaluator` | combo | `pst` | 評価関数 (`pst` / `material`) |
| `Hash` | spin | `64` | 置換表サイズ (MB, 1–4096) |
| `UseTT` / `UseQuiescence` / `UsePVS` / `UseNullMove` / `UseLMR` | check | `true` | 各探索手法の個別 ON/OFF（アブレーション実験用） |

### CUI で人間 vs AI 対局

```bash
.venv/bin/python -m shogi_lab play --side b --movetime 1000
```

### AI 同士の並列自動対局（ペア開始局面・SPRT・KIF 出力付き）

```bash
.venv/bin/python -m shogi_lab match \
  --name-a Full --opt-a UseLMR=true \
  --name-b NoLMR --opt-b UseLMR=false \
  --openings data/openings/basic_openings.sfen \
  --games 40 --movetime 100 --concurrency 12 --sprt
```

対局結果（`summary.json`、`games.jsonl`、`games.sfen`、`kif/*.kif`）は `experiments/` 以下に自動保存されます。

### ベンチマーク（NPS・深さ・戦術正答率）

```bash
# 計測と保存
.venv/bin/python -m shogi_lab bench --movetime 250 --out experiments/bench_base.json

# 改良後の差分比較
.venv/bin/python -m shogi_lab bench --movetime 250 --compare experiments/bench_base.json
```

### `perft` / 局面表示 CLI

```bash
./build/shogi_engine perft 5
./build/shogi_engine divide 3
./build/shogi_engine show
```

---

## 計測ベースライン（Intel Core i7-14650HX / Release）

- **合法手生成 (`perft` / シングルスレッド):**
  - `perft(5)` = `19,861,490` nodes（約 0.13秒 / **約 1.57 億 NPS**）
  - `perft(6)` = `547,581,517` nodes（約 3.59秒 / **約 1.52 億 NPS**）
- **探索ベンチマーク（`AlphaBeta` + `O(1) 差分 PST` / 250ms・シングルスレッド）:**
  - 総合 **約 7.25M NPS** / 平均到達深さ **8.20**（seldepth **17.90**） / 戦術・詰み **4/4 (100%)**
- **強さ検証（12戦型ペア開始局面・80ms/手・12並列）:**
  - `Phase 3 Full` vs `Phase 2 素の AlphaBeta`: **+19 -0 =0（100%、SPRT `H1_ACCEPTED`）**

---

## 開発ロードマップ

- [x] **Phase 1:** コア盤面・128-bit Bitboard・合法手生成・ルール検証・`perft`
- [x] **Phase 2:** USI プロトコル・探索/評価 IF 分離・基本 AlphaBeta/Random・自動対局 & CUI 対局
- [x] **Phase 3:** 置換表・静止探索・PVS・Null Move・LMR・O(1) 差分 PST・SPRT・ベンチマーク・KIF/CSA 出力
- [ ] **Phase 4:** 自己対局データ生成・NNUE 学習＆SIMD 差分推論・高度探索（MCTS 等）への拡張
