"""Optional PyTorch GPU/CPU trainer for shogi_ai NNUE (exports SHOGINN1 binary format).

Requires `torch` (install inside project venv: `.venv/bin/pip install torch`).
For zero-dependency fast CPU training, use `shogi-lab train-nnue --backend cpp`.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Tuple

INPUT_DIM = 2344
H1 = 128
H2 = 32
QA = 256
OUTPUT_SCALE = 400.0
SIGMOID_K = 600.0

BOARD_MAT = {
    1: 100, 2: 350, 3: 400, 4: 550, 5: 850, 6: 1000, 7: 600, 8: 0,
    9: 600, 10: 600, 11: 600, 12: 600, 13: 1150, 14: 1300,
}
HAND_MAT = {1: 105, 2: 365, 3: 420, 4: 575, 5: 890, 6: 1050, 7: 630}

PIECE_TO_PT = {
    "P": 1, "L": 2, "N": 3, "S": 4, "B": 5, "R": 6, "G": 7, "K": 8,
    "+P": 9, "+L": 10, "+N": 11, "+S": 12, "+B": 13, "+R": 14,
}
HAND_OFFSET = {1: 0, 2: 18, 3: 22, 4: 26, 5: 30, 6: 32, 7: 34}
HAND_MAX = {1: 18, 2: 4, 3: 4, 4: 4, 5: 2, 6: 2, 7: 4}


def _sfen_to_feature_lists(sfen: str) -> Tuple[List[int], List[int], float]:
    """Extract (feats_us, feats_them, mat_cp) matching engine/src/eval/nnue.cpp exactly."""
    parts = sfen.split()
    board_str, turn_str, hand_str = parts[0], parts[1], parts[2]
    stm = 0 if turn_str == "b" else 1

    board_pieces: List[Tuple[int, int, int]] = []  # (color, pt, sq)
    ranks = board_str.split("/")
    for r, r_str in enumerate(ranks):
        f = 8  # FILE_9 = 8 down to FILE_1 = 0
        prom = False
        for ch in r_str:
            if ch == "+":
                prom = True
            elif ch.isdigit():
                f -= int(ch)
            else:
                color = 0 if ch.isupper() else 1
                key = ("+" if prom else "") + ch.upper()
                pt = PIECE_TO_PT[key]
                sq = f * 9 + r
                board_pieces.append((color, pt, sq))
                prom = False
                f -= 1

    hand_pieces: List[Tuple[int, int, int]] = []  # (color, pt, count)
    if hand_str != "-":
        cnt = 0
        for ch in hand_str:
            if ch.isdigit():
                cnt = cnt * 10 + int(ch)
            else:
                color = 0 if ch.isupper() else 1
                pt = PIECE_TO_PT[ch.upper()]
                hand_pieces.append((color, pt, max(1, cnt)))
                cnt = 0

    b_mat = sum(BOARD_MAT[pt] for c, pt, _ in board_pieces if c == 0) + sum(
        HAND_MAT[pt] * n for c, pt, n in hand_pieces if c == 0
    )
    w_mat = sum(BOARD_MAT[pt] for c, pt, _ in board_pieces if c == 1) + sum(
        HAND_MAT[pt] * n for c, pt, n in hand_pieces if c == 1
    )
    mat_cp = float(b_mat - w_mat) if stm == 0 else float(w_mat - b_mat)

    def extract(persp: int) -> List[int]:
        feats: List[int] = []
        for c, pt, sq in board_pieces:
            rel_c = 0 if c == persp else 1
            osq = sq if persp == 0 else (80 - sq)
            feats.append((rel_c * 14 + (pt - 1)) * 81 + osq)
        for c, pt, n in hand_pieces:
            rel_c = 0 if c == persp else 1
            for k in range(1, min(n, HAND_MAX[pt]) + 1):
                feats.append(2268 + rel_c * 38 + HAND_OFFSET[pt] + (k - 1))
        return feats

    return extract(stm), extract(1 - stm), mat_cp


def train_nnue_torch(
    data_path: Path,
    output_path: Path,
    *,
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 4e-3,
    weight_decay: float = 1e-4,
    result_lambda: float = 0.35,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed in .venv. Install with `.venv/bin/pip install torch` "
            "or run with `--backend cpp` for the built-in multi-threaded C++ trainer."
        ) from exc

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TrainNNUE-Torch] Device: {device}")

    samples = []
    for raw in data_path.read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith("#"):
            continue
        sfen, sc, res = raw.split("\t")
        f_us, f_th, mat_cp = _sfen_to_feature_lists(sfen)
        samples.append((f_us, f_th, mat_cp, float(sc), float(res)))

    n_total = len(samples)
    n_val = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val
    perm = torch.randperm(n_total).tolist()
    train_data = [samples[i] for i in perm[:n_train]]
    val_data = [samples[i] for i in perm[n_train:]]

    class ShogiNNUE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.EmbeddingBag(INPUT_DIM, H1, mode="sum")
            nn.init.normal_(self.ft.weight, std=0.08)
            self.ft_bias = nn.Parameter(torch.full((H1,), 0.1))
            self.l1 = nn.Linear(2 * H1, H2)
            self.l2 = nn.Linear(H2, 1)

        def forward(self, us_idx, us_off, th_idx, th_off):
            a_us = torch.clamp(self.ft(us_idx, us_off) + self.ft_bias, 0.0, 1.0)
            a_th = torch.clamp(self.ft(th_idx, th_off) + self.ft_bias, 0.0, 1.0)
            h1 = torch.cat([a_us, a_th], dim=1)
            h2 = torch.clamp(self.l1(h1), 0.0, 1.0)
            return self.l2(h2).squeeze(1)

    model = ShogiNNUE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def collate(batch):
        us_idx, us_off, th_idx, th_off, mats, scores, results = [], [], [], [], [], [], []
        for f_us, f_th, mat_cp, sc, res in batch:
            us_off.append(len(us_idx))
            us_idx.extend(f_us)
            th_off.append(len(th_idx))
            th_idx.extend(f_th)
            mats.append(mat_cp)
            scores.append(sc)
            results.append(res)
        return (
            torch.tensor(us_idx, dtype=torch.long, device=device),
            torch.tensor(us_off, dtype=torch.long, device=device),
            torch.tensor(th_idx, dtype=torch.long, device=device),
            torch.tensor(th_off, dtype=torch.long, device=device),
            torch.tensor(mats, dtype=torch.float32, device=device),
            torch.tensor(scores, dtype=torch.float32, device=device),
            torch.tensor(results, dtype=torch.float32, device=device),
        )

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_data)).tolist()
        tr_loss = 0.0
        for start in range(0, len(train_data), batch_size):
            batch = [train_data[i] for i in order[start : start + batch_size]]
            ui, uo, ti, to, mat, sc, res = collate(batch)
            pred_cp = mat + model(ui, uo, ti, to) * OUTPUT_SCALE
            pred = torch.sigmoid(pred_cp / SIGMOID_K)
            target = (1.0 - result_lambda) * torch.sigmoid(sc / SIGMOID_K) + result_lambda * res
            loss = torch.mean((pred - target) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(batch)
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(val_data), batch_size):
                batch = val_data[start : start + batch_size]
                ui, uo, ti, to, mat, sc, res = collate(batch)
                pred_cp = mat + model(ui, uo, ti, to) * OUTPUT_SCALE
                pred = torch.sigmoid(pred_cp / SIGMOID_K)
                target = (1.0 - result_lambda) * torch.sigmoid(sc / SIGMOID_K) + result_lambda * res
                val_loss += torch.sum((pred - target) ** 2).item()

        print(
            f"[Epoch {epoch:2d}/{epochs}] train_loss={tr_loss / len(train_data):.5f} "
            f"| val_loss={val_loss / len(val_data):.5f}",
            flush=True,
        )

    # Export SHOGINN1 binary weights compatible with C++ NnueEvaluator
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ft_w = torch.clamp(torch.round(model.ft.weight.detach().cpu() * QA), -32000, 32000).to(torch.int16)
    ft_b = torch.clamp(torch.round(model.ft_bias.detach().cpu() * QA), -32000, 32000).to(torch.int16)
    l1_w = model.l1.weight.detach().cpu().to(torch.float32)
    l1_b = model.l1.bias.detach().cpu().to(torch.float32)
    l2_w = model.l2.weight.detach().cpu().squeeze(0).to(torch.float32)
    l2_b = float(model.l2.bias.detach().cpu().item())

    with output_path.open("wb") as f:
        f.write(b"SHOGINN1")
        f.write(struct.pack("<IIII", 2, INPUT_DIM, H1, H2))
        f.write(ft_w.numpy().tobytes())
        f.write(ft_b.numpy().tobytes())
        f.write(l1_w.numpy().tobytes())
        f.write(l1_b.numpy().tobytes())
        f.write(l2_w.numpy().tobytes())
        f.write(struct.pack("<f", l2_b))

    print(f"[TrainNNUE-Torch] Saved quantized NNUE weights to {output_path}")
