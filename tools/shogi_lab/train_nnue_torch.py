"""Optional PyTorch GPU/CPU trainer for King-Bucketed SHOGINN3 NNUE.

Uses the Virtual Factorizer (W_global + W_bucket) during training and fuses them
into pure-integer int16/int8 SHOGINN3 weights on export for AVX2/AVX-VNNI inference.
Requires `torch` (install inside project venv: `.venv/bin/pip install torch`).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Tuple

BASE_DIM = 2344
NUM_BUCKETS = 9
INPUT_DIM = NUM_BUCKETS * BASE_DIM  # 21096
H1 = 128
H2 = 32
QA = 127
QB = 64
QC = 64
OUTPUT_SCALE = 400.0
SIGMOID_K = 600.0

PIECE_TO_PT = {
    "P": 1, "L": 2, "N": 3, "S": 4, "B": 5, "R": 6, "G": 7, "K": 8,
    "+P": 9, "+L": 10, "+N": 11, "+S": 12, "+B": 13, "+R": 14,
}
HAND_OFFSET = {1: 0, 2: 18, 3: 22, 4: 26, 5: 30, 6: 32, 7: 34}
HAND_MAX = {1: 18, 2: 4, 3: 4, 4: 4, 5: 2, 6: 2, 7: 4}
BOARD_MAT = {
    1: 100, 2: 350, 3: 400, 4: 550, 5: 850, 6: 1000, 7: 600, 8: 0,
    9: 600, 10: 600, 11: 600, 12: 600, 13: 1150, 14: 1300,
}
HAND_MAT = {1: 105, 2: 365, 3: 420, 4: 575, 5: 890, 6: 1050, 7: 630}


def _king_bucket(persp: int, ksq: int) -> int:
    if ksq < 0:
        return 7
    osq = ksq if persp == 0 else (80 - ksq)
    bf = (osq // 9) // 3
    br = (osq % 9) // 3
    return br * 3 + bf


def _sfen_to_sample(sfen: str) -> Tuple[List[int], List[int], int, int, float]:
    """Extract (base_us, base_them, bucket_us, bucket_them, mat_cp) matching nnue.cpp."""
    parts = sfen.split()
    board_str, turn_str, hand_str = parts[0], parts[1], parts[2]
    stm = 0 if turn_str == "b" else 1

    board_pieces: List[Tuple[int, int, int]] = []
    kings = [-1, -1]
    for r, r_str in enumerate(board_str.split("/")):
        f = 8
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
                if pt == 8:
                    kings[color] = sq
                prom = False
                f -= 1

    hand_pieces: List[Tuple[int, int, int]] = []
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

    def extract_base(persp: int) -> List[int]:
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

    b_us = _king_bucket(stm, kings[stm])
    b_th = _king_bucket(1 - stm, kings[1 - stm])
    return extract_base(stm), extract_base(1 - stm), b_us, b_th, mat_cp


def train_nnue_torch(
    data_path: Path,
    output_path: Path,
    *,
    epochs: int = 8,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    result_lambda: float = 0.0,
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
    print(f"[TrainNNUE-v3-Torch] Device: {device}")

    samples = []
    for raw in data_path.read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith("#"):
            continue
        sfen, sc, res = raw.split("\t")
        bu, bt, kbu, kbt, mat_cp = _sfen_to_sample(sfen)
        samples.append((bu, bt, kbu, kbt, mat_cp, float(sc), float(res)))

    n_total = len(samples)
    n_val = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val
    train_data = samples[:n_train]
    val_data = samples[n_train:]

    class ShogiKingBucketNNUE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft_global = nn.EmbeddingBag(BASE_DIM, H1, mode="sum")
            self.ft_bucket = nn.EmbeddingBag(INPUT_DIM, H1, mode="sum")
            nn.init.normal_(self.ft_global.weight, std=0.04)
            nn.init.zeros_(self.ft_bucket.weight)
            self.ft_bias = nn.Parameter(torch.full((H1,), 0.05))
            self.l1 = nn.Linear(2 * H1, H2)
            self.l2 = nn.Linear(H2, 1)

        def forward(self, gu_i, gu_o, bu_i, bu_o, gt_i, gt_o, bt_i, bt_o):
            a_us = torch.clamp(self.ft_global(gu_i, gu_o) + self.ft_bucket(bu_i, bu_o) + self.ft_bias, 0.0, 1.0)
            a_th = torch.clamp(self.ft_global(gt_i, gt_o) + self.ft_bucket(bt_i, bt_o) + self.ft_bias, 0.0, 1.0)
            h1 = torch.cat([a_us, a_th], dim=1)
            h2 = torch.clamp(self.l1(h1), 0.0, 1.0)
            return self.l2(h2).squeeze(1)

    model = ShogiKingBucketNNUE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def collate(batch):
        gu_i, gu_o, bu_i, bu_o, gt_i, gt_o, bt_i, bt_o = [], [], [], [], [], [], [], []
        mats, scores, results = [], [], []
        for bu, bt, kbu, kbt, mat_cp, sc, res in batch:
            gu_o.append(len(gu_i))
            bu_o.append(len(bu_i))
            gu_i.extend(bu)
            bu_i.extend(kbu * BASE_DIM + f for f in bu)
            gt_o.append(len(gt_i))
            bt_o.append(len(bt_i))
            gt_i.extend(bt)
            bt_i.extend(kbt * BASE_DIM + f for f in bt)
            mats.append(mat_cp)
            scores.append(sc)
            results.append(res)
        mk = lambda x: torch.tensor(x, dtype=torch.long, device=device)
        mkf = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
        return (mk(gu_i), mk(gu_o), mk(bu_i), mk(bu_o), mk(gt_i), mk(gt_o), mk(bt_i), mk(bt_o),
                mkf(mats), mkf(scores), mkf(results))

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_data)).tolist()
        tr_loss = 0.0
        for start in range(0, len(train_data), batch_size):
            batch = [train_data[i] for i in order[start : start + batch_size]]
            *x, mat, sc, res = collate(batch)
            pred_cp = mat + model(*x) * OUTPUT_SCALE
            pred = torch.sigmoid(pred_cp / SIGMOID_K)
            target = (1.0 - result_lambda) * torch.sigmoid(sc / SIGMOID_K) + result_lambda * res
            loss = torch.mean((pred - target) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                model.l1.weight.clamp_(-1.98, 1.98)
            tr_loss += loss.item() * len(batch)
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(val_data), batch_size):
                batch = val_data[start : start + batch_size]
                *x, mat, sc, res = collate(batch)
                pred_cp = mat + model(*x) * OUTPUT_SCALE
                pred = torch.sigmoid(pred_cp / SIGMOID_K)
                target = (1.0 - result_lambda) * torch.sigmoid(sc / SIGMOID_K) + result_lambda * res
                val_loss += torch.sum((pred - target) ** 2).item()

        print(
            f"[Epoch {epoch:2d}/{epochs}] train_loss={tr_loss / len(train_data):.5f} "
            f"| val_loss={val_loss / len(val_data):.5f}",
            flush=True,
        )

    # Fuse factorizer (ft_global + ft_bucket) and quantize to pure-integer SHOGINN3
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wg = model.ft_global.weight.detach().cpu()
    wb = model.ft_bucket.weight.detach().cpu().view(NUM_BUCKETS, BASE_DIM, H1)
    fused_ft = (wb + wg.unsqueeze(0)).view(INPUT_DIM, H1)

    ft_w = torch.clamp(torch.round(fused_ft * QA), -32000, 32000).to(torch.int16)
    ft_b = torch.clamp(torch.round(model.ft_bias.detach().cpu() * QA), -32000, 32000).to(torch.int16)
    l1_w = torch.clamp(torch.round(model.l1.weight.detach().cpu() * QB), -127, 127).to(torch.int8)
    l1_b = torch.round(model.l1.bias.detach().cpu() * QA * QB).to(torch.int32)
    l2_w = torch.clamp(torch.round(model.l2.weight.detach().cpu().squeeze(0) * QC), -32000, 32000).to(torch.int16)
    l2_b = int(round(float(model.l2.bias.detach().cpu().item()) * QA * QC))

    with output_path.open("wb") as f:
        f.write(b"SHOGINN3")
        f.write(struct.pack("<IIIII", 3, NUM_BUCKETS, BASE_DIM, H1, H2))
        f.write(ft_w.numpy().tobytes())
        f.write(ft_b.numpy().tobytes())
        f.write(l1_w.numpy().tobytes())
        f.write(l1_b.numpy().tobytes())
        f.write(l2_w.numpy().tobytes())
        f.write(struct.pack("<i", l2_b))

    print(f"[TrainNNUE-v3-Torch] Saved fused SHOGINN3 weights to {output_path}")
