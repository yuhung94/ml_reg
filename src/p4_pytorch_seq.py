"""P4 Symmetrized Multi-Target Dilated 1D-CNN + Bi-GRU Sequence Model (PyTorch CPU)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from baseline import TARGETS, WEIGHTS
    from p3_kalman_symmetry_pseudo import DEFAULT_SCRATCH_ROOT, _mae, compute_audit_b_detailed
    from p4_features import P4Context, build_pytorch_sequence_inputs, load_p4_context
    import es_policy
except ImportError:
    from src.baseline import TARGETS, WEIGHTS
    from src.p3_kalman_symmetry_pseudo import DEFAULT_SCRATCH_ROOT, _mae, compute_audit_b_detailed
    from src.p4_features import P4Context, build_pytorch_sequence_inputs, load_p4_context
    from src import es_policy


class SeqWindowDataset(Dataset):
    """Windowed sequence dataset supporting variable trailing lengths padded to W."""

    def __init__(
        self,
        cont: np.ndarray,
        cats: np.ndarray,
        anchors: np.ndarray,
        y: np.ndarray,
        sup_mask: np.ndarray,
        windows: list[tuple[int, int]],
        win_len: int,
    ) -> None:
        self.cont = cont
        self.cats = cats
        self.anchors = anchors
        self.y = y
        self.sup_mask = sup_mask
        self.windows = windows
        self.win_len = win_len
        self.n_cont = cont.shape[1]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, item: int):
        s, e = self.windows[item]
        length = e - s
        if length == self.win_len:
            return (
                torch.from_numpy(self.cont[s:e]),
                torch.from_numpy(self.cats[s:e]),
                torch.from_numpy(self.anchors[s:e]),
                torch.from_numpy(self.y[s:e]),
                torch.from_numpy(self.sup_mask[s:e]),
                s,
                e,
            )
        xc = np.zeros((self.win_len, self.n_cont), dtype=np.float32)
        xk = np.zeros((self.win_len, 2), dtype=np.int64)
        xa = np.zeros((self.win_len, 4), dtype=np.float32)
        yy = np.zeros((self.win_len, 4), dtype=np.float32)
        mm = np.zeros((self.win_len, 4), dtype=np.float32)
        xc[:length] = self.cont[s:e]
        xk[:length] = self.cats[s:e]
        xa[:length] = self.anchors[s:e]
        yy[:length] = self.y[s:e]
        mm[:length] = self.sup_mask[s:e]
        return (
            torch.from_numpy(xc),
            torch.from_numpy(xk),
            torch.from_numpy(xa),
            torch.from_numpy(yy),
            torch.from_numpy(mm),
            s,
            e,
        )


class DilatedResBlock(nn.Module):
    """Symmetric non-causal dilated 1D-CNN residual block."""

    def __init__(self, hidden: int, dilation: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, H)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(self.norm(h)))
        return x + h


class HVACSeqNet(nn.Module):
    """Joint 4-target Dilated 1D-CNN + Bi-GRU with physical midpoint & fan-physics anchors."""

    def __init__(self, n_cont: int, hidden: int = 96, dropout: float = 0.1) -> None:
        super().__init__()
        self.emb_sched = nn.Embedding(6, 8)
        self.emb_reg = nn.Embedding(8, 8)
        self.in_proj = nn.Sequential(
            nn.Linear(n_cont + 16, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.cnn = nn.Sequential(
            DilatedResBlock(hidden, dilation=1, dropout=dropout),
            DilatedResBlock(hidden, dilation=2, dropout=dropout),
            DilatedResBlock(hidden, dilation=4, dropout=dropout),
            DilatedResBlock(hidden, dilation=8, dropout=dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 4)

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        e_s = self.emb_sched(x_cat[..., 0])
        e_r = self.emb_reg(x_cat[..., 1])
        h = self.in_proj(torch.cat([x_cont, e_s, e_r], dim=-1))
        h = self.cnn(h)
        h_g, _ = self.gru(h)
        raw = self.head(self.out_norm(h + h_g))

        p_in = anchors[..., 0] + raw[..., 0]
        p_cool = anchors[..., 1] + raw[..., 1]
        p_heat = anchors[..., 2] + raw[..., 2]
        p_fan = anchors[..., 3] + raw[..., 3]
        return torch.stack([p_in, p_cool, p_heat, p_fan], dim=-1)


def _slice_windows(segments: list[np.ndarray], active_mask: np.ndarray, win_len: int, stride: int) -> list[tuple[int, int]]:
    """Generate sliding windows over segments having at least one True entry in active_mask."""
    windows: list[tuple[int, int]] = []
    for seg in segments:
        s0, e0 = int(seg[0]), int(seg[-1]) + 1
        seg_len = e0 - s0
        if seg_len <= win_len:
            if active_mask[s0:e0].any():
                windows.append((s0, e0))
            continue
        starts = list(range(s0, e0 - win_len + 1, stride))
        if starts[-1] != e0 - win_len:
            starts.append(e0 - win_len)
        for st in starts:
            en = st + win_len
            if active_mask[st:en].any():
                windows.append((st, en))
    return windows


def _window_weights(win_len: int) -> np.ndarray:
    """Smooth raised-cosine stitching weights with positive floor at boundaries."""
    if win_len <= 2:
        return np.ones(win_len, dtype=np.float64)
    u = np.linspace(0.0, math.pi, win_len, dtype=np.float64)
    return 0.15 + 0.85 * np.sin(u)


@torch.no_grad()
def _predict_windows(
    model: nn.Module,
    loader: DataLoader,
    n_total: int,
    win_len: int,
) -> np.ndarray:
    """Run inference over windowed DataLoader and stitch overlaps smoothly in float64."""
    model.eval()
    acc = np.zeros((n_total, 4), dtype=np.float64)
    wsum = np.zeros(n_total, dtype=np.float64)
    base_w = _window_weights(win_len)

    for xc, xk, xa, _, _, ss, ee in loader:
        preds = model(xc, xk, xa).cpu().numpy().astype(np.float64)
        for b in range(len(ss)):
            s, e = int(ss[b]), int(ee[b])
            ln = e - s
            w = base_w if ln == win_len else _window_weights(ln)
            acc[s:e] += preds[b, :ln] * w[:, None]
            wsum[s:e] += w

    valid = wsum > 0.0
    out = np.full((n_total, 4), np.nan, dtype=np.float64)
    out[valid] = acc[valid] / wsum[valid, None]
    out[:, 0] = np.clip(out[:, 0], 50.0, 95.0)
    out[:, 1] = np.maximum(out[:, 1], 0.0)
    out[:, 2] = np.maximum(out[:, 2], 0.0)
    out[:, 3] = np.clip(out[:, 3], 0.0, 30.0)
    return out


def _masked_wmae_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weights_t: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - target) * mask
    loss = pred.new_tensor(0.0)
    for ti in range(4):
        denom = mask[..., ti].sum()
        if denom > 0:
            loss = loss + weights_t[ti] * (diff[..., ti].sum() / denom)
    return loss


def _train_one_fold(
    seq_view: dict,
    fit_orig_idx: np.ndarray,
    val_orig_idx: np.ndarray,
    te_orig_mask: np.ndarray | None,
    n_orig_total: int,
    epochs: int,
    batch_size: int,
    hidden: int,
    win_len: int,
    stride: int,
    lr: float,
    seed: int,
    smoke: bool,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Train one CV fold of HVACSeqNet using strictly fold-fit feature normalization."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    order = seq_view["order"]
    n_seq = len(order)
    cont_raw = seq_view["cont"]
    cats = seq_view["cats"]
    anchors = seq_view["anchors"]
    y_seq = seq_view["y"]
    segments = seq_view["segments"]

    fit_orig_flag = np.zeros(n_orig_total, dtype=bool)
    fit_orig_flag[fit_orig_idx] = True
    val_orig_flag = np.zeros(n_orig_total, dtype=bool)
    val_orig_flag[val_orig_idx] = True

    fit_seq = fit_orig_flag[order]
    val_seq = val_orig_flag[order]

    # Strictly fit-fold feature normalization (zero val/test statistics!)
    fit_rows = cont_raw[fit_seq]
    mean = fit_rows.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(fit_rows.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    cont_norm = ((cont_raw - mean) / std).astype(np.float32)

    y_clean = np.nan_to_num(y_seq, nan=0.0).astype(np.float32)
    sup_mask = (np.isfinite(y_seq) & fit_seq[:, None]).astype(np.float32)

    # Zero-leakage training windows: keep ONLY fit_seq contiguous stretches so neither val_seq nor test exogenous enter training
    fit_segments: list[np.ndarray] = []
    for seg in segments:
        s0, e0 = int(seg[0]), int(seg[-1]) + 1
        sub_mask = fit_seq[s0:e0]
        if sub_mask.all():
            fit_segments.append(seg)
        elif sub_mask.any():
            padded = np.concatenate([[False], sub_mask, [False]])
            starts = np.where(padded[1:] & ~padded[:-1])[0] + s0
            ends = np.where(~padded[1:] & padded[:-1])[0] + s0
            for a, b in zip(starts, ends):
                fit_segments.append(np.arange(a, b, dtype=np.int64))

    tr_windows = _slice_windows(fit_segments, fit_seq, win_len, stride)
    val_windows = _slice_windows(segments, val_seq, win_len, stride)
    if smoke:
        tr_windows = tr_windows[: min(240, len(tr_windows))]
        val_windows = val_windows[: min(160, len(val_windows))]
        epochs = min(epochs, 2)

    eval_mask = val_seq.copy()
    if te_orig_mask is not None:
        eval_mask = eval_mask | te_orig_mask[order]
    eval_windows = _slice_windows(segments, eval_mask, win_len, stride)
    if smoke and len(eval_windows) > 320:
        # Keep val + some test windows in smoke test
        te_only = _slice_windows(segments, te_orig_mask[order] if te_orig_mask is not None else val_seq, win_len, stride)
        eval_windows = sorted(set(val_windows + te_only[:160]))

    tr_ds = SeqWindowDataset(cont_norm, cats, anchors, y_clean, sup_mask, tr_windows, win_len)
    val_ds = SeqWindowDataset(cont_norm, cats, anchors, y_clean, sup_mask, val_windows, win_len)
    eval_ds = SeqWindowDataset(cont_norm, cats, anchors, y_clean, sup_mask, eval_windows, win_len)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size * 2, shuffle=False)

    model = HVACSeqNet(cont_norm.shape[1], hidden=hidden, dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-4)
    weights_t = torch.tensor(WEIGHTS, dtype=torch.float32)

    best_wmae = 1e9
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    best_per_t = {}

    y_val_true = y_seq[val_seq]
    # Note: align predictions mapped back to val_seq positions
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for xc, xk, xa, yy, mm, _, _ in tr_loader:
            opt.zero_grad()
            pred = model(xc, xk, xa)
            loss = _masked_wmae_loss(pred, yy, mm, weights_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1
        sched.step()

        seq_preds = _predict_windows(model, val_loader, n_seq, win_len)
        pv = seq_preds[val_seq]
        t_maes = {t: _mae(y_val_true[:, ti], pv[:, ti]) for ti, t in enumerate(TARGETS)}
        wmae = sum(t_maes[t] * float(WEIGHTS[ti]) for ti, t in enumerate(TARGETS))
        # ES_MODE=inner: no epoch selection on the scored fold; keep the final (cosine-annealed) epoch.
        take = (ep == epochs) if es_policy.mode() == "inner" else (wmae < best_wmae)
        if take:
            best_wmae = wmae
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            best_per_t = {k: round(v, 5) for k, v in t_maes.items()}
        print(
            f"    ep {ep:02d}/{epochs:02d} | tr_loss={tr_loss_sum/max(n_batches,1):.4f} | val_wmae={wmae:.5f} "
            f"(in={t_maes['indoor_temperature']:.4f} c={t_maes['cooling_energy']:.4f} "
            f"h={t_maes['heating_energy']:.4f} f={t_maes['fan_energy']:.4f}) [{time.time()-ep_t0:.1f}s]",
            flush=True,
        )

    model.load_state_dict(best_state)
    seq_eval_preds = _predict_windows(model, eval_loader, n_seq, win_len)
    orig_preds = np.full((n_orig_total, 4), np.nan, dtype=np.float64)
    orig_preds[order] = seq_eval_preds
    val_out = orig_preds[val_orig_idx]
    te_out = orig_preds[te_orig_mask] if te_orig_mask is not None else None
    info = {
        "best_epoch": best_ep,
        "best_val_wmae": round(best_wmae, 5),
        "best_per_target": best_per_t,
        "n_tr_windows": len(tr_windows),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return val_out, te_out, info


def run_pytorch_seq(args: argparse.Namespace) -> None:
    """Train joint symmetric Dilated 1D-CNN + Bi-GRU across VA, VA_SM, and VC."""
    t0 = time.time()
    torch.set_num_threads(args.n_jobs)
    ctx = load_p4_context(args.work_root)
    seq_in = build_pytorch_sequence_inputs(ctx)

    n_tr, n_te = len(ctx.train), len(ctx.test)
    n_comb = n_tr + n_te
    te_mask_comb = np.zeros(n_comb, dtype=bool)
    te_mask_comb[n_tr:] = True
    va_idx, vc_idx = ctx.va_idx, ctx.vc_idx
    va_pos_map = {int(o): i for i, o in enumerate(va_idx)}
    y_all = ctx.train[TARGETS].to_numpy(dtype=np.float64)
    sfx = "_smoke" if args.smoke_test else ""

    # 1. View A (5 folds) + Test Q4
    print(f"\n=== [P4 PyTorch Seq :: View A] epochs={args.epochs} hidden={args.hidden} n_jobs={args.n_jobs} ===", flush=True)
    va_raw = np.full((len(va_idx), 4), np.nan, dtype=np.float64)
    te_folds = []
    va_fold_infos = []
    va_folds = ctx.va_split["folds"][:1] if args.smoke_test else ctx.va_split["folds"]
    for fi, f in enumerate(va_folds):
        print(f"  [VA Fold {fi+1}/{len(va_folds)}]", flush=True)
        vi = f["val_idx"].to_numpy()
        pv, pte, inf = _train_one_fold(
            seq_in["va"],
            f["fit_idx"].to_numpy(),
            vi,
            te_mask_comb,
            n_comb,
            args.epochs,
            args.batch_size,
            args.hidden,
            args.win_len,
            args.stride,
            args.lr,
            42 + fi,
            args.smoke_test,
        )
        va_raw[[va_pos_map[int(o)] for o in vi]] = pv
        assert pte is not None
        te_folds.append(pte)
        va_fold_infos.append(inf)
        np.savez(ctx.p4_dir / f"pytorch_seq{sfx}_ckpt_va_f{fi}.npz", vi=vi, pv=pv.astype(np.float32), pte=pte.astype(np.float32))
    te_raw = np.mean(np.stack(te_folds, axis=0), axis=0)

    # 2. VA_SM (5 folds)
    print(f"\n=== [P4 PyTorch Seq :: VA_SM] ===", flush=True)
    vasm_raw = np.full((len(va_idx), 4), np.nan, dtype=np.float64)
    vasm_fold_infos = []
    vasm_folds = ctx.vasm_split["folds"][:1] if args.smoke_test else ctx.vasm_split["folds"]
    for fi, f in enumerate(vasm_folds):
        print(f"  [VA_SM Fold {fi+1}/{len(vasm_folds)}]", flush=True)
        vi = f["val_idx"].to_numpy()
        pv, _, inf = _train_one_fold(
            seq_in["vasm"],
            f["fit_idx"].to_numpy(),
            vi,
            None,
            n_comb,
            args.epochs,
            args.batch_size,
            args.hidden,
            args.win_len,
            args.stride,
            args.lr,
            142 + fi,
            args.smoke_test,
        )
        vasm_raw[[va_pos_map[int(o)] for o in vi]] = pv
        vasm_fold_infos.append(inf)
        np.savez(ctx.p4_dir / f"pytorch_seq{sfx}_ckpt_vasm_f{fi}.npz", vi=vi, pv=pv.astype(np.float32))

    # 3. View C (1 fold on train ONLY)
    print(f"\n=== [P4 PyTorch Seq :: View C] ===", flush=True)
    f_vc = ctx.vc_split["folds"][0]
    vc_raw, _, vc_inf = _train_one_fold(
        seq_in["vc"],
        f_vc["fit_idx"].to_numpy(),
        vc_idx,
        None,
        n_tr,
        args.epochs,
        args.batch_size,
        args.hidden,
        args.win_len,
        args.stride,
        args.lr,
        242,
        args.smoke_test,
    )

    # Build gated & fan-ticked evaluation view alongside raw outputs
    gp = seq_in["gate_probs"]
    rf = seq_in["rfan"]

    def _post_view(raw_mat: np.ndarray, p_c: np.ndarray, p_h: np.ndarray, p_pos: np.ndarray, p_sat: np.ndarray) -> np.ndarray:
        out = raw_mat.copy()
        out[:, 1] = np.where(p_c >= 0.40, out[:, 1], 0.0)
        out[:, 2] = np.where(p_h >= 0.40, out[:, 2], 0.0)
        gf = np.where(p_pos < 0.20, 0.0, np.where(p_sat >= 0.65, 30.0, out[:, 3]))
        out[:, 3] = np.clip(np.round(gf * 4.0) / 4.0, 0.0, 30.0)
        return out

    va_gated = _post_view(va_raw, gp["p_c_va"], gp["p_h_va"], rf["p_pos_va"], rf["p_sat30_va"])
    vasm_gated = _post_view(vasm_raw, gp["p_c_va"], gp["p_h_va"], rf["p_pos_sm"], rf["p_sat30_sm"])
    vc_gated = _post_view(vc_raw, gp["p_c_vc"], gp["p_h_vc"], rf["p_pos_vc"], rf["p_sat30_vc"])
    te_gated = _post_view(te_raw, gp["p_c_te"], gp["p_h_te"], rf["p_pos_te"], rf["p_sat30_te"])

    def _score_mat(y_true_sub: np.ndarray, pred_sub: np.ndarray, mask: np.ndarray | None = None) -> dict:
        if mask is not None:
            y_true_sub = y_true_sub[mask]
            pred_sub = pred_sub[mask]
        d = {t: round(_mae(y_true_sub[:, ti], pred_sub[:, ti]), 5) for ti, t in enumerate(TARGETS)}
        d["weighted_mae"] = round(sum(d[t] * float(WEIGHTS[ti]) for ti, t in enumerate(TARGETS)), 5)
        return d

    m_va = np.isfinite(va_gated[:, 0])
    m_sm = np.isfinite(vasm_gated[:, 0])
    sc_va = _score_mat(y_all[va_idx], va_gated, m_va)
    sc_sm = _score_mat(y_all[va_idx], vasm_gated, m_sm)
    sc_vc = _score_mat(y_all[vc_idx], vc_gated)

    te_df = pd.DataFrame(te_gated, index=ctx.test.index, columns=TARGETS)
    ab = compute_audit_b_detailed(ctx.train, ctx.test, te_df, ctx.region_map)
    te_out = ctx.test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    lt2 = np.isfinite(te_out) & (te_out < 2.0)

    np.savez(
        ctx.p4_dir / f"pytorch_seq{sfx}_oof.npz",
        va_idx=va_idx,
        vc_idx=vc_idx,
        raw_va=va_raw.astype(np.float32),
        raw_vasm=vasm_raw.astype(np.float32),
        raw_vc=vc_raw.astype(np.float32),
        raw_te=te_raw.astype(np.float32),
        gated_va=va_gated.astype(np.float32),
        gated_vasm=vasm_gated.astype(np.float32),
        gated_vc=vc_gated.astype(np.float32),
        gated_te=te_gated.astype(np.float32),
    )

    summary = {
        "family": "pytorch_seq",
        "smoke": args.smoke_test,
        "config": {"epochs": args.epochs, "batch_size": args.batch_size, "hidden": args.hidden, "win_len": args.win_len, "stride": args.stride, "lr": args.lr},
        "va_folds": va_fold_infos,
        "vasm_folds": vasm_fold_infos,
        "vc_fold": vc_inf,
        "gated_scores": {"view_a": sc_va, "vasm": sc_sm, "view_c": sc_vc},
        "audit_b_heat_30_50f": ab["q1_vs_nonq1_30_50f"]["heating_energy"],
        "audit_b_fan_30_50f": ab["q1_vs_nonq1_30_50f"]["fan_energy"],
        "te_means": {t: round(float(te_df[t].mean()), 5) for t in TARGETS},
        "te_lt2f_means": {t: round(float(te_df.loc[lt2, t].mean()), 4) for t in TARGETS},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (ctx.p4_dir / f"pytorch_seq{sfx}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[DONE PyTorch Seq] VA={sc_va} | VASM={sc_sm} | VC={sc_vc} | HeatAuditB={ab['q1_vs_nonq1_30_50f']['heating_energy']} ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=str, default=str(DEFAULT_SCRATCH_ROOT))
    parser.add_argument("--n-jobs", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--win-len", type=int, default=192)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--smoke-test", action="store_true", default=False)
    args = parser.parse_args()
    run_pytorch_seq(args)


if __name__ == "__main__":
    main()
