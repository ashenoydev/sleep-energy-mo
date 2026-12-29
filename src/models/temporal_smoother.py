"""Strictly causal and non-causal temporal smoothers for sleep staging.

Decision delays (at epoch_sec=30):
- per_epoch:              0 epochs (0.0 s)
- causal_hmm_forward:     0 epochs (0.0 s) — uses x_{0:t} only
- causal_hmm_viterbi:     0 epochs (0.0 s) — online Viterbi argmax at step t using x_{0:t}
- noncausal_centered_5ep: 2 epochs (60.0 s) — half-span of centered 5-epoch window
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

_EPS = 1e-12
DEFAULT_PRIOR_POWER_GRID: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50)


def get_decision_delay(method: str, epoch_sec: int = 30) -> dict[str, float | int]:
    """Return exact decision delay in epochs and seconds for a smoothing method."""
    if method in ("per_epoch", "causal_hmm_forward", "causal_hmm_viterbi"):
        return {"decision_delay_epochs": 0, "decision_delay_sec": 0.0}
    if method == "noncausal_centered_5ep":
        return {"decision_delay_epochs": 2, "decision_delay_sec": float(2 * epoch_sec)}
    if method == "noncausal_whole_night":
        return {"decision_delay_epochs": -1, "decision_delay_sec": -1.0}
    raise ValueError(f"Unknown smoother method: {method!r}")


class CausalHMMSmoother:
    """Discriminative-hybrid HMM smoother fitted strictly on training-fold subjects."""

    def __init__(
        self,
        n_classes: int,
        laplace: float = 1.0,
        prior_power: float = 0.0,
        trans_damping: float = 0.0,
    ) -> None:
        self.n_classes = int(n_classes)
        self.laplace = float(laplace)
        self.prior_power = float(prior_power)
        self.trans_damping = float(np.clip(trans_damping, 0.0, 1.0))
        self.pi_: np.ndarray | None = None
        self.base_trans_: np.ndarray | None = None
        self.trans_: np.ndarray | None = None
        self.prior_: np.ndarray | None = None

    def fit(
        self,
        subject_ids: np.ndarray,
        epoch_idx: np.ndarray,
        y: np.ndarray,
    ) -> CausalHMMSmoother:
        """Estimate initial distribution, transition matrix, and class prior on train fold."""
        k = self.n_classes
        pi_counts = np.full(k, self.laplace, dtype=np.float64)
        trans_counts = np.full((k, k), self.laplace, dtype=np.float64)
        class_counts = np.full(k, self.laplace, dtype=np.float64)

        df = pd.DataFrame(
            {"subject_id": subject_ids, "epoch_idx": epoch_idx, "y": y}
        ).sort_values(["subject_id", "epoch_idx"])

        for _, grp in df.groupby("subject_id", sort=False):
            seq = grp["y"].to_numpy(dtype=np.int64)
            if seq.size == 0:
                continue
            pi_counts[seq[0]] += 1.0
            for c in seq:
                class_counts[c] += 1.0
            if seq.size >= 2:
                np.add.at(trans_counts, (seq[:-1], seq[1:]), 1.0)

        self.pi_ = pi_counts / np.sum(pi_counts)
        self.base_trans_ = trans_counts / np.sum(trans_counts, axis=1, keepdims=True)
        self.trans_ = (
            (1.0 - self.trans_damping) * self.base_trans_ + self.trans_damping * np.eye(k)
            if self.trans_damping > 0.0
            else self.base_trans_.copy()
        )
        self.prior_ = class_counts / np.sum(class_counts)
        return self

    def with_hyperparams(
        self,
        *,
        prior_power: float,
        trans_damping: float | None = None,
    ) -> CausalHMMSmoother:
        """Return a shallow copy sharing fitted counts with updated prior_power / damping."""
        damp = self.trans_damping if trans_damping is None else float(np.clip(trans_damping, 0.0, 1.0))
        clone = CausalHMMSmoother(
            n_classes=self.n_classes,
            laplace=self.laplace,
            prior_power=prior_power,
            trans_damping=damp,
        )
        clone.pi_ = self.pi_
        clone.base_trans_ = self.base_trans_
        if self.base_trans_ is not None:
            clone.trans_ = (
                (1.0 - damp) * self.base_trans_ + damp * np.eye(self.n_classes)
                if damp > 0.0
                else self.base_trans_.copy()
            )
        clone.prior_ = self.prior_
        return clone

    def _scaled_log_likelihood(self, probs: np.ndarray) -> np.ndarray:
        assert self.prior_ is not None
        p = np.clip(probs, _EPS, 1.0)
        p = p / np.sum(p, axis=1, keepdims=True)
        log_lik = np.log(p) - self.prior_power * np.log(np.clip(self.prior_, _EPS, 1.0))[None, :]
        return log_lik

    def filter_sequence(self, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal HMM forward filter: returns (filtered_probs, argmax_preds)."""
        assert self.pi_ is not None and self.trans_ is not None
        t_len, k = probs.shape
        log_lik = self._scaled_log_likelihood(probs)
        log_pi = np.log(np.clip(self.pi_, _EPS, 1.0))
        log_trans = np.log(np.clip(self.trans_, _EPS, 1.0))

        filtered = np.zeros((t_len, k), dtype=np.float64)
        alpha = log_pi + log_lik[0]
        alpha -= np.max(alpha)
        p0 = np.exp(alpha)
        p0 /= np.sum(p0)
        filtered[0] = p0

        for t in range(1, t_len):
            # logsumexp over previous state i: log(sum_i exp(alpha[i] + log_trans[i, j]))
            mat = alpha[:, None] + log_trans
            m = np.max(mat, axis=0)
            pred_log = m + np.log(np.sum(np.exp(mat - m[None, :]), axis=0))
            alpha = pred_log + log_lik[t]
            alpha -= np.max(alpha)
            pt = np.exp(alpha)
            pt /= np.sum(pt)
            filtered[t] = pt

        return filtered, np.argmax(filtered, axis=1).astype(np.int64)

    def online_viterbi_sequence(self, probs: np.ndarray) -> np.ndarray:
        """Strictly causal online Viterbi: outputs argmax best path ending at step t using x_{0:t}."""
        assert self.pi_ is not None and self.trans_ is not None
        t_len, _ = probs.shape
        log_lik = self._scaled_log_likelihood(probs)
        log_pi = np.log(np.clip(self.pi_, _EPS, 1.0))
        log_trans = np.log(np.clip(self.trans_, _EPS, 1.0))

        preds = np.zeros(t_len, dtype=np.int64)
        delta = log_pi + log_lik[0]
        preds[0] = int(np.argmax(delta))
        for t in range(1, t_len):
            delta = np.max(delta[:, None] + log_trans, axis=0) + log_lik[t]
            preds[t] = int(np.argmax(delta))
        return preds


def centered_moving_average_smooth(probs: np.ndarray, window: int = 5) -> np.ndarray:
    """Non-causal centered moving-average smoother (decision delay = window // 2 epochs)."""
    if window % 2 == 0 or window < 1:
        raise ValueError(f"window must be odd and >= 1, got {window}")
    half = window // 2
    t_len, k = probs.shape
    out = np.zeros((t_len, k), dtype=np.float64)
    for t in range(t_len):
        lo = max(0, t - half)
        hi = min(t_len, t + half + 1)
        m = np.mean(probs[lo:hi], axis=0)
        s = float(np.sum(m))
        out[t] = m / s if s > _EPS else 1.0 / k
    return out


def apply_smoother_by_subject(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    probs: np.ndarray,
    *,
    method: str,
    hmm: CausalHMMSmoother | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a temporal smoother independently per subject ordered by epoch_idx.

    Returns (smoothed_probs, preds) aligned to the original row order.
    """
    n, k = probs.shape
    out_probs = np.copy(probs)
    out_preds = np.argmax(probs, axis=1).astype(np.int64)
    if method == "per_epoch":
        return out_probs, out_preds

    order_df = pd.DataFrame(
        {"pos": np.arange(n, dtype=np.int64), "subject_id": subject_ids, "epoch_idx": epoch_idx}
    )
    for _, grp in order_df.groupby("subject_id", sort=False):
        g_sorted = grp.sort_values("epoch_idx")
        pos = g_sorted["pos"].to_numpy(dtype=np.int64)
        p_seq = probs[pos]
        if method == "causal_hmm_forward":
            if hmm is None:
                raise ValueError("CausalHMMSmoother must be provided for causal_hmm_forward.")
            sp, yp = hmm.filter_sequence(p_seq)
            out_probs[pos] = sp
            out_preds[pos] = yp
        elif method == "causal_hmm_viterbi":
            if hmm is None:
                raise ValueError("CausalHMMSmoother must be provided for causal_hmm_viterbi.")
            sp, _ = hmm.filter_sequence(p_seq)
            yp = hmm.online_viterbi_sequence(p_seq)
            out_probs[pos] = sp
            out_preds[pos] = yp
        elif method == "noncausal_centered_5ep":
            sp = centered_moving_average_smooth(p_seq, window=5)
            out_probs[pos] = sp
            out_preds[pos] = np.argmax(sp, axis=1).astype(np.int64)
        else:
            raise ValueError(f"Unsupported smoother method: {method!r}")

    return out_probs, out_preds


def tune_hmm_prior_power(
    inner_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, CausalHMMSmoother]],
    *,
    scheme: str = "primary_4class",
    epoch_sec: int = 30,
    prior_power_grid: tuple[float, ...] = DEFAULT_PRIOR_POWER_GRID,
    trans_damping_grid: tuple[float, ...] = (0.0,),
    f2_tol: float = 0.0,
) -> tuple[float, float, dict[str, float]]:
    """Tune HMM (prior_power, trans_damping) strictly on inner-fold validation sets.

    Each element of `inner_records` is `(sid_va, ep_va, y_va, probs_va, hmm_in_fitted)`.
    Objective: maximize pooled Cohen's kappa without degrading Composite Normalized
    Error `f2` beyond `f2_per_epoch + f2_tol`. Falls back to `(0.0, 0.0)` if no
    candidate meets the `f2` constraint.
    """
    from src.eval.metrics import compute_mean_predictor_mae, compute_subject_and_pooled_metrics

    if not inner_records:
        return 0.0, 0.0, {"fallback": 1.0}

    sid_all = np.concatenate([r[0] for r in inner_records])
    ep_all = np.concatenate([r[1] for r in inner_records])
    y_all = np.concatenate([r[2] for r in inner_records])
    p_all = np.concatenate([r[3] for r in inner_records])

    ref_mae = compute_mean_predictor_mae(sid_all, ep_all, y_all, scheme=scheme, epoch_sec=epoch_sec)
    base_pred = np.argmax(p_all, axis=1).astype(np.int64)
    base_res = compute_subject_and_pooled_metrics(
        sid_all, ep_all, y_all, base_pred,
        scheme=scheme, epoch_sec=epoch_sec,
        ref_mean_predictor_mae=ref_mae,
    )
    base_k = float(base_res["pooled"]["cohen_kappa"])
    base_f2 = float(base_res["f2_composite_normalized_error"])

    best_k = -np.inf
    best_pp = 0.0
    best_damp = 0.0
    best_f2 = base_f2
    found_feasible = False

    # Also track closest-f2 fallback in case none strictly meets f2_tol
    fb_score = -np.inf
    fb_pp = 0.0
    fb_damp = 0.0
    fb_k = base_k
    fb_f2 = base_f2

    for pp in prior_power_grid:
        for damp in trans_damping_grid:
            preds_parts: list[np.ndarray] = []
            for sid_va, ep_va, _y_va, p_va, hmm_in in inner_records:
                hm = hmm_in.with_hyperparams(prior_power=pp, trans_damping=damp)
                _, yp = apply_smoother_by_subject(
                    sid_va, ep_va, p_va, method="causal_hmm_forward", hmm=hm
                )
                preds_parts.append(yp)
            yp_all = np.concatenate(preds_parts)
            cand_res = compute_subject_and_pooled_metrics(
                sid_all, ep_all, y_all, yp_all,
                scheme=scheme, epoch_sec=epoch_sec,
                ref_mean_predictor_mae=ref_mae,
            )
            ck = float(cand_res["pooled"]["cohen_kappa"])
            cf2 = float(cand_res["f2_composite_normalized_error"])
            if not np.isfinite(ck):
                ck = float(cohen_kappa_score(y_all, yp_all))

            feasible = (not np.isfinite(base_f2)) or (np.isfinite(cf2) and cf2 <= base_f2 + f2_tol)
            if feasible and ck > best_k:
                best_k = ck
                best_pp = float(pp)
                best_damp = float(damp)
                best_f2 = cf2
                found_feasible = True

            # Tradeoff fallback if strictly non-degrading is empty
            penalized = ck - (0.5 * max(0.0, cf2 - base_f2) if np.isfinite(cf2) and np.isfinite(base_f2) else 0.0)
            if penalized > fb_score:
                fb_score = penalized
                fb_pp = float(pp)
                fb_damp = float(damp)
                fb_k = ck
                fb_f2 = cf2

    if found_feasible:
        return best_pp, best_damp, {
            "base_kappa": round(base_k, 5),
            "base_f2": round(base_f2, 5) if np.isfinite(base_f2) else float("nan"),
            "tuned_kappa": round(best_k, 5),
            "tuned_f2": round(best_f2, 5) if np.isfinite(best_f2) else float("nan"),
            "prior_power": best_pp,
            "trans_damping": best_damp,
            "feasible_f2": True,
        }
    return fb_pp, fb_damp, {
        "base_kappa": round(base_k, 5),
        "base_f2": round(base_f2, 5) if np.isfinite(base_f2) else float("nan"),
        "tuned_kappa": round(fb_k, 5),
        "tuned_f2": round(fb_f2, 5) if np.isfinite(fb_f2) else float("nan"),
        "prior_power": fb_pp,
        "trans_damping": fb_damp,
        "feasible_f2": False,
    }
