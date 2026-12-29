"""Pure-NumPy scaling-law fitter (Hoffmann N/D & compute power law) and Rung 3 forecaster."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from lumen.analysis.flops import estimate_flops_per_token
from lumen.config import LumenConfig, count_parameters

TPU_V5E_BF16_FLOPS_PER_S: float = 197e12  # 197 TFLOP/s/chip (1.576 PFLOP/s per v5e-8)
TPU_V6E_BF16_FLOPS_PER_S: float = 918e12  # 918 TFLOP/s/chip (Trillium)

ScalingModelType = Literal["chinchilla_nd", "compute_power_law"]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ScalingPoint:
    """Empirical validation loss/BPB measurement for a single scaling run."""

    rung: str
    total_params: int
    active_non_emb_params: int
    tokens: int
    flops: float
    val_loss: float
    val_bpb: float
    is_annealed: bool = True


@dataclass(frozen=True)
class ScalingLawFit:
    """Fitted scaling law parameters, goodness-of-fit metrics, and diagnostics."""

    model_type: ScalingModelType
    params: dict[str, float]
    r2: float
    rmse: float
    converged: bool
    mean_bpb_per_nat: float
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class Rung3Forecast:
    """Projected Rung 3 (4.04B) validation loss/BPB and TPU compute requirements."""

    target_tokens: int
    total_flops: float
    predicted_val_loss: float
    predicted_val_bpb: float
    tpu_v5e_chip_hours_mfu30: float
    tpu_v5e_chip_hours_mfu40: float
    tpu_v6e_chip_hours_mfu35: float


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    clamped = min(max(p, 1e-9), 1.0 - 1e-9)
    return math.log(clamped / (1.0 - clamped))


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            value = int(value)
        else:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {value!r}")
    return out


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            value = int(value)
        else:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _validate_non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a non-negative finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return out


def _validate_points(points: Sequence[ScalingPoint]) -> None:
    if len(points) < 3:
        raise ValueError(f"At least 3 scaling points are required, got {len(points)}")
    for idx, p in enumerate(points):
        _validate_positive_int(p.total_params, f"points[{idx}].total_params")
        _validate_positive_int(p.active_non_emb_params, f"points[{idx}].active_non_emb_params")
        _validate_positive_int(p.tokens, f"points[{idx}].tokens")
        _validate_positive_float(p.flops, f"points[{idx}].flops")
        _validate_positive_float(p.val_loss, f"points[{idx}].val_loss")
        _validate_positive_float(p.val_bpb, f"points[{idx}].val_bpb")


def _can_fit_chinchilla_nd(points: Sequence[ScalingPoint]) -> tuple[bool, str | None]:
    if len(points) < 5:
        return (
            False,
            (
                f"Only {len(points)} scaling points provided (< 5 required for 5-parameter "
                "Hoffmann L(N, D)); falling back to 3-parameter compute_power_law."
            ),
        )
    distinct_n = len({p.active_non_emb_params for p in points})
    distinct_d = len({p.tokens for p in points})
    if distinct_n < 2 or distinct_d < 2:
        return (
            False,
            (
                f"Insufficient variation in (N, D) (distinct N={distinct_n}, "
                f"distinct D={distinct_d}); falling back to 3-parameter compute_power_law."
            ),
        )
    log_n = np.log(np.asarray([p.active_non_emb_params for p in points], dtype=np.float64))
    log_d = np.log(np.asarray([p.tokens for p in points], dtype=np.float64))
    log_n_c = log_n - float(np.mean(log_n))
    log_d_c = log_d - float(np.mean(log_d))
    norm_n = float(np.linalg.norm(log_n_c))
    norm_d = float(np.linalg.norm(log_d_c))
    if norm_n <= 0.0 or norm_d <= 0.0:
        return (
            False,
            "Degenerate log(N) or log(D) variance; falling back to 3-parameter compute_power_law.",
        )
    design = np.column_stack([log_n_c / norm_n, log_d_c / norm_d])
    rank = int(np.linalg.matrix_rank(design, tol=1e-6))
    if rank < 2:
        return (
            False,
            (
                "log(N) and log(D) are collinear (rank < 2); falling back to "
                "3-parameter compute_power_law."
            ),
        )
    return True, None


def _run_lm(
    u0: FloatArray,
    eval_fn: Callable[[FloatArray], tuple[FloatArray, FloatArray] | None],
    lower: FloatArray,
    upper: FloatArray,
    *,
    max_iter: int = 400,
) -> tuple[FloatArray, float]:
    """Bounded Levenberg-Marquardt optimizer with Marquardt diagonal scaling."""
    u = np.clip(u0.astype(np.float64, copy=True), lower, upper)
    evaluated = eval_fn(u)
    if evaluated is None:
        return u, float("inf")
    r, jac = evaluated
    cost = 0.5 * float(np.dot(r, r))
    lam = 1e-2

    for _ in range(max_iter):
        grad = jac.T @ r
        hess = jac.T @ jac
        diag = np.maximum(np.diag(hess), 1e-8)
        damped = hess + lam * np.diag(diag)

        try:
            step = np.linalg.solve(damped, -grad)
        except np.linalg.LinAlgError:
            step_ls, _, _, _ = np.linalg.lstsq(damped, -grad, rcond=None)
            step = step_ls

        if not np.all(np.isfinite(step)):
            lam *= 5.0
            if lam > 1e12:
                break
            continue

        u_cand = np.clip(u + step, lower, upper)
        cand_eval = eval_fn(u_cand)
        if cand_eval is None:
            lam *= 5.0
            if lam > 1e12:
                break
            continue

        r_cand, jac_cand = cand_eval
        cost_cand = 0.5 * float(np.dot(r_cand, r_cand))

        if cost_cand < cost:
            improvement = cost - cost_cand
            step_inf = float(np.max(np.abs(u_cand - u)))
            u = u_cand
            r = r_cand
            jac = jac_cand
            cost = cost_cand
            lam = max(lam / 3.0, 1e-12)
            if cost < 1e-18 or (improvement <= 1e-14 * max(1.0, cost) and step_inf < 1e-9):
                break
        else:
            lam *= 5.0
            if lam > 1e12:
                break

    return u, 2.0 * cost  # return SSE = 2 * cost


def _fit_chinchilla_nd(
    n_arr: FloatArray,
    d_arr: FloatArray,
    y_obs: FloatArray,
) -> tuple[dict[str, float], FloatArray, bool]:
    """Fit L(N, D) = E + A * N^-alpha + B * D^-beta in scaled log coordinates."""
    log_n = np.log(n_arr)
    log_d = np.log(d_arr)
    mean_log_n = float(np.mean(log_n))
    mean_log_d = float(np.mean(log_d))
    ln_n = log_n - mean_log_n
    ln_d = log_d - mean_log_d

    y_min = float(np.min(y_obs))
    y_mean = float(np.mean(y_obs))
    e_max = 0.99 * y_min

    lower = np.asarray([-18.0, -30.0, -10.0, -30.0, -10.0], dtype=np.float64)
    upper = np.asarray([18.0, 30.0, 3.0, 30.0, 3.0], dtype=np.float64)

    def _eval(u: FloatArray) -> tuple[FloatArray, FloatArray] | None:
        s = _sigmoid(float(u[0]))
        e_val = e_max * s
        a_tilde = math.exp(float(u[1]))
        alpha = math.exp(float(u[2]))
        b_tilde = math.exp(float(u[3]))
        beta = math.exp(float(u[4]))

        exp_n = -alpha * ln_n
        exp_d = -beta * ln_d
        if float(np.max(np.abs(exp_n))) > 500.0 or float(np.max(np.abs(exp_d))) > 500.0:
            return None

        term_n = a_tilde * np.exp(exp_n)
        term_d = b_tilde * np.exp(exp_d)
        pred = e_val + term_n + term_d
        resid = pred - y_obs
        if not np.all(np.isfinite(resid)):
            return None

        jac = np.empty((len(y_obs), 5), dtype=np.float64)
        jac[:, 0] = e_max * s * (1.0 - s)
        jac[:, 1] = term_n
        jac[:, 2] = -term_n * alpha * ln_n
        jac[:, 3] = term_d
        jac[:, 4] = -term_d * beta * ln_d
        if not np.all(np.isfinite(jac)):
            return None
        return resid, jac

    exponent_starts = (
        (0.15, 0.15),
        (0.30, 0.30),
        (0.50, 0.50),
        (0.20, 0.40),
        (0.40, 0.20),
        (0.34, 0.28),
    )
    e_frac_starts = (0.30, 0.60, 0.85)

    best_u: FloatArray | None = None
    best_sse = float("inf")
    for alpha0, beta0 in exponent_starts:
        for e_frac in e_frac_starts:
            e0 = e_frac * y_min
            u_e = _logit(e0 / e_max)
            amp0 = max(0.5 * (y_mean - e0), 1e-3)
            u0 = np.asarray(
                [u_e, math.log(amp0), math.log(alpha0), math.log(amp0), math.log(beta0)],
                dtype=np.float64,
            )
            u_opt, sse = _run_lm(u0, _eval, lower, upper)
            if math.isfinite(sse) and sse < best_sse:
                best_sse = sse
                best_u = u_opt

    if best_u is None:
        return (
            {"E": float("nan"), "A": float("nan"), "alpha": float("nan"), "B": float("nan"), "beta": float("nan")},
            np.full_like(y_obs, float("nan")),
            False,
        )

    s_opt = _sigmoid(float(best_u[0]))
    e_opt = e_max * s_opt
    u_a = float(best_u[1])
    alpha_opt = math.exp(float(best_u[2]))
    u_b = float(best_u[3])
    beta_opt = math.exp(float(best_u[4]))

    log_a = u_a + alpha_opt * mean_log_n
    log_b = u_b + beta_opt * mean_log_d
    a_opt = math.exp(log_a) if log_a < 700.0 else float("inf")
    b_opt = math.exp(log_b) if log_b < 700.0 else float("inf")

    pred = e_opt + math.exp(u_a) * np.exp(-alpha_opt * ln_n) + math.exp(u_b) * np.exp(-beta_opt * ln_d)
    params = {
        "E": e_opt,
        "A": a_opt,
        "alpha": alpha_opt,
        "B": b_opt,
        "beta": beta_opt,
    }
    converged = (
        all(math.isfinite(v) for v in params.values())
        and e_opt >= 0.0
        and a_opt > 0.0
        and b_opt > 0.0
        and alpha_opt > 0.0
        and beta_opt > 0.0
        and bool(np.all(np.isfinite(pred)))
    )
    return params, pred, converged


def _fit_compute_power_law(
    c_arr: FloatArray,
    y_obs: FloatArray,
) -> tuple[dict[str, float], FloatArray, bool]:
    """Fit L(C) = E + K * C^-gamma in scaled log-compute coordinates."""
    log_c = np.log(c_arr)
    mean_log_c = float(np.mean(log_c))
    ln_c = log_c - mean_log_c

    y_min = float(np.min(y_obs))
    y_mean = float(np.mean(y_obs))
    e_max = 0.99 * y_min

    lower = np.asarray([-18.0, -30.0, -10.0], dtype=np.float64)
    upper = np.asarray([18.0, 30.0, 3.0], dtype=np.float64)

    def _eval(u: FloatArray) -> tuple[FloatArray, FloatArray] | None:
        s = _sigmoid(float(u[0]))
        e_val = e_max * s
        k_tilde = math.exp(float(u[1]))
        gamma = math.exp(float(u[2]))

        exp_c = -gamma * ln_c
        if float(np.max(np.abs(exp_c))) > 500.0:
            return None

        term_c = k_tilde * np.exp(exp_c)
        pred = e_val + term_c
        resid = pred - y_obs
        if not np.all(np.isfinite(resid)):
            return None

        jac = np.empty((len(y_obs), 3), dtype=np.float64)
        jac[:, 0] = e_max * s * (1.0 - s)
        jac[:, 1] = term_c
        jac[:, 2] = -term_c * gamma * ln_c
        if not np.all(np.isfinite(jac)):
            return None
        return resid, jac

    gamma_starts = (0.04, 0.08, 0.15, 0.30, 0.50)
    e_frac_starts = (0.30, 0.60, 0.85)

    best_u: FloatArray | None = None
    best_sse = float("inf")
    for gamma0 in gamma_starts:
        for e_frac in e_frac_starts:
            e0 = e_frac * y_min
            u_e = _logit(e0 / e_max)
            amp0 = max(y_mean - e0, 1e-3)
            u0 = np.asarray([u_e, math.log(amp0), math.log(gamma0)], dtype=np.float64)
            u_opt, sse = _run_lm(u0, _eval, lower, upper)
            if math.isfinite(sse) and sse < best_sse:
                best_sse = sse
                best_u = u_opt

    if best_u is None:
        return (
            {"E": float("nan"), "K": float("nan"), "gamma": float("nan")},
            np.full_like(y_obs, float("nan")),
            False,
        )

    s_opt = _sigmoid(float(best_u[0]))
    e_opt = e_max * s_opt
    u_k = float(best_u[1])
    gamma_opt = math.exp(float(best_u[2]))

    log_k = u_k + gamma_opt * mean_log_c
    k_opt = math.exp(log_k) if log_k < 700.0 else float("inf")
    pred = e_opt + math.exp(u_k) * np.exp(-gamma_opt * ln_c)
    params = {"E": e_opt, "K": k_opt, "gamma": gamma_opt}
    converged = (
        all(math.isfinite(v) for v in params.values())
        and e_opt >= 0.0
        and k_opt > 0.0
        and gamma_opt > 0.0
        and bool(np.all(np.isfinite(pred)))
    )
    return params, pred, converged


def fit_scaling_law(points: Sequence[ScalingPoint]) -> ScalingLawFit:
    """Fit a Hoffmann (N, D) scaling law or fall back to a compute power law."""
    _validate_points(points)

    y_obs = np.asarray([p.val_loss for p in points], dtype=np.float64)
    bpb_per_nat_vals = np.asarray([p.val_bpb / p.val_loss for p in points], dtype=np.float64)
    mean_bpb_per_nat = float(np.mean(bpb_per_nat_vals))
    if not math.isfinite(mean_bpb_per_nat) or mean_bpb_per_nat <= 0.0:
        raise ValueError(f"Computed mean_bpb_per_nat is invalid: {mean_bpb_per_nat}")

    warnings_list: list[str] = []
    use_nd, fallback_reason = _can_fit_chinchilla_nd(points)
    if use_nd:
        n_arr = np.asarray([p.active_non_emb_params for p in points], dtype=np.float64)
        d_arr = np.asarray([p.tokens for p in points], dtype=np.float64)
        params, pred, converged = _fit_chinchilla_nd(n_arr, d_arr, y_obs)
        model_type: ScalingModelType = "chinchilla_nd"
    else:
        if fallback_reason is not None:
            warnings_list.append(fallback_reason)
        c_arr = np.asarray([p.flops for p in points], dtype=np.float64)
        params, pred, converged = _fit_compute_power_law(c_arr, y_obs)
        model_type = "compute_power_law"

    if not converged:
        warnings_list.append(f"Scaling-law optimizer for {model_type} did not converge cleanly.")

    sse = float(np.sum((pred - y_obs) ** 2))
    sst = float(np.sum((y_obs - float(np.mean(y_obs))) ** 2))
    if not math.isfinite(sse):
        r2 = float("nan")
        rmse = float("nan")
    else:
        r2 = 1.0 - (sse / sst) if sst > 0.0 else (1.0 if sse == 0.0 else 0.0)
        rmse = math.sqrt(sse / len(points))

    return ScalingLawFit(
        model_type=model_type,
        params=params,
        r2=r2,
        rmse=rmse,
        converged=converged,
        mean_bpb_per_nat=mean_bpb_per_nat,
        warnings=tuple(warnings_list),
    )


def predict_val_loss(
    fit: ScalingLawFit,
    *,
    active_non_emb_params: int | None = None,
    tokens: int | None = None,
    flops: float | None = None,
) -> float:
    """Predict validation cross-entropy loss (nats) from a fitted :class:`ScalingLawFit`."""
    if fit.model_type == "chinchilla_nd":
        if active_non_emb_params is None or tokens is None:
            raise ValueError(
                "chinchilla_nd prediction requires both active_non_emb_params and tokens"
            )
        n_val = _validate_positive_int(active_non_emb_params, "active_non_emb_params")
        d_val = _validate_positive_int(tokens, "tokens")
        e_val = fit.params["E"]
        a_val = fit.params["A"]
        alpha = fit.params["alpha"]
        b_val = fit.params["B"]
        beta = fit.params["beta"]
        term_n = math.exp(math.log(a_val) - alpha * math.log(float(n_val)))
        term_d = math.exp(math.log(b_val) - beta * math.log(float(d_val)))
        return e_val + term_n + term_d

    if fit.model_type == "compute_power_law":
        if flops is None:
            raise ValueError("compute_power_law prediction requires flops")
        c_val = _validate_positive_float(flops, "flops")
        e_val = fit.params["E"]
        k_val = fit.params["K"]
        gamma = fit.params["gamma"]
        term_c = math.exp(math.log(k_val) - gamma * math.log(c_val))
        return e_val + term_c

    raise ValueError(f"Unknown scaling model_type: {fit.model_type!r}")


def forecast_rung3(
    fit: ScalingLawFit,
    rung3_cfg: LumenConfig,
    *,
    seq_len: int = 8192,
    bpb_per_nat: float | None = None,
    token_budgets: Sequence[int] = (2_000_000_000_000, 5_000_000_000_000),
) -> list[Rung3Forecast]:
    """Forecast Rung 3 validation loss/BPB and TPU v5e/v6e chip-hours across token budgets."""
    _validate_positive_int(seq_len, "seq_len")
    if not token_budgets:
        raise ValueError("token_budgets must not be empty")

    ratio = _validate_positive_float(
        bpb_per_nat if bpb_per_nat is not None else fit.mean_bpb_per_nat,
        "bpb_per_nat",
    )
    active_non_emb = count_parameters(rung3_cfg).active_non_emb
    flops_per_token = estimate_flops_per_token(rung3_cfg, seq_len).total_flops_per_token

    forecasts: list[Rung3Forecast] = []
    for raw_budget in token_budgets:
        target_tokens = _validate_positive_int(raw_budget, "target_tokens")
        total_flops = flops_per_token * float(target_tokens)
        pred_loss = predict_val_loss(
            fit,
            active_non_emb_params=active_non_emb,
            tokens=target_tokens,
            flops=total_flops,
        )
        pred_bpb = pred_loss * ratio
        v5e_mfu30 = total_flops / (TPU_V5E_BF16_FLOPS_PER_S * 0.30 * 3600.0)
        v5e_mfu40 = total_flops / (TPU_V5E_BF16_FLOPS_PER_S * 0.40 * 3600.0)
        v6e_mfu35 = total_flops / (TPU_V6E_BF16_FLOPS_PER_S * 0.35 * 3600.0)
        forecasts.append(
            Rung3Forecast(
                target_tokens=target_tokens,
                total_flops=total_flops,
                predicted_val_loss=pred_loss,
                predicted_val_bpb=pred_bpb,
                tpu_v5e_chip_hours_mfu30=v5e_mfu30,
                tpu_v5e_chip_hours_mfu40=v5e_mfu40,
                tpu_v6e_chip_hours_mfu35=v6e_mfu35,
            )
        )
    return forecasts


def extract_scaling_point_from_jsonl(
    rung: str,
    cfg: LumenConfig,
    metrics_jsonl: Path,
    *,
    seq_len: int,
    is_annealed: bool = True,
    prior_tokens: int = 0,
    prior_flops: float = 0.0,
) -> ScalingPoint:
    """Extract the final evaluation :class:`ScalingPoint` from a training metrics JSONL file."""
    _validate_positive_int(seq_len, "seq_len")
    validated_prior_tokens = _validate_non_negative_int(prior_tokens, "prior_tokens")
    validated_prior_flops = _validate_non_negative_float(prior_flops, "prior_flops")
    required_keys = ("val_loss", "val_bpb", "tokens_seen", "cumulative_flops")

    final_record: dict[str, Any] | None = None
    text = Path(metrics_jsonl).read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise TypeError(f"Expected JSON object at {metrics_jsonl}:{line_no}")
        if all(record.get(k) is not None for k in required_keys):
            final_record = record

    if final_record is None:
        raise ValueError(
            f"No eval record containing {required_keys} found in {metrics_jsonl}"
        )

    val_loss = _validate_positive_float(final_record["val_loss"], "val_loss")
    val_bpb = _validate_positive_float(final_record["val_bpb"], "val_bpb")
    tokens = _validate_positive_int(final_record["tokens_seen"], "tokens_seen")
    flops = _validate_positive_float(final_record["cumulative_flops"], "cumulative_flops")
    param_report = count_parameters(cfg)

    return ScalingPoint(
        rung=rung,
        total_params=param_report.total,
        active_non_emb_params=param_report.active_non_emb,
        tokens=tokens + validated_prior_tokens,
        flops=flops + validated_prior_flops,
        val_loss=val_loss,
        val_bpb=val_bpb,
        is_annealed=is_annealed,
    )


def render_scaling_markdown(
    points: Sequence[ScalingPoint],
    fit: ScalingLawFit,
    forecasts: Sequence[Rung3Forecast],
) -> str:
    """Render scaling points, fitted law, and Rung 3 forecasts as Markdown."""
    param_str = ", ".join(f"`{k}={v:.6g}`" for k, v in fit.params.items())
    lines = [
        "# LUMEN Scaling-Law Analysis & Rung 3 Forecast",
        "",
        f"- **Model Type:** `{fit.model_type}`",
        f"- **Converged:** `{fit.converged}`",
        f"- **Parameters:** {param_str}",
        f"- **R^2:** `{fit.r2:.6f}`",
        f"- **RMSE (nats):** `{fit.rmse:.6f}`",
        f"- **Mean BPB/nat:** `{fit.mean_bpb_per_nat:.6f}`",
    ]
    if fit.warnings:
        lines.append("- **Warnings:**")
        for w in fit.warnings:
            lines.append(f"  - {w}")

    lines.extend(
        [
            "",
            "## Empirical Scaling Points",
            "",
            "| Rung | Total Params | Active Non-Emb | Tokens | FLOPs | Val Loss | Val BPB | Annealed |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for p in points:
        lines.append(
            f"| {p.rung} | {p.total_params:,} | {p.active_non_emb_params:,} | "
            f"{p.tokens:,} | {p.flops:.3e} | {p.val_loss:.4f} | {p.val_bpb:.4f} | "
            f"{'yes' if p.is_annealed else 'no'} |"
        )

    lines.extend(
        [
            "",
            "## Rung 3 (4.04B) Forecasts",
            "",
            (
                "| Target Tokens | Total FLOPs | Pred Val Loss | Pred Val BPB | "
                "v5e Chip-h (30% MFU) | v5e Chip-h (40% MFU) | v6e Chip-h (35% MFU) |"
            ),
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for f in forecasts:
        lines.append(
            f"| {f.target_tokens / 1e12:.2f}T | {f.total_flops:.3e} | "
            f"{f.predicted_val_loss:.4f} | {f.predicted_val_bpb:.4f} | "
            f"{f.tpu_v5e_chip_hours_mfu30:,.1f} | {f.tpu_v5e_chip_hours_mfu40:,.1f} | "
            f"{f.tpu_v6e_chip_hours_mfu35:,.1f} |"
        )
    return "\n".join(lines) + "\n"
