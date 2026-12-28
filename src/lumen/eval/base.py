"""Core evaluation dataclasses, protocol, and PyTorch HF evaluator for LUMEN."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from lumen.model.vision import preprocess_image
from lumen.tokenizer.bpe import LumenTokenizer

EvalDtype = Literal["float32", "bfloat16"]

_TORCH_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def resolve_torch_dtype(dtype: EvalDtype) -> torch.dtype:
    """Map an :data:`EvalDtype` string to the corresponding ``torch.dtype``."""
    if dtype not in _TORCH_DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {tuple(_TORCH_DTYPE_MAP)}")
    return _TORCH_DTYPE_MAP[dtype]


def truncate_at_stop(text: str, stop: Sequence[str]) -> str:
    """Truncate ``text`` at the earliest occurrence of any non-empty stop sequence."""
    earliest: int | None = None
    for stop_seq in stop:
        if not stop_seq:
            continue
        idx = text.find(stop_seq)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    return text[:earliest] if earliest is not None else text


@dataclass(frozen=True)
class EvalTaskResult:
    """Result record for a single evaluation task within a benchmark suite."""

    suite: str
    task: str
    metrics: dict[str, float]
    num_samples: int
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this task result to a JSON-compatible dictionary."""
        return {
            "suite": self.suite,
            "task": self.task,
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "num_samples": int(self.num_samples),
            "details": list(self.details),
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    """Aggregated evaluation report across one or more suites."""

    model_dir: str
    results: list[EvalTaskResult]
    summary_metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full suite report to a JSON-compatible dictionary."""
        return {
            "model_dir": self.model_dir,
            "summary_metrics": {k: float(v) for k, v in self.summary_metrics.items()},
            "results": [r.to_dict() for r in self.results],
        }

    def save_json(self, path: Path | str) -> None:
        """Write the report JSON to ``path``, creating parent directories if needed."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def to_markdown(self) -> str:
        """Render the report as a compact Markdown summary table."""
        lines = [
            "# LUMEN Evaluation Report",
            "",
            f"- **Model:** `{self.model_dir}`",
            "",
            "## Task Results",
            "",
            "| Suite | Task | Samples | Metrics |",
            "| --- | --- | ---: | --- |",
        ]
        for res in self.results:
            metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(res.metrics.items()))
            lines.append(f"| {res.suite} | {res.task} | {res.num_samples} | {metrics_str} |")

        if self.summary_metrics:
            lines.extend(["", "## Summary Metrics", ""])
            for key, value in sorted(self.summary_metrics.items()):
                lines.append(f"- **{key}:** {value:.4f}")

        lines.append("")
        return "\n".join(lines)


@dataclass(frozen=True)
class MultimodalInputs:
    """Aligned multimodal tensors ready for ``LumenForCausalLM`` forward or generation."""

    input_ids: torch.Tensor
    pos_ids: torch.Tensor
    is_vision: torch.Tensor
    images: torch.Tensor
    vision_slot_indices: torch.Tensor
    grid_hws: list[tuple[int, int]]


@runtime_checkable
class EvalAdapter(Protocol):
    """Uniform protocol implemented by all LUMEN benchmark suite adapters."""

    name: str

    def evaluate(
        self,
        evaluator: LumenTorchEvaluator,
        *,
        smoke: bool = False,
    ) -> list[EvalTaskResult]:
        """Run evaluation tasks against ``evaluator`` and return per-task results."""
        ...


class LumenTorchEvaluator:
    """Offline PyTorch evaluator wrapping an exported ``trust_remote_code`` LUMEN bundle."""

    def __init__(
        self,
        model: Any,
        tokenizer: LumenTokenizer,
        *,
        device: str = "cpu",
        dtype: EvalDtype = "float32",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.dtype = dtype
        self.torch_dtype = resolve_torch_dtype(dtype)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Path | str,
        tokenizer_path: Path | str,
        *,
        device: str = "cpu",
        dtype: EvalDtype = "float32",
    ) -> LumenTorchEvaluator:
        """Load an exported HF LUMEN bundle and tokenizer for evaluation."""
        torch_dtype = resolve_torch_dtype(dtype)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            dtype=torch_dtype,
        )
        tokenizer = LumenTokenizer.from_file(Path(tokenizer_path))
        return cls(model=model, tokenizer=tokenizer, device=device, dtype=dtype)

    @torch.no_grad()
    def loglikelihood(self, context: str, continuation: str) -> tuple[float, bool]:
        """Return ``(sum_logprob, is_greedy)`` for ``continuation`` conditioned on ``context``."""
        ctx_ids = self.tokenizer.encode(context, add_bos=False)
        cont_ids = self.tokenizer.encode(continuation, add_bos=False)
        if not cont_ids:
            return 0.0, True
        if not ctx_ids:
            ctx_ids = [self.tokenizer.special_token_id("<|bos|>")]

        max_len = max(2, int(self.model.config.max_position_embeddings))
        if len(cont_ids) >= max_len:
            cont_ids = cont_ids[-(max_len - 1) :]
        max_ctx = max_len - len(cont_ids)
        if len(ctx_ids) > max_ctx:
            ctx_ids = ctx_ids[-max_ctx:]

        full_ids = ctx_ids + cont_ids
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=input_ids)
        logits = out.logits
        if logits is None:
            raise RuntimeError("Model forward pass returned logits=None")

        ctx_len = len(ctx_ids)
        cont_len = len(cont_ids)
        step_logits = logits[0, ctx_len - 1 : ctx_len - 1 + cont_len, :].to(torch.float32)
        log_probs = F.log_softmax(step_logits, dim=-1)
        targets = torch.tensor(cont_ids, dtype=torch.long, device=self.device)
        token_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        sum_lp = float(token_lps.sum().item())
        is_greedy = bool(torch.equal(torch.argmax(step_logits, dim=-1), targets))
        return sum_lp, is_greedy

    @torch.no_grad()
    def loglikelihood_rolling(self, text: str) -> float:
        """Return total log-likelihood of ``text`` conditioned on ``<|bos|>``."""
        ids = self.tokenizer.encode(text, add_bos=False)
        if not ids:
            return 0.0

        bos_id = self.tokenizer.special_token_id("<|bos|>")
        full_ids = [bos_id, *ids]
        max_len = max(2, int(self.model.config.max_position_embeddings))
        n_targets = len(ids)
        total_lp = 0.0
        scored = 0

        while scored < n_targets:
            if scored == 0:
                end_target = min(n_targets, max_len - 1)
                win_start = 0
            else:
                step = max(1, max_len // 2)
                end_target = min(n_targets, scored + step)
                win_start = max(0, end_target + 1 - max_len)

            win_ids = full_ids[win_start : end_target + 1]
            inp = torch.tensor([win_ids], dtype=torch.long, device=self.device)
            out = self.model(input_ids=inp)
            logits = out.logits
            if logits is None:
                raise RuntimeError("Model forward pass returned logits=None")

            pred_start = scored - win_start
            pred_end = end_target - win_start
            step_logits = logits[0, pred_start:pred_end, :].to(torch.float32)
            step_targets = torch.tensor(
                ids[scored:end_target],
                dtype=torch.long,
                device=self.device,
            )
            log_probs = F.log_softmax(step_logits, dim=-1)
            total_lp += float(log_probs.gather(-1, step_targets.unsqueeze(-1)).squeeze(-1).sum().item())
            scored = end_target

        return total_lp

    def build_multimodal_inputs(
        self,
        prompt: str,
        images: Sequence[np.ndarray],
    ) -> MultimodalInputs:
        """Preprocess ``images`` and align tokens, ``is_vision``, slots, and 2D MRoPE positions."""
        if not images:
            raise ValueError("build_multimodal_inputs requires at least one image")

        cfg = self.model.config
        patch_size = int(cfg.vision_patch_size)
        merge_size = int(cfg.vision_merge_size)
        max_tokens = int(cfg.vision_max_tokens)
        in_channels = int(cfg.vision_in_channels)
        stride = patch_size * merge_size

        preprocessed: list[tuple[np.ndarray, tuple[int, int]]] = []
        for img in images:
            arr = np.asarray(img)
            if arr.ndim != 3:
                raise ValueError(f"Expected (H, W, C) image array, got shape {arr.shape}")
            if arr.shape[2] != in_channels:
                raise ValueError(
                    f"Expected image with {in_channels} channels, got {arr.shape[2]}"
                )
            pre = preprocess_image(
                arr,
                patch_size=patch_size,
                merge_size=merge_size,
                max_tokens=max_tokens,
            )
            pre_np = np.asarray(pre.pixels, dtype=np.float32)
            preprocessed.append((pre_np, pre.grid_hw))

        canvas_h = max(pixels.shape[0] for pixels, _ in preprocessed)
        canvas_w = max(pixels.shape[1] for pixels, _ in preprocessed)
        canvas_gh = canvas_h // stride
        canvas_gw = canvas_w // stride
        tokens_per_img = canvas_gh * canvas_gw

        canvas_stack = np.zeros(
            (len(preprocessed), canvas_h, canvas_w, in_channels),
            dtype=np.float32,
        )

        img_start_id = self.tokenizer.special_token_id("<|img_start|>")
        img_row_break_id = self.tokenizer.special_token_id("<|img_row_break|>")
        img_end_id = self.tokenizer.special_token_id("<|img_end|>")

        tokens: list[int] = []
        pos_list: list[tuple[int, int]] = []
        is_vis_list: list[bool] = []
        slot_list: list[int] = []
        grid_hws: list[tuple[int, int]] = []
        text_pos = 0

        for img_idx, (pre_np, (gh, gw)) in enumerate(preprocessed):
            ph, pw, _ = pre_np.shape
            canvas_stack[img_idx, :ph, :pw, :] = pre_np
            grid_hws.append((gh, gw))
            slot_base = img_idx * tokens_per_img

            tokens.append(img_start_id)
            pos_list.append((text_pos, text_pos))
            is_vis_list.append(False)
            slot_list.append(0)
            text_pos += 1

            for r in range(gh):
                for c in range(gw):
                    tokens.append(img_start_id)
                    pos_list.append((r, c))
                    is_vis_list.append(True)
                    slot_list.append(slot_base + r * canvas_gw + c)

                tokens.append(img_row_break_id)
                pos_list.append((text_pos, text_pos))
                is_vis_list.append(False)
                slot_list.append(0)
                text_pos += 1

            tokens.append(img_end_id)
            pos_list.append((text_pos, text_pos))
            is_vis_list.append(False)
            slot_list.append(0)
            text_pos += 1

        prompt_ids = self.tokenizer.encode(prompt, add_bos=False)
        for tok_id in prompt_ids:
            tokens.append(tok_id)
            pos_list.append((text_pos, text_pos))
            is_vis_list.append(False)
            slot_list.append(0)
            text_pos += 1

        return MultimodalInputs(
            input_ids=torch.tensor([tokens], dtype=torch.long, device=self.device),
            pos_ids=torch.tensor([pos_list], dtype=torch.long, device=self.device),
            is_vision=torch.tensor([is_vis_list], dtype=torch.bool, device=self.device),
            images=torch.from_numpy(canvas_stack).unsqueeze(0).to(self.device),
            vision_slot_indices=torch.tensor([slot_list], dtype=torch.long, device=self.device),
            grid_hws=grid_hws,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        stop: Sequence[str] = (),
        images: Sequence[np.ndarray] = (),
    ) -> str:
        """Greedily decode up to ``max_new_tokens`` from text or multimodal inputs."""
        if max_new_tokens <= 0:
            return ""

        eos_id = self.tokenizer.special_token_id("<|eos|>")
        if images:
            mm = self.build_multimodal_inputs(prompt, images)
            prompt_len = int(mm.input_ids.shape[1])
            out_ids = self.model.generate_greedy(
                mm.input_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_id,
                pos_ids=mm.pos_ids,
                is_vision=mm.is_vision,
                images=mm.images,
                vision_slot_indices=mm.vision_slot_indices,
            )
        else:
            prompt_ids = self.tokenizer.encode(prompt, add_bos=False)
            if not prompt_ids:
                prompt_ids = [self.tokenizer.special_token_id("<|bos|>")]
            prompt_len = len(prompt_ids)
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            out_ids = self.model.generate_greedy(
                input_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_id,
            )

        new_ids: list[int] = [int(tok) for tok in out_ids[0, prompt_len:].tolist()]
        if eos_id in new_ids:
            new_ids = new_ids[: new_ids.index(eos_id)]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        return truncate_at_stop(text, stop)
