"""LoRA / QLoRA supervised fine-tuning on SIS stories.

Owner: Behrad.

Design highlights:

* Pure helpers (:func:`load_train_records`, :func:`load_eval_records`,
  :func:`check_train_leakage`, :func:`estimate_total_steps`, :func:`warn_eval_schedule`,
  :func:`verify_resume_config`, :func:`build_train_messages`, :func:`assistant_header_ids`,
  :func:`find_assistant_start`, :func:`mask_prompt_labels`, :func:`decode_batch_labels`,
  :func:`build_lora_kwargs`, :func:`build_training_args_kwargs`)
  have no ``torch`` dependency so they run in CPU-only CI.
* Training requires an explicit committed ``train.train_subset`` list (refusing ``None`` and
  ``full``), blocks ``aesop`` (strictly unseen), blocks held-out test splits, checks that
  training IDs do not overlap train-time eval IDs or ``eval.calibration_subset``, and fails
  if the eval split or subset is missing (unless ``train.eval_steps=0``).
* :class:`VLMDataCollator` temporarily uses right padding during collation (restoring the
  processor's original ``padding_side`` afterwards), masks prompt, image, assistant-header,
  and padding tokens with ``-100`` so loss is computed only on the story, truncates safely
  without cutting visual tokens, and counts how many sequences hit ``max_seq_len``.
* :func:`train` writes ``resolved_config.yaml`` before training starts (refusing to resume
  checkpoints written by a different config, ignoring ``hub`` and ``logging``), warns if the
  final step is not evaluated, keeps all adapter checkpoints under ``cfg.run_dir / "checkpoints"``,
  loads and logs the best checkpoint by ``eval_loss`` when eval and save steps align, saves the
  adapter to ``cfg.run_dir / "adapter"``, and optionally pushes privately to the Hugging Face Hub.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import re
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from p13.common.config import ExperimentConfig, parse_config_dict
from p13.common.logging import init_wandb
from p13.common.prompts import get_prompt
from p13.common.schema import StoryRecord
from p13.common.seed import set_seed
from p13.common.subset import read_ids, read_split_records, subset_file
from p13.infer.generate import build_messages
from p13.infer.model_loading import LoadPlan, load_model, resolve_load_plan

log = logging.getLogger(__name__)

IGNORE_INDEX = -100
VISION_EXCLUDE_PATTERN = r".*visual.*"
DEFAULT_VISION_TARGET_MODULES: tuple[str, ...] = ("qkv", "proj", "linear_fc1", "linear_fc2")
_VISION_BATCH_KEYS = frozenset(
    {"pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"}
)
_RESUME_IGNORED_SECTIONS = frozenset({"hub", "logging"})


# ---------------------------------------------------------------- data & leakage guards


def _assert_trainable_dataset(dataset: str, *, purpose: str) -> None:
    """Refuse datasets that are strictly held out from adaptation (AESOP)."""
    if dataset == "aesop":
        raise ValueError(
            f"refusing to use aesop for {purpose}: AESOP is strictly unseen "
            "(only aesop_train_dev200 is for GROOViST calibration and aesop_test_991 for test)"
        )


def _assert_not_final_split(
    cfg: ExperimentConfig, dataset: str, split: str, *, purpose: str
) -> None:
    """Refuse to use any test split or dataset's ``eval.final_split`` for training/dev eval."""
    if split == "test" or cfg.eval.final_split.get(dataset) == split:
        raise ValueError(
            f"refusing to use {dataset}/{split} for {purpose}: "
            f"it is a held-out test split (eval.final_split={cfg.eval.final_split})"
        )


def _filter_by_subset(
    cfg: ExperimentConfig,
    dataset: str,
    split: str,
    records: list[StoryRecord],
    subset: str | None,
) -> list[StoryRecord]:
    """Filter ``records`` using ``data/splits/<dataset>_<split>_<subset>.txt`` when set."""
    if subset is None or subset == "full":
        return records
    ids_path = subset_file(cfg.data.splits_dir, dataset, split, subset)
    if not ids_path.is_file():
        raise FileNotFoundError(f"{ids_path} not found; create the split list or set subset='full'")
    by_id = {r.id: r for r in records}
    want = read_ids(ids_path)
    missing = [i for i in want if i not in by_id]
    if missing:
        raise RuntimeError(
            f"{ids_path} lists {len(missing)} id(s) missing from {dataset}/{split} "
            f"(e.g. {missing[0]})"
        )
    return [by_id[i] for i in want]


def _calibration_keys(cfg: ExperimentConfig, dataset: str) -> tuple[str, set[tuple[str, str, str]]]:
    """Return ``(subset_name, {(dataset, split, id), ...})`` for ``eval.calibration_subset``."""
    name = cfg.eval.calibration_subset.get(dataset)
    if name is None:
        raise ValueError(f"eval.calibration_subset has no entry for {dataset}")
    match = re.fullmatch(rf"{dataset}_(train|val|test)_\w+", name)
    if match is None:
        raise ValueError(
            f"eval.calibration_subset.{dataset}={name!r}: expected {dataset}_<split>_<name>"
        )
    cal_split = match.group(1)
    cal_path = Path(cfg.data.splits_dir) / f"{name}.txt"
    if not cal_path.is_file():
        raise FileNotFoundError(
            f"{cal_path} not found: cannot verify training split is disjoint from "
            f"eval.calibration_subset[{dataset!r}]={name!r}"
        )
    return name, {(dataset, cal_split, sid) for sid in read_ids(cal_path)}


def check_train_leakage(
    cfg: ExperimentConfig,
    train_records: Sequence[StoryRecord],
    eval_records: Sequence[StoryRecord] = (),
) -> None:
    """Fail if training records overlap ``eval_records`` or ``eval.calibration_subset``."""
    train_keys = {(r.dataset, r.split, r.id) for r in train_records}

    if eval_records:
        eval_keys = {(r.dataset, r.split, r.id) for r in eval_records}
        overlap = sorted(train_keys & eval_keys)
        if overlap:
            sample = overlap[0]
            raise ValueError(
                f"training records overlap train-time eval on {len(overlap)} story id(s) "
                f"(e.g. {sample[0]}/{sample[1]} id={sample[2]!r})"
            )

    for ds in sorted({r.dataset for r in train_records}):
        cal_name, cal_keys = _calibration_keys(cfg, ds)
        cal_overlap = sorted(train_keys & cal_keys)
        if cal_overlap:
            sample = cal_overlap[0]
            raise ValueError(
                f"training records overlap eval.calibration_subset[{ds!r}]={cal_name!r} "
                f"on {len(cal_overlap)} story id(s) (e.g. id={sample[2]!r})"
            )


def load_train_records(cfg: ExperimentConfig) -> list[StoryRecord]:
    """Load training ``StoryRecord`` items from ``cfg.train.train_split``.

    Requires an explicit committed ``cfg.train.train_subset`` list (refusing ``None`` and
    ``full``), refuses ``aesop`` and held-out test splits, and checks calibration overlap.
    """
    subset = cfg.train.train_subset
    if not subset or subset == "full":
        raise ValueError(
            "train.train_subset is required for training (refusing None/'full' to prevent "
            "leaking held-out dev/test stories); pass a committed split tag such as "
            "--set train.train_subset=5265 or --set train.train_subset=1000"
        )

    split = cfg.train.train_split
    records: list[StoryRecord] = []
    for ds in cfg.data.datasets:
        _assert_trainable_dataset(ds, purpose="training")
        _assert_not_final_split(cfg, ds, split, purpose="training")
        split_records = read_split_records(cfg, ds, split)
        records.extend(_filter_by_subset(cfg, ds, split, split_records, subset))
    if not records:
        raise ValueError("no training records found")
    check_train_leakage(cfg, records)
    return records


def resolve_eval_split(cfg: ExperimentConfig, dataset: str) -> str:
    """Return the train-time validation split for ``dataset`` from ``cfg.train.eval_split``."""
    raw = cfg.train.eval_split
    if isinstance(raw, str):
        if not raw:
            raise ValueError(
                "train.eval_split is empty while train.eval_steps > 0; "
                "set train.eval_split or pass --set train.eval_steps=0 to train without validation"
            )
        return raw
    if not raw:
        raise ValueError(
            "train.eval_split is empty while train.eval_steps > 0; "
            "set train.eval_split or pass --set train.eval_steps=0 to train without validation"
        )
    split = raw.get(dataset)
    if not split:
        raise ValueError(
            f"train.eval_split has no entry for {dataset!r} (got {raw!r}); "
            "add every training dataset or pass --set train.eval_steps=0 "
            "to train without validation"
        )
    return split


def load_eval_records(cfg: ExperimentConfig) -> list[StoryRecord]:
    """Load dev-time validation records from ``cfg.train.eval_split``.

    ``cfg.train.eval_split`` may be one split name (``"val"`` / ``"train"``) or a per-dataset
    mapping (``{"vist": "val", "vwp": "train"}``) for mixed-dataset training. Blocks ``aesop``
    and any Frozen Test split. Set ``train.eval_steps = 0`` to disable train-time evaluation;
    otherwise a missing split, subset file, or empty eval set fails loudly so validation is
    never skipped by mistake.
    """
    if cfg.train.eval_steps <= 0:
        return []
    records: list[StoryRecord] = []
    for ds in cfg.data.datasets:
        split = resolve_eval_split(cfg, ds)
        _assert_trainable_dataset(ds, purpose="train-time evaluation")
        _assert_not_final_split(cfg, ds, split, purpose="train-time evaluation")
        try:
            split_records = read_split_records(cfg, ds, split)
            records.extend(_filter_by_subset(cfg, ds, split, split_records, cfg.data.subset))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"{exc} (pass --set train.eval_steps=0 to train without validation)"
            ) from exc
    if not records:
        raise ValueError(
            f"no train-time eval records found for {cfg.data.datasets}/{cfg.train.eval_split}/"
            f"{cfg.data.subset} (pass --set train.eval_steps=0 to train without validation)"
        )
    return records


# ---------------------------------------------------------------- chat formatting & masking


def build_train_messages(
    image_paths: Sequence[str | Path], prompt_text: str, story: str
) -> list[dict[str, Any]]:
    """Build a 2-turn Qwen3-VL conversation with ordered images + prompt + target story."""
    messages = build_messages(image_paths, prompt_text)
    messages.append({"role": "assistant", "content": [{"type": "text", "text": story}]})
    return messages


def assistant_header_ids(processor: Any) -> list[int]:
    """Derive the token IDs emitted by ``add_generation_prompt=True`` before assistant text."""
    probe = [{"role": "user", "content": [{"type": "text", "text": "__p13_probe__"}]}]
    without_gen = processor.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
    with_gen = processor.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
    if not with_gen.startswith(without_gen) or len(with_gen) <= len(without_gen):
        raise ValueError("chat template did not append a generation header for assistant turn")
    header = with_gen[len(without_gen) :]
    tokenizer = getattr(processor, "tokenizer", processor)
    header_ids = [int(x) for x in tokenizer.encode(header, add_special_tokens=False)]
    if not header_ids:
        raise ValueError("assistant generation header tokenized to an empty sequence")
    return header_ids


def find_assistant_start(token_ids: Sequence[int], header_ids: Sequence[int]) -> int:
    """Return the index right after the last occurrence of ``header_ids`` in ``token_ids``."""
    h_len = len(header_ids)
    if h_len == 0 or len(token_ids) < h_len:
        raise ValueError("token sequence is shorter than assistant header")
    target = [int(x) for x in header_ids]
    seq = [int(x) for x in token_ids]
    for idx in range(len(seq) - h_len, -1, -1):
        if seq[idx : idx + h_len] == target:
            return idx + h_len
    raise ValueError("assistant header tokens not found in tokenized sequence")


def mask_prompt_labels(
    input_ids: Sequence[Sequence[int]],
    attention_mask: Sequence[Sequence[int]],
    header_ids: Sequence[int],
    *,
    max_seq_len: int | None = None,
) -> tuple[list[list[int]], int]:
    """Mask prompt, image, header, and pad tokens with ``-100``; safely cap ``max_seq_len``."""
    if not input_ids:
        return [], 0
    if len(input_ids) != len(attention_mask):
        raise ValueError("input_ids and attention_mask batch sizes do not match")
    if max_seq_len is not None and max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")

    seq_len = len(input_ids[0])
    labels: list[list[int]] = []

    for row_ids, row_mask in zip(input_ids, attention_mask, strict=True):
        if len(row_ids) != seq_len or len(row_mask) != seq_len:
            raise ValueError("all batch rows must have identical padded length")
        mask_vals = [int(m) for m in row_mask]
        first_zero = next((j for j, m in enumerate(mask_vals) if m == 0), seq_len)
        if any(m != 0 for m in mask_vals[first_zero:]):
            raise ValueError("expected right-padded attention_mask, got active token after padding")
        active_end = first_zero
        if active_end == 0:
            raise ValueError("empty sequence in batch (no active tokens)")

        start = find_assistant_start(row_ids[:active_end], header_ids)
        if start >= active_end:
            raise ValueError("no assistant story tokens found after assistant header")
        if max_seq_len is not None and active_end > max_seq_len and start >= max_seq_len:
            raise ValueError(
                f"prompt and image tokens ({start}) exceed train.max_seq_len={max_seq_len}; "
                "lower data.max_image_side or raise train.max_seq_len"
            )

        labels.append(
            [
                IGNORE_INDEX if (j < start or mask_vals[j] == 0) else int(row_ids[j])
                for j in range(seq_len)
            ]
        )

    cut_len = min(seq_len, max_seq_len) if max_seq_len is not None else seq_len
    return [row[:cut_len] for row in labels], cut_len


def decode_batch_labels(batch: dict[str, Any], processor: Any) -> list[tuple[str, str]]:
    """Decode each batch row into ``(masked_prompt_prefix, supervised_target)`` strings.

    Useful on a real GPU smoke test to confirm that unmasked labels decode to the exact
    ``story + <|im_end|>`` target and the masked prefix matches generation's prompt.
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    raw_ids = batch["input_ids"]
    raw_mask = batch["attention_mask"]
    raw_labels = batch["labels"]
    ids_rows = raw_ids.tolist() if hasattr(raw_ids, "tolist") else list(raw_ids)
    mask_rows = raw_mask.tolist() if hasattr(raw_mask, "tolist") else list(raw_mask)
    label_rows = raw_labels.tolist() if hasattr(raw_labels, "tolist") else list(raw_labels)

    decoded: list[tuple[str, str]] = []
    for row_ids, row_mask, row_labels in zip(ids_rows, mask_rows, label_rows, strict=True):
        prefix_ids = [
            int(tok)
            for tok, m, lbl in zip(row_ids, row_mask, row_labels, strict=True)
            if int(m) == 1 and int(lbl) == IGNORE_INDEX
        ]
        target_ids = [
            int(lbl)
            for m, lbl in zip(row_mask, row_labels, strict=True)
            if int(m) == 1 and int(lbl) != IGNORE_INDEX
        ]
        decoded.append(
            (
                tokenizer.decode(prefix_ids, skip_special_tokens=False),
                tokenizer.decode(target_ids, skip_special_tokens=False),
            )
        )
    return decoded


# ---------------------------------------------------------------- dataset & collator


class StoryDataset:
    """Minimal map-style dataset wrapping :class:`StoryRecord` items."""

    def __init__(self, records: Sequence[StoryRecord]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> StoryRecord:
        return self.records[idx]


def _open_rgb_images(paths: Sequence[str | Path]) -> list[Image.Image]:
    """Open each path and copy as an in-memory RGB image so file handles close immediately."""
    images: list[Image.Image] = []
    for p in paths:
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
    return images


class VLMDataCollator:
    """Collate ``StoryRecord`` batches for causal-LM training with assistant-only labels.

    Temporarily sets ``processor.tokenizer.padding_side = "right"`` while tokenizing each
    batch and restores the original ``padding_side`` immediately afterwards.
    """

    def __init__(
        self,
        processor: Any,
        prompt_text: str,
        *,
        max_seq_len: int | None = None,
    ) -> None:
        self.processor = processor
        self.prompt_text = prompt_text
        self.max_seq_len = max_seq_len
        self.header_ids = assistant_header_ids(processor)
        self.n_sequences = 0
        self.n_truncated = 0

    def __call__(self, records: Sequence[StoryRecord]) -> dict[str, Any]:
        full_texts: list[str] = []
        flat_images: list[Image.Image] = []
        tokenizer = getattr(self.processor, "tokenizer", None)
        orig_padding_side = getattr(tokenizer, "padding_side", None)
        if tokenizer is not None:
            tokenizer.padding_side = "right"
        try:
            for rec in records:
                messages = build_train_messages(rec.images, self.prompt_text, rec.story)
                full_texts.append(
                    self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=False
                    )
                )
                flat_images.extend(_open_rgb_images(rec.images))
            batch = dict(
                self.processor(
                    text=full_texts,
                    images=flat_images,
                    padding=True,
                    return_tensors="pt",
                )
            )
        finally:
            if tokenizer is not None and orig_padding_side is not None:
                tokenizer.padding_side = orig_padding_side
            for im in flat_images:
                im.close()

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        ids_list = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        mask_list = (
            attention_mask.tolist() if hasattr(attention_mask, "tolist") else list(attention_mask)
        )

        labels, cut_len = mask_prompt_labels(
            ids_list,
            mask_list,
            self.header_ids,
            max_seq_len=self.max_seq_len,
        )

        self.n_sequences += len(records)
        if self.max_seq_len is not None:
            self.n_truncated += sum(
                1 for row_mask in mask_list if sum(int(m) for m in row_mask) > self.max_seq_len
            )

        batch_size = len(records)
        orig_len = len(ids_list[0]) if ids_list else 0
        if cut_len < orig_len:
            for key, val in list(batch.items()):
                if key in _VISION_BATCH_KEYS:
                    continue
                shape = getattr(val, "shape", None)
                if shape == (batch_size, orig_len):
                    batch[key] = val[:, :cut_len]

        if hasattr(input_ids, "new_tensor"):
            import torch

            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        else:
            batch["labels"] = labels
        return batch


# ---------------------------------------------------------------- LoRA, resume & Trainer config


def build_lora_kwargs(cfg: ExperimentConfig) -> dict[str, Any]:
    """Build ``peft.LoraConfig`` kwargs from ``cfg.lora``, freezing ``visual`` by default."""
    if cfg.lora.train_vision_tower:
        targets = list(dict.fromkeys([*cfg.lora.target_modules, *DEFAULT_VISION_TARGET_MODULES]))
        exclude: str | None = None
    else:
        targets = list(cfg.lora.target_modules)
        exclude = VISION_EXCLUDE_PATTERN
    return {
        "r": cfg.lora.r,
        "lora_alpha": cfg.lora.alpha,
        "lora_dropout": cfg.lora.dropout,
        "target_modules": targets,
        "exclude_modules": exclude,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }


def build_training_args_kwargs(
    cfg: ExperimentConfig,
    plan: LoadPlan,
    *,
    output_dir: Path,
    has_eval: bool,
    supported_params: Collection[str] | None = None,
) -> dict[str, Any]:
    """Build ``transformers.TrainingArguments`` kwargs adapted to hardware and version."""
    bf16 = plan.device == "cuda" and plan.dtype == "bfloat16"
    fp16 = plan.device == "cuda" and plan.dtype == "float16"
    optim = "paged_adamw_8bit" if plan.load_in_4bit else "adamw_torch"
    do_eval = has_eval and cfg.train.eval_steps > 0
    do_save = cfg.train.save_steps > 0

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "seed": cfg.experiment.seed,
        "data_seed": cfg.experiment.seed,
        "per_device_train_batch_size": cfg.train.per_device_batch_size,
        "per_device_eval_batch_size": cfg.train.per_device_batch_size,
        "gradient_accumulation_steps": cfg.train.grad_accum,
        "learning_rate": cfg.train.learning_rate,
        "num_train_epochs": cfg.train.epochs,
        "max_steps": cfg.train.max_steps,
        "lr_scheduler_type": cfg.train.lr_scheduler,
        "bf16": bf16,
        "fp16": fp16,
        "optim": optim,
        "gradient_checkpointing": cfg.train.gradient_checkpointing,
        "logging_steps": min(10, max(1, cfg.train.save_steps)) if do_save else 10,
        "save_strategy": "steps" if do_save else "no",
        "max_grad_norm": 1.0,
        "remove_unused_columns": False,
        "dataloader_pin_memory": plan.device == "cuda",
        "report_to": "wandb" if cfg.logging.wandb else "none",
    }
    if cfg.train.gradient_checkpointing:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if do_save:
        kwargs["save_steps"] = cfg.train.save_steps

    if supported_params is None or "warmup_ratio" in supported_params:
        kwargs["warmup_ratio"] = cfg.train.warmup_ratio
    else:
        kwargs["warmup_steps"] = cfg.train.warmup_ratio

    eval_key = (
        "eval_strategy"
        if supported_params is None or "eval_strategy" in supported_params
        else "evaluation_strategy"
    )
    kwargs[eval_key] = "steps" if do_eval else "no"
    if do_eval:
        kwargs["eval_steps"] = cfg.train.eval_steps

    if do_eval and do_save:
        if cfg.train.save_steps % cfg.train.eval_steps == 0:
            kwargs["load_best_model_at_end"] = True
            kwargs["metric_for_best_model"] = "eval_loss"
            kwargs["greater_is_better"] = False
        else:
            log.warning(
                "train.save_steps=%d is not a multiple of train.eval_steps=%d; "
                "keeping all checkpoints with load_best_model_at_end=False",
                cfg.train.save_steps,
                cfg.train.eval_steps,
            )

    return kwargs


def estimate_total_steps(cfg: ExperimentConfig, n_train: int) -> int:
    """Estimate total optimizer steps for single-device Trainer (matching HF ceil math)."""
    if n_train <= 0:
        raise ValueError(f"n_train must be > 0, got {n_train}")
    if cfg.train.max_steps > 0:
        return cfg.train.max_steps
    steps_per_epoch = max(1, math.ceil(n_train / cfg.effective_batch_size))
    return max(1, math.ceil(cfg.train.epochs * steps_per_epoch))


def warn_eval_schedule(cfg: ExperimentConfig, n_train: int, *, has_eval: bool) -> int:
    """Warn if eval/save steps will skip validation or leave the last step unevaluated."""
    total_steps = estimate_total_steps(cfg, n_train)
    if not has_eval or cfg.train.eval_steps <= 0:
        return total_steps

    eval_steps = cfg.train.eval_steps
    save_steps = cfg.train.save_steps
    if total_steps < eval_steps:
        log.warning(
            "estimated total steps (%d) < train.eval_steps (%d): no validation will run "
            "during training",
            total_steps,
            eval_steps,
        )
    elif total_steps % eval_steps != 0:
        last_eval = (total_steps // eval_steps) * eval_steps
        log.warning(
            "estimated total steps (%d) is not a multiple of train.eval_steps (%d): "
            "last validation runs at step %d, leaving %d final step(s) unevaluated",
            total_steps,
            eval_steps,
            last_eval,
            total_steps - last_eval,
        )
    elif (
        save_steps > 0
        and save_steps != eval_steps
        and save_steps % eval_steps == 0
        and (total_steps < save_steps or total_steps % save_steps != 0)
    ):
        last_saved = (total_steps // save_steps) * save_steps
        log.warning(
            "estimated total steps (%d) is not a multiple of train.save_steps (%d): "
            "with load_best_model_at_end=True, the last candidate checkpoint is at step %d",
            total_steps,
            save_steps,
            last_saved,
        )
    return total_steps


def _resume_fingerprint(cfg: ExperimentConfig) -> dict[str, Any]:
    """Config dict used for resume checks, ignoring ``hub`` and ``logging``."""
    return {k: v for k, v in cfg.to_dict().items() if k not in _RESUME_IGNORED_SECTIONS}


def verify_resume_config(cfg: ExperimentConfig, checkpoints_dir: Path, resolved_path: Path) -> bool:
    """Return True if valid matching checkpoints exist to resume from; fail on mismatch.

    Ignores ``hub`` and ``logging`` sections so a finished run can be resumed to push an
    adapter to the Hub or change logging settings without re-training.
    """
    has_ckpt = checkpoints_dir.is_dir() and any(checkpoints_dir.glob("checkpoint-*"))
    if not has_ckpt:
        return False
    if not resolved_path.is_file():
        raise RuntimeError(
            f"cannot resume {cfg.run_dir}: checkpoints exist in {checkpoints_dir} but "
            f"{resolved_path} is missing; use a new experiment.name or delete {cfg.run_dir}"
        )
    raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RuntimeError(f"cannot resume {cfg.run_dir}: {resolved_path} is not a YAML mapping")
    existing = _resume_fingerprint(parse_config_dict(raw))
    if existing != _resume_fingerprint(cfg):
        raise RuntimeError(
            f"cannot resume {cfg.run_dir}: {resolved_path} does not match current config; "
            f"use a new experiment.name or delete {cfg.run_dir}"
        )
    return True


# ---------------------------------------------------------------- runtime training & saving


def _apply_lora(model: Any, cfg: ExperimentConfig, plan: LoadPlan) -> Any:
    """Prepare the frozen base model for QLoRA/LoRA and wrap with trainable adapters."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if plan.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.train.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif cfg.train.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model = get_peft_model(model, LoraConfig(**build_lora_kwargs(cfg)))

    if plan.dtype == "float16":
        for param in model.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = (100.0 * trainable / total) if total else 0.0
    log.info("trainable parameters: %d / %d (%.3f%%)", trainable, total, pct)
    return model


def push_adapter_to_hub(adapter_dir: Path, repo_id: str, *, private: bool = True) -> None:
    """Upload the trained adapter directory to a private Hugging Face Hub repository."""
    if not private:
        raise ValueError("adapter repositories must stay private (hub.private=true)")
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(adapter_dir), repo_id=repo_id, repo_type="model")
    log.info("pushed private adapter to Hugging Face Hub: %s", repo_id)


def _log_peak_vram() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        log.info("peak GPU memory allocated: %.2f GB", torch.cuda.max_memory_allocated() / 1e9)


def train(
    cfg: ExperimentConfig,
    *,
    loader: Callable[[ExperimentConfig], tuple[Any, Any]] = load_model,
    peft_builder: Callable[[Any, ExperimentConfig, LoadPlan], Any] = _apply_lora,
    trainer_factory: Callable[..., Any] | None = None,
    hub_pusher: Callable[..., None] = push_adapter_to_hub,
    plan: LoadPlan | None = None,
) -> Path:
    """Train a LoRA/QLoRA adapter on SIS stories; return the local adapter directory."""
    if cfg.model.adapter is not None:
        raise ValueError(
            f"model.adapter={cfg.model.adapter!r} is set; clear it before starting SFT training"
        )
    if cfg.hub.push_adapter and not cfg.hub.private:
        raise ValueError("hub.private must be true when hub.push_adapter is enabled")

    set_seed(cfg.experiment.seed)
    load_plan = plan if plan is not None else resolve_load_plan(cfg)
    prompt_text = get_prompt(cfg.prompt.train_id, cfg.prompt.file)

    checkpoints_dir = cfg.run_dir / "checkpoints"
    adapter_dir = cfg.run_dir / "adapter"
    resolved_path = cfg.run_dir / "resolved_config.yaml"
    has_ckpt = verify_resume_config(cfg, checkpoints_dir, resolved_path)

    train_records = load_train_records(cfg)
    eval_records = load_eval_records(cfg)
    check_train_leakage(cfg, train_records, eval_records)

    if isinstance(cfg.train.eval_split, dict):
        eval_desc = ",".join(
            f"{ds}/{cfg.train.eval_split.get(ds, '?')}" for ds in cfg.data.datasets
        )
    else:
        eval_desc = f"{','.join(cfg.data.datasets)}/{cfg.train.eval_split}"
    log.info(
        "training records: %d (%s/%s/%s); eval records: %d (%s/%s)",
        len(train_records),
        ",".join(cfg.data.datasets),
        cfg.train.train_split,
        cfg.train.train_subset,
        len(eval_records),
        eval_desc,
        cfg.data.subset,
    )
    warn_eval_schedule(cfg, len(train_records), has_eval=bool(eval_records))

    if loader is load_model:
        model, processor = load_model(cfg, plan=load_plan)
    else:
        model, processor = loader(cfg)

    if hasattr(model, "train"):
        model.train()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model = peft_builder(model, cfg, load_plan)

    collator = VLMDataCollator(processor, prompt_text, max_seq_len=cfg.train.max_seq_len)
    train_ds = StoryDataset(train_records)
    eval_ds = StoryDataset(eval_records) if eval_records else None

    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    wandb_run = init_wandb(cfg, "train")
    try:
        if trainer_factory is not None:
            args_kwargs = build_training_args_kwargs(
                cfg,
                load_plan,
                output_dir=checkpoints_dir,
                has_eval=eval_ds is not None,
                supported_params=None,
            )
            trainer = trainer_factory(
                model=model,
                args_kwargs=args_kwargs,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                data_collator=collator,
                processing_class=processor,
            )
        else:
            from transformers import Trainer, TrainingArguments

            ta_params = inspect.signature(TrainingArguments.__init__).parameters
            args_kwargs = build_training_args_kwargs(
                cfg,
                load_plan,
                output_dir=checkpoints_dir,
                has_eval=eval_ds is not None,
                supported_params=ta_params,
            )
            trainer = Trainer(
                model=model,
                args=TrainingArguments(**args_kwargs),
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                data_collator=collator,
                processing_class=processor,
            )

        trainer.train(resume_from_checkpoint=True if has_ckpt else None)
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    if collator.n_truncated:
        log.warning(
            "collated sequences hitting max_seq_len=%d: %d / %d",
            cfg.train.max_seq_len,
            collator.n_truncated,
            collator.n_sequences,
        )
    else:
        log.info(
            "collated sequences hitting max_seq_len=%d: 0 / %d",
            cfg.train.max_seq_len,
            collator.n_sequences,
        )

    state = getattr(trainer, "state", None)
    best_ckpt = getattr(state, "best_model_checkpoint", None)
    best_metric = getattr(state, "best_metric", None)
    if best_ckpt is not None:
        metric_str = (
            f"{best_metric:.4f}"
            if isinstance(best_metric, int | float) and not isinstance(best_metric, bool)
            else str(best_metric)
        )
        log.info("loaded best checkpoint: %s (eval_loss=%s)", best_ckpt, metric_str)
    elif args_kwargs.get("load_best_model_at_end"):
        log.warning(
            "load_best_model_at_end was enabled, but no best checkpoint was recorded; "
            "saving final model weights"
        )

    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_target = getattr(trainer, "model", None) or model
    save_target.save_pretrained(adapter_dir)
    log.info("saved LoRA adapter to %s and resolved config to %s", adapter_dir, resolved_path)

    if cfg.hub.push_adapter:
        assert cfg.hub.repo_id is not None
        hub_pusher(adapter_dir, cfg.hub.repo_id, private=True)

    _log_peak_vram()
    return adapter_dir
