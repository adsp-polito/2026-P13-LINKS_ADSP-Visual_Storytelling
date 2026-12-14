"""LoRA / QLoRA supervised fine-tuning on SIS stories.

Owner: Behrad.

Design highlights:

* Pure helpers (:func:`load_train_records`, :func:`load_eval_records`,
  :func:`build_train_messages`, :func:`assistant_header_ids`, :func:`find_assistant_start`,
  :func:`mask_prompt_labels`, :func:`build_lora_kwargs`, :func:`build_training_args_kwargs`)
  have no ``torch`` dependency so they run in CPU-only CI.
* :class:`VLMDataCollator` switches tokenizer padding to the right, masks prompt, image,
  assistant-header, and padding tokens with ``-100`` so loss is computed only on the story,
  and truncates safely without cutting visual tokens.
* :func:`train` freezes the base model (and ``model.visual`` unless
  ``cfg.lora.train_vision_tower`` is set), applies QLoRA or LoRA, trains via
  ``transformers.Trainer``, saves the adapter and resolved config to ``cfg.run_dir``, and
  optionally pushes privately to the Hugging Face Hub.
"""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from p13.common.config import ExperimentConfig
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


# ---------------------------------------------------------------- data & leakage guards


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


def load_train_records(cfg: ExperimentConfig) -> list[StoryRecord]:
    """Load training ``StoryRecord`` items from ``cfg.train.train_split``."""
    split = cfg.train.train_split
    records: list[StoryRecord] = []
    for ds in cfg.data.datasets:
        _assert_not_final_split(cfg, ds, split, purpose="training")
        split_records = read_split_records(cfg, ds, split)
        records.extend(_filter_by_subset(cfg, ds, split, split_records, cfg.train.train_subset))
    if not records:
        raise ValueError("no training records found")
    return records


def load_eval_records(cfg: ExperimentConfig) -> list[StoryRecord]:
    """Load dev-time validation records from ``cfg.train.eval_split`` if available.

    Blocks any Frozen Test split via :func:`_assert_not_final_split`. If the validation split
    or subset file is missing on disk, logs a warning and returns ``[]`` so train-only smoke
    runs still work.
    """
    split = cfg.train.eval_split
    if cfg.train.eval_steps <= 0 or not split:
        return []
    records: list[StoryRecord] = []
    for ds in cfg.data.datasets:
        _assert_not_final_split(cfg, ds, split, purpose="train-time evaluation")
        try:
            split_records = read_split_records(cfg, ds, split)
            records.extend(_filter_by_subset(cfg, ds, split, split_records, cfg.data.subset))
        except FileNotFoundError as exc:
            log.warning("skipping train-time eval for %s/%s: %s", ds, split, exc)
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
    """Collate ``StoryRecord`` batches for causal-LM training with assistant-only labels."""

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
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "right"
        self.header_ids = assistant_header_ids(processor)

    def __call__(self, records: Sequence[StoryRecord]) -> dict[str, Any]:
        full_texts: list[str] = []
        flat_images: list[Image.Image] = []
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

        batch_size = len(records)
        orig_len = len(ids_list[0]) if ids_list else 0
        if cut_len < orig_len:
            for key, val in list(batch.items()):
                shape = getattr(val, "shape", None)
                if shape == (batch_size, orig_len):
                    batch[key] = val[:, :cut_len]

        if hasattr(input_ids, "new_tensor"):
            import torch

            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        else:
            batch["labels"] = labels
        return batch


# ---------------------------------------------------------------- LoRA & Trainer config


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
        kwargs["save_total_limit"] = 2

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

    return kwargs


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

    set_seed(cfg.experiment.seed)
    load_plan = plan if plan is not None else resolve_load_plan(cfg)
    prompt_text = get_prompt(cfg.prompt.train_id, cfg.prompt.file)
    train_records = load_train_records(cfg)
    eval_records = load_eval_records(cfg)

    log.info(
        "training records: %d (%s/%s); eval records: %d (%s/%s)",
        len(train_records),
        ",".join(cfg.data.datasets),
        cfg.train.train_split,
        len(eval_records),
        ",".join(cfg.data.datasets),
        cfg.train.eval_split,
    )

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

    checkpoints_dir = cfg.run_dir / "checkpoints"
    adapter_dir = cfg.run_dir / "adapter"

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

        has_ckpt = checkpoints_dir.is_dir() and any(checkpoints_dir.glob("checkpoint-*"))
        trainer.train(resume_from_checkpoint=True if has_ckpt else None)
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_target = getattr(trainer, "model", None) or model
    save_target.save_pretrained(adapter_dir)

    resolved_path = cfg.run_dir / "resolved_config.yaml"
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    log.info("saved LoRA adapter to %s and resolved config to %s", adapter_dir, resolved_path)

    if cfg.hub.push_adapter:
        if not cfg.hub.private:
            raise ValueError("hub.private must be true when hub.push_adapter is enabled")
        assert cfg.hub.repo_id is not None
        hub_pusher(adapter_dir, cfg.hub.repo_id, private=True)

    _log_peak_vram()
    return adapter_dir
