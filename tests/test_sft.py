"""Tests for LoRA/QLoRA SFT training (CPU-only, no model downloads)."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from p13.common.config import ExperimentConfig, load_config, parse_config_dict
from p13.common.jsonl import write_jsonl
from p13.common.schema import StoryRecord
from p13.common.subset import write_ids
from p13.infer.generate import build_messages
from p13.infer.model_loading import plan_load
from p13.train.sft import (
    DEFAULT_VISION_TARGET_MODULES,
    IGNORE_INDEX,
    VISION_EXCLUDE_PATTERN,
    VLMDataCollator,
    _apply_lora,
    assistant_header_ids,
    build_lora_kwargs,
    build_train_messages,
    build_training_args_kwargs,
    find_assistant_start,
    load_eval_records,
    load_train_records,
    mask_prompt_labels,
    train,
)


def _make_images(root: Path, names: list[str]) -> list[str]:
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for name in names:
        p = img_dir / f"{name}.jpg"
        Image.new("RGB", (32, 32), "green").save(p)
        paths.append(p.as_posix())
    return paths


def _write_records(
    root: Path,
    dataset: str,
    split: str,
    ids: list[str],
    *,
    use_sets_dir: bool = False,
) -> list[StoryRecord]:
    records = [
        StoryRecord(
            id=sid,
            dataset=dataset,
            split=split,
            images=_make_images(root, [f"{dataset}_{split}_{sid}_{i}" for i in range(3)]),
            story=f"story {sid} happened . then it ended .",
        )
        for sid in ids
    ]
    if use_sets_dir:
        set_dir = root / "sets" / dataset / "set_01"
        set_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(set_dir / "stories.jsonl", records)
    else:
        write_jsonl(root / "processed" / f"{dataset}_{split}.jsonl", records)
    return records


def _make_cfg(root: Path, **overrides) -> ExperimentConfig:
    prompts_file = root / "prompts.yaml"
    if not prompts_file.exists():
        prompts_file.write_text(
            "prompts:\n  P1:\n    text: Write a grounded story.\n",
            encoding="utf-8",
        )
    raw: dict = {
        "experiment": {"id": "E1", "name": "test_sft", "seed": 42},
        "model": {"name": "Qwen/Qwen3-VL-2B-Instruct", "load_in_4bit": False, "dtype": "bfloat16"},
        "data": {
            "datasets": ["vist"],
            "split": "val",
            "jsonl_dir": str(root / "processed"),
            "image_dir": str(root / "images"),
            "splits_dir": str(root / "splits"),
            "subset": "dev2",
            "dev_subset_size": 2,
            "max_image_side": 448,
        },
        "prompt": {"file": str(prompts_file), "ids": ["P1"], "train_id": "P1"},
        "train": {
            "per_device_batch_size": 1,
            "grad_accum": 2,
            "epochs": 1.0,
            "eval_steps": 10,
            "save_steps": 10,
            "max_seq_len": 256,
        },
        "output": {"dir": str(root / "outputs")},
    }
    for section, vals in overrides.items():
        if isinstance(vals, dict) and isinstance(raw.get(section), dict):
            raw[section].update(vals)
        else:
            raw[section] = vals
    return parse_config_dict(raw)


class _FakeSliceable2D:
    """Minimal 2D tensor stand-in supporting ``.shape``, ``.tolist()``, and ``[:, :k]``."""

    def __init__(self, rows: list[list[int]]):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def tolist(self) -> list[list[int]]:
        return [list(r) for r in self.rows]

    def __getitem__(self, key):
        row_slice, col_slice = key
        assert row_slice == slice(None)
        return _FakeSliceable2D([r[col_slice] for r in self.rows])


class _FakeVisualTensor:
    """Stand-in for ``pixel_values`` / ``image_grid_thw`` whose leading dim is not batch_size."""

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape


class _FakeTrainTokenizer:
    def __init__(self):
        self.padding_side = "left"
        self._header = "<|im_start|>assistant\n"
        self._vocab = {
            "<|im_start|>": 10,
            "assistant": 11,
            "\n": 12,
            "<|im_end|>": 13,
        }

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        if text == self._header:
            return [10, 11, 12]
        return [100 + (ord(ch) % 50) for ch in text]


class _FakeTrainProcessor:
    def __init__(self):
        self.tokenizer = _FakeTrainTokenizer()
        self.calls: list[tuple[list[str], int]] = []

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False) -> str:
        assert not tokenize
        user_content = messages[0]["content"]
        n_img = sum(1 for item in user_content if item["type"] == "image")
        prompt_text = next(item["text"] for item in user_content if item["type"] == "text")
        rendered = f"<imgs={n_img}>{prompt_text}<|im_end|>\n"
        if add_generation_prompt:
            return rendered + "<|im_start|>assistant\n"
        if len(messages) > 1:
            story_text = messages[1]["content"][0]["text"]
            rendered += f"<|im_start|>assistant\n{story_text}<|im_end|>\n"
        return rendered

    def __call__(self, *, text, images, padding=True, return_tensors="pt"):
        assert padding is True and return_tensors == "pt"
        self.calls.append((list(text), len(images)))
        # Ensure all images are still open inside processor()
        for im in images:
            im.load()
        seqs: list[list[int]] = []
        for t in text:
            head, tail = t.split("<|im_start|>assistant\n", 1)
            story_part = tail.removesuffix("<|im_end|>\n")
            prompt_ids = [20 + (i % 10) for i in range(max(4, len(head) // 8))]
            story_ids = [200 + (i % 30) for i in range(max(3, len(story_part) // 4))]
            seqs.append([*prompt_ids, 10, 11, 12, *story_ids, 13])

        max_len = max(len(s) for s in seqs)
        padded_ids = [s + [0] * (max_len - len(s)) for s in seqs]
        padded_mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
        mm_types = [[1 if tok < 10 else 0 for tok in row] for row in padded_ids]
        return {
            "input_ids": _FakeSliceable2D(padded_ids),
            "attention_mask": _FakeSliceable2D(padded_mask),
            "mm_token_type_ids": _FakeSliceable2D(mm_types),
            "pixel_values": _FakeVisualTensor((len(images) * 4, 16)),
            "image_grid_thw": _FakeVisualTensor((len(images), 3)),
        }


# ---------------------------------------------------------------- messages & masking


def test_build_train_messages_matches_inference_user_turn():
    imgs = ["a.jpg", "b.jpg", "c.jpg"]
    train_msgs = build_train_messages(imgs, "Write a story.", "A dog ran.")
    assert train_msgs[0] == build_messages(imgs, "Write a story.")[0]
    assert train_msgs[1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "A dog ran."}],
    }
    assert len(train_msgs) == 2


def test_mask_prompt_labels_masks_prompt_header_and_right_pad():
    proc = _FakeTrainProcessor()
    header = assistant_header_ids(proc)
    assert header == [10, 11, 12]
    assert find_assistant_start([5, 6, 10, 11, 12, 50, 51], header) == 5

    # Row 0: 3 prompt tokens + 3 header tokens + 3 story/EOS tokens + 2 right-pad
    # Row 1: 2 prompt tokens + 3 header tokens + 6 story/EOS tokens + 0 pad
    input_ids = [
        [91, 92, 93, 10, 11, 12, 201, 202, 13, 0, 0],
        [81, 82, 10, 11, 12, 301, 302, 303, 304, 305, 13],
    ]
    attention_mask = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]
    labels, cut_len = mask_prompt_labels(input_ids, attention_mask, header)
    assert cut_len == 11
    assert labels[0] == [IGNORE_INDEX] * 6 + [201, 202, 13, IGNORE_INDEX, IGNORE_INDEX]
    assert labels[1] == [IGNORE_INDEX] * 5 + [301, 302, 303, 304, 305, 13]


def test_mask_prompt_labels_validation_and_safe_truncation():
    header = [10, 11, 12]

    # Left-padding must be rejected.
    with pytest.raises(ValueError, match="right-padded"):
        mask_prompt_labels([[0, 10, 11, 12, 50]], [[0, 1, 1, 1, 1]], header)

    # Missing header must be rejected.
    with pytest.raises(ValueError, match="assistant header"):
        mask_prompt_labels([[1, 2, 3, 4]], [[1, 1, 1, 1]], header)

    # Empty assistant turn (nothing after header) must be rejected.
    with pytest.raises(ValueError, match="no assistant story tokens"):
        mask_prompt_labels([[1, 2, 10, 11, 12]], [[1, 1, 1, 1, 1]], header)

    # Truncating inside the story tail succeeds cleanly.
    labels, cut_len = mask_prompt_labels(
        [[1, 2, 10, 11, 12, 201, 202, 203, 13]],
        [[1, 1, 1, 1, 1, 1, 1, 1, 1]],
        header,
        max_seq_len=7,
    )
    assert cut_len == 7
    assert labels == [[IGNORE_INDEX] * 5 + [201, 202]]

    # Truncating before assistant tokens start (into prompt/images) must fail loudly.
    with pytest.raises(ValueError, match=r"exceed train\.max_seq_len=4"):
        mask_prompt_labels(
            [[1, 2, 10, 11, 12, 201, 13]],
            [[1, 1, 1, 1, 1, 1, 1]],
            header,
            max_seq_len=4,
        )


def test_vlm_data_collator_sets_right_padding_closes_images_and_slices_seq_tensors(
    tmp_path, monkeypatch
):
    opened: list[Image.Image] = []
    real_open = Image.open

    class _TrackedImage:
        def __init__(self, im: Image.Image):
            self._im = im
            self.closed = False
            opened.append(self)

        def __enter__(self):
            return self._im

        def __exit__(self, *args):
            self._im.close()

    # Track the converted RGB copies returned by _open_rgb_images via PIL.Image.Image.close.
    closed_count = 0
    real_convert = Image.Image.convert

    def tracked_convert(self, mode=None, *args, **kwargs):
        out = real_convert(self, mode, *args, **kwargs)
        orig_close = out.close

        def _count_close():
            nonlocal closed_count
            closed_count += 1
            orig_close()

        out.close = _count_close  # type: ignore[method-assign]
        return out

    monkeypatch.setattr(Image.Image, "convert", tracked_convert)
    _ = (opened, real_open)

    records = _write_records(tmp_path, "vist", "train", ["s1", "s2"])
    proc = _FakeTrainProcessor()
    collator = VLMDataCollator(proc, "Write a grounded story.", max_seq_len=14)
    assert proc.tokenizer.padding_side == "right"

    batch = collator(records)
    assert len(proc.calls) == 1
    assert closed_count == 6
    assert batch["input_ids"].shape == (2, 14)
    assert batch["attention_mask"].shape == (2, 14)
    assert batch["mm_token_type_ids"].shape == (2, 14)
    assert len(batch["labels"]) == 2 and len(batch["labels"][0]) == 14
    assert batch["pixel_values"].shape == (24, 16)
    assert batch["image_grid_thw"].shape == (6, 3)


# ---------------------------------------------------------------- LoRA & TrainingArguments


def test_build_lora_kwargs_vision_tower_toggle(tmp_path):
    cfg = _make_cfg(tmp_path)
    kw_frozen = build_lora_kwargs(cfg)
    assert kw_frozen["exclude_modules"] == VISION_EXCLUDE_PATTERN
    assert kw_frozen["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert kw_frozen["task_type"] == "CAUSAL_LM"

    cfg_vis = _make_cfg(tmp_path, lora={"train_vision_tower": True})
    kw_vis = build_lora_kwargs(cfg_vis)
    assert kw_vis["exclude_modules"] is None
    for mod in DEFAULT_VISION_TARGET_MODULES:
        assert mod in kw_vis["target_modules"]


def test_apply_lora_on_tiny_qwen3vl_freezes_vision_and_keeps_fp32_on_fp16(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    tiny_cfg = Qwen3VLConfig(
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
        text_config={
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 128,
        },
    )

    # 1) Default: freeze vision tower; T4 float16 base keeps trainable LoRA weights in float32.
    cfg = _make_cfg(tmp_path, model={"dtype": "bfloat16", "load_in_4bit": False})
    t4_plan = plan_load(cfg, cuda=True, bf16_supported=False)
    assert t4_plan.dtype == "float16"

    base_model = Qwen3VLForConditionalGeneration(tiny_cfg).to(torch.float16)
    peft_model = _apply_lora(base_model, cfg, t4_plan)

    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert trainable_names
    assert all("visual" not in n for n in trainable_names)
    assert all(p.dtype == torch.float32 for p in peft_model.parameters() if p.requires_grad)

    # 2) Opt-in vision tower training: visual LoRA modules become trainable.
    cfg_vis = _make_cfg(tmp_path, lora={"train_vision_tower": True})
    vis_plan = plan_load(cfg_vis, cuda=True, bf16_supported=True)
    vis_model = _apply_lora(
        Qwen3VLForConditionalGeneration(tiny_cfg).to(torch.bfloat16), cfg_vis, vis_plan
    )
    vis_trainable = [n for n, p in vis_model.named_parameters() if p.requires_grad]
    assert any("visual" in n for n in vis_trainable)


def test_build_training_args_kwargs_hardware_and_transformers_versions(tmp_path):
    out = tmp_path / "checkpoints"

    # L4 bf16, transformers 5.x signature (no warmup_ratio, has eval_strategy)
    cfg_l4 = _make_cfg(tmp_path, model={"dtype": "bfloat16", "load_in_4bit": False})
    plan_l4 = plan_load(cfg_l4, cuda=True, bf16_supported=True)
    kw_l4 = build_training_args_kwargs(
        cfg_l4,
        plan_l4,
        output_dir=out,
        has_eval=True,
        supported_params={"eval_strategy", "warmup_steps"},
    )
    assert (kw_l4["bf16"], kw_l4["fp16"], kw_l4["optim"]) == (True, False, "adamw_torch")
    assert kw_l4["eval_strategy"] == "steps" and kw_l4["eval_steps"] == 10
    assert kw_l4["warmup_steps"] == cfg_l4.train.warmup_ratio
    assert "warmup_ratio" not in kw_l4

    # T4 fp16 + 4-bit QLoRA, transformers 4.x signature (warmup_ratio + evaluation_strategy)
    cfg_t4 = _make_cfg(tmp_path, model={"dtype": "bfloat16", "load_in_4bit": True})
    plan_t4 = plan_load(cfg_t4, cuda=True, bf16_supported=False)
    kw_t4 = build_training_args_kwargs(
        cfg_t4,
        plan_t4,
        output_dir=out,
        has_eval=False,
        supported_params={"evaluation_strategy", "warmup_ratio"},
    )
    assert (kw_t4["bf16"], kw_t4["fp16"], kw_t4["optim"]) == (False, True, "paged_adamw_8bit")
    assert kw_t4["evaluation_strategy"] == "no"
    assert kw_t4["warmup_ratio"] == cfg_t4.train.warmup_ratio
    assert "eval_steps" not in kw_t4

    # CPU fallback: no bf16/fp16, no pin_memory
    plan_cpu = plan_load(cfg_t4, cuda=False)
    kw_cpu = build_training_args_kwargs(cfg_t4, plan_cpu, output_dir=out, has_eval=False)
    assert (kw_cpu["bf16"], kw_cpu["fp16"], kw_cpu["dataloader_pin_memory"]) == (
        False,
        False,
        False,
    )


# ---------------------------------------------------------------- data loading & leakage guards


def test_load_train_and_eval_records_subsets_sets_dir_and_guards(tmp_path, caplog):
    _write_records(tmp_path, "vist", "train", ["t1", "t2", "t3"])
    _write_records(tmp_path, "vist", "val", ["v1", "v2", "v3"])
    write_ids(tmp_path / "splits" / "vist_train_2.txt", ["t3", "t1"])
    write_ids(tmp_path / "splits" / "vist_val_dev2.txt", ["v2", "v1"])

    # data.subset="dev2" must NOT filter train when train.train_subset is None.
    cfg = _make_cfg(tmp_path)
    assert [r.id for r in load_train_records(cfg)] == ["t1", "t2", "t3"]
    assert [r.id for r in load_eval_records(cfg)] == ["v2", "v1"]

    # train.train_subset filters train split cleanly.
    cfg_sub = _make_cfg(tmp_path, train={"train_subset": "2"})
    assert [r.id for r in load_train_records(cfg_sub)] == ["t3", "t1"]

    # Works with data.sets_dir too.
    _write_records(tmp_path, "vist", "train", ["s10", "s11"], use_sets_dir=True)
    cfg_sets = _make_cfg(tmp_path, data={"sets_dir": str(tmp_path / "sets")})
    assert [r.id for r in load_train_records(cfg_sets)] == ["s10", "s11"]

    # Frozen Test guard blocks vist/test and vwp/val for both training and train-time eval.
    with pytest.raises(ValueError, match="held-out test split"):
        load_train_records(_make_cfg(tmp_path, train={"train_split": "test"}))
    with pytest.raises(ValueError, match="held-out test split"):
        load_train_records(
            _make_cfg(tmp_path, data={"datasets": ["vwp"]}, train={"train_split": "val"})
        )
    with pytest.raises(ValueError, match="held-out test split"):
        load_eval_records(
            _make_cfg(tmp_path, data={"datasets": ["vwp"]}, train={"eval_split": "val"})
        )

    # Missing eval split warns and returns [] instead of crashing.
    (tmp_path / "processed" / "vist_val.jsonl").unlink()
    with caplog.at_level(logging.WARNING):
        assert load_eval_records(cfg) == []
    assert "skipping train-time eval" in caplog.text

    # eval_steps <= 0 disables eval loading.
    assert load_eval_records(_make_cfg(tmp_path, train={"eval_steps": 0})) == []


# ---------------------------------------------------------------- end-to-end train() with fakes


def test_train_end_to_end_with_fakes_saves_adapter_config_resumes_and_pushes(tmp_path):
    _write_records(tmp_path, "vist", "train", ["t1", "t2"])
    _write_records(tmp_path, "vist", "val", ["v1", "v2"])
    write_ids(tmp_path / "splits" / "vist_val_dev2.txt", ["v1", "v2"])
    cfg = _make_cfg(tmp_path)

    # Rejects pre-set model.adapter.
    with pytest.raises(ValueError, match=r"model\.adapter"):
        train(_make_cfg(tmp_path, model={"adapter": "some/adapter"}))

    class _FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(use_cache=True)
            self.train_called = False
            self.saved_to: list[Path] = []

        def train(self):
            self.train_called = True

        def save_pretrained(self, path: Path):
            self.saved_to.append(Path(path))
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")

    class _FakeTrainer:
        def __init__(
            self,
            model,
            args_kwargs,
            train_dataset,
            eval_dataset,
            data_collator,
            processing_class,
        ):
            self.model = model
            self.args_kwargs = args_kwargs
            self.train_dataset = train_dataset
            self.eval_dataset = eval_dataset
            self.data_collator = data_collator
            self.processing_class = processing_class
            self.resume_arg = "unset"

        def train(self, resume_from_checkpoint=None):
            self.resume_arg = resume_from_checkpoint
            batch = self.data_collator([self.train_dataset[0], self.train_dataset[1]])
            assert "labels" in batch

    created_trainers: list[_FakeTrainer] = []

    def _trainer_factory(**kwargs):
        tr = _FakeTrainer(**kwargs)
        created_trainers.append(tr)
        return tr

    fake_model = _FakeModel()
    fake_proc = _FakeTrainProcessor()
    peft_calls: list[tuple] = []

    def _peft_builder(m, c, p):
        peft_calls.append((m, c, p))
        return m

    pushed: list[tuple[Path, str, bool]] = []
    adapter_dir = train(
        cfg,
        loader=lambda c: (fake_model, fake_proc),
        peft_builder=_peft_builder,
        trainer_factory=_trainer_factory,
        hub_pusher=lambda d, repo, *, private: pushed.append((d, repo, private)),
        plan=plan_load(cfg, cuda=True, bf16_supported=True),
    )

    assert adapter_dir == cfg.run_dir / "adapter"
    assert (adapter_dir / "adapter_config.json").is_file()
    assert fake_model.train_called is True
    assert fake_model.config.use_cache is False
    assert len(peft_calls) == 1
    assert created_trainers[0].resume_arg is None
    assert created_trainers[0].eval_dataset is not None
    assert pushed == []

    # Saved resolved_config.yaml loads cleanly back through ExperimentConfig.
    reloaded = load_config(cfg.run_dir / "resolved_config.yaml")
    assert reloaded.experiment.name == "test_sft"

    # When checkpoint-* exists and hub push is enabled, train resumes and pushes privately.
    (cfg.run_dir / "checkpoints" / "checkpoint-10").mkdir(parents=True)
    cfg_push = _make_cfg(
        tmp_path,
        hub={"push_adapter": True, "repo_id": "adsp-polito/e1-test", "private": True},
    )
    train(
        cfg_push,
        loader=lambda c: (fake_model, fake_proc),
        peft_builder=_peft_builder,
        trainer_factory=_trainer_factory,
        hub_pusher=lambda d, repo, *, private: pushed.append((d, repo, private)),
        plan=plan_load(cfg_push, cuda=True, bf16_supported=True),
    )
    assert created_trainers[1].resume_arg is True
    assert pushed == [(cfg_push.run_dir / "adapter", "adsp-polito/e1-test", True)]

    # hub.private=false must be rejected.
    cfg_public = _make_cfg(
        tmp_path,
        hub={"push_adapter": True, "repo_id": "adsp-polito/e1-test", "private": False},
    )
    with pytest.raises(ValueError, match=r"hub\.private"):
        train(
            cfg_public,
            loader=lambda c: (fake_model, fake_proc),
            peft_builder=_peft_builder,
            trainer_factory=_trainer_factory,
            plan=plan_load(cfg_public, cuda=True, bf16_supported=True),
        )
