"""Experiment configs: one YAML file per experiment → typed, nested dataclasses.

GPU-dependent knobs live in a handful of keys so switching hardware is a one-line change::

    model.name            Qwen/Qwen3-VL-2B-Instruct | -4B- | -8B-
    model.load_in_4bit    true (QLoRA, ~6 GB GPU) | false (bf16 LoRA, 24 GB GPU)
    data.max_image_side   448 by default (long side, pixels)
    train.per_device_batch_size / train.grad_accum

Any key can also be overridden on the command line::

    p13-train --config configs/e1_lora_2b_6gb.yaml --set model.name=Qwen/Qwen3-VL-4B-Instruct \
              --set train.grad_accum=8
"""

from __future__ import annotations

import dataclasses
import re
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

DEFAULT_SEED = 42

# A subset tag names an id list data/splits/<dataset>_<split>_<tag>.txt (dev200, 1010, 791).
# No leading 0: YAML reads "0710" as the octal number 456.
SUBSET_TAG_RE = re.compile(r"[a-z1-9][a-z0-9]*")


@dataclass
class ExperimentSection:
    id: str = "E0"
    name: str = "unnamed"
    seed: int = DEFAULT_SEED
    notes: str = ""


@dataclass
class ModelSection:
    name: str = "Qwen/Qwen3-VL-2B-Instruct"
    load_in_4bit: bool = False
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    attn_implementation: str = "sdpa"
    adapter: str | None = None  # path or HF Hub id of a LoRA adapter (inference only)


@dataclass
class DataSection:
    datasets: list[str] = field(default_factory=lambda: ["vist"])
    split: Literal["train", "val", "test"] = "val"
    jsonl_dir: str = "data/processed"
    sets_dir: str | None = None
    raw_dir: str = "data/raw"
    image_dir: str = "data/images"
    splits_dir: str = "data/splits"
    max_image_side: int = 448
    # "full" = every story; any other tag = only the ids in
    # data/splits/<dataset>_<split>_<tag>.txt (see p13.common.subset.load_subset_records).
    subset: str = "dev200"
    # Size of the dev list that p13-prepare writes (dev<N>); a dev<N> subset must match.
    dev_subset_size: int = 200

    def __post_init__(self) -> None:
        if not SUBSET_TAG_RE.fullmatch(self.subset):
            raise ConfigError(
                f"data.subset: {self.subset!r} must be 'full' or a tag of a-z and 0-9 "
                "that does not start with 0 (e.g. dev200, 1010)"
            )


@dataclass
class PromptSection:
    file: str = "configs/prompts.yaml"
    ids: list[str] = field(default_factory=lambda: ["P0", "P1"])
    train_id: str = "P1"


@dataclass
class GenerationSection:
    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    batch_size: int = 1
    backend: Literal["transformers", "vllm"] = "transformers"


@dataclass
class LoraSection:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    train_vision_tower: bool = False


@dataclass
class TrainSection:
    per_device_batch_size: int = 1
    grad_accum: int = 16
    learning_rate: float = 2e-4
    epochs: float = 1.0
    max_steps: int = -1
    warmup_ratio: float = 0.03
    lr_scheduler: str = "cosine"
    gradient_checkpointing: bool = True
    max_seq_len: int = 2048
    eval_steps: int = 200
    save_steps: int = 200
    train_split: str = "train"
    eval_split: str | dict[str, str] = "val"
    train_subset: str | None = None

    def __post_init__(self) -> None:
        if self.train_subset is None:
            return
        if self.train_subset == "full" or not SUBSET_TAG_RE.fullmatch(self.train_subset):
            raise ConfigError(
                f"train.train_subset: {self.train_subset!r} must be a committed split tag "
                "of a-z and 0-9 that does not start with 0 (e.g. 5265, 1000); 'full' is not allowed"
            )


@dataclass
class GroovistThreshold:
    theta: float
    clip_model: str
    region_model: str
    regions_per_image: int
    max_image_side: int
    spacy_model: str
    dtype: str
    device: str


@dataclass
class ObjectThreshold:
    threshold: float
    region_model: str
    max_image_side: int
    spacy_model: str
    dtype: str
    min_concreteness: float
    query_template: str
    device: str


@dataclass
class EvalSection:
    metrics: list[str] = field(
        default_factory=lambda: [
            # headline
            "groovist",
            "groovist_raw",
            "groovist_grounded_share",
            "rovist_c",
            "rovist_nr",
            "dhm_g",
            "dhm_c",
            "dhm_nr",
            "dhm",
            "halluc_ner_any",
            "halluc_obj_share",
            "n_objects",
            "halluc_ner",
            "halluc_any",
            # supporting
            "clipscore",
            "distinct_2",
            "length",
            "reading_grade",
            # comparability
            "bleu4",
            "meteor",
            "cider",
            "rouge_l",
            "bertscore",
        ]
    )
    judge_model: str = "Qwen/Qwen3-VL-32B-Instruct"
    judge_order_swap: bool = True
    human_check_n: int = 40
    human_check_raters: int = 3
    bootstrap_samples: int = 1000
    ci_level: float = 0.95
    allow_test: bool = False
    final_split: dict[str, str] = field(
        default_factory=lambda: {"vist": "test", "vwp": "val", "aesop": "test"}
    )
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    spacy_model: str = "en_core_web_trf"
    clip_model: str = "openai/clip-vit-base-patch32"
    region_model: str = "google/owlv2-base-patch16-ensemble"
    regions_per_image: int = 10
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    concreteness_file: str = "data/raw/concreteness/brysbaert2014.tsv"
    first_names_file: str = "data/raw/names/first_names.txt"
    places_file: str = "data/raw/names/places.txt"
    obj_min_concreteness: float = 4.0
    obj_query_template: str = "{}"
    obj_calibration_recall: float = 0.9
    obj_threshold: dict[str, ObjectThreshold] = field(default_factory=dict)
    obj_skip_ids: dict[str, list[str]] = field(
        default_factory=lambda: {
            "vist": [
                "41025",
                "41178",
                "45828",
                "46114",
                "46756",
                "49065",
                "49240",
                "49667",
                "49762",
                "49982",
                "50292",
            ]
        }
    )
    groovist_threshold: dict[str, GroovistThreshold] = field(default_factory=dict)
    calibration_subset: dict[str, str] = field(
        default_factory=lambda: {
            "vist": "vist_val_dev200",
            "vwp": "vwp_train_dev200",
            "aesop": "aesop_train_dev200",
        }
    )
    ignore_threshold_mismatch: bool = False
    rovist_c_base_model: str = "albert/albert-large-v1"
    rovist_c_weights: str = "data/raw/rovist_c/sop_albert_large.safetensors"
    rovist_c_batch_size: int = 32


@dataclass
class LoggingSection:
    level: str = "INFO"
    wandb: bool = False
    wandb_project: str = "p13-visual-storytelling"
    wandb_entity: str | None = None


@dataclass
class HubSection:
    push_adapter: bool = False
    repo_id: str | None = None
    private: bool = True


@dataclass
class OutputSection:
    dir: str = "outputs"


@dataclass
class ExperimentConfig:
    experiment: ExperimentSection = field(default_factory=ExperimentSection)
    model: ModelSection = field(default_factory=ModelSection)
    data: DataSection = field(default_factory=DataSection)
    prompt: PromptSection = field(default_factory=PromptSection)
    generation: GenerationSection = field(default_factory=GenerationSection)
    lora: LoraSection = field(default_factory=LoraSection)
    train: TrainSection = field(default_factory=TrainSection)
    eval: EvalSection = field(default_factory=EvalSection)
    logging: LoggingSection = field(default_factory=LoggingSection)
    hub: HubSection = field(default_factory=HubSection)
    output: OutputSection = field(default_factory=OutputSection)

    @property
    def run_dir(self) -> Path:
        """``outputs/<E-id>_<name>``: where this experiment writes stories, scores, adapters."""
        return Path(self.output.dir) / f"{self.experiment.id}_{self.experiment.name}"

    @property
    def effective_batch_size(self) -> int:
        return self.train.per_device_batch_size * self.train.grad_accum

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class ConfigError(ValueError):
    pass


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load a YAML config, apply ``a.b=c`` overrides, return a validated dataclass."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    for ov in overrides or []:
        _apply_override(raw, ov)
    cfg = _build(ExperimentConfig, raw, where=str(path))
    _sanity_check(cfg)
    return cfg


def parse_config_dict(raw: dict[str, Any]) -> ExperimentConfig:
    cfg = _build(ExperimentConfig, raw, where="<dict>")
    _sanity_check(cfg)
    return cfg


def _apply_override(raw: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ConfigError(f"override must look like key.sub=value, got {override!r}")
    key, value = override.split("=", 1)
    parts = key.strip().split(".")
    node = raw
    for p in parts[:-1]:
        node = node.setdefault(p, {})
        if not isinstance(node, dict):
            raise ConfigError(f"cannot override {key}: {p} is not a section")
    parsed = yaml.safe_load(value)
    if (
        key.strip() in {"data.subset", "train.train_subset"}
        and isinstance(parsed, int)
        and not isinstance(parsed, bool)
        and str(parsed) != value.strip()
    ):
        raise ConfigError(
            f"{key.strip()}: YAML reads {value.strip()!r} as the number {parsed}; "
            "write the tag without a leading 0 (e.g. dev200, 1010)"
        )
    node[parts[-1]] = parsed


def _build(cls: type, data: Any, where: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping for {cls.__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)} in {cls.__name__}")
    required = [
        f.name
        for f in dataclasses.fields(cls)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    ]
    absent = [name for name in required if name not in data]
    if absent:
        raise ConfigError(f"{where}: missing key(s) {absent} in {cls.__name__}")
    kwargs = {}
    for name, value in data.items():
        tp = hints[name]
        sub = f"{where}:{name}"
        if (
            (cls is DataSection and name == "subset")
            or (cls is TrainSection and name == "train_subset")
        ) and type(value) is int:  # not bool
            value = str(value)  # YAML reads subset: 1010 as the int 1010
        kwargs[name] = (
            _build(tp, value, sub) if dataclasses.is_dataclass(tp) else _coerce(tp, value, sub)
        )
    return cls(**kwargs)


def _coerce(tp: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is Literal:
        if value not in args:
            raise ConfigError(f"{where}: {value!r} not one of {list(args)}")
        return value
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        if len(inner) == 1:
            return _coerce(inner[0], value, where)
        for option in inner:
            try:
                return _coerce(option, value, where)
            except ConfigError:
                pass
        names = [getattr(a, "__name__", str(a)) for a in inner]
        raise ConfigError(f"{where}: expected one of {names}, got {value!r}")
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return {
            _coerce(args[0], k, where): (
                _build(args[1], v, f"{where}.{k}")
                if dataclasses.is_dataclass(args[1])
                else _coerce(args[1], v, where)
            )
            for k, v in value.items()
        }
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        return [_coerce(args[0], v, where) for v in value] if args else value
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true/false, got {value!r}")
        return value
    if tp is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if tp is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if tp is str and isinstance(value, str):
        return value
    if tp is Any:
        return value
    raise ConfigError(f"{where}: expected {getattr(tp, '__name__', tp)}, got {value!r}")


def _sanity_check(cfg: ExperimentConfig) -> None:
    from p13.common.schema import DATASETS, SPLITS

    bad = [d for d in cfg.data.datasets if d not in DATASETS]
    if bad:
        raise ConfigError(f"data.datasets: unknown dataset(s) {bad}; expected {list(DATASETS)}")
    if cfg.data.max_image_side <= 0:
        raise ConfigError("data.max_image_side must be > 0")
    if cfg.train.per_device_batch_size < 1 or cfg.train.grad_accum < 1:
        raise ConfigError("train.per_device_batch_size and train.grad_accum must be >= 1")
    if isinstance(cfg.train.eval_split, dict):
        bad_ds = [d for d in cfg.train.eval_split if d not in DATASETS]
        if bad_ds:
            raise ConfigError(
                f"train.eval_split: unknown dataset(s) {bad_ds}; expected {list(DATASETS)}"
            )
        bad_sp = {d: s for d, s in cfg.train.eval_split.items() if s not in SPLITS}
        if bad_sp:
            raise ConfigError(
                f"train.eval_split: unknown split(s) {bad_sp}; expected {list(SPLITS)}"
            )
    elif cfg.train.eval_split and cfg.train.eval_split not in SPLITS:
        raise ConfigError(
            f"train.eval_split: unknown split {cfg.train.eval_split!r}; expected {list(SPLITS)}"
        )
    for key in (
        "groovist_threshold",
        "obj_threshold",
        "obj_skip_ids",
        "calibration_subset",
        "final_split",
    ):
        bad = [d for d in getattr(cfg.eval, key) if d not in DATASETS]
        if bad:
            raise ConfigError(f"eval.{key}: unknown dataset(s) {bad}; expected {list(DATASETS)}")
    bad = {d: s for d, s in cfg.eval.final_split.items() if s not in SPLITS}
    if bad:
        raise ConfigError(f"eval.final_split: unknown split(s) {bad}; expected {list(SPLITS)}")
    if cfg.eval.regions_per_image < 0:
        raise ConfigError("eval.regions_per_image must be >= 0")
    if not 0 < cfg.eval.obj_calibration_recall <= 1:
        raise ConfigError("eval.obj_calibration_recall must be in (0, 1]")
    if cfg.eval.obj_query_template.count("{}") != 1:
        raise ConfigError("eval.obj_query_template must contain {} once, for the noun")
    if cfg.eval.rovist_c_batch_size < 1:
        raise ConfigError("eval.rovist_c_batch_size must be >= 1")
    if cfg.hub.push_adapter and not cfg.hub.repo_id:
        raise ConfigError("hub.push_adapter is true but hub.repo_id is empty")
    n = cfg.data.dev_subset_size
    if re.fullmatch(r"dev\d+", cfg.data.subset) and cfg.data.subset != f"dev{n}":
        raise ConfigError(
            f"data.subset={cfg.data.subset!r} but data.dev_subset_size={n}: p13-prepare "
            f"writes the dev list as dev{n}; set both to the same size"
        )
