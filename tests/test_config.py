from pathlib import Path

import pytest

from p13.common.config import ConfigError, load_config, parse_config_dict
from p13.common.prompts import get_prompt

CONFIGS = sorted(p for p in Path("configs").glob("e*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_example_configs_load(path):
    cfg = load_config(path)
    assert cfg.experiment.seed == 42
    assert cfg.data.max_image_side == 448
    for pid in cfg.prompt.ids:
        assert get_prompt(pid)


def test_gpu_profiles_differ_as_intended():
    small = load_config("configs/e1_lora_2b_6gb.yaml")
    big = load_config("configs/e1_lora_4b_24gb.yaml")
    assert small.model.load_in_4bit and not big.model.load_in_4bit
    assert "2B" in small.model.name and "4B" in big.model.name
    assert small.effective_batch_size == big.effective_batch_size == 16


def test_overrides():
    cfg = load_config(
        "configs/e1_lora_2b_6gb.yaml",
        [
            "model.name=Qwen/Qwen3-VL-8B-Instruct",
            "model.load_in_4bit=false",
            "train.grad_accum=8",
            "data.max_image_side=336",
        ],
    )
    assert cfg.model.name.endswith("8B-Instruct")
    assert cfg.model.load_in_4bit is False
    assert cfg.train.grad_accum == 8
    assert cfg.data.max_image_side == 336


@pytest.mark.parametrize(
    "override",
    [
        "model.nmae=x",
        "model.load_in_4bit=yes-please",
        "data.datasets=[coco]",
        "data.subset=../x",
        "data.subset=Dev200",
        "data.subset=true",
        "no_equals_sign",
    ],
)
def test_bad_values_rejected(override):
    with pytest.raises(ConfigError):
        load_config("configs/e0_zeroshot.yaml", [override])


@pytest.mark.parametrize("tag", ["1010", "791", "dev200", "full"])
def test_subset_tag_override(tag):
    # YAML reads 1010 and 791 as numbers; they must still become the text tag.
    cfg = load_config("configs/e0_zeroshot.yaml", [f"data.subset={tag}"])
    assert cfg.data.subset == tag


def test_unquoted_number_subset_in_yaml():
    assert parse_config_dict({"data": {"subset": 791}}).data.subset == "791"


def test_numbers_become_text_only_for_subset():
    # YAML reads 0710 as the octal int 456; other text fields must not accept it.
    with pytest.raises(ConfigError, match="experiment:name"):
        load_config("configs/e0_zeroshot.yaml", ["experiment.name=0710"])


def test_subset_with_leading_zero_is_rejected():
    with pytest.raises(ConfigError, match="leading 0"):
        load_config("configs/e0_zeroshot.yaml", ["data.subset=0710"])


def test_dev_subset_must_match_dev_subset_size():
    # prepare names the dev list after dev_subset_size; generate/eval read data.subset.
    with pytest.raises(ConfigError, match="dev_subset_size"):
        load_config("configs/e0_zeroshot.yaml", ["data.dev_subset_size=100"])
    with pytest.raises(ConfigError, match="dev_subset_size"):
        load_config("configs/e0_zeroshot.yaml", ["data.subset=dev100"])
    cfg = load_config(
        "configs/e0_zeroshot.yaml", ["data.subset=dev100", "data.dev_subset_size=100"]
    )
    assert (cfg.data.subset, cfg.data.dev_subset_size) == ("dev100", 100)


def test_prompts_text():
    assert get_prompt("P0") == "Write a coherent story from this sequence of images."
    p1 = get_prompt("P1")
    assert p1.startswith(get_prompt("P0")) and "50–100 words" in p1
    p2 = get_prompt("P2")
    assert "third-person past tense" in p2
    assert "do not invent names" in p2
    assert "one plain paragraph" in p2
    assert p2.endswith("Output only the story.")
    p3 = get_prompt("P3")
    assert "third-person past tense" in p3
    assert "4 to 7 complete sentences" in p3
    assert "50 to 80 words" in p3
    assert "distinguishing children from adults" in p3
    assert "without inventing proper names" in p3
    assert "camera" not in p3.lower()
    with pytest.raises(KeyError):
        get_prompt("P99")


def test_train_subset_validation_and_numeric_coercion():
    assert load_config("configs/e1_lora_2b_6gb.yaml").train.train_subset is None

    for tag in ["1000", "5265"]:
        cfg = load_config("configs/e1_lora_2b_6gb.yaml", [f"train.train_subset={tag}"])
        assert cfg.train.train_subset == tag

    assert parse_config_dict({"train": {"train_subset": 5265}}).train.train_subset == "5265"

    for bad in ["full", "0710", "../x", "BadTag"]:
        with pytest.raises(ConfigError, match="train_subset"):
            load_config("configs/e1_lora_2b_6gb.yaml", [f"train.train_subset={bad}"])


def test_train_eval_split_str_and_mapping():
    cfg_str = load_config("configs/e1_lora_2b_6gb.yaml", ["train.eval_split=train"])
    assert cfg_str.train.eval_split == "train"

    cfg_map = load_config(
        "configs/e1_lora_2b_6gb.yaml", ["train.eval_split={vist: val, vwp: train}"]
    )
    assert cfg_map.train.eval_split == {"vist": "val", "vwp": "train"}

    assert parse_config_dict({"train": {"eval_split": ""}}).train.eval_split == ""
    assert parse_config_dict({"train": {"eval_split": {}}}).train.eval_split == {}

    for bad in [
        {"train": {"eval_split": "bogus"}},
        {"train": {"eval_split": {"coco": "val"}}},
        {"train": {"eval_split": {"vist": "dev"}}},
        {"train": {"eval_split": ["val"]}},
        {"train": {"eval_split": 123}},
    ]:
        with pytest.raises(ConfigError, match="eval_split"):
            parse_config_dict(bad)


def test_e1_and_e2_configs_match_splits_and_aligned_steps():
    from p13.train.sft import estimate_total_steps

    e1a = load_config("configs/e1a_vwp_4b.yaml")
    assert (e1a.experiment.id, e1a.data.datasets) == ("E1a", ["vwp"])
    assert (e1a.data.split, e1a.data.subset) == ("train", "dev200")
    assert (e1a.train.train_split, e1a.train.train_subset, e1a.train.eval_split) == (
        "train",
        "1000",
        "train",
    )
    assert (e1a.prompt.ids, e1a.prompt.train_id) == (["P2"], "P2")
    assert e1a.effective_batch_size == 16
    assert (e1a.train.eval_steps, e1a.train.save_steps) == (21, 21)
    assert estimate_total_steps(e1a, 1000) == 189
    assert 189 % e1a.train.eval_steps == 0
    assert e1a.generation.max_new_tokens == 512
    assert get_prompt(e1a.prompt.train_id)

    e1b = load_config("configs/e1b_vist_4b.yaml")
    assert (e1b.experiment.id, e1b.data.datasets) == ("E1b", ["vist"])
    assert (e1b.data.split, e1b.data.subset) == ("val", "dev200")
    assert (e1b.train.train_split, e1b.train.train_subset, e1b.train.eval_split) == (
        "train",
        "1000",
        "val",
    )
    assert (e1b.prompt.ids, e1b.prompt.train_id) == (["P2"], "P2")
    assert e1b.effective_batch_size == 16
    assert (e1b.train.eval_steps, e1b.train.save_steps) == (21, 21)
    assert estimate_total_steps(e1b, 1000) == 189
    assert 189 % e1b.train.eval_steps == 0
    assert e1b.generation.max_new_tokens == 512
    assert get_prompt(e1b.prompt.train_id)

    e2 = load_config("configs/e2_mix_4b.yaml")
    assert (e2.experiment.id, e2.data.datasets) == ("E2", ["vist", "vwp"])
    assert e2.data.subset == "dev200"
    assert (e2.train.train_split, e2.train.train_subset, e2.train.eval_split) == (
        "train",
        "1000",
        {"vist": "val", "vwp": "train"},
    )
    assert (e2.prompt.ids, e2.prompt.train_id) == (["P2"], "P2")
    assert e2.effective_batch_size == 16
    assert (e2.train.eval_steps, e2.train.save_steps) == (25, 25)
    assert estimate_total_steps(e2, 2000) == 375
    assert 375 % e2.train.eval_steps == 0
    assert e2.generation.max_new_tokens == 512
    assert get_prompt(e2.prompt.train_id)
