"""judge.py: prompt answers, order swap, backends, resume, summary and agreement with humans."""

from __future__ import annotations

import csv
import io
import json
import urllib.error

import pytest
from PIL import Image

from p13 import cli
from p13.common.config import load_config
from p13.common.jsonl import write_jsonl
from p13.common.schema import GeneratedStory, StoryRecord
from p13.eval import judge

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
ZS = (MODEL, None, "P2")
FT = (MODEL, "adapters/e1", "P2")
IDS = ["1", "2", "3", "4", "5", "6"]


def _cfg(tmp_path, *overrides):
    return load_config(
        "configs/e0_zeroshot.yaml",
        [
            f"data.jsonl_dir={tmp_path / 'processed'}",
            f"output.dir={tmp_path / 'outputs'}",
            "eval.judge_model=Qwen/Qwen3-VL-8B-Instruct",
            *overrides,
        ],
    )


def _setup(tmp_path, ids=IDS):
    records = []
    for i in ids:
        images = []
        for k in range(3):
            path = tmp_path / "img" / f"{i}_{k}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), (k * 50, 0, 0)).save(path)
            images.append(str(path))
        records.append(
            StoryRecord(id=i, dataset="vist", split="val", images=images, story=f"human {i}.")
        )
    write_jsonl(tmp_path / "processed" / "vist_val.jsonl", records)
    sides = []
    for name, (model, adapter, prompt_id) in (("left", ZS), ("right", FT)):
        stories = [
            GeneratedStory(
                id=i,
                dataset="vist",
                split="val",
                model=model,
                adapter=adapter,
                prompt_id=prompt_id,
                story=f"the {name} story {i}.",
            )
            for i in ids
        ]
        path = tmp_path / f"{name}.jsonl"
        write_jsonl(path, stories)
        sides.append(path)
    return sides


def _answer(verdict, **extra):
    answer = {c: verdict for c in judge.CRITERIA}
    answer.update(extra)
    return "Here you go:\n" + json.dumps(answer) + "\nDone."


def _prefers_right(images, prompt):
    a = prompt.split("Story A:\n", 1)[1].split("\n\nStory B:", 1)[0]
    return _answer("A" if "right" in a else "B", unsupported_a="a cake")


def _always_a(images, prompt):
    return _answer("A")


def test_parse_judgement_reads_json_and_marks_bad_answers():
    text = 'Sure. {"grounding": "a", "coherence": "Both bad", "fluency": "tie.", "overall": "B",'
    text += ' "engagement": "maybe", "unsupported_a": ["cake", "john"]} thanks'
    out = judge.parse_judgement(text)
    assert [out[c] for c in judge.CRITERIA] == ["A", "both_bad", "tie", "invalid", "B"]
    assert out["unsupported_a"] == "cake, john" and out["unsupported_b"] == ""
    assert set(judge.parse_judgement("no json here").values()) == {"invalid", ""}


@pytest.mark.parametrize(
    "first, swapped, final",
    [
        ("A", "B", "A"),
        ("B", "A", "B"),
        ("A", "A", "tie"),
        ("tie", "tie", "tie"),
        ("both_bad", "both_bad", "both_bad"),
        ("both_bad", "A", "tie"),
        ("A", "invalid", "invalid"),
    ],
)
def test_combine_swapped(first, swapped, final):
    assert judge.combine_swapped(first, swapped) == final


def test_cohen_kappa_known_values():
    assert judge.cohen_kappa(["x", "y", "x"], ["x", "y", "x"]) == pytest.approx(1.0)
    assert judge.cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        judge.cohen_kappa(["A"], [])


def test_prompt_holds_both_stories_and_the_image_count():
    prompt = judge.build_prompt(5, "story one", "story two")
    assert "(5 images" in prompt and "Story A:\nstory one" in prompt
    assert "Story B:\nstory two" in prompt and '"overall"' in prompt


def test_judge_unblinds_wins_and_survives_the_swap(tmp_path):
    cfg = _cfg(tmp_path)
    left, right = _setup(tmp_path)
    path = judge.judge_pairs(cfg, left, right, backend=_prefers_right)
    assert path == cfg.run_dir / "judge" / judge.VERDICTS_FILE
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6
    ft_label = f"{MODEL} + adapters/e1 + P2"
    assert {judge.winner(r, "overall") for r in rows} == {ft_label}
    assert all(r["overall_first"] == r["overall_swapped"] for r in rows)
    assert {r["backend"] for r in rows} == {"local"}

    summary = list(csv.DictReader((path.parent / judge.SUMMARY_FILE).open(encoding="utf-8")))
    overall = next(s for s in summary if s["criterion"] == "overall")
    ft_column = "1" if overall["system_1"] == ft_label else "2"
    assert overall[f"wins_{ft_column}"] == "6"
    assert float(overall[f"win_rate_{ft_column}"]) == 1.0
    assert float(overall["position_disagreement"]) == 0.0


def test_position_bias_becomes_ties(tmp_path):
    cfg = _cfg(tmp_path)
    left, right = _setup(tmp_path)
    path = judge.judge_pairs(cfg, left, right, backend=_always_a)
    summary = list(csv.DictReader((path.parent / judge.SUMMARY_FILE).open(encoding="utf-8")))
    overall = next(s for s in summary if s["criterion"] == "overall")
    assert (overall["ties"], overall["wins_1"], overall["wins_2"]) == ("6", "0", "0")
    assert float(overall["position_disagreement"]) == 1.0


def test_without_swap_one_call_per_item(tmp_path, caplog):
    cfg = _cfg(tmp_path, "eval.judge_order_swap=false")
    left, right = _setup(tmp_path)
    calls = []

    def backend(images, prompt):
        calls.append(len(images))
        return _always_a(images, prompt)

    path = judge.judge_pairs(cfg, left, right, backend=backend)
    assert calls == [3] * 6
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {r["overall"] for r in rows} == {"A"}
    assert "overall_swapped" not in rows[0]
    assert "position disagreement n/a" in caplog.text


def test_judging_continues_and_refuses_other_settings(tmp_path):
    cfg = _cfg(tmp_path, "eval.judge_n=2")
    left, right = _setup(tmp_path)
    judge.judge_pairs(cfg, left, right, backend=_prefers_right)
    path = cfg.run_dir / "judge" / judge.VERDICTS_FILE
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2

    def broken(images, prompt):
        raise AssertionError("judged twice")

    judge.judge_pairs(cfg, left, right, backend=broken)
    full = _cfg(tmp_path)
    judge.judge_pairs(full, left, right, backend=_prefers_right)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 6

    other = _cfg(tmp_path, "eval.judge_model=other/judge")
    with pytest.raises(ValueError, match="holds verdicts of"):
        judge.judge_pairs(other, left, right, backend=_prefers_right)


def test_self_judging_and_length_are_flagged(tmp_path, caplog):
    cfg = _cfg(tmp_path, f"eval.judge_model={MODEL}")
    left, right = _setup(tmp_path, ids=["1"])
    long = GeneratedStory(
        id="1",
        dataset="vist",
        split="val",
        model=MODEL,
        adapter="adapters/e1",
        prompt_id="P2",
        story="a much longer story with many many words in it.",
    )
    write_jsonl(right, [long])
    path = judge.judge_pairs(cfg, left, right, backend=_always_a)
    assert "also wrote some of the stories" in caplog.text
    (row,) = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert row["length_flag"] is True


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_api_judge_sends_images_and_retries(tmp_path):
    image = tmp_path / "x.jpg"
    Image.new("RGB", (4, 4)).save(image)
    sent = []
    answers = [urllib.error.HTTPError("u", 503, "busy", {}, None), None]

    def opener(request, timeout):
        sent.append(request)
        err = answers.pop(0)
        if err is not None:
            raise err
        body = {"choices": [{"message": {"content": _answer("B")}}]}
        return _Response(json.dumps(body).encode("utf-8"))

    waits = []
    api = judge.ApiJudge(
        "https://x.test/v1/", "judge-m", "k", 300, opener=opener, sleep=waits.append
    )
    text = api([str(image)], "the prompt")
    assert judge.parse_judgement(text)["overall"] == "B"
    assert waits == [1.0]
    request = sent[-1]
    assert request.full_url == "https://x.test/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer k"
    body = json.loads(request.data)
    assert (body["model"], body["temperature"], body["max_tokens"]) == ("judge-m", 0, 300)
    content = body["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[-1] == {"type": "text", "text": "the prompt"}

    def refuses(request, timeout):
        raise urllib.error.HTTPError("u", 401, "no", {}, None)

    with pytest.raises(RuntimeError, match="HTTP 401"):
        judge.ApiJudge("https://x.test", "m", "k", 10, opener=refuses)([str(image)], "p")


def test_backend_choice_follows_the_boolean(tmp_path, monkeypatch):
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="judge_api_base_url is empty"):
        judge.make_backend(_cfg(tmp_path, "eval.judge_use_api=true"))
    cfg = _cfg(tmp_path, "eval.judge_use_api=true", "eval.judge_api_base_url=https://x.test/v1")
    with pytest.raises(ValueError, match="JUDGE_API_KEY is not set"):
        judge.make_backend(cfg)
    monkeypatch.setenv("JUDGE_API_KEY", "secret")
    backend = judge.make_backend(cfg)
    assert isinstance(backend, judge.ApiJudge) and backend.model == "Qwen/Qwen3-VL-8B-Instruct"

    seen = []

    def loader(judge_cfg):
        seen.append(judge_cfg)
        return object(), object()

    local = judge.LocalJudge(_cfg(tmp_path, "eval.judge_load_in_4bit=false"), loader=loader)
    assert local.max_new_tokens == 400
    (judge_cfg,) = seen
    assert judge_cfg.model.name == "Qwen/Qwen3-VL-8B-Instruct"
    assert (judge_cfg.model.load_in_4bit, judge_cfg.model.adapter) == (False, None)


def _human_items(path, rows):
    columns = ["item_id", "dataset", "split", "id", "system_a", "system_b", "majority", "winner"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_agreement_with_the_human_check(tmp_path):
    cfg = _cfg(tmp_path)
    left, right = _setup(tmp_path)
    path = judge.judge_pairs(cfg, left, right, backend=_prefers_right)
    zs, ft = f"{MODEL} + no adapter + P2", f"{MODEL} + adapters/e1 + P2"
    human = [
        {"id": "1", "winner": ft},
        {"id": "2", "winner": ft},
        {"id": "3", "winner": zs},
        {"id": "4", "winner": "no_majority"},
    ]
    rows = [
        {
            "item_id": f"vist-val-{h['id']}",
            "dataset": "vist",
            "split": "val",
            "id": h["id"],
            "system_a": zs,
            "system_b": ft,
            "majority": "A",
            "winner": h["winner"],
        }
        for h in human
    ]
    out = judge.judge_agreement(cfg, _human_items(tmp_path / "human.csv", rows))
    (row,) = list(csv.DictReader(out.open(encoding="utf-8")))
    assert (row["n_shared"], row["n_compared"], row["n_no_human_majority"]) == ("4", "3", "1")
    assert float(row["agreement"]) == pytest.approx(2 / 3)
    assert path.parent / judge.AGREEMENT_FILE == out


def test_cli_judges_and_validates(tmp_path, monkeypatch):
    left, right = _setup(tmp_path)
    monkeypatch.setattr(judge, "make_backend", lambda cfg: _prefers_right)
    args = [
        "--config",
        "configs/e0_zeroshot.yaml",
        "--set",
        f"data.jsonl_dir={tmp_path / 'processed'}",
        "--set",
        f"output.dir={tmp_path / 'outputs'}",
    ]
    assert cli.eval_main([*args, "--judge", str(left), str(right)]) == 0
    run = _cfg(tmp_path).run_dir / "judge"
    assert (run / judge.SUMMARY_FILE).is_file()
    zs, ft = f"{MODEL} + no adapter + P2", f"{MODEL} + adapters/e1 + P2"
    rows = [
        {
            "item_id": "vist-val-1",
            "dataset": "vist",
            "split": "val",
            "id": "1",
            "system_a": ft,
            "system_b": zs,
            "majority": "A",
            "winner": ft,
        }
    ]
    human = _human_items(tmp_path / "human.csv", rows)
    assert cli.eval_main([*args, "--judge-validate", str(human)]) == 0
    (row,) = list(csv.DictReader((run / judge.AGREEMENT_FILE).open(encoding="utf-8")))
    assert float(row["agreement"]) == 1.0


class _Shape:
    shape = (1, 4)


class _Processor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.calls.append(messages)
        return "chat text"

    def __call__(self, text, images, padding, return_tensors):
        assert len(images) == 3 and text == ["chat text"]
        return {"input_ids": _Shape()}

    def batch_decode(self, tokens, skip_special_tokens, clean_up_tokenization_spaces):
        assert tokens == [[9, 9]]
        return [_answer("tie")]


class _Model:
    def generate(self, input_ids, max_new_tokens, do_sample):
        assert (max_new_tokens, do_sample) == (400, False)
        return [[1, 2, 3, 4, 9, 9]]


def test_local_judge_runs_greedy_on_the_images(tmp_path):
    processor = _Processor()
    local = judge.LocalJudge(_cfg(tmp_path), loader=lambda cfg: (_Model(), processor))
    images = []
    for k in range(3):
        path = tmp_path / f"{k}.jpg"
        Image.new("RGB", (4, 4)).save(path)
        images.append(str(path))
    text = local(images, "the prompt")
    assert judge.parse_judgement(text)["overall"] == "tie"
    content = processor.calls[0][0]["content"]
    assert [c["type"] for c in content] == ["image", "image", "image", "text"]
