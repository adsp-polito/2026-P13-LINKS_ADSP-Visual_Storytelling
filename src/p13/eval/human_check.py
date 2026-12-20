"""Human check: ``eval.human_check_n`` sequences × ``eval.human_check_raters`` raters.
**Owner: Nioosha.**

Export (:func:`export_human_check`), into ``<out_dir>`` (default ``<run_dir>/human_check``):

* Pair two systems' stories (:func:`p13.eval.blinding.make_pairs`, seed
  ``experiment.seed``) and sample ``eval.human_check_n`` items, split evenly over the datasets
  (:func:`sample_keys`).
* ``raters/rater_<k>.html``: one self-contained page per rater (images embedded, works offline,
  no server). Items come in a different seeded order per rater. The rater picks
  A / B / tie / both_bad, flags a story that contains something not in the images (with the
  words), ticks error tags, and downloads ``rater_<k>.csv``. Progress is kept in the browser.
* ``raters/items.jsonl``: the blinded items. ``private/key.jsonl``: the key; never send the
  ``private`` folder to raters. The pages hold photos: never commit them.

Import (:func:`import_human_check`): read the rater CSVs, check them (every rater rates every
item once, known verdicts), compute Fleiss' κ over the four verdicts and the majority verdict
(more than half of the raters, else ``no_majority``), unblind, and write:

* ``human_check_items.csv``: one row per item with every rater's verdict, the majority, the
  winner (system label, ``tie``, ``both_bad`` or ``no_majority``), per side the share of
  raters who flagged unsupported content and the flagged words, and the error tag counts.
* ``human_check_summary.csv``: one row per system pair: items, raters, κ, wins per system,
  ties, both_bad, no_majority, win rate per system (wins / items) and per system the share of
  items where most raters flagged its story.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import logging
import mimetypes
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from p13.common.config import ExperimentConfig
from p13.common.schema import StoryRecord
from p13.common.subset import read_split_records
from p13.eval.blinding import (
    VERDICTS,
    Key,
    Pair,
    item_row,
    make_pairs,
    read_key,
    read_stories,
    unblind_one,
    write_blind,
)
from p13.eval.metrics import _write_csv

log = logging.getLogger(__name__)

TAGS: tuple[str, ...] = (
    "repetition",
    "isolated_descriptions",
    "ghost_entities",
    "contradictions",
)
SHEET_COLUMNS: tuple[str, ...] = (
    "item_id",
    "rater",
    "verdict",
    "a_unsupported",
    "a_words",
    "b_unsupported",
    "b_words",
    "tags",
    "notes",
)
ITEMS_FILE = "human_check_items.csv"
SUMMARY_FILE = "human_check_summary.csv"
NO_MAJORITY = "no_majority"


def sample_keys(keys: Sequence[Key], n: int, seed: int) -> list[Key]:
    """``n`` keys split evenly over the datasets (the first datasets in name order get the
    remainder), each dataset's share drawn with ``random.Random(seed)``; returned sorted."""
    if n <= 0:
        raise ValueError(f"the sample size must be positive, got {n}")
    by_dataset: dict[str, list[Key]] = {}
    for key in sorted(set(keys)):
        by_dataset.setdefault(key[0], []).append(key)
    datasets = sorted(by_dataset)
    if not datasets:
        raise ValueError("no keys to sample from")
    rng = random.Random(seed)
    out: list[Key] = []
    for i, dataset in enumerate(datasets):
        quota = n // len(datasets) + (1 if i < n % len(datasets) else 0)
        pool = by_dataset[dataset]
        if quota > len(pool):
            raise ValueError(f"{dataset} has {len(pool)} paired stories, fewer than {quota} asked")
        out.extend(rng.sample(pool, quota))
    return sorted(out)


def load_records(cfg: ExperimentConfig, keys: Sequence[Key]) -> dict[Key, StoryRecord]:
    """The reference record (images) of every key, read from the data of each dataset split."""
    out: dict[Key, StoryRecord] = {}
    for dataset, split in sorted({(k[0], k[1]) for k in keys}):
        for record in read_split_records(cfg, dataset, split):
            out[(record.dataset, record.split, record.id)] = record
    missing = sorted(set(keys) - set(out))
    if missing:
        raise ValueError(
            f"{len(missing)} paired stories have no reference record, e.g. {missing[0]}"
        )
    return out


def image_data_url(path: str | Path) -> str:
    """A ``data:`` URL holding the image file's bytes, for a page that works offline."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run p13-prepare or check the image paths")
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>P13 human check, rater __RATER__</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:16px;color:#222}
.item{border:1px solid #ccc;border-radius:8px;padding:12px;margin:18px 0}
.item.done{border-color:#3a7}
.imgs{display:flex;gap:6px;overflow-x:auto}
.imgs img{height:150px;border-radius:4px}
.stories{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px}
.story{background:#f6f6f6;padding:10px;border-radius:6px;white-space:pre-wrap}
.row{margin-top:8px}
label{margin-right:12px}
input[type=text]{width:100%}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd}
</style>
</head>
<body>
<div id="bar"><b>Rater __RATER__</b> &middot; <span id="count"></span>
<button id="download">Download CSV</button></div>
<h2>Instructions</h2>
<p>Each item shows an image sequence and two stories written for it, A and B. You do not know
who wrote them. Read both and choose:</p>
<ul>
<li><b>A</b> or <b>B</b>: that story is better overall. Most important: it does not state things
that are not in the images. Then: it is coherent, reads as one story, and follows the image
order. Then: it is engaging.</li>
<li><b>tie</b>: both are fine and about equally good.</li>
<li><b>both bad</b>: neither is acceptable.</li>
</ul>
<p>Tick <b>contains something not in the images</b> for a story that names a person, date or
place the images do not show, or mentions an object that is not visible. Write those words in
the box. Plausible inferences ("they were happy", "a family day out") are allowed. Text you can
read in an image (a sign) counts as visible.</p>
<p>Your answers are saved in this browser. When you are done, press <b>Download CSV</b> and send
the file back.</p>
<div id="items"></div>
<script type="application/json" id="data">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);
const store = "p13-human-check-" + data.rater;
const saved = JSON.parse(localStorage.getItem(store) || "{}");
const root = document.getElementById("items");
function el(tag, attrs, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}
function answer(id) {
  if (!saved[id]) saved[id] = {verdict: "", a_unsupported: 0, a_words: "", b_unsupported: 0,
    b_words: "", tags: [], notes: ""};
  return saved[id];
}
function save() {
  localStorage.setItem(store, JSON.stringify(saved));
  let done = 0;
  for (const item of data.items) {
    const ok = Boolean(saved[item.item_id] && saved[item.item_id].verdict);
    if (ok) done += 1;
    document.getElementById("item-" + item.item_id).classList.toggle("done", ok);
  }
  document.getElementById("count").textContent = done + " / " + data.items.length + " rated";
}
data.items.forEach((item, n) => {
  const a = answer(item.item_id);
  const box = el("div", {class: "item", id: "item-" + item.item_id});
  box.appendChild(el("h3", {}, "Item " + (n + 1) + " (" + item.item_id + ")"));
  const imgs = el("div", {class: "imgs"});
  item.images.forEach((src, k) => imgs.appendChild(el("img", {src: src, alt: "image " + (k + 1)})));
  box.appendChild(imgs);
  const stories = el("div", {class: "stories"});
  for (const side of ["a", "b"]) {
    const col = el("div");
    col.appendChild(el("h4", {}, "Story " + side.toUpperCase()));
    col.appendChild(el("div", {class: "story"}, item["story_" + side]));
    const flag = el("label");
    const check = el("input", {type: "checkbox"});
    check.checked = Boolean(a[side + "_unsupported"]);
    check.addEventListener("change", () => {
      a[side + "_unsupported"] = check.checked ? 1 : 0;
      save();
    });
    flag.appendChild(check);
    flag.appendChild(document.createTextNode(" contains something not in the images"));
    col.appendChild(el("div", {class: "row"})).appendChild(flag);
    const words = el("input", {type: "text", placeholder: "the words not in the images"});
    words.value = a[side + "_words"];
    words.addEventListener("input", () => { a[side + "_words"] = words.value; save(); });
    col.appendChild(el("div", {class: "row"})).appendChild(words);
    stories.appendChild(col);
  }
  box.appendChild(stories);
  const verdicts = el("div", {class: "row"});
  verdicts.appendChild(el("b", {}, "Better story: "));
  for (const [value, text] of [["A", "A"], ["B", "B"], ["tie", "tie"], ["both_bad", "both bad"]]) {
    const lab = el("label");
    const radio = el("input", {type: "radio", name: "v-" + item.item_id, value: value});
    radio.checked = a.verdict === value;
    radio.addEventListener("change", () => { a.verdict = value; save(); });
    lab.appendChild(radio);
    lab.appendChild(document.createTextNode(" " + text));
    verdicts.appendChild(lab);
  }
  box.appendChild(verdicts);
  const tags = el("div", {class: "row"});
  tags.appendChild(el("b", {}, "Problems seen: "));
  for (const tag of data.tags) {
    const lab = el("label");
    const check = el("input", {type: "checkbox"});
    check.checked = a.tags.includes(tag);
    check.addEventListener("change", () => {
      a.tags = a.tags.filter(t => t !== tag);
      if (check.checked) a.tags.push(tag);
      save();
    });
    lab.appendChild(check);
    lab.appendChild(document.createTextNode(" " + tag.replace(/_/g, " ")));
    tags.appendChild(lab);
  }
  box.appendChild(tags);
  const notes = el("input", {type: "text", placeholder: "notes (optional)"});
  notes.value = a.notes;
  notes.addEventListener("input", () => { a.notes = notes.value; save(); });
  box.appendChild(el("div", {class: "row"})).appendChild(notes);
  root.appendChild(box);
});
function cell(value) {
  const text = String(value);
  return /[",\\n\\r]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
}
document.getElementById("download").addEventListener("click", () => {
  const missing = data.items.filter(item => !answer(item.item_id).verdict).length;
  if (missing && !confirm(missing + " item(s) have no verdict yet. Download anyway?")) return;
  const lines = [data.columns.join(",")];
  for (const item of data.items) {
    const a = answer(item.item_id);
    lines.push([item.item_id, data.rater, a.verdict, a.a_unsupported, a.a_words,
      a.b_unsupported, a.b_words, a.tags.join(";"), a.notes].map(cell).join(","));
  }
  const blob = new Blob([lines.join("\\n") + "\\n"], {type: "text/csv"});
  const link = el("a", {href: URL.createObjectURL(blob), download: "rater_" + data.rater + ".csv"});
  document.body.appendChild(link);
  link.click();
  link.remove();
});
save();
</script>
</body>
</html>
"""


def render_page(rater: str, items: Sequence[dict[str, object]]) -> str:
    """The rater's self-contained HTML page. ``items`` hold the blinded item fields plus
    ``images`` (data URLs)."""
    payload = {
        "rater": rater,
        "items": list(items),
        "tags": list(TAGS),
        "columns": list(SHEET_COLUMNS),
    }
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return _PAGE.replace("__RATER__", html.escape(rater)).replace("__DATA__", data)


def export_human_check(
    cfg: ExperimentConfig, left: Path, right: Path, out_dir: Path | None = None
) -> Path:
    """Write the rater pages, the blinded items and the private key; return the output folder."""
    out = Path(out_dir) if out_dir is not None else cfg.run_dir / "human_check"
    seed = cfg.experiment.seed
    pairs = make_pairs(read_stories(left), read_stories(right), seed=seed)
    chosen = set(sample_keys([p.key for p in pairs], cfg.eval.human_check_n, seed))
    pairs = [p for p in pairs if p.key in chosen]
    records = load_records(cfg, [p.key for p in pairs])
    write_blind(pairs, out / "raters" / "items.jsonl", out / "private" / "key.jsonl")
    items = [_page_item(p, records[p.key]) for p in pairs]
    for k in range(1, cfg.eval.human_check_raters + 1):
        order = list(items)
        random.Random(seed + k).shuffle(order)
        page = out / "raters" / f"rater_{k}.html"
        page.write_text(render_page(str(k), order), encoding="utf-8")
    log.info(
        "human check: %d items for %d raters in %s (send only the raters folder; the key is in %s)",
        len(items),
        cfg.eval.human_check_raters,
        out / "raters",
        out / "private",
    )
    return out


def _page_item(pair: Pair, record: StoryRecord) -> dict[str, object]:
    return {**item_row(pair), "images": [image_data_url(p) for p in record.images]}


def _flag(cell: str, where: str) -> int:
    value = cell.strip().lower()
    if value in ("", "0", "false", "no"):
        return 0
    if value in ("1", "true", "yes"):
        return 1
    raise ValueError(f"{where}: {cell!r} is not 0 or 1")


def read_sheets(paths: Sequence[Path]) -> list[dict[str, object]]:
    """Every row of the rater CSVs (files, or folders holding ``*.csv``), checked and parsed."""
    files: list[Path] = []
    for path in map(Path, paths):
        if path.is_dir():
            files.extend(sorted(path.glob("*.csv")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"{path} not found")
    if not files:
        raise FileNotFoundError(f"no rater CSV in {[str(p) for p in paths]}")
    rows: list[dict[str, object]] = []
    for file in files:
        with file.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = [c for c in SHEET_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{file}: not a rater sheet, missing column(s) {missing}")
            for n, row in enumerate(reader, 2):
                where = f"{file}:{n}"
                verdict = row["verdict"].strip()
                if verdict not in VERDICTS:
                    raise ValueError(f"{where}: verdict {verdict!r}; expected one of {VERDICTS}")
                tags = [t for t in row["tags"].split(";") if t.strip()]
                unknown = [t for t in tags if t not in TAGS]
                if unknown:
                    raise ValueError(f"{where}: unknown tag(s) {unknown}")
                rows.append(
                    {
                        "item_id": row["item_id"].strip(),
                        "rater": row["rater"].strip(),
                        "verdict": verdict,
                        "a_unsupported": _flag(row["a_unsupported"], where),
                        "a_words": row["a_words"].strip(),
                        "b_unsupported": _flag(row["b_unsupported"], where),
                        "b_words": row["b_words"].strip(),
                        "tags": tags,
                    }
                )
    return rows


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' κ for an ``(items, categories)`` table of rating counts, the same number of
    raters per item. NaN when every rating falls in one category."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or counts.shape[0] == 0:
        raise ValueError("counts must be a non-empty (items, categories) table")
    raters = counts.sum(axis=1)
    if raters.min() < 2 or not np.all(raters == raters[0]):
        raise ValueError("every item needs the same number of raters, at least 2")
    n = raters[0]
    p_items = ((counts * (counts - 1)).sum(axis=1)) / (n * (n - 1))
    p_bar = p_items.mean()
    shares = counts.sum(axis=0) / counts.sum()
    p_e = float((shares**2).sum())
    if p_e == 1.0:
        return float("nan")
    return float((p_bar - p_e) / (1.0 - p_e))


def majority(verdicts: Sequence[str]) -> str:
    """The verdict of more than half of the raters, else :data:`NO_MAJORITY`."""
    top, count = Counter(verdicts).most_common(1)[0]
    return top if count * 2 > len(verdicts) else NO_MAJORITY


def import_human_check(
    cfg: ExperimentConfig,
    sheets: Sequence[Path],
    key_path: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Read the rater sheets, check and unblind them; write the items and summary files and
    return the summary path."""
    out = Path(out_dir) if out_dir is not None else cfg.run_dir / "human_check"
    key = read_key(key_path if key_path is not None else out / "private" / "key.jsonl")
    rows = read_sheets(sheets)
    by_item: dict[str, dict[str, dict[str, object]]] = {}
    for row in rows:
        item, rater = str(row["item_id"]), str(row["rater"])
        if item not in key:
            raise ValueError(f"rater {rater} rated item {item}, which is not in the key")
        if rater in by_item.setdefault(item, {}):
            raise ValueError(f"rater {rater} rated item {item} twice")
        by_item[item][rater] = row
    raters = sorted({str(r["rater"]) for r in rows})
    unrated = sorted(set(key) - set(by_item))
    if unrated:
        raise ValueError(f"{len(unrated)} item(s) have no rating, e.g. {unrated[0]}")
    for item, given in by_item.items():
        absent = sorted(set(raters) - set(given))
        if absent:
            raise ValueError(f"item {item} is not rated by rater(s) {absent}")
    if len(raters) < cfg.eval.human_check_raters:
        log.warning(
            "%d rater(s) found, eval.human_check_raters is %d",
            len(raters),
            cfg.eval.human_check_raters,
        )

    items = sorted(by_item)
    counts = np.array(
        [[sum(by_item[i][r]["verdict"] == v for r in raters) for v in VERDICTS] for i in items]
    )
    kappa = fleiss_kappa(counts) if len(raters) >= 2 else float("nan")
    item_rows: list[dict[str, object]] = []
    for item in items:
        entry = key[item]
        given = [by_item[item][r] for r in raters]
        verdicts = [str(g["verdict"]) for g in given]
        top = majority(verdicts)
        tag_counts = Counter(t for g in given for t in g["tags"])
        row: dict[str, object] = {
            "item_id": item,
            "dataset": entry.get("dataset", ""),
            "split": entry.get("split", ""),
            "id": entry.get("id", ""),
            "system_a": entry["A"],
            "system_b": entry["B"],
            **{f"verdict_{r}": v for r, v in zip(raters, verdicts, strict=True)},
            "majority": top,
            "winner": top if top == NO_MAJORITY else unblind_one(top, entry),
        }
        for side in ("a", "b"):
            row[f"{side}_unsupported_share"] = sum(
                int(g[f"{side}_unsupported"]) for g in given
            ) / len(given)
            row[f"{side}_words"] = " | ".join(
                str(g[f"{side}_words"]) for g in given if g[f"{side}_words"]
            )
        row.update({f"tag_{t}": tag_counts.get(t, 0) for t in TAGS})
        item_rows.append(row)

    item_columns = [
        "item_id",
        "dataset",
        "split",
        "id",
        "system_a",
        "system_b",
        *(f"verdict_{r}" for r in raters),
        "majority",
        "winner",
        "a_unsupported_share",
        "a_words",
        "b_unsupported_share",
        "b_words",
        *(f"tag_{t}" for t in TAGS),
    ]
    _write_csv(out / ITEMS_FILE, item_columns, item_rows)
    summary = summary_rows(item_rows, len(raters), kappa)
    path = out / SUMMARY_FILE
    _write_csv(path, list(SUMMARY_COLUMNS), summary)
    log.info(
        "human check: %d items, %d raters, Fleiss' kappa %.3f, written to %s",
        len(items),
        len(raters),
        kappa,
        out,
    )
    return path


SUMMARY_COLUMNS: tuple[str, ...] = (
    "system_1",
    "system_2",
    "n_items",
    "n_raters",
    "fleiss_kappa",
    "wins_1",
    "wins_2",
    "ties",
    "both_bad",
    "no_majority",
    "win_rate_1",
    "win_rate_2",
    "unsupported_1",
    "unsupported_2",
)


def summary_rows(
    item_rows: Sequence[dict[str, object]], n_raters: int, kappa: float
) -> list[dict[str, object]]:
    """Win counts and rates per system pair; ``unsupported_k`` = share of items where more
    than half of the raters flagged that system's story."""
    by_pair: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in item_rows:
        pair = tuple(sorted((str(row["system_a"]), str(row["system_b"]))))
        by_pair.setdefault(pair, []).append(row)
    out: list[dict[str, object]] = []
    for (first, second), rows in sorted(by_pair.items()):
        n = len(rows)
        winners = Counter(str(r["winner"]) for r in rows)

        def flagged(system: str, rows: list[dict[str, object]] = rows) -> float:
            hits = 0
            for r in rows:
                side = "a" if r["system_a"] == system else "b"
                hits += float(r[f"{side}_unsupported_share"]) > 0.5
            return hits / len(rows)

        out.append(
            {
                "system_1": first,
                "system_2": second,
                "n_items": n,
                "n_raters": n_raters,
                "fleiss_kappa": kappa,
                "wins_1": winners[first],
                "wins_2": winners[second],
                "ties": winners["tie"],
                "both_bad": winners["both_bad"],
                "no_majority": winners[NO_MAJORITY],
                "win_rate_1": winners[first] / n,
                "win_rate_2": winners[second] / n,
                "unsupported_1": flagged(first),
                "unsupported_2": flagged(second),
            }
        )
    return out
