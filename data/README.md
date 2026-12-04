# data/

Only scripts, documentation and **ID lists** are committed here. Everything else is gitignored:

```
data/raw/<dataset>/        original downloads (annotations + images)     – gitignored
data/images/<dataset>/     resized images (long side ≤ 448 px)           – gitignored
data/processed/            unified JSONL: <dataset>_<split>.jsonl        – gitignored
data/splits/               id lists: <dataset>_<split>_<tag>.txt          – COMMITTED
```

## Datasets

| Dataset | Content | Images / story | Texts | Where to get it (owner: Parsa – fill in) |
|---|---|---|---|---|
| VIST | Flickr photo albums | 5 | DII, DIS, SIS | https://visionandlanguage.net/VIST/ – see `download_vist.sh` |
| VWP | Movie shots | 5–9 | SIS | https://huggingface.co/datasets/tonyhong/vwp (v2.1) – see `download_vwp.py` |
| AESOP | Clip-art panels | 3 | SIS | https://github.com/adobe-research/aesop (v1.0) - see `download_aesop.py` |

Eval resource: `python data/download_concreteness.py` writes the Brysbaert et al. (2014)
concreteness ratings (official supplementary .xlsx, converted) to
`data/raw/concreteness/brysbaert2014.tsv` for GROOViST. `python data/download_rovist_c.py` writes
the RoViST authors' ALBERT sentence-order model (their checkpoint, checksum-verified and converted
to weights only) to `data/raw/rovist_c/sop_albert_large.safetensors` for RoViST-C.
`python data/download_names.py` writes the name lists for `halluc_ner` to `data/raw/names/`:
`first_names.txt` (1990 US Census first names, public domain, checksum-verified) and
`places.txt` (GeoNames, CC BY 4.0: continents, countries, first-level regions and cities of at
least 100,000 people). GeoNames changes daily, so the download date and file hashes go to
`data/raw/names/sources.json`.

DII = descriptions of images in isolation · DIS = descriptions of images in sequence ·
SIS = stories of images in sequence (our training target).

## VWP (Visual Writing Prompts)

- Paper: Hong et al., TACL 2023 – https://vwprompt.github.io/
- Files: `vwp_v2.1_{train,val,test}.csv` from Hugging Face; shot images are linked in the
  CSV (`link0`–`link9`, MPI-INF server). `python data/download_vwp.py --split val` gets both
  into `data/raw/vwp/` (images: `data/raw/vwp/images/<split>/<folder>_<shot file>.jpg`; a
  shot can sit in two scene folders, so the folder is part of the name).
- Text: `anonymised_story` (names → `[male0]`, `[female1]` …), rewritten to "a man",
  "another man", "the first man" …; character names the anonymiser missed → "a person".
- Each story has its own shots (writers picked different shots of the same scene), so the
  images of a record are that row's links, in order.
- Dropped: train stories that use a shot that is also in val (`val_overlap`, checked first:
  17 train stories; same movie + shot number, from the val CSV, so training never sees a
  val/test frame); rows whose links do not match `img_id_list` and the text segments
  (mostly the CSV lost the 10th link; 15 in val, 373 in train before `val_overlap`),
  duplicates with the same images and the same anonymised text (2,294 in train before
  `val_overlap`), and the usual length / missing / broken checks. The test CSV is blind (no
  stories): VWP val is our VWP **test** set; **validation** and **train** both come from
  VWP train.
- Id lists, with no movie in two sets (#25). VWP splits by scene, not by movie: 38 of the 42
  val movies are also in train (and its blind test shares 29 of its 31 movies with train),
  so we split by movie ourselves:
  - test = `vwp_val_791`: one story per image sequence (several writers often wrote about
    the same shots); 42 movies.
  - validation = `vwp_train_dev200`: one story per scene, from 19 train movies that are not
    in val (whole movies, picked with seed 42 until they hold 200 scenes).
  - train = `vwp_train_5265`: every kept story of the other 89 train movies that are not in
    val. Train stories of the 38 val movies stay in `vwp_train.jsonl` but are in no list.

## Id lists and groups

`data.subset` picks the stories: `full` = all of them, any other tag = the ids in
`data/splits/<dataset>_<split>_<tag>.txt`. Run generation once per dataset and split (see
the E0 configs). `p13-prepare` writes each list once (seed 42) and never overwrites it.

| Dataset | Train (LoRA) | Validation (prompt tuning, model choice) | Test |
|---|---|---|---|
| VIST | – (not prepared yet) | `vist_val_dev200` (one story per album) | `vist_test_1010` (one story per album) |
| VWP | `vwp_train_5265` | `vwp_train_dev200` | `vwp_val_791` |
| AESOP | 0 (held out) | `aesop_train_dev200` | `aesop_test_991` |

`p13-prepare` also writes `data/processed/<dataset>_<split>_groups.tsv` (`id`, `group`; the
VWP scene or the VIST album) for the cluster bootstrap in eval. It is gitignored and shared with the JSONL.
For VWP it also writes `vwp_<split>_movies.tsv` (same format; the group is the movie, CSV
`imdb_id`) and `vwp_<split>_characters.tsv` (`id`, `characters`: the story's CSV
`char0`–`char4` names joined by `|`, as written, repeats removed; empty if the story has
none), for the hallucination check in eval. Same ids and order as the JSONL; find and read it
with `characters_path()` and `read_characters()` in `p13.data.vwp`. A few entries are titles,
not names (e.g. `Dr.`).

## AESOP (Abstract Encoding of Stories, Objects and Pictures)

- Paper: Ravi et al., ICCV 2021 - https://github.com/adobe-research/aesop
- Files: `python data/download_aesop.py` downloads the v1.0 release archives (`data.tar.gz`
  and `previews.tar.gz`, SHA-256 verified) into `data/raw/aesop/archives/` and extracts
  `train.json` (6,024 stories), `test.json` (991 stories), `character_names.json`,
  `objects.json`, and clean panel renders under `data/raw/aesop/image_renderings/<id>/`.
  It skips `previews/previews/` because those strips have story text drawn on the image.
- Note on image names: the raw JSON lists `panel_0.png`..`panel_2.png`, while the rendered
  files on disk are `panel_0.jpg`..`panel_2.jpg` (700x400 RGB). `p13-prepare` resolves each
  panel by filename stem and resizes it to long side <= 448 px.
- Text: normal-cased English prose with the 20 original doll names kept untouched; `story`
  joins the 3 panel texts and `dis` keeps the 3 per-panel texts (`dii` is `[]`).
- Splits: AESOP has only `train` and `test` (no `val` split). We hold out AESOP as an unseen
  visual domain test set (0 LoRA training stories):
  - calibration / sanity dev = `aesop_train_dev200`: 200 stories sampled from `train.json`
    (seed 42).
  - test = `aesop_test_991`: all 991 stories in `test.json`.

## Licensing / GDPR

VIST photos are Flickr images of real people. They are used for research only, are never
redistributed, and must **never be committed** to this repository (enforced by pre-commit
and `tests/test_repo_hygiene.py`). Check each dataset's terms before use.

VWP stories are Apache-2.0; the movie shots belong to their copyright holders (see each
`imdb_id`) and are for academic use only. The same rule applies: never commit them.

AESOP code and dataset are under Adobe Research's non-commercial research license (academic
research and teaching only). Never commit raw files or rendered panels.

## Pipeline

```bash
bash data/download_vist.sh                  # manual steps documented inside
python data/download_vwp.py --split val     # CSV + shot images (needs the venv)
python data/download_aesop.py               # v1.0 JSON + clean panel images (needs the venv)
p13-prepare --config configs/e0_zeroshot.yaml --split val  --set "data.datasets=[vist,vwp]"
p13-prepare --config configs/e0_zeroshot.yaml --split test --set "data.datasets=[vist,aesop]"
p13-prepare --config configs/e0_zeroshot.yaml --split train --set "data.datasets=[aesop]"
```

Run one split at a time: `--split all` runs train first (it fails if the train images are not
downloaded) and VWP refuses its blind test split.
