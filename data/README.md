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

## VIST (Visual Storytelling)

- Text: SIS `text` (lower-cased, tokenised), detokenised by `p13.data.text.detokenize`.
  VIST hides every WORD of a name: people as `[male]` / `[female]`, places and organizations
  as BARE `location` / `organization` words ("Minute Maid Park" -> `location location
  location`). `original_text` is read only to find which bare words hide a name (a real
  "location" stays); it is never written to the JSONL.
- Photos are turned upright by their EXIF orientation tag (`images.upright_turn`): tag 3
  always, tag 6 / 8 only if the photo is stored as landscape (many Flickr photos are already
  upright but keep the old tag). `vist.KEEP_ORIENTATION` lists photos whose tag is wrong
  (433031095). Rule and checks: #50.
- Broken characters (UTF-8 read as cp1252, up to three times) are repaired: "café" gets its
  accent back, curly apostrophes become `'` (4 val, 9 test, 77 train sentences). One train
  story stays partly broken (6890, a character is lost in the source).
- A run of placeholders is one name and becomes one phrase: "a man", "a woman", "a place",
  "an organization", then "the …". Titles and nearby words pick the phrase: "mrs. Gregg" ->
  "the woman", "Dr. X" -> "a doctor", "St. Patrick's Day" -> "a saint's day", "my friend
  Lucy" -> "my friend", "a dog named Max ran" -> "a dog ran", "little Jimmy" -> "a little
  boy", "baby James" -> "a baby" (rules in `rewrite_story_placeholders`). DII / DIS keep the
  simple rewrite (`rewrite_placeholders`).
- Known limits (for the report): the anonymiser sometimes tagged the wrong thing ("Sydney had
  fun" -> "a place had fun", "the DSLR" -> "the organization"); names used as modifiers read
  oddly ("the man statue" for "the Abraham Lincoln statue", "an organization game"); and
  "the man" / "the woman" can point to a different person than the first mention, or to a
  pet ("our dog ... a man ran").
- Train (LoRA, E1b): only `vist_train_1000` (1,000 stories, one per album, all 69 event types
  in the shares of full train, nothing shared with val / test). The stories were chosen before
  any image was downloaded (`choose_vist_train.py` -> `vist_train_candidates.tsv`: 1,000 main
  + 362 reserve). `extract_vist_train.py` takes only their photos out of the 13 official
  image parts (274 GB, checked against the official sha1); a main story with a missing,
  broken or "no longer available" photo is replaced by the next reserve story of its event
  type. `vist_train_1000_events.tsv` compares our event types with full train;
  `vist_train_1000_photos.tsv` lists every photo (album, part, SHA-256, licence).
  `p13-prepare --split train` builds every train story whose photos are on disk (3,890), so
  always train with the `1000` list, never on the full `vist_train.jsonl`.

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
  - smaller train sample = `vwp_train_1000` (`choose_vwp_train.py`, seed 42): 1,000 stories of
    `vwp_train_5265`, one per scene, all 89 movies; only the movies with the most scenes lose
    some. Same size as `vist_train_1000`, for the VIST + VWP LoRA run.

## Id lists and groups

`data.subset` picks the stories: `full` = all of them, any other tag = the ids in
`data/splits/<dataset>_<split>_<tag>.txt`. Run generation once per dataset and split (see
the E0 configs). `p13-prepare` writes each list once (seed 42) and never overwrites it.

| Dataset | Train (LoRA) | Validation (prompt tuning, model choice) | Test |
|---|---|---|---|
| VIST | `vist_train_1000` (one story per album) | `vist_val_dev200` (one story per album) | `vist_test_1010` (one story per album) |
| VWP | `vwp_train_5265`; sample `vwp_train_1000` (one story per scene) | `vwp_train_dev200` | `vwp_val_791` |
| AESOP | - | `aesop_train_dev200` | `aesop_test_991` |

`aesop_train_dev200` is only for metric calibration (and zero-shot format sanity checks);
never train on `aesop_train.jsonl`.

`p13-prepare` also writes `data/processed/<dataset>_<split>_groups.tsv` (`id`, `group`; the
VWP scene, the VIST album, or the AESOP 3-panel image hash) for the cluster bootstrap in eval.
It is gitignored and shared with the JSONL.
For VWP it also writes `vwp_<split>_movies.tsv` (same format; the group is the movie, CSV
`imdb_id`) and `vwp_<split>_characters.tsv` (`id`, `characters`: the story's CSV
`char0`–`char4` names joined by `|`, as written, repeats removed; empty if the story has
none), for the hallucination check in eval. Both list every story of the CSV in CSV order, also
the ones the JSONL drops (a missing image doesn't change a movie's names); find and read them
with `characters_path()` and `read_characters()` in `p13.data.vwp`. A few entries are titles,
not names (e.g. `Dr.`).

Eval of any VWP split needs all four files, `vwp_{train,val}_{characters,movies}.tsv`: a
story is checked against the names of its whole movie in train and val together. So run
`p13-prepare` for VWP train and val before eval, and copy all four with the JSONL when the
processed data moves to another machine (e.g. Colab).

## AESOP (Abstract Encoding of Stories, Objects and Pictures)

- Paper: Ravi et al., ICCV 2021 - https://github.com/adobe-research/aesop
- Files: `python data/download_aesop.py` downloads the v1.0 release archives (`data.tar.gz`
  and `previews.tar.gz`, SHA-256 verified) into `data/raw/aesop/archives/` and extracts
  `train.json` (6,024 stories), `test.json` (991 stories), `character_names.json`,
  `objects.json`, and clean panel renders under `data/raw/aesop/image_renderings/<id>/`.
  It skips `previews/previews/` because those strips have story text drawn on the image.
  The 2.1 GB of `.tar.gz` files stay in `data/raw/aesop/archives/` for offline re-extraction;
  pass `--delete-archives` (or delete `archives/` after unpacking) to free 2.1 GB (doing so
  turns off local archive reuse on the next run).
- Images and counts: the raw JSON lists `panel_0.png`..`panel_2.png`, while the rendered
  files on disk are `panel_0.jpg`..`panel_2.jpg` (700x400 RGB). `p13-prepare` resolves each
  panel by filename stem, checks that `train.json` and `test.json` share no `storyid` and
  match their `split` field, and resizes kept panels to long side <= 448 px (`train`: 6,024
  of 6,024 kept, 0 dropped; `test`: 991 of 991 kept, 0 dropped).
- Text (raw human prose + our 3 light surface fixes): the paper ships raw crowdsourced text
  (with human typos, occasional first-person or script-style dialogue, and the 20 fixed doll
  names from `character_names.json` in 908/991 test stories). We keep human spelling,
  grammar, and doll names untouched (so `model="human"` naturally shows high `halluc_ner` on
  AESOP, noted in the report), set `dis` and `dii` to `[]` (AESOP has no image captions), and
  apply only 3 surface fixes before joining the 3 panels into `story`:
  1. Turn `` ` ``, `´`, `‘`, `’` into `'`, `“`, `”` into `"`, `…` into `...`, and remove `\u200b`.
  2. Remove spaces before `.,!?;:` and add a missing space after sentence `.` and `,!?` when
     followed by a letter (`house.He` -> `house. He`), keeping abbreviations (`a.m.`,
     `Ph.D.`, `T.V.`), decimals, and `COVID-19` intact.
  3. Insert `.` between two panels when the first has no ending punctuation and the next
     starts with a capital letter or dialogue dash (`- `) (avoids run-on merges for `RoViST-C`).
- Splits and groups: AESOP has only `train` and `test` (no `val` split; `p13-prepare` skips
  `val` cleanly). We hold out AESOP as an unseen visual domain test set:
  - calibration only = `aesop_train_dev200`: 200 stories sampled from `train.json` (seed 42);
    never train on `aesop_train.jsonl`.
  - test = `aesop_test_991`: all 991 stories in `test.json`.
  - `aesop_<split>_groups.tsv` groups stories by the SHA-256 of their 3 raw panel images so
    duplicate-panel submissions share one cluster in the eval bootstrap.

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
python data/extract_vist_train.py --archive <train_split.N.tar.gz>   # VIST train: once per part
python data/extract_vist_train.py --finish  # after all 13 parts: vist_train_1000 + tables
python data/download_vwp.py --split val     # CSV + shot images (needs the venv)
python data/download_aesop.py               # v1.0 JSON + clean panel images (needs the venv)
p13-prepare --config configs/e0_zeroshot.yaml --split val  --set "data.datasets=[vist,vwp]"
p13-prepare --config configs/e0_zeroshot.yaml --split test --set "data.datasets=[vist,aesop]"
p13-prepare --config configs/e0_zeroshot.yaml --split train --set "data.datasets=[aesop]"
```

Run one split at a time when only part of a dataset is downloaded: `--split all` skips splits
a dataset does not have (VWP's blind `test` and AESOP's `val`), and runs `train` first (so it
fails if the train images are not downloaded).
