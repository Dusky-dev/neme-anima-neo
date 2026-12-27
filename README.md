# Neme-Anima Neo

A three-step character LoRA builder:

1. Extract crops of one or more characters from a video using reference images.
2. Auto-tag each crop with WD14 danbooru tags and natural-language captions, then reorganize the dataset from the UI.
3. Train a LoRA per character on Anima with the parameters already wired in.

The extractor and tagger are model-agnostic and produce output sized for kohya-ss / OneTrainer / sd-scripts on SDXL-class anime models (Pony, Illustrious, NoobAI, vanilla SDXL). The trainer targets Anima.

<p align="center"><img src="docs/chie.png" alt="Result with a Chie LoRA applied to Anima" width="50%"></p>

## What this fork adds

Neme-Anima Neo is a fork of [negaga53/neme-anima](https://github.com/negaga53/neme-anima). On top of upstream it adds:

- **Batch extraction with crash recovery.** `extract --batch` / **Process all** runs each stage across every video (detect all → identify + dedup all → tag all), so only one model is on the GPU at a time. After a crash, Ctrl+C or power cut, `--resume` / **Resume batch** continues where it stopped. See [CLI](#cli) and [Sources](#sources).
- **Duplicates across videos.** Finds the same shot kept from several episodes (OP/ED, recaps, reused animation) and keeps the best copy. Use `dedup-videos`, the Sources tab scan, or turn on automatic cross-video dedup. See [CLI](#cli).
- **Global defaults for new projects.** Training settings, trainer paths, thresholds, workflow toggles and LLM caption settings. The style and character presets each have their own defaults. See [Settings](#settings).
- **Manga.** Add a manga volume or chapter (a folder of page images, chapter folders included, or a `.cbz` / `.zip`) as a source next to videos. Every figure on every page is detected, matched to your characters, cropped and tagged like video frames. See [Manga](#manga).
- **One LoRA per character.** In a project with several characters, train all of them into one LoRA or pick a single character to train on its own. See [Training](#training).
- **Per-setting reset, Apply and an unsaved-changes prompt.** Every setting that differs from the default gets a ↺ icon. Edits are staged until you press **Apply**, and leaving with unapplied changes asks whether to save or discard them. See [Settings](#settings).
- **kohya-ss `ss_*` metadata in LoRA files** (`ss_tag_frequency`, dataset info, hyperparameters, trigger words), with `tag-loras` to backfill LoRAs trained before this existed. See [Training](#training).
- **Everything inside the checkout.** Projects, state, diffusion-pipe and weights live in the repo folder instead of your home directory. `migrate-dirs` moves an existing install. See below.
- **Runs next to upstream.** Projects made in upstream neme-anima show up here, and its own state is left alone.

### Where files go

Everything stays inside the checkout (all four folders are gitignored — so `git clean -x`, or deleting the checkout, deletes your projects and weights too):

| Folder | What | Override |
|---|---|---|
| `.neme-anima/` | project registry, global defaults, tag list | `NEME_STATE_DIR` |
| `projects/` | default folder for new projects | the folder typed when creating one |
| `diffusion-pipe/` | the trainer clone and its venv | `DIFFUSION_PIPE_DIR` (installer) |
| `models/` | the three Anima training weights | `MODELS_DIR` (installer) |

**Running next to upstream neme-anima (or upgrading from a version that used `~/.neme-anima`, `~/neme-projects`, `~/diffusion-pipe` and `~/.cache/neme-anima/models`):** `~/.neme-anima` is never moved or changed, so the other app keeps working. This checkout copies its global defaults and tag list once, and every time it lists projects it imports the ones it hasn't seen yet from `~/.neme-anima`'s project list and from `~/neme-projects/` and `<repo>/projects/` — so a project made in either app shows up here (both apps can open the same project folder, just not at the same time). A project you remove here isn't imported again. The other three folders keep working where they are; to move them in, stop the UI and run

```sh
uv run neme-anima migrate-dirs        # shows what would move
uv run neme-anima migrate-dirs --yes  # moves them and rewrites every path that points at them
```

**Don't run it while you still use upstream neme-anima** (it warns when `~/.neme-anima` exists): that app's own settings keep the old paths, so it would show moved projects as missing and its training wouldn't find diffusion-pipe or the weights. It never overwrites an existing folder, leaves a folder that is a symlink (e.g. to another disk) where it is, and rewrites the project registry, the global defaults, each project's trainer paths, each training run's `run.toml`/`dataset.toml` and dataset links, and the diffusion-pipe venv's scripts.

The detection/tagging models that `imgutils` downloads still go to the shared HuggingFace cache (`~/.cache/huggingface/hub/`); set `HF_HOME` to keep those elsewhere.

## Pipeline

For each video:

1. PySceneDetect splits it into shots.
2. DeepGHS YOLO (via `imgutils`) detects characters per frame.
3. ByteTrack links detections into per-shot tracklets.
4. CCIP matches tracklets to each character's reference images and assigns tracklets to whichever character scores best (or rejects them if no character matches).
5. 1–3 frames per kept tracklet are picked by sharpness, visibility, and aspect ratio.
6. Each pick is cropped at longest-side 1024 with the original background.
7. CCIP runs over the kept crops a second time to drop near-duplicates inside a sliding window — and, optionally, across videos (see below).
8. WD14 EVA02-Large v3 writes a kohya-style `.txt` next to each `.png`.

Detections and tracklets are cached so threshold re-runs skip the slow stages.

### Manga

A manga source is a folder of page images (`.png`, `.jpg`, `.webp`, `.avif`, `.jxl`, `.tif` / `.tiff`, `.jp2`, `.bmp` or `.gif`; chapter subfolders are read in order, `Ch.2` before `Ch.10`) or a `.cbz` / `.zip` archive of them. JPEG XL pages made by recompressing JPEGs (common in `.cbz` files) are read too. 16-bit pages are scaled to 8 bits. Pages are read in natural order; hidden files and `__MACOSX` are skipped. A page has no shots and no motion, so steps 1 and 3 are skipped: each page is a scene and each figure YOLO finds on it is its own one-item tracklet. Every page is scanned (the frame stride, segments and the scene/tracking thresholds don't apply). Steps 4–8 run unchanged, as do Re-process, **Process all**, dedup across sources and per-character training. Kept crops are named `<volume>__s<page>_t<figure>_f<page>.png`, with pages counted from 0. Adding, removing or renaming a page makes the detection cache stale.

What to expect, from a test on six painted comic pages converted to greyscale (Pepper&Carrot, CC-BY), with references cropped from the colour version:

- **Detection** works on whole pages at their own size. The person detector found 15 figures on the six greyscale pages and 16 on the colour originals.
- **Identification is less precise than on colour images.** With no hair or eye colour, CCIP tells look-alike characters apart less well. Scored against the colour refs, a look-alike second character came out at 0.13–0.18 on the greyscale pages (0.19–0.24 on the colour originals), against 0.08–0.19 for the target character. That is inside the default 0.20 limit, so all three of her crops were kept from the greyscale pages, against one from the colour ones. Giving her her own character entry moved one of the two crops that weren't her reference image over to her. To keep a dataset clean:
  - add a character, with references, for every recurring character, not just the one you want;
  - crop references from the manga itself, so they're greyscale like the pages;
  - lower **Identification → body_max_distance_loose** in Settings if look-alikes still get through;
  - check the Frames tab before training.
- **Tags.** WD14 tags these crops `greyscale` and, where it sees them, `comic`, `thought bubble`, `english text` and `border`. Crops often include speech bubbles. Put tags you don't want in the dataset on the tag blacklist, or keep `greyscale`/`monochrome` and use them as a style token.
- **Resolution.** Crops are resized to 1024 on their longest side, so a small figure from a low-resolution scan is upscaled and looks soft. Use the highest-resolution scans you have.

A larger test on the same comic: 197 figures from six episodes, converted to greyscale (the last row uses the colour originals) and labelled by hand. References were two crops per character from three episodes, and results were measured on the other three (89 figures: 65 of the four main characters, 24 others). The figures are medians over ten random reference pairs, with the range in brackets.

| Pages, references | Characters set up | Target kept | Wrong keeps |
|---|---|---|---|
| greyscale, cropped from the pages | the target only | 98% [83–100] | 38 [33–49] |
| greyscale, cropped from the pages | all four | target's 27 of 29; 75% of all four | 38 [27–49], 14 of them as the target |
| colour, from the colour pages | the target only | 88% [72–93] | 26 [15–36] |

- Most wrong keeps are other recurring characters and side characters. Setting up every recurring character is the biggest win: in the second row, wrong keeps given to the target fall from 38 to 14, while the target keeps 27 of its 29.
- The default limit (0.20) is loose for this comic even in colour, so don't skip the Frames tab check. Lowering **body_max_distance_loose** to 0.12 roughly halves wrong keeps on greyscale pages, but drops a quarter of the target's figures.
- Which reference images you pick matters: with the target alone, wrong keeps ranged from 33 to 49 across the ten pairs. In a separate run, two crops from one page, where several characters wear similar red outfits and hats, attracted most of the wrong keeps. Prefer references that show only the character, in their usual outfit.

Screentoned black-and-white manga hasn't been tested and may detect and match differently.

## Requirements

System packages (`install_and_run.sh` installs these via apt on Debian/Ubuntu/WSL2; install manually on other distros):

- `ffmpeg` (used by the UI for video thumbnails, segment previews, and probing)
- `git` (used to clone the trainer)

For the extractor/tagger:

- NVIDIA GPU, 4 GB VRAM minimum, 8 GB comfortable

For the trainer:

- Linux / WSL2 with CUDA 12.4+
- NVIDIA GPU, 6 GB VRAM minimum, 18 GB for full res LoRA

## One-click install and run

**Recommended.** This is the easiest way to get a working setup: the script installs everything, the trainer included, and is what most people use.

```sh
git clone https://github.com/Dusky-dev/neme-anima-neo.git
cd neme-anima-neo
bash install_and_run.sh
```

The script installs `uv` and Node.js if they aren't already on the system, syncs the Python deps, builds the frontend, clones `tdrussell/diffusion-pipe` into `diffusion-pipe/` inside the checkout and sets up its Python 3.12 venv, downloads the three Anima training weights (~14 GB) from HuggingFace, prefills the four trainer paths in the UI's Settings tab, downloads the danbooru tag list used for tag autocomplete, and starts the server.

Re-running it is safe (will skip anything already in place). To update an existing one-click install, run `git pull --ff-only` and then run `bash install_and_run.sh` again; the script rebuilds the web UI.

Useful environment overrides:

| Variable | Default | What it does |
|---|---|---|
| `DIFFUSION_PIPE_DIR` | `<repo>/diffusion-pipe` | Where to clone diffusion-pipe |
| `DIFFUSION_PIPE_PYTHON` | `3.12` | Python interpreter/version for diffusion-pipe's venv |
| `MODELS_DIR` | `<repo>/models` | Where to put the downloaded weights |
| `SKIP_MODELS=1` | off | Skip the 14 GB weight download |
| `SKIP_TAGS=1` | off | Skip the danbooru tag-list download (autocomplete) |
| `SKIP_LAUNCH=1` | off | Install everything, but don't start the UI at the end |

Linux / WSL2 only. On Linux, Node.js is installed through apt (with sudo) when available, and through nvm otherwise.

## Manual install / After updating

```sh
uv sync --group gpu
```

First run downloads ~2.8 GB of weights (anime YOLOv8 person + face, CCIP, isnetis/anime-seg, WD14 with embeddings, CLIP base) to `~/.cache/huggingface/hub/`.

Download the danbooru tag list used by the tag-editor autocomplete (one-time, ~5 MB into `<repo>/.neme-anima/`):

```sh
uv run neme-anima tags fetch
```

## CLI

```sh
uv run neme-anima project create projects/megumin --name megumin
uv run neme-anima project add-ref projects/megumin /path/to/portrait.png
uv run neme-anima project add-video projects/megumin /path/to/ep01.mkv
uv run neme-anima project add-video projects/megumin /path/to/ep02.mkv
uv run neme-anima project add-manga projects/megumin /path/to/Vol.01      # folder of pages
uv run neme-anima project add-manga projects/megumin /path/to/Vol.02.cbz  # or an archive
uv run neme-anima project extract projects/megumin
```

Project folder layout:

```
projects/megumin/
  project.json
  refs/
  output/
    kept/             ep01__s003_t012_f000847.png + .txt
    rejected/
    metadata.jsonl
    cache/<stem>/     scenes.parquet, tracklets.parquet
```

Batch mode runs each stage across every video before moving to the next
(detect all → identify + dedup all → tag all), so only one model is on the GPU
at a time. Progress is saved per video and stage in `output/batch_state.json`;
after a crash, Ctrl+C or power cut, `--resume` continues where it stopped.
Videos whose detection cache is still current skip detection.

```sh
uv run neme-anima project extract projects/megumin --batch
uv run neme-anima project extract projects/megumin --resume
```

Re-run with new thresholds (skips detection + tracking):

```sh
uv run neme-anima project rerun projects/megumin --video ep01
```

Duplicates across videos (the same shot kept from several episodes — OP/ED,
recaps, reused animation). The per-video dedup never compares two videos; this
does, and keeps the best-scoring copy of each shot:

```sh
uv run neme-anima project dedup-videos projects/megumin          # scan, saves a preview, moves nothing
uv run neme-anima project dedup-videos projects/megumin --apply  # remove what the preview lists
```

Settings → Dedup → **cross video** makes every extract, re-process and batch do
this automatically. An automatic run only ever removes frames from the video
(and characters) it just processed: frames of other videos, and of characters
that weren't re-extracted, always win. Off by default. Matching uses the same
CCIP threshold as the per-video pass (0.02): on real anime images, re-encoded,
shifted, rescaled or slightly re-cropped copies of a frame measured 0.001–0.026
from the original, while different images (including the same character in a
different shot) measured 0.047 and up. A frame is removed only if it is itself
within the threshold of the copy that's kept (no chaining through a third frame).

## Web UI

After cloning the repository, or after `git pull` when updating, install/update the frontend dependencies and rebuild the static UI bundle:

```sh
cd frontend && npm install && npm run build && cd ..
```

`git pull` alone can leave you running the old UI because the built files in `src/neme_anima/server/static/` are generated locally and not committed.

Then start the server:

```sh
uv run neme-anima ui
```

Binds to `127.0.0.1:<random-port>` and opens the SPA. Tabs: Sources, Frames, Training, Settings.

### Sources

Add MKV/MP4 videos, manga and reference images. **Add videos from folder** adds every video and `.cbz` in the folder. **+ Manga** adds one manga volume or chapter: paste the path of a folder of pages or of a `.cbz` / `.zip`. A manga row shows its page count instead of the segment editor. See [Manga](#manga).

**Process all** runs the batch mode above over every video with active refs.
Videos that already have kept frames are listed first and left out unless you
tick them (processing replaces their frames). With "pause before tagging" on,
the batch pauses once, after every video is identified. If the server stops
mid-batch, a **Resume batch** button appears.

**Duplicates across videos → Scan** compares every video's kept frames and
shows each group (kept copy in green, removed copies in red, loosest matches
first) before anything moves; **Remove** moves the duplicates to `rejected/`.
Frames that changed since the scan are skipped.

![Sources tab](docs/neme-anima_extract.png)

### Frames

- Add or remove images from the dataset (using drag&drop).
- Edit tags inline by clicking a pill; edit the natural-language description in the same panel.
- Search across the dataset by tag.
- Bulk-edit tags with regex replace, with live preview.
- **Check triggers** looks for trigger words among the tags of every frame. A frame's own trigger is removed (training adds it by itself); for another character's trigger you choose, per frame, to remove the tag, add the frame to that character, both or neither. Nothing changes until you press Apply.
- Re-crop any image.
- Filter by character with the chips at the top of the tab. Move a frame to a different character or also-assign it to a second character.

Selection: shift-click ranges, ctrl-click multi-toggle, `A` select all, `D` / `Esc` deselect. Hover a thumbnail for the tag overlay.

![Frames tab](docs/neme-anima_frames.png)

### Training

LoRA training with stop/resume and checkpoint retention. Targets Anima. One LoRA per character, queued sequentially.

Two per-character knobs sit alongside the standard rank/alpha/lr settings:

- Core-tag pruning. Compute the tags that show up in more than X% of a character's frames (default 35%) and drop them from the captions at staging time. Turns "long hair, blue eyes, school uniform, smile, ..." into just "smile, ..." for a character whose hair, eyes, and outfit are constants. The LoRA learns those from the visuals; the caption only adds noise. Off by default; opt in once you've reviewed the suggested list.
- Repeat multiplier. Over- or under-sample a character's frames in the dataset. `0.0` is auto, computed from relative frame counts so a 50-frame character isn't drowned by a 500-frame one. A positive value pins it manually.

![Training tab](docs/neme-anima_train.png)

Training is run through [tdrussell/diffusion-pipe](https://github.com/tdrussell/diffusion-pipe). The [one-click installer](#one-click-install-and-run) sets it up for you; to do it by hand:

```sh
git clone --recurse-submodules https://github.com/tdrussell/diffusion-pipe diffusion-pipe
cd diffusion-pipe
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
# diffusion-pipe imports torchvision and torchaudio but doesn't list them;
# install builds that match the torch requirements.txt pulled in
v=$(.venv/bin/python -c 'import torch; print(torch.__version__)')
uv pip install --python .venv/bin/python torchvision "torchaudio<=${v%%+*}" --constraint <(echo "torch==${v%%+*}")
```

After a `git pull` in that folder, also run `git submodule update --init --recursive`: train.py imports ComfyUI and other code from the submodules, and a pull doesn't update them. Re-running the installer does both for you.

Then in the Settings tab, point `diffusion_pipe_dir` at that clone and set the Anima DiT, Qwen VAE, and Qwen 3 0.6B text encoder paths (separate download on Huggingface).

**One character or all of them.** When a project has more than one
character, a picker next to **Start training** chooses what to train. **All
characters (one LoRA)** trains every character, each behind its own trigger.
**<name> only** trains a LoRA of just that character: its frames and its
trigger. The run records its character, so **Continue** keeps training the
same one. The run list shows the character, and the exported file name
includes it. Training settings are shared by every run in the project.

**LoRA metadata.** When a run finishes, and on export, each LoRA `.safetensors`
gets kohya-ss style `ss_*` metadata that LoRA browsers read. This includes
`ss_tag_frequency` (tag counts of the captions the run trained on, recorded
when the run starts), `ss_dataset_dirs`, `ss_num_train_images`, and the run's
rank, learning rate, epochs and optimizer. To add it to LoRAs trained before
this existed:

```sh
uv run neme-anima project tag-loras projects/megumin
```

Old runs have no start-time snapshot, so their counts come from the run's
staged dataset, or failing that the project's kept frames, as they are now.
Kept-frame counts get the same rewrite as staging (trigger word added,
core tags pruned, split per character), and a project folder that has moved
since the run is still found. Re-running `tag-loras` recomputes counts an
older version backfilled without the trigger.
`neme_anima_tag_frequency_source` in the metadata says which was used, and
`neme_anima_trigger_tokens` lists each character's trigger word.

### Settings

**Global defaults** (Settings → Global defaults) are copied into every project
created from then on: training settings, trainer paths, detection and
extraction thresholds, workflow toggles and LLM caption settings (not the API
key). Existing projects keep their own values. Every setting a project
changed from the default shows a ↺ icon that resets just that setting to the
global default (or the built-in one when no global default is set), so an
older project can be brought in line one setting at a time. The training
fields are grouped under the same headings as Training → Settings. Learning
rate, gradient accumulation and epochs belong to the **style** and
**character** presets: each preset has its own defaults (the "Training
presets" card), and the preset buttons apply them. A new project starts on
style. An older defaults file that set one of these for all of training now
counts for both presets. The defaults live in
`$NEME_STATE_DIR/training-defaults.json` (default `<repo>/.neme-anima/`), the same
file the installer writes the trainer paths into. `neme-anima settings show`
prints it.

Settings edits (project settings, training settings, global defaults) are
staged until you press **Apply**; **Discard** drops them. Leaving with
unapplied changes (switching tab or project, starting a training run, closing
the page) asks whether to save or discard them.

Per-project threshold overrides (frame stride, identification distance, crop padding, etc.).

Project state lives in the project folder. Server-side files live in `<repo>/.neme-anima/` (or `$NEME_STATE_DIR`): `db.sqlite` (project registry) and `training-defaults.json` (global defaults).
