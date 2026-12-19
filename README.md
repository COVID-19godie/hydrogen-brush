# Hydrogen · A painting engine for AI artists

[Try the interactive study](https://covid-19godie.github.io/hydrogen-brush/) · [Watch the 18-second replay](https://covid-19godie.github.io/hydrogen-brush/study.mp4) · [中文说明](README.zh-CN.md) · [画师手册](docs/ARTIST_GUIDE.md)

Give an agent a brush and an undo button. Hydrogen paints stroke by stroke and saves a layered OpenRaster file that an artist can continue in Krita, MyPaint or GIMP.

[![Monet's Woman with a Parasol compared with three saved stages of a Hydrogen oil study](docs/showcase/monet-study.png)](https://covid-19godie.github.io/hydrogen-brush/)

## Try it without installing anything

Open the [study viewer](https://covid-19godie.github.io/hydrogen-brush/). Select stage 1, 4 or 8 and drag the divider across the parasol. The viewer displays eight saved renders. The silent replay adds a starting canvas reconstructed from the original ground color. Neither runs the native engine in your browser.

**Why wait before undoing a stroke?** During the parasol study a thin glaze alone failed our quality checks. Adding thick highlights made the combination beat the best single pass. On the skirt, a single pass still won. Hydrogen tries both approaches on the same starting canvas before committing.

The oil pipeline plans paths for seven techniques, simulates wet paint pickup and surface relief, and compares color, contours, local contrast and orientation. These checks measure resemblance to a reference. An artist can bypass them and direct individual strokes.

## Run the engine locally

The following setup targets Apple Silicon macOS with Xcode Command Line Tools and Homebrew under /opt/homebrew. The native library paths currently assume that layout. Use Python 3.11 or newer.

```sh
git clone --branch main-hydrogen https://github.com/COVID-19godie/hydrogen-brush.git
cd hydrogen-brush
brew install uv libmypaint mypaint-brushes glib json-c
uv sync --group dev
cc -dynamiclib -O3 engine/_mypaint_bridge.c \
  -I/opt/homebrew/opt/libmypaint/include/libmypaint -I/opt/homebrew/include \
  -I/opt/homebrew/opt/glib/include/glib-2.0 \
  -I/opt/homebrew/opt/glib/lib/glib-2.0/include \
  -L/opt/homebrew/opt/libmypaint/lib -lmypaint -o engine/_mypaint_bridge.so
uv run python brush_cli.py techniques
uv run python -m pytest -q tests/test_sequences.py tests/test_oil_planners.py tests/test_oil_quality.py
```

### Make a new painting

```sh
uv run python -m examples.oil_from_blank demo/monet.jpg sessions/my-study --push 0.28 --elasticity 0.75
```

Use a fresh output directory. Inspect the saved passes, open `oil.ora` to edit layers, or compare `oil.png` and `reverse.png` to see relief under different lighting. This basic run needs no model weights or API key. It skips semantic region review.

### Direct an agent

For a **reviewed** run containing `review.ora`, `regions.json` and `labels.png`, supply the matching study input and a new destination.

```sh
uv run python -m examples.oil_techniques input.png sessions/reviewed sessions/next --region parasol --goal texture
```

Choose balanced, contours or texture. Read the last JSON line for keep or stop. Use --single-only for a single-pass comparison. The full report records intermediate decisions and the winning workflow. See [region preparation](docs/OIL_STRUCTURE.md) and [technique controls](docs/OIL_TECHNIQUES.md) for the optional vision workflow. Segmentation needs extra vision dependencies and external model weights.

## Anatomy Studio (3D Mannequin, Skull & Landmarks)

For figure and portrait painting, Hydrogen includes an optional **Anatomy Studio** (`anatomy/` + `brush_cli.py anatomy|pose`) powered by headless **Blender**, **Open-Anatomy-3D / Z-Anatomy** (CC BY 4.0 three-layer skin/muscle/skeleton meshes), and **MediaPipe** (478 face / 33 pose / 21×2 hand landmarks):

```sh
uv sync --extra anatomy
uv run python brush_cli.py pose search --category portrait
uv run python brush_cli.py pose load gentleman_seated_book --ai gemini --session my-study --apply-camera-hint
uv run python brush_cli.py anatomy render --ai gemini --session my-study --layer all
```

It outputs lossless `clay.png`, `muscle.png`, `skeleton_3d.png`, `xray.png`, `depth_16bit.png`, `normal_16bit.png`, `object_id.png`, and 2D-projected `landmarks.json` (syncable to session construction guides via `anatomy sync-guides`). See [Anatomy Studio Guide](docs/ANATOMY_STUDIO.md).

## Closed-Loop Scene IR Benchmark & 4B / 9B Replays

Beyond oil painting, Hydrogen includes a closed-loop **SceneIR** benchmark: two real photographs reconstructed under a **≈165 KiB gzip (≈169 kB)** payload budget, with a zero-AI DCT baseline (`A2`) and zero-shot 4B / 9B / cloud models that only write JSON plans.

- **Dataset & full controlled tables on Hugging Face:** [Zhang-mg/hydrogen-brush-benchmark](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark) (raw runs: [benchmarks/leaderboard.json](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/benchmarks/leaderboard.json) in the public release repo)
- **Side-by-side 2×2 Replays (Reference | Qwen3-4B | Qwen3.5-9B | Qwythos-9B; early `m36` batch):**
  - [CityStreet 2×2 Replay (MP4)](docs/showcase/compare_4B_9B_Qwythos_CityStreet.mp4)
  - [OutdoorPortrait 2×2 Replay (MP4)](docs/showcase/compare_4B_9B_Qwythos_OutdoorPortrait.mp4)

**How the 4B/9B models actually paint (Hierarchical Tool-Use):** Models do *not* hand-write raw coordinates. Starting from a shared 95 KB base (`gradient_mesh` → `gaussian_splat` → `fiber_trace` → `frequency_field`), the model outputs a compact JSON plan selecting 2–3 ROI bounding boxes `[x0,y0,x1,y1]`, local geometry budgets, and DCT `quant_step`. The engine then runs `auto_optimize_region` inside each selected box (highlighted in yellow in the replays) followed by `fit_frequency_field` for residual detail.

**What the current evidence says (protocol batch `m381b`, tuned `A2-sweep` baseline; 2 photos × 1 run per cell, zero-shot):** 4 of 16 model runs beat A2 on MAE and 0 of 16 beat it on both MAE and SSIM. The same configurations flip across batches (4B text-only `V0` on `OutdoorPortrait`: `1.6633` in batch `m381` vs `1.7610` in `m381b`; 9B VLM `V2`: `1.6789` in `m381b` vs `1.7825` in `m381`), so this is **not yet a consistent zero-shot win over the zero-AI codec**. What it does show: a 4B text-only model can drive the full JSON→engine loop and land in the same MAE band as a tuned DCT baseline on the portrait, and every step is deterministic and re-evaluable.

| Scene (batch `m381b`) | A2-sweep baseline MAE / SSIM | Best zero-shot run | ΔMAE vs A2 | ΔSSIM vs A2 |
|---|---:|---:|---:|---:|
| OutdoorPortrait | 1.7448 / 0.9709 | 9B VLM `V2` — 1.6789 / 0.9706 | −0.0659 | −0.0003 |
| CityStreet | 9.8947 / 0.7835 | MiniMax M3.1-Flash `V2` — 9.6334 / 0.7671 | −0.2613 | −0.0164 |

Full per-run tables for both batches, run IDs, limitations and dedup notes: [Hugging Face dataset card](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark).

## Study notes

The original experiment used a 724 × 900 analysis canvas. Across the saved stages shown on the cover, mean absolute RGB error fell from 15.747 to 6.778 and edge F1 rose from 11.45% to 83.63%. These results describe one experiment. The viewer uses a different reproduction for comparison, so a new run with the bundled image will differ.

Reference image from the [National Gallery of Art, Washington](https://www.nga.gov/artworks/61379-woman-parasol-madame-monet-and-her-son), Claude Monet, *Woman with a Parasol – Madame Monet and Her Son*, 1875, accession 1983.1.29. [Open-access image](https://api.nga.gov/iiif/99758d9d-c10b-4d02-a198-7e49afb1f3a6/full/1200,/0/default.jpg).

Created by **zmg** with development assistance from Codex.
