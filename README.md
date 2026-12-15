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

## VLM Commander Benchmark & 4B / 9B Replays

Beyond oil painting, Hydrogen includes a closed-loop **SceneIR** benchmark evaluating how well 4B and 9B models allocate limited byte budgets (~165 KB gzip) across spatial regions:

- **Dataset on Hugging Face:** [Zhang-mg/hydrogen-brush-benchmark](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark)
- **Side-by-side 2×2 Replays (Reference | Qwen3-4B | Qwen3.5-9B | Qwythos-9B):**
  - [CityStreet 2×2 Replay (MP4)](docs/showcase/compare_4B_9B_Qwythos_CityStreet.mp4)
  - [OutdoorPortrait 2×2 Replay (MP4)](docs/showcase/compare_4B_9B_Qwythos_OutdoorPortrait.mp4)

**How the 4B/9B models actually paint (Hierarchical Tool-Use):** Models do *not* hand-write raw coordinates. Starting from a shared 95 KB base (`gradient_mesh` → `gaussian_splat` → `fiber_trace` → `frequency_field`), the model outputs a compact JSON plan selecting 2–3 ROI bounding boxes `[x0,y0,x1,y1]`, local geometry budgets, and DCT `quant_step`. The engine then runs `auto_optimize_region` inside each selected box (highlighted in yellow in the replays) followed by `fit_frequency_field` for residual detail:

| Model (L3) | CityStreet MAE ↓ / SSIM ↑ | OutdoorPortrait MAE ↓ / SSIM ↑ |
|---|---|---|
| Qwen3-4B | 10.0902 / 0.7712 | 1.7780 / 0.9691 |
| Qwen3.5-9B | 10.5039 / 0.7437 | 1.8090 / 0.9684 |
| Qwythos-9B (VLM) | 10.0154 / 0.7651 | 1.8580 / 0.9681 |

## Study notes

The original experiment used a 724 × 900 analysis canvas. Across the saved stages shown on the cover, mean absolute RGB error fell from 15.747 to 6.778 and edge F1 rose from 11.45% to 83.63%. These results describe one experiment. The viewer uses a different reproduction for comparison, so a new run with the bundled image will differ.

Reference image from the [National Gallery of Art, Washington](https://www.nga.gov/artworks/61379-woman-parasol-madame-monet-and-her-son), Claude Monet, *Woman with a Parasol – Madame Monet and Her Son*, 1875, accession 1983.1.29. [Open-access image](https://api.nga.gov/iiif/99758d9d-c10b-4d02-a198-7e49afb1f3a6/full/1200,/0/default.jpg).

Created by **zmg** with development assistance from Codex.
