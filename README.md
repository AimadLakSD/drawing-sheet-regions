# Drawing sheet regions

Find the parts of a construction drawing sheet: the **drawing** itself, **legends**, **tables**,
**notes**, **abbreviation lists** and the **title block**.

Use it as the first step of reading a drawing. It tells the next step where to look: crop the legend
before searching for its symbols, or read the notes without the plan in the way.

It is a small Python program that you run from a terminal. It takes a PDF or a picture and gives back a list of boxes, and a
marked-up picture if you ask for one.

![The same sheet boxed by version 1 and version 2](examples/before_after.jpg)
<sub>The same sheet, before and after (US Air Force confinement facility, sheet A-107). This set was not used in
training, but other Air Force sets with the same title strip were. Version 1 finds
only the bottom of the title strip, calls its middle an abbreviation list and its "not for construction" box a table, and
draws the lower view far too big. Version 2 boxes the three views, the room schedule and the whole title strip.
Its second table box runs over both tables, so the keynote table has no box of its own; version 1 keeps the two apart.</sub>

**Version 2.** Tested on 136 public sheets from 68 projects that were not in its training data, it finds **77%** of the
regions, and **86%** of the boxes it draws are right. Version 1 gets 38% and 47% on the same sheets. The right answers were
drawn by an AI labeller, like the training boxes, and no person checked them. They also follow newer box rules than version 1
learned, so part of the gap is the change of rules ([details](#how-well-it-works)).

## What it finds

| Colour | Region | What counts |
|---|---|---|
| 🟦 | `drawing` | The plan, section, elevation or detail. One box per drawn view; symbols on the plan are not boxed one by one. |
| 🟥 | `legend` | A symbol key: a shape you could draw with a pen, next to what it means. |
| 🟩 | `table` | Any ruled grid: schedules, revision lists, drawing indexes, design-criteria tables. |
| 🟧 | `notes` | General notes and other blocks of text. |
| 🟪 | `abbreviation` | A letters-only key, such as "FFL - finished floor level". |
| 🩵 | `title_block` | The strip or block with the project, sheet number, date and firm. A revision list or notes inside the strip get their own box, so one sheet can have two or three `title_block` boxes. |

## Quick start

You need Python 3.11 or newer and about 1.5 GB of disk for the packages and weights. No graphics card is needed.
A Mac needs an Apple chip (M1 or later).

```bash
git clone https://github.com/AimadLakSD/drawing-sheet-regions
cd drawing-sheet-regions
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python predict.py examples/fuel_site_plan.pdf --draw out/
```

On Windows, replace the third line with `py -m venv .venv` and then `.venv\Scripts\activate`.

The first run downloads the weights (148 MB) from the
[release page](https://github.com/AimadLakSD/drawing-sheet-regions/releases/tag/v2.0) and a small public network
(DINOv3-small, about 86 MB) from Hugging Face. After that it works offline. When there is a connection, each start still
asks huggingface.co whether the DINOv3 file has changed; set `HF_HUB_OFFLINE=1` to stop that.

Each page prints one JSON line (shortened here):

```json
{"file": "fuel_site_plan.pdf", "page": 1, "width": 2400, "height": 1553,
 "boxes": [..., {"label": "legend", "conf": 0.798, "box_px": [1996, 1260, 2201, 1352], "box": [0.8318, 0.8112, 0.9169, 0.8704]}, ...]}
```

- `box_px` is in pixels of the page as rendered here, 2400 on the long side (see `width` and `height`). PNG and JPEG files are
  resized to that too, so to crop your own file use `box`.
- `box` gives the same box as fractions of the page width and height, so it can be drawn on a render
  of any size.
- `also` appears when the same box could be a second kind of region.
- `--draw` writes a picture of each page with its boxes.
- `--pages 2 5` reads only those PDF pages.
- `--conf` sets the lowest confidence kept (default 0.4).
- `--fast` skips the text reading and the second look (see [How it works](#how-it-works)).
- PNG and JPEG files work as well as PDFs.

From Python:

```python
from pathlib import Path
from predict import load_model, pages_of, detect

model = load_model()
for page, image in pages_of(Path("sheet.pdf"), None):
    for box in detect(model, image):
        print(page, box["label"], box["conf"], box["box"])
```

On an Apple M4 laptop a sheet takes about 3 seconds, or 0.3 seconds with `--fast`, plus a few seconds to start. With RapidOCR in
place of Apple's reader it takes about 17 seconds. It used about 1.4 GB of memory, or 3 GB with RapidOCR.

**Coming from version 1:** the printed JSON is the same. The default confidence is now 0.4 (it was 0.25), `--weights` and
`load_model()` take a folder instead of a file, and the device is given to `load_model()`, not to `detect()`.

## Examples

I picked these sheets by hand, with the mistakes left in. None of these drawing sets was used in training, but other Air Force
and Army Corps sets with similar title strips were, so expect less on a firm the model has never met.

![Existing conditions plan with its drawing, legend, four notes blocks and title block boxed](examples/existing_conditions_plan.jpg)
<sub>**Survey plan** (National Park Service, Elk Creek Visitor Center, sheet C0.1). The drawing, the legend, all four blocks
of notes and the title block are found. It leaves out the last line, "ELEVATION = 7550.16'".</sub>

| | |
|---|---|
| ![Confinement facility plan with legend, notes, schedule and title strip](examples/confinement_plan.jpg) | ![General information sheet with abbreviations, notes, symbols and wall types](examples/general_information.jpg) |
| **Plan and 3D view** (US Air Force, sheet A-101). Both drawings, the colour legend, the general notes, the room schedule and the title strip are found. | **General information** (Elk Creek, sheet G0.1). The abbreviation list, general notes, symbols and title block are found. Under "CODE ANALYSIS" only the first block is boxed; the rest is missed. The wall types are marked `drawing` (0.52). |
| ![Legend sheet with civil, architectural, mechanical and plumbing legends](examples/legend_sheet.jpg) | ![Site plan of a fuelling system with notes, legend and title strip](examples/fuel_site_plan.jpg) |
| **Legend sheet** (US Army Corps of Engineers, fuelling system, sheet G-004). Twelve legend blocks are found. "SECTION IDENTIFICATION" is missed and the north arrows are marked `drawing`. The title strip comes as two boxes, one on each side of the empty revision list, as the rules ask. | **Site plan** (same set, sheet CS101). The small two-line legend at the bottom right is found. The notes come as three boxes: one on each of the first two columns, and a weak one (0.41) over all three. The truck offload corner of the plan gets a second drawing box of its own. The title strip comes as two boxes, for the same reason. |

## How well it works

The test: **two sheets drawn at random from each of 68 projects with publicly posted drawings, 136 in all**, in the US, Canada, the UK, Ireland, Australia, New Zealand
and eight other countries, found and downloaded after the two detectors were finished. No project, owner or design firm in it was used for training,
as far as I could check from the listings. The second look was fitted again after a first test on these sheets, on public training
sheets only and with the same settings (0.82 before, 0.81 now). Nothing was chosen on the test sheets.

![Bars per kind of region, version 1 against version 2](docs/results.png)
<sub>The score, AP50, runs from 0 to 1. It is 1 when every region is found with the right kind and a box that overlaps the
answer by at least half, and no wrong box is rated above a right one. mAP50 is the plain average of the six kinds. Abbreviation
lists have only 8 answer boxes but count for a sixth of that average: without them version 1 scores 0.41 and version 2 0.81.</sub>

| Region | Answer boxes | Version 1 | Version 2 |
|---|---:|---:|---:|
| Drawing | 436 | 0.26 | **0.96** |
| Notes | 313 | 0.41 | **0.85** |
| Legend | 50 | 0.54 | **0.83** |
| Abbreviation list | 8 | 0.13 | **0.81** |
| Table | 135 | 0.48 | **0.76** |
| Title block | 209 | 0.38 | **0.65** |
| **All six (mAP50)** | **1,151** | **0.37** | **0.81** |

Another set of projects would give a slightly different score: when the 68 projects are drawn again at random 300 times, 95%
of the scores for version 2 fall between 0.76 and 0.87. This does not cover mistakes in the answers themselves.

What you see at the default confidence of 0.4:

| | Regions found | Boxes that are right |
|---|---:|---:|
| Version 1 (its default, 0.25) | 38% | 47% |
| **Version 2** | **77%** | **86%** |

On 14 of the 136 sheets everything was right, and on 4 fewer than half of the regions were found (version 1: 3 and 72).
Check the boxes before you rely on them.

| Setting | mAP50 on the same sheets |
|---|---:|
| Version 2, text read by Apple's reader (Mac) | **0.81** |
| Version 2 with `--fast` | 0.77 |

On 100 other public sheets, the ones used while choosing settings, reading the text with RapidOCR (Linux, Windows) scored 0.80 and
with Apple's reader 0.79: no real difference.

**What this does not check**

- **No person checked the answers.** They were drawn by an AI labeller: two passes that could not see each other or any
  model, then a third reading where the two disagreed. The training boxes come from the same labeller and the same written
  rules, but in one pass only, so part of the score is agreement with that labeller's habits.
- **Part of the gap to version 1 is a change of rules, and I cannot say exactly how much.** Version 1 learned an older, looser
  way of drawing the boxes, and sometimes puts one box around several regions; the answers follow the new way. If a box only has
  to overlap the answer by a tenth instead of half, version 1 scores 0.56 and version 2 0.89. If grouping is ignored too,
  version 1 covers 67% of the regions and version 2 82%.
- **Portrait and small pages.** Every test sheet was landscape and about A3 size or larger.
- **The numbers of version 1's old README** (0.72 and 0.69) come from other sheets and the older rules. Do not compare them
  with these.

## What it gets wrong

![Colour site plan where three of the four small tables are missed](examples/miss_parking_tables.jpg)
<sub>**Tables missed over an aerial photo** (Elk Creek, sheet L1.0). One of the four small parking and area tables at the
bottom left is boxed (0.43), the other three are missed. Version 1 boxes them all, in two groups.
The small "Accessible route" view at the top left gets no box of its own either.</sub>

- **Title blocks are the weakest kind.** At the default setting 55% of them get a good enough box, and the largest one on the
  sheet is found on 78% of sheets. A long strip can come back too short, in too many pieces, or not at all. With `--fast` 65%
  are found, so try that if title blocks are all you need.
- **One block or several.** A long text with several headings may get one box, or a box for the first part only.
- **Look-alikes.** Wall types, north arrows and typical details can be marked as `legend` or as `drawing`.
- **Pages turned sideways.** On 12 test sheets turned by 90 degrees it found 53% of the regions, against 77% upright.
  Turn the page upright first.
- **Edges are approximate.** A box can cut the first letters or the last line of a block. Add a small margin before you crop.
- **English words only.** The second look knows English headings. Few test sheets were in another language.
- **It only finds regions.** It reads words to decide what a box is, but it does not give you the text or the symbols inside.

## How it works

1. **Two detectors** ([RF-DETR](https://github.com/roboflow/rf-detr) Medium, one at 960 px and one at 768 px) look at the
   whole sheet. Their boxes are joined: a box that both see gets the average of the two, a box only one sees loses half.
2. **A second look.** Every box is cut out and judged again from three things: what it looks like close up
   ([DINOv3](https://github.com/facebookresearch/dinov3)-small), where it lies on the sheet, and the words printed in it
   and just above it. A block under the words "GENERAL NOTES" is likely notes; a ruled grid under "DOOR SCHEDULE" is a table.
   The second look can change the kind of a box, and raise or lower its confidence. It never moves an edge.

The words are read on your own computer: by Apple's text reader on a Mac, by
[RapidOCR](https://github.com/RapidAI/RapidOCR) elsewhere. Your drawings and their text never leave your computer.

## Training data

**Public drawings.** 1,335 openly posted sheets, each boxed by the AI labeller following one written set of rules. Half of them (675)
are building bid sets from the State of Missouri; the rest come from other US agencies and cities, Brazil, Australia, New Zealand,
South Africa, Japan and Canada. The full list is in [docs/SOURCES.md](docs/SOURCES.md).

Boxes on these sheets: 4,317 drawings, 2,129 notes, 1,670 title blocks, 1,226 tables, 642 legends, 145 abbreviation lists.
The second look learned from these public sheets only.

**Generated sheets.** About 14,000 sheets drawn by a program, with invented firms and projects, plus new sheets
pasted together from pieces of the labelled sheets, public and not public.

**Other sheets.** The two detectors also learned from a smaller number of real sheets that are not public, boxed by the same AI
labeller. I cannot share or list them. No score on this page uses them.

No drawing is redistributed here except the examples below. Many public sources state no licence, some ask for credit or
share-alike, and some keep all rights: check their terms before you use the weights commercially.

## Files

| Path | What |
|---|---|
| `predict.py` | Render, detect, print JSON, and optionally draw. |
| `checker.py` | The second look. |
| `words.py` | Text reading. |
| `weights/` | Filled on the first run: two detectors (68 MB each) and the second look (11 MB). |
| `docs/` | The list of public training sources, the results as JSON, the chart, and the script that draws it. |
| `licenses/` | The licences of the two networks the weights build on. |
| `examples/` | The pictures above, and one public PDF sheet to try. |

**To go back to version 1** (one DocLayout-YOLO model, weights included), run `git checkout v1.0` and install its
`requirements.txt` in a new virtual environment.

## Licence and credits

- **Code and the two detectors:** [AGPL-3.0](LICENSE). The detectors are Roboflow's RF-DETR Medium weights (Apache-2.0,
  [copy](licenses/Apache-2.0.txt)), changed by further training on drawing sheets.
- **The second look** (`checker.npz`) was fitted on what DINOv3-small sees, so the [DINOv3 licence](licenses/DINOv3-LICENSE.md)
  applies to it as well. That licence excludes some military, nuclear and export-controlled uses. `--fast` runs without it.
- **Built on:** [RF-DETR](https://github.com/roboflow/rf-detr) (Apache-2.0), [timm](https://github.com/huggingface/pytorch-image-models)
  (Apache-2.0), [PyMuPDF](https://github.com/pymupdf/PyMuPDF) (AGPL-3.0), [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0).
  [DINOv3](https://github.com/facebookresearch/dinov3)-small is downloaded from Hugging Face under its own licence.
- **Example drawings:** made for US federal agencies and published openly by them. The sheets used carry no copyright or
  distribution notice.
  - US Air Force Civil Engineer Center, Confinement Facility prototype, sheets A-101 and A-107
    ([WBDG](https://www.wbdg.org/FFC/AF/AFDP/CONFINEMENT/ConfinementFacility01APR15.pdf)).
  - US Army Corps of Engineers, Omaha District, AW 078-24-28 Pressurized Hydrant Fueling System Type III, sheets G-004 and
    CS101 ([WBDG](https://www.wbdg.org/FFC/DOD/COS/AW_078-24-28_march_2020.pdf)).
  - National Park Service, Elk Creek Visitor Center, Curecanti National Recreation Area, sheets G0.1, C0.1 and L1.0
    ([NPS](https://parkplanning.nps.gov/showFile.cfm?sfid=397741&projectID=55422)). Drawn by Anderson Hallas Architects, PC. The plot stamp in the left margin of G0.1 and
    C0.1, which names a person, is blanked in the pictures.

> Robinson et al., "RF-DETR: Neural Architecture Search for Real-Time Detection Transformers", 2025. arXiv:2511.09554
