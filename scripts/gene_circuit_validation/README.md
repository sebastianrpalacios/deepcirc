# genetic_circuit_validation.py

Validation of genetic circuits from raw flow cytometry data.

The script reads `.fcs` files, applies the P1 scatter gate, converts YFP
fluorescence to Relative Promoter Units (RPU), decides whether the circuit
behaves as designed, and writes publication-style figures, tables and a
plain-text report.

It is a single self-contained file. It needs only **numpy** and **matplotlib**
(plus **openpyxl** for the project batch mode); no flow cytometry package is
required, because the FCS 3.x reader, the gate, the Verilog parser and the
figures are all inside the script.

```bash
python genetic_circuit_validation.py --help      # full help with examples
```

---

## 1. Two modes

| Mode | Circuit | Sweep variable | Works when | Score |
|---|---|---|---|---|
| `--mode logic` (default) | combinational (boolean) circuit | input conditions of a truth table | `min(ON) / max(OFF) > 1` | the same ratio |
| `--mode band` | band detector | inducer concentration | `peak >= 0.25 RPU` (`--min-peak`) | `peak / y_edge` — reported only, it does **not** decide the verdict |

Definitions used by the band mode:

* **peak** — the largest replicate-mean median inside the window (`--window`,
  default `0 8` ng/mL).
* **y_edge** — the larger of the two window-edge values.

Every measured point is kept in the CSV files and in `report.txt`. The
`in_window` column of `per_x.csv` says which points the verdict actually used.

---

## 2. File naming — the most important input convention

The script has no sample sheet: **the file name is the metadata.** Which
condition, which time point, which concentration and which replicate a file
belongs to is read from its name. Keep the conventions below, or override the
patterns on the command line (see 2.3).

Put all `.fcs` files of one circuit in one folder and pass it with `-d`.

### 2.1 logic mode — `<prefix> (<condition>).fcs`

```
2-DeepCirc 11 (+-+).fcs
          ^^^^ ^^^ the input condition, in parentheses, '+' = induced, '-' = not
^^^^^^^^^^^^^^ the prefix: everything before the parentheses = one replicate
```

* One **prefix** = one replicate. `1-DeepCirc 11 (...)`, `2-DeepCirc 11 (...)`,
  `3-DeepCirc 11 (...)` are three replicates of the same circuit.
* The number of `+`/`-` characters sets the number of inputs: 3 characters →
  8 conditions, 4 characters → 16 conditions.
* **Bit order.** For 3-input circuits the label is already in truth-table order,
  MSB first — `---, --+, -+-, -++, +--, +-+, ++-, +++` for `case({C,B,A})`.
  For 4-input circuits the label is written LSB first, so the script reverses it
  — `----, +---, -+--, ++--, --+-, ...` for `case({D,C,B,A})`. Condition *k* of
  the figure therefore always corresponds to bit *k* of the Verilog truth table.
  This is the convention of the raw data of this study; if your labels are
  written the other way round, the verdict will be wrong, so check the first
  rows of `per_condition.csv` against the expected output.
* A **time point** in the prefix (`5h1-...`, `7h-...`) groups replicates. When a
  folder holds several time points, the one with the most complete replicate
  sets is used, so two time points are never mixed in a single figure. Pick a
  different one with `-t 5h`.
* Alternative plate layout: `NN-Well-R1.fcs` (e.g. `01-Well-A1.fcs`). One plate
  row holds the conditions in column order and is added as one more replicate.
  A row whose length does not match the number of conditions is skipped.

### 2.2 band mode — the concentration in the name

```
1-4band Topology 1-aTc 0.5.fcs
                   ^^^^^^^ x value: 'aTc' followed by the concentration in ng/mL
^ replicate: the leading number before the first '-'
```

* Default x pattern: `aTc\s*([0-9.]+)` — searched in the name **without** the
  `.fcs` extension, so the trailing dot of `aTc 0.fcs` is not read as part of
  the number and `aTc 0.fcs` is correctly x = 0.
* Default replicate pattern: `^\s*(\d+)\s*-` — the number that starts the name.
* The series of this study is `aTc 0, 0.1 … 0.8, 1, 2, 5, 10, 20, 30, 50`,
  three replicates each (48 files).
* One folder may hold several topologies: select one with
  `--include "Topology 1"` (every `--include` string must appear in the name,
  no `--exclude` string may).
* **References measured at every x.** Topology 1 has one global blank and one
  global standard, so plain `-b`/`-s` numbers are enough. When they were
  instead measured at *every* concentration, there are two ways to pass them:
  `--blank-tag 1201 --standard-tag 1717` picks the `.fcs` file of each x whose
  name contains that substring, and `-b "0=716.9,0.1=668,0.2=453"` writes the
  values out directly when those `.fcs` files are not in the folder (they are
  only in the plate-reader workbook).

### 2.3 When your names are different

Nothing is hard-coded — give your own regular expressions, group 1 being the
value to read:

```bash
--x-pattern   "IPTG[_ ]([0-9.]+)"     # e.g. 'Topo2_IPTG_12.5_rep2.fcs'
--rep-pattern "rep([0-9]+)"
```

If no file matches, the script stops and prints the pattern it tried.
`--rep-pattern` that matches nothing is not fatal: all files of one x value are
then treated as replicate `1`, which silently averages them — check the
`[files] N x value(s), up to R replicate(s)` line printed at the start.

---

## 3. Gating and RPU

**Gate.** P1 is a rectangle on FSC-A vs SSC-A: FSC-A `0 … 44000`,
SSC-A `-112 … 44000`. Gate coordinates are not stored in an FCS file, so these
corners were back-calculated from the original CytExpert screen (P1 = 95.33 %
of events). The lower SSC-A bound is the sensitive one, because ~8.6 % of
SSC-A values are negative and pile up near −100 … −200.

**RPU** (Nielsen *et al.*, Science 2016, SM eq. S7/S9), with `YFP0` from the
promoterless blank and `YFP_RPU` from the standard strain:

```
median:        RPU = (M - YFP0) / (YFP_RPU - YFP0)                    (S7)
distribution:  c   = (M - YFP0) / (M (YFP_RPU - YFP0)),  RPU = FITC-A * c   (S9)
```

`-b/--blank` and `-s/--standard` each accept a **number**, a single `.fcs`
file, or a folder (the gated medians are then averaged). Give both, or every
result stays in raw fluorescence (AU) — which the axis labels then say.

---

## 4. Outputs (written into `-o`)

| File | Content |
|---|---|
| `<name>_stacked_histograms.svg/.png` | the YFP distribution of every condition / x value, stacked, with a median line per row |
| `<name>_medians.svg/.png` | logic only: bar chart of the condition medians, ON/OFF coloured by the truth table |
| `<name>_response.svg/.png` | band only: median output against the inducer concentration, mean ± SD, with the peak, `y_edge` and the band threshold marked |
| `per_sample.csv` | one row per `.fcs` file: gated events, median AU, median RPU |
| `per_condition.csv` / `per_x.csv` | one row per condition / x value; `in_window` says whether the verdict used it |
| `report.txt` | the criterion in words, the numbers it was applied to, and `WORKS` / `FAILS` |

SVG text is saved as real text (`svg.fonttype = none`), so every label stays
editable in Illustrator or Inkscape.

---

## 5. Figure conventions of this study

* Colours — band detector dark green `#1E7D32`, logic ON `#00a0e8` /
  OFF `#d1d3d4`.
* **No line is drawn between measured points**; the points are the data.
* **Band x axis: evenly spaced categories** (`0, 0.1, 0.2 … 50`), every measured
  concentration labelled, exactly as in the lab's dot-plot notebook. `aTc = 0`
  is shown like any other point. A true log axis is still available with
  `--x-scale log` (there `x = 0` has no position: it is dropped from that figure
  only, or placed at the left decade with `--zero-at`).
* **y axis linear** (`--y-scale log` if ever needed; it then uses 1/2/5 ticks
  written as plain numbers).
* `--style dot` switches the response figure to the lab's dot-plot layout:
  12 × 5 in, black error bars with wide caps, **every replicate as a white dot
  with a black edge** next to the mean (reproducible jitter, fixed seed), larger
  axis labels. Ticks, colours and the marked lines stay the same as in
  `classic`. Error bars are SD in both styles.

---

## 6. Options

### Common

| Option | Meaning |
|---|---|
| `-d DIR` | folder with the `.fcs` files |
| `-o DIR` | output folder |
| `-n NAME` | name used in figure titles and tables |
| `-b` / `-s` | `YFP0` / `YFP_RPU` — a number, an `.fcs` file, a folder, or (band) `x=value` pairs; give both to get RPU |
| `--figures ...` | restrict which figures are written |
| `--stack-width INCH` | width of the stacked histogram |
| `--help` | full help, including the RPU definitions and the naming rules |

### logic only

| Option | Meaning |
|---|---|
| `-v verilog/<hex>.v` | expected truth table (required) |
| `-i Ara aTc IPTG` | inducer names, in the order of the `+`/`-` label |
| `-t 5h` | use only the replicates of that time point |
| `--stack-labels in\|left` | position of the condition labels |
| `--batch` / `--only NAME …` | run the circuits registered in the script |
| `--write-verilog HEX …` | write `verilog/<hex>.v` and exit |

### band only

| Option | Meaning |
|---|---|
| `--window LO HI` | range used for the verdict, in ng/mL; default `0 8` |
| `--min-peak X` | value the peak must reach; default `0.25` RPU |
| `--blank-tag TEXT` / `--standard-tag TEXT` | find the per-x reference files by a string in their name (e.g. `1201` / `1717`) |
| `--include TEXT …` / `--exclude TEXT …` | choose / skip files by name |
| `--x-pattern REGEX` / `--rep-pattern REGEX` | read the x value / replicate from a different naming scheme |
| `--x-label TEXT` | x axis title |
| `--x-scale category\|linear\|log` | x axis; default `category` |
| `--y-scale linear\|log` | y axis; default `linear` |
| `--zero-at X` | only with `--x-scale log`: draw `x = 0` at this position and label its tick `0` |
| `--style classic\|dot` | response figure layout; default `classic` |
| `--color "#1E7D32"` | figure colour |

---

## 6b. Running everything at once

`run_all.py` is a batch runner written for one specific study's folder layout
and `.fcs` file set (see the docstring at the top of the file for the exact
data sets and RPU references it expects) — it is included for reference, not
as a demo, since that raw data is not part of this repository. Point `GROWTH`
near the top of the file at your own data laid out the same way to reuse it,
or use it as a template for batching `genetic_circuit_validation.py` over
your own `.fcs` data sets:

```bash
python run_all.py                 # everything it is configured to run -> ./all_circuits
python run_all.py --only band     # one group: logic | band
python run_all.py --list          # print the commands without running them
```

It writes `all_circuits/{logic,band}/<circuit>/`, a `run_all.log` with the
console output of every run, and `summary.csv` with one row per circuit
(verdict, score, unit, peak).

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `no .fcs file ... matched a condition` | logic mode: names must contain `(+-+)`-style labels, or be `NN-Well-R1.fcs`. Check 2.1. |
| `no .fcs file ... matched the x pattern` | band: the concentration is not where the default pattern looks — give `--x-pattern`. |
| fewer replicates than expected | `--rep-pattern` did not match; all files of one x became replicate `1`. Check the `[files] …` line. |
| everything is in AU, not RPU | `-b` and `-s` must both be given. |
| ON and OFF look swapped | the `+`/`-` bit order of the file names (2.1) does not match the Verilog file. |
| a point is missing from the band figure | only on `--x-scale log`: `x = 0` has no log position. It is still in the verdict, the CSV files and the report. |

---

*Author: Euijin Seo — ufoooo1391@postech.ac.kr*
