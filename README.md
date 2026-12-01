# Traffic Smoothing for Admissions Reduction

**Wave-absorbing truck platoons on Interstate 24.** Final project for Harvard GENED 1167.

Truck platooning saves fuel on a test track but little in real traffic, because stop-and-go waves keep breaking platoons apart. This project asks what happens if the lead truck of a platoon *absorbs* those waves instead of passing them on. We simulate it on stop-and-go traffic measured by the I-24 MOTION testbed near Nashville, then model whether trucking fleets would adopt it without a mandate.

## Main findings

- **Absorbing pays the absorber.** Absorbing barely changes how long platoons stay coupled. Per congested mile, though, it saves the platoon's two trucks 0.22 kg of CO₂. That is 6.6 times what drafting saves in the same traffic. The first 100 vehicles behind save 1.61 kg, seven times more again.
- **Smoothing alone cannot tip adoption.** Each additional absorbing truck is worth less to the next one.
- **Finding partners across fleets can.** Suppose there is an interoperability standard and each truck pairs in its own interest. Then adoption on the 133-mile Nashville–Chattanooga corridor rises from 6% to 36% of trucks, at no public cost.
  - In the conservative base case this saves 10.4 kt of CO₂ a year.
  - Across 10,000 draws of all uncertain inputs, the median saving is 17 kt. At least half the trucks equip in 61% of draws.
- **A small rebate helps where adoption can tip.** In those cases a one-time rebate of about $77–132 per truck gets adoption past the tipping point. That is roughly $1.60 per tonne of CO₂, against a social cost of carbon of $190.

The full write-up is in `paper/`.

## Repository layout

```
src/platoonwave/    the model, as an importable package
  config.py           every parameter in one place, each tagged with where it comes from
  idm.py              Intelligent Driver Model (car-following)
  stability.py        string-stability conditions
  microsim.py         single-lane traffic simulator
  wavex.py            loads the I-24 MOTION speed field and builds "virtual leaders"
  controller.py       the wave-absorbing lead-truck controller
  platoon.py          platoon coupling, cut-ins, follower rule
  energy.py           fuel and energy models (diesel, gasoline, electric)
  experiment.py       shared run and fuel-accounting helpers
  economics.py        payback and break-even thresholds
  matching.py         partner matching between equipped trucks
  adoption.py         adoption model and rebate design
scripts/            one script per experiment, numbered in build order (see below)
  checks/             one-off diagnostic checks
tests/              pytest suite (200 tests)
notebooks/          data exploration (01_wavex_explore.ipynb)
data/raw/           input data, not tracked (see Data)
results/figures/    figures written by the scripts
results/tables/     CSV tables written by the scripts
paper/              LaTeX source of the report (main.tex, sections/, refs.bib)
docs/sources.md     every literature value used, with the page it came from
```

## Setup

You need Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The scripts import the package as `platoonwave`.

## Data

The traffic data come from the **WaveX** dataset (Ji et al., 2025, Zenodo, https://zenodo.org/records/17122740). It holds I-24 MOTION and I-24 SMART Corridor data from May 17 to July 17, 2024. The data are not included in this repository. Download them and place them as follows:

```
data/raw/wavex/MOTION/<YYYY-MM-DD>/lane_1_speed_matrix.csv   I-24 MOTION lane-1 speed field
data/raw/wavex/rds/<YYYY-MM-DD>.csv                           RDS radar station speeds (only for `--vbar rds`)
```

- The base day is 2024-07-09 (`WAVEX.date` in `config.py`).
- The paths are set in `config.py`.
- Please cite the dataset as its Zenodo page asks.

## Reproducing the results

Run every script from the repository root. Every random draw is seeded, so reruns give the same numbers. The default arguments reproduce the paper's base case.

Steps 1–3 need no data. Steps 4–10 need the output of step 4.

| Step | Command | Paper section | Notes |
|---|---|---|---|
| 1 | `python3 scripts/s1a_ring_road.py` | 4 | ring-road validation |
| 2 | `python3 scripts/s1b_stability_table.py` | 3 | stability table |
| 3 | `python3 scripts/s6_payback.py`<br>`python3 scripts/s6_payback.py --smoothing` | 5 | payback maps |
| 4 | `python3 scripts/s0c_wavex.py` | 6 | speed field and virtual leaders |
| 5 | `python3 scripts/s7_absorber.py`<br>`python3 scripts/s7_absorber.py --integral --cutins`<br>`python3 scripts/s7b_tradeoff.py`<br>`python3 scripts/s7c_hard_braking.py` | 7 | controller design (about 3 min deterministic, 30 min with cut-ins) |
| 6 | `python3 scripts/s8_uptime.py`<br>`python3 scripts/s9_energy.py`<br>`python3 scripts/s9_energy.py --fuel affine` | 9 | uptime and fuel, about 15–25 min each |
| 7 | `python3 scripts/s9b_figure3.py` | 9 | CO₂ per platoon-mile; reads step 6 |
| 8 | `python3 scripts/s9c_reach.py`<br>`python3 scripts/s9c_reach.py --noise 0.2` | 9 | how far the benefit reaches; noise 0.2 is the base case |
| 9 | `python3 scripts/s10_penetration.py` | 10 | many absorbing trucks in one queue (long run) |
| 10 | `python3 scripts/s11_matching.py`<br>`python3 scripts/s11b_sensitivity.py --n 10000`<br>`python3 scripts/s12_corridor.py`<br>`python3 scripts/s12b_delay.py` | 11–13 | adoption, sensitivity (long run), corridor CO₂ and travel time |

Add `--peaked` to `s11_matching.py`, `s11b_sensitivity.py` and `s12_corridor.py` to get the business-day traffic case instead of the flat base case.

Other variants used in the paper:
- `python3 scripts/s9_energy.py --ev` — electric vehicles (Section 14).
- `python3 scripts/s9_energy.py --vbar posted`, and likewise `--vbar own` and `--vbar rds` — alternative target speeds (Section 13; `rds` needs the RDS data).

Each script lists its options with `--help`.

### Output file suffixes

Outputs share a base name and differ by suffix:

| Suffix | Meaning |
|---|---|
| none | base case |
| `_peaked` | business-day traffic profile |
| `_noise0.2` | noisy drivers (`s9c_reach.py --noise 0.2`) |
| `_whole` | fuel counted over the whole run instead of the measured section (an upper bound) |
| `_ev` | electric-vehicle energy |

## Tests

```bash
python3 -m pytest
```

## Building the paper

```bash
cd paper
latexmk -pdf main.tex
```

## Conventions

- **Sourced parameters.** Every parameter in `config.py` carries a tag:
  - `[SRC key]` — taken from a source in `paper/refs.bib`, with the page in `docs/sources.md`.
  - `[VERIFIED]` — checked against the data.
  - `[DECIDE]` — a modelling choice.
  - `[ASSUMED]` — an assumption, tested in the sensitivity analysis (Section 13).
- **Conservative base values.** Base values sit at the conservative end, and realistic ranges are explored in `s11b_sensitivity.py`.
- **Seeds.** Every random draw takes an explicit seed.