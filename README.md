# Drift-Gated Ridge Radar

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=badge&utm_medium=readme)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/undervisited-radar-1457-ridge/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/undervisited-radar-1457-ridge/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Python forecaster for the Undervisited Radar bounty. It reads one
snapshot from `/input/<id>.in` and writes a ranked shortlist of at most
ten eligible game ids to `/output/<id>.out`.

## Method

- 93 features per game: recent level, log-linear slopes over several
  windows, growth ratios, favorites share, session length, age bands,
  spike/consistency measures, exponential 30-day projections with
  quality-adjusted persistence, and within-snapshot percentiles.
- Two ridge models fitted on the twelve public practice snapshots:
  one predicts log future visits (weighted toward large outcomes),
  the other breakout membership. Their within-snapshot ranks blend
  85/15.
- An empty-week gate: when the strongest candidate's predicted log
  future visits is low and eligible-game drift is weak, the answer
  is an empty list.
- List length follows the week kind inferred from eligible drift:
  3 picks in a quiet week, 6 in a normal week, 10 in a viral week.

Deterministic, offline, standard library only. Fitted weights live in
`weights.json`.

## Run

```sh
python3 main.py            # processes /input/*.in into /output/*.out
python3 main.py in.json out.json
```
