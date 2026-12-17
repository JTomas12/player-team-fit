# Execution guide

All commands run from the project root after installing requirements. Use a fresh run directory for training and separate output folders for each season. Keep private datasets and checkpoints outside version control.

## Synthetic walkthrough

Run `python pipeline.py --synthetic --run runs/demo` once. The sample uses the research season ID convention with fictional data. One epoch per stage is sufficient to check execution. The model learned from this tiny sample has no predictive value.

### Simulate one pairing

```powershell
python -m player_team_fit.match --root runs/demo --team 1 --opponent 2 --n 4
```

The first team supplies the adapter. Each orientation uses four simulations, with equal action prior. Add `--base-only` for the shared model. The output includes win, draw and loss probabilities from the first team's perspective, expected points, completion counts and tactical metrics.

### Simulate a season before and after a replacement

```powershell
python -m player_team_fit.transfer --player-csv runs/demo/outputs/player_embeddings_portugal_2022_2023.csv --team-csv runs/demo/outputs/team_embeddings_portugal_2022_2023.csv --target-team "Harbour FC" --incoming-player "Alex Vale" --outgoing-player "Sam Reed" --output-csv runs/demo/swap.csv

python -m player_team_fit.season --root runs/demo --events-file runs/demo/188146.feather --one-team-id 1 --n-sims 2 --output-dir runs/demo/base --base-only

python -m player_team_fit.season --root runs/demo --events-file runs/demo/188146.feather --one-team-id 1 --n-sims 2 --output-dir runs/demo/lora

python -m player_team_fit.season --root runs/demo --events-file runs/demo/188146.feather --one-team-id 1 --n-sims 2 --output-dir runs/demo/swap --transfer-csv runs/demo/swap.csv --transfer-team-id 1

python -m player_team_fit.compare runs/demo/lora runs/demo/swap --out runs/demo/delta.csv
```

The comparison checks the focal team, season, seed, fixture counts, simulation settings and fixture order when available. Keep the same action prior and simulation settings across runs. The season engine uses observed opponents and an empirical action prior. Omit `--one-team-id` for a league run without a transfer. For a transfer, specify the same team ID for the scenario and evaluator. By default only the team embedding changes. The optional `--use-transfer-as-player-emb` also substitutes the new team vector for the average player vector. Record the choice.

## Train from historical inputs

The supported research layout targets Portugal 2022/23 (season 188146, competition 707). Place these inputs in a local directory such as `private/events`.

| Relative path | Content |
|---|---|
| train_events/*.feather | Historical training seasons only, each named with the numeric season ID |
| fine_tuning/train_lora_events/188146.feather | Adaptation season with distinct match IDs |
| seasons.csv | wy_id, name, competition_id |
| competitions.csv | wy_id, name |

Expected event columns are id, match_id, match_period, minute, second, match_timestamp, type_primary, x, y, team_id, team_name, opponent_team_id, opponent_team_name, player_id and player_name. Use pitch coordinates on a 0–100 scale and 1H/2H period labels. Supply goal, shot, card, action and success flags consistent with the training data. Missing flags may default to zero and change outcomes. See the synthetic generator and the profile and tabular modules for the mapping. Verify event semantics before interpreting simulations.

```powershell
python pipeline.py --data private/events --run runs/research --base-epochs 5 --adapter-epochs 40
```

This rebuilds profiles per season, applies a 500-event minimum, creates four shards per season and trains the embedding MLP. It then fits one adapter per team and writes validation.csv. Add `--team 9606` for Porto only. The output may take many gigabytes. The raw adaptation file remains under private/events. Use its path for `--events-file` when running the season evaluator. This workflow assumes comparable event definitions and the original metadata convention.

## Use existing research weights without retraining

Set `private/bundle` to an extracted checkpoint bundle containing models, adapters_with_embeddings/2022_2023 and outputs. The two embedding files under outputs are player_embeddings_portugal_2022_2023.csv and team_embeddings_portugal_2022_2023.csv. Use only trusted weights. The verification command additionally requires the original results_with_embeddings summaries and saved match splits.

```powershell
python verify.py private/bundle
python -m player_team_fit.match --root private/bundle --team 9606 --opponent 9607 --n 8
python -m player_team_fit.match --root private/bundle --team 9606 --opponent 9607 --n 8 --transfer private/bundle/outputs/transfer_sim_vinijr_to_porto.csv
```

These small simulation counts are smoke tests. For the archived scenario summaries, the run settings were 1,000 simulations per orientation, a 2,500-step limit and seed 42. A single pairing does not recreate a season. Original team histories and scenario exports are checked separately by verify.py.

## Validation scope

Tests were run on Python 3.12 with CPU PyTorch, NumPy, pandas, scikit-learn and PyArrow. The collected environment metadata listed Python 3.11.5 and PyTorch 2.6.0. The dependency list supports a fresh installation and does not lock the original machine. For historical comparisons, record versions, input hashes, feature columns and seeds.
