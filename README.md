# Player–team fit in football

**João Tomás Teixeira · MSc in Informatics and Computing Engineering · FEUP · 2026**

What happens to a team's playing style when it replaces a player? What happens to its expected points? I investigated these questions using an event prediction model, team-specific low-rank adapters and mirrored match simulations.

For Sporting CP, the simulated replacement of Paulinho with Viktor Gyökeres barely changed the incoming player's similarity to the team compared with the outgoing player's. Yet simulated season points rose from **70.25 to 73.60**. A shortlist built on similarity alone could miss that distinction.

## Research results

![Changes in expected points for the three simulated scenarios](docs/scenarios.svg)

| Incoming player | Replacing | Team identity similarity | Δ xPts | Δ goals scored | Δ goals conceded |
|---|---|---:|---:|---:|---:|
| Gyökeres at Sporting CP | Paulinho | 0.907 | +3.35 | +4.89 | −1.66 |
| Vinícius Jr. at Porto | Galeno | 0.906 | +2.10 | +1.10 | −2.53 |
| Ugarte at Benfica | Florentino | 0.994 | −0.40 | −0.46 | +0.12 |

These are counterfactual differences from paired 34-fixture season summaries. Team identity similarity is the cosine between the original and modified team profiles. The Benfica scenario preserved the team profile most closely. These estimates do not establish causal effects or predict the success of a signing. Small changes may reflect simulation noise.

**LoRA reduced mean validation cross-entropy from 1.6448 to 1.6252 across 18 clubs.** All improved within the same season, although predicted points remained compressed toward the league average. Each adapter trained 34,336 parameters. [Methods, evidence and limitations](docs/methods.md)

## Run the complete pipeline on CPU

Use a fresh Python 3.12 environment. In Windows PowerShell, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python pipeline.py --synthetic --run runs/demo
python -m unittest discover -s tests
```

This creates two small fictional seasons, extracts player and team profiles, writes training shards, trains a base model and two adapters, compares validation losses and simulates a pairing. Inspect `runs/demo/validation.csv` and the generated checkpoints. Each training run requires a new output directory. With two fictional teams, both adapters see the same fixtures. The synthetic outputs are for testing software only.

For the quick profile-only example, run `python demo.py`. For match simulation, season evaluation, transfer scenarios and historical training, follow the [execution guide](docs/run.md). The original events, embeddings and weights are external inputs. All training and simulation code is included.

## Inside the repository

| Stage | Implementation |
|---|---|
| Orchestration | [Pipeline](pipeline.py) · [Checkpoint and result checks](verify.py) |
| Representation | [Event profiles](player_team_fit/profiles.py) · [Players](player_team_fit/players.py) · [Teams](player_team_fit/teams.py) |
| Event prediction | [Training tables](player_team_fit/tabular.py) · [Tokenizer and MLP](player_team_fit/model.py) · [Base training](player_team_fit/train_base.py) |
| Adaptation | [LoRA layers](player_team_fit/lora.py) · [Team training and validation](player_team_fit/train_lora.py) |
| Recruitment | [Ranking](player_team_fit/ranking.py) · [Replacement](player_team_fit/transfer.py) |
| Simulation | [Single pairing](player_team_fit/match.py) · [Season engine](player_team_fit/season.py) · [Scenario comparison](player_team_fit/compare.py) |

## Attribution

João Tomás Teixeira. *Efficient Fine-Tuning of Large Events Models for Player-Team Fit Estimation in Soccer Analytics*. FEUP, June 2026, working version.

The event vocabulary and modelling approach build on the Large Events Model work of Tiago Mendes-Neves, Luís Meireles and João Mendes-Moreira. See [Towards a foundation large events model for soccer](https://doi.org/10.1007/s10994-024-06606-y). The tokenizer and neural model code are adapted from the research implementation used in the dissertation.
