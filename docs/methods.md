# How to interpret a replacement

## Two stages of the research

```mermaid
flowchart TD
 E[Match events] --> P[Player profiles]
 P --> V[Standardized player vectors]
 V --> T[Event-weighted team vectors]
 T --> S[Replacement scenario]
 V --> S
 E --> M[Embedding-conditioned event model]
 V --> M
 T --> M
 M --> L[Team-specific LoRA]
 L --> B[Baseline fixtures]
 L --> F[Modified fixtures]
 S --> F
 B --> C[Compare points and style]
 F --> C
```

The lightweight demo starts at player profiles and ends at the replacement scenario. The training pipeline starts from events and uses the full simulation engine. The actual match simulator conditions on representations of behaviour. Replacing a vector cannot account for coaching, injuries, adaptation or playing time decisions.

## A reproducible calculation

For each of 20 features, impute missing values using the cohort median and standardize within the input file. Let T be the event-weighted mean of player vectors for the target team and N its total event count. For incoming and outgoing vectors i and o, the research implementation uses

```text
T_new = T + (n_in * i - n_out * o) / N
```

The old denominator stays fixed. If event counts differ, the updated vector is not a newly normalized squad mean. The model can respond to usage as well as style. A useful sensitivity check would fix incoming usage to the outgoing player's count. The demo preserves the original convention.

- **Incoming fit** compares i with T. Outgoing fit compares o with T.
- **Identity similarity** compares T with T_new. Shift size is their Euclidean distance.
- **Season xPts** in the dissertation aggregate three times the simulated win probability plus the draw probability over fixtures.

Use one comparable cohort when running the example on other profiles. Separately fitted standardizers define different reference populations. Exact names must resolve to one row. For production analysis use stable player, team, competition and season IDs.

## What the evidence supports

Chapters 6 and 7 report a three-event context, a shared MLP, and team adapters with rank 32, alpha 64 and dropout 0.05. Each adapter trained 34,336 of 151,057 parameters in the adapted model. Base and adapted event losses use the same held-out matches within each team. Checkpoint selection uses validation loss, so the comparison is exploratory. For a prospective test, build profiles with past data only, freeze transformations, select checkpoints separately and evaluate on an untouched later season.

Source locations in the June 30 working version are section 6.3 and chapter 7 for adaptation, table 6.2 for identity similarity, and figures 6.10, 6.14 and 6.18 with accompanying text for the simulated outcomes. No results in the research table were recomputed from synthetic data.

## Checkpoint audit and reconstruction

All 18 supplied team training histories contain **40 epochs**. The saved batch configuration overrides the 10 epochs described in the dissertation working version. The trainer restores the lowest-validation-loss state, which occurred between epochs 2 and 39 depending on the club. The archived team losses agree with those minima. The 40-epoch default here follows the supplied run. Pass `--adapter-epochs 10` to investigate the alternative.

The base metadata records 96 training shards and five epochs. The MLP uses three hidden layers of 196 units, followed by 101 output logits. Each row has 93 inputs, comprising 6 current event fields, 9 game context fields, 60 embedding values and 18 fields for the preceding three events. Identifiers remain available for joins, matching and splitting. The public trainer selects the saved feature order explicitly because the original exclusion list would allow extra numeric IDs from the current preprocessing code.

With rank 32, alpha 64 and dropout 0.05, low-rank updates target linear layers 0, 4 and 8. The base weights and batch normalization statistics are frozen. Training and validation use separate match IDs. The simulator samples successive event fields subject to token restrictions. It mirrors the two sides under the focal team's model. In season mode the share of actions is estimated from observed team action counts. This retrospective prior and the use of full-season profiles limit prospective interpretation.

The research metrics above were checked against saved summaries and adapter histories. Synthetic tests exercise the pipeline independently. Recreating the historical results requires the same source events, profile cohorts, software environment and experiment settings. The original season simulation and training were not rerun from historical events.
