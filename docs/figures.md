# What changed when the model replaced a player?

[Project overview](../README.md) · [Methods](methods.md) · [Run the simulations](run.md)

These 11 figures come directly from João Tomás Teixeira’s FEUP dissertation, *Efficient Fine-Tuning of Large Events Models for Player-Team Fit Estimation in Soccer Analytics*, working version dated 30 June 2026. Figure numbers match the PDF. Select any image for the full-size plot. All transfer results describe simulated scenarios.

## Sporting CP · Gyökeres for Paulinho

The simulated team gained **3.35 expected points** over 34 matches. The clearest tactical changes were a higher shot rate and more shots per pass. The radar indexes Sporting's baseline to 100 on each axis. A value of 110 means a 10% relative increase.

![Figure 6.12. Sporting's shot rate and shot-to-pass ratio expand beyond the baseline on the radar.](figures/6.12.png)

### How far did Sporting move?

The arrow in each plot connects the original team profile to the simulated one. Both projections keep Sporting apart from most clubs. PCA shows linear directions of variation and the variational autoencoder provides a nonlinear view. Distances across the two plots use different scales.

| Figure 6.9 · Principal components | Figure A.4 · VAE representation |
|---|---|
| ![Sporting moves down in the second principal component.](figures/6.9.png) | ![The modified Sporting profile remains in the same broad region of the VAE projection.](figures/A.4.png) |

## Benfica · Ugarte for Florentino

Benfica retained the highest team identity similarity of the three scenarios at **0.994**. Every relative change plotted below is under one percent in magnitude. The slight fall in shot rate accompanies a simulated change of **−0.40 expected points**. Without uncertainty intervals, that small difference is weak evidence for a recruitment decision.

![Figure 6.15. Benfica's small changes in shot rate, duel intensity and other tactical metrics.](figures/6.15.png)

The two pitch markers almost overlap. They summarize where actions occurred on average and do not describe the entire spatial distribution.

![Figure 6.16. Benfica's mean simulated action locations before and after the replacement.](figures/6.16.png)

## Porto · Vinícius Jr. for Galeno

Porto gained **2.10 expected points** in the simulations. Long passes fell as a share of all passes while shots per pass increased. A recruitment team could use this combination to ask whether a less direct style suits the intended role.

![Figure 6.19. Long-pass share declined while shots per pass and final-third actions increased.](figures/6.19.png)

![Figure 6.17. Porto's modified profile moves down on the second principal component.](figures/6.17.png)

## What did team-specific fine-tuning improve?

### Predicting the next event

Each bar measures validation cross-entropy for the base model minus the adapted model. All 18 clubs improved. Porto recorded the largest reduction and Vizela the smallest. This comparison uses held-out matches from the same season.

![Figure 6.1. Positive event-level validation improvements across all 18 clubs.](figures/6.1.png)

### Training duration

The appendix compares several training limits for Benfica. This separate experiment illustrates diminishing returns. The archived all-team run used 40 epochs and restored each club's best validation checkpoint. See the [checkpoint audit](methods.md#checkpoint-audit-and-reconstruction) for the distinction from the 10 epochs described in the dissertation.

![Figure A.6. Benfica validation loss declines rapidly early in training and fluctuates at later epochs.](figures/A.6.png)

### Reproducing tactical style

Positive values indicate lower error after adaptation. Mean action coordinates and wide-action share improved, while some duel measures worsened. Metrics use different units, so the lengths of bars across metrics do not measure their relative football importance.

![Figure 6.8. Tactical error reductions vary by metric, with some deteriorations.](figures/6.8.png)

### Where the model struggled

The diagonal represents perfect agreement. Both models compressed the points distribution. The strongest teams often fell below the diagonal and several lower-ranked teams appeared above it. Better event prediction alone did not resolve that bias.

![Figure 6.2. Observed versus simulated points for the shared and adapted models.](figures/6.2.png)

[Return to the repository](../README.md)
