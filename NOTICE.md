# Sources and modifications

The [LargeEventsModel repository](https://github.com/nvsclub/LargeEventsModel) credits Tiago Mendes-Neves, Luís Meireles and João Mendes-Moreira. Its README identifies the GNU Affero General Public License (AGPL). The version of the README included in the thesis workspace does not specify a licence version.

The research uses the event vocabulary, tokenization and neural modelling approach from the LEM implementation. The portfolio adaptation, prepared on 17 December 2026, isolates the event tokenizer and embedding-conditioned network in player_team_fit/model.py, specifies the 93 inputs used by the saved checkpoint, and integrates team adapters, mirrored fixture simulation and transfer analysis.

The figures in docs/figures are extracted from João Tomás Teixeira’s FEUP dissertation working version dated 30 June 2026. The example player profiles and generated events are fictional. Original match events and pretrained weights are excluded.

## Software licence and changes

This modified program is distributed under the [GNU Affero General Public License, version 3](LICENSE) (SPDX identifier AGPL-3.0-only), without warranty. The upstream authors retain their rights in the original implementation. The licence choice for this distribution does not change the original authors' terms for their project.

On 18 December 2026 the portfolio release added the licence and a deterministic generator for the six fictional profiles in examples/profiles.csv. The distribution excludes research datasets, embeddings, adapters and trained checkpoints. The figures illustrate the dissertation results. The software licence does not grant rights to any underlying third-party dataset.
