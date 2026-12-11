# Score SELEX reads with MPBind

MPBind (Jiang et al., 2014) scores the motifs of a SELEX experiment from how
much they are enriched in the last round and how their share grows over the
selection, and then scores every aptamer of the last round from the motifs it
contains. {class}`~pyaptamer.mpbind.MpBindPipeline` runs the whole workflow on
one table of reads.

## Quick start

The input is one row per read with the sequence and the SELEX round:

```python
import pandas as pd

from pyaptamer.mpbind import MpBindPipeline

X = pd.DataFrame(
    {
        "seq": ["GGGG", "GGGG", "AAAC", "AAAC", "AAAC"],
        "round": [0, 1, 1, 2, 2],
    }
)

scores = MpBindPipeline(motif_length=2).fit_transform(X)
scores.round(2)
```

```text
         score
aptamer
AAAC     14.34
```

`AAAC` is the only distinct sequence of the last round, so it is the only
aptamer. The output is indexed by `aptamer` and is not sorted by score; sort
it to rank the aptamers.

## The four motif scores

Every motif is scored four times:

| Column | Test |
| --- | --- |
| `z_fisher_occurrences` | One-sided Fisher test: is the motif more frequent in the last round than in the control round? |
| `z_fisher_sequences` | One-sided Fisher test: is the motif in more reads of the last round than of the control round? |
| `z_spearman_occurrences` | One-sided Spearman trend: does the share of the motif among all motif occurrences grow over the rounds? |
| `z_spearman_sequences` | One-sided Spearman trend: does the share of reads with the motif grow over the rounds? |

With a control round, `z_combined` is the sum of the four scores divided by 2.
Each score is a Z score clipped to `-8` and `8`, so `z_combined` lies between
`-16` and `16`. A non-positive trend counts as `p = 1` and scores `-8`, so only
a rising share earns a positive trend score. With exactly two trend points a
rising share scores `8` and anything else `-8`.

## Rounds and the control round

The rounds are sorted by their values. Round `0` is the control round and the
last round is the round whose aptamers are scored, unless `control_round` and
`last_round` say otherwise.

- The trends leave out the control round; it is no part of the selection
  series. At least two rounds besides the control are needed.
- Without a round `0` there is no control round. Then only the two trends are
  computed, the Fisher columns are `NaN`, and `z_combined` is
  `(z3 + z4) / sqrt(2)`, as in the original MPBind without a control file.

### How many rounds do I need?

| Rounds | Control round | Works? |
| --- | --- | --- |
| 4 or more | yes | yes |
| 3, e.g. `0, 1, 2` | round `0` | yes: one control round and two trend rounds |
| 2, e.g. `0, 1` | round `0` | no: `ValueError`, one trend round is left |
| 2, e.g. `1, 2` | none | yes: only the two trends, the Fisher columns are `NaN` |
| 1 | — | no: `ValueError`, at least two rounds are needed |

With a control round, the minimum is three rounds. Two rounds only work without
a control round, and then the scores are the trends alone. With exactly two
trend points a trend is exact: a rising share scores `8`, anything else `-8`,
whatever the size of the increase.

The control round is always left out of the trend, so the same two rounds cannot
serve as the Fisher comparison and as the trend. That would give an exact `+8`
for any increase and count the same evidence twice.

A round whose reads all disappear, for example because the `trimmer` drops them,
is no longer a round: it does not count towards this minimum.

## Motif scores on their own

{class}`~pyaptamer.mpbind.MotifScores` returns one row per motif. It runs both
counters itself, one round at a time:

```python
from pyaptamer.mpbind import MotifScores
from pyaptamer.transformations.encode import MotifCounts
from pyaptamer.transformations.transform import SequenceCounts

motif_scores = MotifScores(
    motif_counter=MotifCounts(motif_length=2),
    sequence_counter=SequenceCounts(),
).fit_transform(X)

motif_scores.round(2)
```

```text
       z_fisher_occurrences  z_fisher_sequences  z_spearman_occurrences  z_spearman_sequences  z_combined
motif
AA                     0.84                 0.0                     8.0                   8.0        8.42
AC                     0.00                 0.0                     8.0                   8.0        8.00
GG                    -8.00                -8.0                    -8.0                  -8.0      -16.00
```

`GG` disappears after round 0, so it takes the floor everywhere. `AA` and `AC`
appear and take over, so they score high.

Three parameters of {class}`~pyaptamer.mpbind.MotifScores` shape the scores:

- `motif_counter` counts the motifs of one round, for example
  `MotifCounts(motif_length=6)`. Its `reads` parameter decides what the Fisher
  tests and the trends count: `"unique"` counts distinct sequences,
  `"redundant"` counts reads.
- `sequence_counter` gives the number of reads and distinct sequences per
  round, the "rest" cells of the Fisher tests.
- `group_col`, `control_round` and `last_round` pick the round column and the
  two rounds of the Fisher test.

## Aptamer scores on their own

{class}`~pyaptamer.mpbind.AptamerScores` scores each distinct sequence of the
last round from the `z_combined` of its motifs:

`score = sum(z_combined of the motifs) / sqrt(number of motifs)`

The motifs are counted at every position, so `AAAC` with `motif_length=2`
contributes `AA`, `AA` and `AC`. An aptamer shorter than `motif_length` has no
motif and scores 0.

```python
from pyaptamer.mpbind import AptamerScores

scorer = AptamerScores(
    motif_scores=MotifScores(
        motif_counter=MotifCounts(motif_length=2),
        sequence_counter=SequenceCounts(),
    )
)
scorer.fit_transform(X).round(2)
```

```text
         score
aptamer
AAAC     14.34
```

## Pipeline parameters

{class}`~pyaptamer.mpbind.MpBindPipeline` builds both steps from its
parameters:

- `motif_length`, default `6`, the length of a motif.
- `reads`, default `"unique"`, forwarded to `MotifCounts`.
- `group_col`, default `"round"`, the column of the rounds.
- `control_round` and `last_round`, default `None`, the two rounds of the
  Fisher test. `None` means round `0` and the last round.
- `trimmer`, default `None`, a transformer for reads that still carry their
  primers.

## Trim the primers

Reads from a FASTQ file usually still carry the constant primer regions.
Pass a {class}`~pyaptamer.transformations.transform.PrimerTrimmer` as
`trimmer`; the pipeline fits it on all reads and drops reads it cannot trim
together with their round.

```python
from pyaptamer.transformations.transform import PrimerTrimmer

pipeline = MpBindPipeline(
    motif_length=6,
    trimmer=PrimerTrimmer(
        start_primer="TAATACGACTCACTATAGGGAGAACTTCGACCAGAAG",
        end_primer="TATGTGCGCATACATGGATCCTC",
        variable_length=40,
    ),
)
scores = pipeline.fit_transform(reads)
```

## Counting and speed

Counting runs on DataFrames: the motifs, reads and distinct sequences of every
round come from `MotifCounts` and `SequenceCounts`, fitted per round by
{class}`~pyaptamer.transformations.compose.ApplyToGroups`. The Fisher and
Spearman tests are per motif and have no DataFrame form, so they run as
scalar calls, one row at a time.

The [MPBind tutorial
notebook](https://github.com/gc-os-ai/pyaptamer/blob/main/examples/mpbind_tutorial.ipynb)
runs the workflow on the real `datasetD_wang2024.fastq` reads and shows the
motif and aptamer tables.
