# Encode sequences as features

The transformers in {mod}`pyaptamer.transformations.encode` turn a column of sequence
strings into a numeric table with one row per sequence. They take a one-column
`pandas.DataFrame` or a {class}`~pyaptamer.data.MoleculeLoader` and return a
`pandas.DataFrame` with the same index. Columns are numbered by position.

| Transformer | Input | Output |
| --- | --- | --- |
| {class}`~pyaptamer.transformations.encode.PSeAAC` | protein sequences | pseudo amino acid composition, 350 values by default |
| {class}`~pyaptamer.transformations.encode.KMerFrequencies` | nucleotide sequences | frequency of every k-mer up to length `k`, 340 values by default |
| {class}`~pyaptamer.transformations.encode.ConjointTriad` | protein sequences | frequency of every k-mer up to length `k` over 7 amino acid groups, 399 values by default |
| {class}`~pyaptamer.transformations.encode.KMerIndexEncoder` | nucleotide sequences | one id per overlapping k-mer of length `k` |
| {class}`~pyaptamer.transformations.encode.GreedyEncoder` | any sequences | one token index per position |

## Pseudo amino acid composition of proteins

{class}`~pyaptamer.transformations.encode.PSeAAC` computes the pseudo amino acid
composition of Chou. For every group of physicochemical properties the vector
holds the 20 amino acid frequencies, in the order `ACDEFGHIKLMNPQRSTVWY`,
followed by `lambda_val` sequence-order correlation factors. Sequences must
be longer than `lambda_val`, which is 30 by default.

From amino acid strings:

```python
import pandas as pd
from pyaptamer.transformations.encode import PSeAAC

X = pd.DataFrame(
    {
        "protein": [
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
        ]
    }
)

features = PSeAAC().fit_transform(X)
features
```

```text
     0    1      2      3      4    ...    345    346    347   348   349
0  0.021  0.0  0.018  0.017  0.007  ...  0.019  0.021  0.021  0.02  0.02

[1 rows x 350 columns]
```

Columns 0 to 19 are the normalized frequencies of A, C, D, E, F and so on.
Columns 20 to 49 are the 30 correlation factors of the first property group.
The same 50 columns repeat for each of the 7 groups.

```python
features.iloc[:, 20:24]
```

```text
      20     21     22     23
0  0.026  0.025  0.026  0.025
```

From a PDB structure, through a loader. With `tiling="samples"` the loader
gives one row per chain, and the index carries the chain label:

```python
from pyaptamer.datasets import load_1gnh
from pyaptamer.transformations.encode import PSeAAC

features = PSeAAC().fit_transform(load_1gnh(tiling="samples"))
features.iloc[:3, :6]
```

```text
          0      1      2      3      4      5
0__A  0.011  0.002  0.011  0.017  0.017  0.021
0__B  0.011  0.002  0.011  0.017  0.017  0.021
0__C  0.011  0.002  0.011  0.017  0.017  0.021
```

The three chains of 1GNH have the same sequence, so their rows are equal. Any
`MoleculeLoader` works the same way, so a column of PDB or FASTA paths becomes
a feature table in one call. See {doc}`molecule_loader` for the loader
options.

Three arguments choose the properties and how they are grouped:

- `prop_indices` selects properties by 0-based index out of the 21 available.
  `None` uses all of them.
- `group_props` groups the selected properties into consecutive chunks of that
  size. `None` means chunks of 3.
- `custom_groups` gives the groups explicitly as lists of indices into the
  selected properties and overrides `group_props`.

```python
PSeAAC(prop_indices=[0, 1, 2, 3, 4, 5], group_props=2)
PSeAAC(custom_groups=[[0, 1], [2, 3], [4, 5], [6, 7]])
PSeAAC(lambda_val=20, weight=0.1)
```

AptaNet uses the defaults: all 21 properties in 7 groups of 3, `lambda_val=30`
and `weight=0.05`.

Lowercase letters are uppercased. A letter that is not one of the 20 standard
amino acids is replaced with `N` and a warning is issued.

## K-mer frequencies of nucleotides

{class}`~pyaptamer.transformations.encode.KMerFrequencies` counts every k-mer of length
1 to `k` over an alphabet and divides by the total count, so each row sums to
one. K-mers are ordered by length, then alphabetically, so with the default
alphabet the columns are `A, C, G, T, AA, AC, AG, AT, CA, ...`.

```python
import pandas as pd
from pyaptamer.transformations.encode import KMerFrequencies

X = pd.DataFrame(
    {"aptamer": ["AGCTTAGCGTACAGCTTAAAAGGGTTTCCCC", "GGGTTTCCCCTGCCCGCGTAC"]}
)

KMerFrequencies(k=1).fit_transform(X)
```

```text
          0         1         2         3
0  0.258065  0.258065  0.225806  0.258065
1  0.047619  0.428571  0.285714  0.238095
```

With `k=1` the four columns are the base frequencies of A, C, G and T. The
default `k=4` adds the 16 dimers, 64 trimers and 256 tetramers:

```python
KMerFrequencies(k=4).fit_transform(X).iloc[:, :6]
```

```text
          0         1         2         3         4         5
0  0.067797  0.067797  0.059322  0.067797  0.025424  0.008475
1  0.012821  0.115385  0.076923  0.064103  0.000000  0.012821
```

Substrings with a letter outside the alphabet are not counted. The default
alphabet is DNA, so an RNA sequence loses every k-mer containing `U`:

```python
X = pd.DataFrame({"aptamer": ["GGGAGGACGAAGACGACUCGAGACAGGCUAGGGAGGGA"]})

KMerFrequencies(k=1).fit_transform(X)
```

```text
          0         1    2    3
0  0.333333  0.166667  0.5  0.0
```

Pass `alphabet="ACGU"` for RNA. The last column is now `U`:

```python
KMerFrequencies(k=1, alphabet="ACGU").fit_transform(X)
```

```text
          0         1         2         3
0  0.315789  0.157895  0.473684  0.052632
```

By default the counts are divided by the total number of counted k-mers, so
each row sums to one. With `normalize="length"` they are divided by the
number of letters in the sequence instead, so the features of each k-mer
length keep their own scale:

```python
KMerFrequencies(k=1, alphabet="ACGU", normalize="length").fit_transform(X)
```

```text
          0         1         2         3
0  0.315789  0.157895  0.473684  0.052632
```

With `k=1` both give the same values, because every letter is one k-mer.
For `k > 1` the two differ, since each length adds its own counts to the
total.

## Conjoint triad of proteins

{class}`~pyaptamer.transformations.encode.ConjointTriad` puts the 20 amino acids
into 7 groups by the dipole moment and the volume of their side chains,
after Shen et al. (2007): `AGV`, `ILFP`, `YMTS`, `HNQW`, `RK`, `DE` and
`C`. The protein is rewritten in the 7-letter group alphabet, and every
k-mer of length 1 to `k` over it is counted and divided by the sequence
length. With the default `k=3` the width is 7 + 49 + 343 = 399. This is
the improved conjoint triad feature of Lee and Han (2020) that Apta-MCTS
uses. The classic conjoint triad of Shen et al. is the 343 trimers alone.

```python
import pandas as pd
from pyaptamer.transformations.encode import ConjointTriad

X = pd.DataFrame({"protein": ["MKTAYIAKQRQISFVKSHFSRQ", "ACDEFGHIKLMNPQRSTVWY"]})

ConjointTriad(k=1).fit_transform(X)
```

```text
       0      1      2      3      4    5     6
0  0.136  0.182  0.273  0.182  0.227  0.0  0.00
1  0.150  0.200  0.200  0.200  0.100  0.1  0.05
```

The second sequence has every amino acid once, so its row is the group
sizes divided by 20. Lower-case letters are upper-cased. A non amino acid
letter, such as `X`, belongs to no group: k-mers that contain it are not
counted, but it still adds to the length.

```python
ConjointTriad().fit_transform(X).shape
```

```text
(2, 399)
```

## K-mer ids of nucleotides

{class}`~pyaptamer.transformations.encode.KMerIndexEncoder` keeps the order
of the sequence. Each overlapping k-mer becomes one id, from 1 to
`len(alphabet) ** k`, in the order `AAA, AAC, AAG, ...`. Id 0 is padding,
and also marks a k-mer with a letter outside the alphabet. Rows are
zero-padded to the longest sequence, or truncated and padded to `max_len`.

```python
import pandas as pd
from pyaptamer.transformations.encode import KMerIndexEncoder

X = pd.DataFrame({"sequence": ["ACGUA", "GGAC", "AC"]})

KMerIndexEncoder(k=3, alphabet="ACGU").fit_transform(X)
```

```text
    0   1   2
0   7  28  45
1  41  34   0
2   0   0   0
```

`ACGUA` has the triplets `ACG`, `CGU` and `GUA`. `AC` is shorter than `k`
and gives a row of zeros. Lower-case letters are upper-cased.
{class}`~pyaptamer.aptatrans.AptaTransPipeline` encodes aptamers with `k=3`
and `alphabet="ACGUN"`.

## Tables with more than one column

A SELEX table usually has more than the sequence column, for example the
round and a derived feature. An encoder works on one column and raises on
such a table. Name the column with
{class}`~pyaptamer.transformations.compose.ApplyToCols`. It encodes that column and
returns the other columns unchanged. Encoded columns are named after the
source column, for example `sequence__0`.

```python
from pyaptamer.data import MoleculeLoader
from pyaptamer.transformations.compose import ApplyToCols
from pyaptamer.transformations.encode import GreedyEncoder

X = MoleculeLoader(
    data={"sequence": ["ACGT", "GGCC"], "round": [1, 1]},
    tiling="samples",
).to_dataframe()
X["gc_content"] = X["sequence"].str.count("[GC]") / X["sequence"].str.len()

words = {"A": 1, "C": 2, "G": 3, "T": 4}
ApplyToCols(GreedyEncoder(words=words), cols="sequence").fit_transform(X)
```

```text
   sequence__0  sequence__1  sequence__2  sequence__3  round  gc_content
0            1            2            3            4      1         0.5
1            3            3            2            2      1         1.0
```

Rows keep their index. A transformer that drops rows, such as
`PrimerTrimmer`, drops them from every column.

## Encode several columns at once

Each encoder works on one column. To encode a table with an aptamer column and
a protein column, route each column to its encoder with a `ColumnTransformer`.
This is how {class}`~pyaptamer.aptanet.AptaNetPipeline` builds its features:

```python
from sklearn.compose import ColumnTransformer

from pyaptamer.data import MoleculeLoader
from pyaptamer.transformations.encode import KMerFrequencies, PSeAAC

X = MoleculeLoader(
    data={
        "aptamer": ["AGCTTAGCGTACAGCTTAAAAGGGTTTCCCCTGCCCGCGTAC"],
        "protein": ["ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"],
    }
)

features = ColumnTransformer(
    [
        ("aptamer", KMerFrequencies(k=4), ["aptamer"]),
        ("protein", PSeAAC(), ["protein"]),
    ]
)

Xt = features.fit_transform(X.to_dataframe())
Xt.shape, Xt[0, :4], Xt[0, 340:344]
```

```text
((1, 690), array([0.056, 0.08 , 0.062, 0.062]), array([0.012, 0.012, 0.012, 0.012]))
```

`ColumnTransformer` takes a `DataFrame`, so call `to_dataframe()` on a loader
first. Its output is a `numpy` array: the 340 k-mer values, then the 350
PSeAAC values.

A `Pipeline` of {class}`~pyaptamer.transformations.compose.ApplyToCols` steps does
the same with named columns and takes a loader directly. This is how
{class}`~pyaptamer.aptamcts.AptaMCTSPipeline` builds its features:

```python
from sklearn.pipeline import Pipeline

from pyaptamer.transformations.compose import ApplyToCols
from pyaptamer.transformations.encode import ConjointTriad, KMerFrequencies
from pyaptamer.transformations.transform import DNAToRNA

features = Pipeline(
    [
        ("to_rna", ApplyToCols(DNAToRNA(), cols="aptamer")),
        (
            "aptamer",
            ApplyToCols(
                KMerFrequencies(k=4, alphabet="ACGU", normalize="length"),
                cols="aptamer",
            ),
        ),
        ("protein", ApplyToCols(ConjointTriad(k=3), cols="protein")),
    ]
)

Xt = features.fit_transform(X)
Xt.shape, Xt.columns[:2].tolist(), Xt.columns[340:342].tolist()
```

```text
((1, 739), ['aptamer__0', 'aptamer__1'], ['protein__0', 'protein__1'])
```
