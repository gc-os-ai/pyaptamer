# API reference

This page documents the public API.

## Data

```{eval-rst}
.. currentmodule:: pyaptamer.data

.. autosummary::
   :toctree: generated
   :nosignatures:

   MoleculeLoader
```

## Transformations

```{eval-rst}
.. currentmodule:: pyaptamer.transformations.transform

.. autosummary::
   :toctree: generated
   :nosignatures:

   DNAToRNA
   PrimerTrimmer
   SequenceCounts
```

## Compose

```{eval-rst}
.. currentmodule:: pyaptamer.transformations.compose

.. autosummary::
   :toctree: generated
   :nosignatures:

   ApplyToCols
```

## DeepDNAShape

```{eval-rst}
.. currentmodule:: pyaptamer.deepdnashape

.. autosummary::
   :toctree: generated
   :nosignatures:

   DeepDNAShape
```

## AptaNet

```{eval-rst}
.. currentmodule:: pyaptamer.aptanet

.. autosummary::
   :toctree: generated
   :nosignatures:

   AptaNetPipeline
   AptaNetClassifier
   AptaNetRegressor
```

## AptaTrans

```{eval-rst}
.. currentmodule:: pyaptamer.aptatrans

.. autosummary::
   :toctree: generated
   :nosignatures:

   AptaTransPipeline
   AptaTrans
   AptaTransLightning
   AptaTransEncoderLightning
   EncoderPredictorConfig
```

## DeepAptamer

```{eval-rst}
.. currentmodule:: pyaptamer.deepaptamer

.. autosummary::
   :toctree: generated
   :nosignatures:

   DeepAptamerPipeline
   DeepAptamerClassifier
   DeepAptamerFeatures
   DeepAptamerNN
```

## AptaMCTS

```{eval-rst}
.. currentmodule:: pyaptamer.aptamcts

.. autosummary::
   :toctree: generated
   :nosignatures:

   AptaMCTSPipeline
```

## AptaDiff

```{eval-rst}
.. currentmodule:: pyaptamer.aptadiff

.. autosummary::
   :toctree: generated
   :nosignatures:

   AptaDiffGenerator
   AptaDiffModel
   AptaDiffLightning
   AptaDiffDiffusion
   AptaDiffDenoiser
```

## RaptGen

```{eval-rst}
.. currentmodule:: pyaptamer.raptgen

.. autosummary::
   :toctree: generated
   :nosignatures:

   RaptGenGenerator
   RaptGenModel
   RaptGenLightning
   CNNPHMMVAE
   CNNPHMMVAEFast
   VAE
```

## Monte Carlo Tree Search

```{eval-rst}
.. currentmodule:: pyaptamer.mcts

.. autosummary::
   :toctree: generated
   :nosignatures:

   MCTS
```

## Experiments

Scoring functions that connect a model to the search.

```{eval-rst}
.. currentmodule:: pyaptamer.experiments

.. autosummary::
   :toctree: generated
   :nosignatures:

   AptamerEvalAptaMCTS
   AptamerEvalAptaNet
   AptamerEvalAptaTrans
```

## Encodings

```{eval-rst}
.. currentmodule:: pyaptamer.transformations.encode

.. autosummary::
   :toctree: generated
   :nosignatures:

   ConjointTriad
   GreedyEncoder
   KMerFrequencies
   MotifCounts
   PSeAAC
   SequenceIndexEncoder
   SequenceOneHotEncoder
```

(api-datasets)=
## Datasets

```{eval-rst}
.. currentmodule:: pyaptamer.datasets

.. autosummary::
   :toctree: generated
   :nosignatures:

   load_aptacom_full
   load_aptacom
   load_csv_dataset
   load_from_rcsb
   load_hf_to_dataset
   load_1brq
   load_1gnh
   load_5nu7
   load_li2014
   load_sample_fastq
```

```{eval-rst}
.. currentmodule:: pyaptamer.datasets.dataclasses

.. autosummary::
   :toctree: generated
   :nosignatures:

   APIDataset
   MaskedDataset
```

## MPBind

```{eval-rst}
.. currentmodule:: pyaptamer.mpbind

.. autosummary::
   :toctree: generated
   :nosignatures:

   fisher_p
   fisher_z
   spearman_p
   spearman_z
   z_from_p
```

## Benchmarking

```{eval-rst}
.. currentmodule:: pyaptamer.benchmarking

.. autosummary::
   :toctree: generated
   :nosignatures:

   Benchmarking
```

## Base classes

```{eval-rst}
.. currentmodule:: pyaptamer.base

.. autosummary::
   :toctree: generated
   :nosignatures:

   BasePipelineDelegator
```

```{eval-rst}
.. currentmodule:: pyaptamer.transformations.base

.. autosummary::
   :toctree: generated
   :nosignatures:

   BaseTransform
```

## Utilities

```{eval-rst}
.. currentmodule:: pyaptamer.utils

.. autosummary::
   :toctree: generated
   :nosignatures:

   aa_str_to_letter
   dna2rna
   encode_rna
   generate_nplets
   rna2vec
   pdb_to_seq_uniprot
```
