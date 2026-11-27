# sequence-analysis

Analysis code for the nanopore sequencing behind **"Structural basis for
reprogramming group II intron target specificity"**
([doi:10.64898/2026.11.13.765053](https://doi.org/10.64898/2026.11.13.765053)).

The paper measures which positions of a DNA target a group II intron
ribonucleoprotein reads, and how that selection moves when peptide segments of
the intron-encoded protein are exchanged. The measurement is a retrohoming
selection assay: a complex is given a library of targets randomised over a
defined window, the products are sequenced on nanopore, and the sequences that
are recovered more often than the input library predicts are the ones the
complex selects. This repository is the code that turns those reads into the
selected sequences, the significance calls, the fitted motif components and the
motif logos the paper draws.

## The pipeline

| Stage | Code | What it does |
| --- | --- | --- |
| Reads to counts | `scripts/process_fastq.py` | Finds `barcode_keys.csv`, converts reads, aligns them against the target and integrant definitions with BLAST, extracts the randomised target window, and writes per-barcode sequence counts for the reacted, unreacted and input-library barcodes. |
| Counts to significance | `src/geneweaver/experiment/statistics.py`, `analysis.py`, `models.py` | Builds position-specific background probabilities from the input library, scores every observed sequence against them, and calls the products the library does not explain. The published selections use the site-dependent Poisson model at P &lt; 0.001; a binomial path is implemented alongside it, and p-values from the two are never compared or mixed. |
| Significant products to motif components | `bayesian.py`, `cluster_stability.py`, `motif_evaluation.py` | Fits mixture models over the selected sequences, so that a complex recovering two registers is described as two components rather than one blurred average; resamples to put bootstrap support on each component; and evaluates the count threshold the fit is taken at. |
| Components to logos | `visualization.py` | Draws the motif logos, in bits of information content. |

One further entry point of `process_fastq.py` is included because the paper's
methods rest on it. `--profile quality-observations` is the audit-only route
that records per-base Phred scores, and it is what established that calling
every valid A/C/G/T assignment at hard Q0 agreed better with replicate
measurements than a Q10 filter. Q0 is the default for that reason; it is not an
absence of quality control.

The paired EBS1/EBS2 tract extraction is **not** part of this release, in
either half: that line of work is not what the paper's figures rest on, so its
profile, its script and its library module were all left out together rather
than leaving a profile that could be selected and would then fail.

## Target coordinates

Target positions are numbered relative to the insertion site. The last base of
the 5-prime target is **-1**, the first base of the 3-prime target is **+1**,
and **there is no position 0**. For a raw index `j` into the concatenated
template and `B` the length of the 5-prime target field, the biological
coordinate is `j - B` on the 5-prime side and `j - B + 1` on the 3-prime side.
`B` is read from the barcode key for each assay; it is never a midpoint or a
fixed target length, and targets are not required to be symmetric.

The randomised window must lie wholly within one target field and must be
entirely `N`. A fixed A/C/G/T base inside the declared window is treated as an
error rather than silently dropped, because it means the coordinates or the
extraction are wrong.

## Install

```bash
uv sync                       # or: pip install -e .
```

Requires Python 3.14 or newer, and **BLAST+** on `PATH` for the read-processing
stage (`blastn`; the code checks for it and says so if it is missing).

### Optional extras

Each is imported lazily by a single entry point, so the base install stays small.

| Extra | Pulls in | Needed for |
| --- | --- | --- |
| `networks` | pgmpy, NetworkX, pandas | `learn_bayesian_networks`, `topological_layout` in `bayesian.py` |
| `interactive` | Plotly | the interactive count plots in `visualization.py` |

## Start here

[`notebooks/target_libraries.ipynb`](notebooks/target_libraries.ipynb) runs the
analysis end to end on the two windows the protein reads -- the 5-prime library
over **-22 to -13** and the 3-prime library over **+2 to +11** -- and draws the
motif logos. It is the quickest way to see what this code does:

```bash
uv run jupyter lab notebooks/target_libraries.ipynb
```

## Use

Reads to counts, over a directory tree of batches each containing a
`barcode_keys.csv` and a `raw_data/` barcode tree:

```bash
uv run process-fastq /path/to/sequencing-run
```

Counts to a motif, without a database:

```python
import polars as pl
from geneweaver.experiment import Experiment, fit_mixture_model, plot_motif_logo

# each count table is one row per observed sequence: "sequence", "count"
selected = Experiment(
    name="example",
    counts=pl.read_csv("reacted_counts.csv"),
    background_counts=pl.read_csv("library_counts.csv"),
    stats_model="poisson-site-dependent",
)

# the products the input library does not explain
significant = selected.get_significant_counts(p_value_threshold=1e-3)

# two registers, rather than one blurred average over both
mixture = fit_mixture_model(significant, seq_len=8, n_states=2)

plot_motif_logo(significant)
```

## Tests

```bash
uv run pytest
```

296 tests covering the count statistics, the background model, the mixture
fitting and its bootstrap support, the motif evaluation, the register-shift
detection, the target coordinate convention, the per-base quality projection,
the logo rendering and the read-processing logic.

`tests/test_end_to_end.py` runs the whole pipeline. It synthesises a sequencing
run whose answer is known by construction -- a randomised window planted at
known multiplicities, in a plain and a gzipped shard, alongside a read that
misses the intron junction and a read with a damaged flank -- drives
`process_fastq` over it with a real BLAST, and checks that the counts that come
out are exactly the counts that went in, that the unusable reads were dropped,
and that the Q0 and flank-gated definitions differ by exactly the read they
should. It then carries those counts through the background model, the
significance call and the logo.

## Citation

This source code was used in the analysis for the following paper. 

> Dayrell-Armes, N. *et al.* (2026). Structural basis for reprogramming group II
> intron target specificity. *bioRxiv* 2026.11.13.765053.
> <https://doi.org/10.64898/2026.11.13.765053>
