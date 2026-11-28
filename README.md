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
| Counts to significance | `src/geneweaver/experiment/statistics.py`, `models.py` | Builds position-specific background probabilities from the input library, scores every observed sequence against them, and calls the products the library does not explain. The published selections use the site-dependent Poisson model at P &lt; 0.001; a binomial path is implemented alongside it, and p-values from the two are never compared or mixed. |
| Significant products to motif components | `mixture.py`, `cluster_stability.py` | Fits a mixture over the selected sequences, so that a complex recovering two registers is described as two components rather than one blurred average, and resamples the reads to put bootstrap support on each component. |
| Components to logos | `visualization.py` | Draws the motif logos, in bits of information content. |

One further entry point of `process_fastq.py` is included because the paper's
methods rest on it. `--profile quality-observations`, which runs the dataset
builder in `scripts/process_quality_observations.py`, is the audit-only route
that records per-base Phred scores, and it is what established that calling
every valid A/C/G/T assignment at hard Q0 agreed better with replicate
measurements than a Q10 filter. Q0 is the default for that reason; it is not an
absence of quality control.

## Repository layout

```
scripts/         the two command-line entry points
src/geneweaver/  the library both the scripts and the notebook import
notebooks/       the analysis that draws the paper's logo panels
tests/           the suite, including a synthetic end-to-end pipeline run
data/            the count tables the paper's panels are drawn from
```

`src/geneweaver/experiment/` is the library proper:

| Module | What is in it |
| --- | --- |
| `models.py` | `Experiment`, which pairs observed counts with their input library, derives the background and attaches p-values |
| `statistics.py` | background models, binomial and Poisson p-values, count matrices and information content |
| `mixture.py` | the mixture of categoricals, fitted by expectation-maximisation |
| `cluster_stability.py` | read-bootstrap support for the fitted components |
| `visualization.py` | `plot_motif_logo` |
| `target_sequence.py` | the template-index to target-coordinate conversion described below |
| `quality_observations.py` | the audit-only per-base Phred records |

Beside it, `geneweaver/constants.py` holds the alphabet, complements and default
thresholds, `geneweaver/math.py` the sequence validation, enumeration and
one-hot encoding, and `geneweaver/test/` the data factories the suite builds its
fixtures from.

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
make install                  # uv sync against the pinned uv.lock
```

Requires Python 3.14 or newer, and nothing else: the counts the panels are
drawn from are in the repository, so the notebook, the library and 124 of the
131 tests need no external tool.

**BLAST+** is optional, and needed only to go back to reads. `process_fastq.py`
shells out to `blastn` and stops with a message if it is absent, and
`tests/test_end_to_end.py` skips its seven tests, reporting them as skipped.
`make install` says which `blastn` it found, if any, and `make blast` repeats
that check on its own.

`make help` lists the targets. `make check` is what a release is verified with:
it lints, runs the suite, and executes the notebook, so the library cannot drift
away from the analysis without the checks saying so. All three pass on a bare
clone. `make build` produces the wheel and sdist, and `make clean` removes
them.

## Data availability

The count tables the paper's panels are drawn from are in this repository,
under `data/`: one directory per sequencing batch, holding that batch's
`barcode_keys.csv` and the per-barcode count tables `process_fastq.py` writes.
A fresh clone therefore redraws the panels with nothing further to fetch --
Figure 5E from barcodes 47, 51 and 53 of `exq0056_4` against library barcode
61, and Figure 6 panel 2C from barcode 41 of `exq0031_16` against library 63.
They are not offered on the same terms as the code; see **Licence** below.

The nanopore reads behind those counts are not distributed here. The raw FASTQ,
the BLAST output and the extracted sequences run to gigabytes per batch, with
single files of several hundred megabytes, so version control carries only the
counts. Nothing in the repository needs them: the test suite is self-contained,
and `tests/test_end_to_end.py` synthesises its own sequencing run, so the
pipeline can be exercised from reads to logo without the paper's own.

To process your own assay, run `process-fastq` over a batch directory and point
the notebook's `data_dir()` at the `results/counts` it writes.

## Start here

[`notebooks/target_libraries.ipynb`](notebooks/target_libraries.ipynb) runs the
analysis end to end on the two windows the paper's panels are drawn over --
**-20 to -13** on the 5-prime side and **+2 to +10** on the 3-prime side -- and
draws the motif logos. It is the quickest way to see what this code does:

```bash
uv run --frozen jupyter lab notebooks/target_libraries.ipynb
```

## Use

Reads to counts, over a directory tree of batches each containing a
`barcode_keys.csv` and a `raw_data/` barcode tree:

```bash
uv run --frozen process-fastq /path/to/sequencing-run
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
make test
```

131 tests, covering the experiment object and its count statistics, sequence
encoding, the background model and the significance call, the mixture fitting
and its bootstrap support, the target coordinate convention, the per-base
quality observations, the logo rendering and the read-processing logic. Seven
of them are the end-to-end run and need BLAST+; without it the suite reports
them as skipped.

The suite is warning-free and pytest is configured to fail on a warning, so a
numerical edge case or a dependency changing underneath the code surfaces as a
failure rather than accumulating in the summary.

`tests/test_end_to_end.py` runs the whole pipeline. It synthesises a sequencing
run whose answer is known by construction -- a randomised window planted at
known multiplicities, in a plain and a gzipped shard, alongside a read that
misses the intron junction and a read with a damaged flank -- drives
`process_fastq` over it with a real BLAST, and checks that the counts that come
out are exactly the counts that went in, that the unusable reads were dropped,
and that the Q0 and flank-gated definitions differ by exactly the read they
should. It then carries those counts through the background model, the
significance call and the logo.

## Licence

Two licences, because the code and the data are not offered on the same terms.

The code -- `src/`, `scripts/`, `tests/`, the notebook and the packaging -- is
**MIT** ([`LICENSE`](LICENSE)). Use it, change it and redistribute it, in
commercial work or not, keeping the copyright notice.

The count tables under `data/` are **CC BY-NC 4.0**
([`LICENSE-DATA`](LICENSE-DATA)): share and adapt them for research or for
teaching, with credit to the paper, but commercial use needs separate
permission. The two licences are independent and neither reaches the other's
subject matter -- the MIT grant confers no commercial right over the data, and
CC BY-NC restricts nothing about the code.

`make build` packages the code alone, so the wheel and the sdist declare MIT
and carry no data. Redrawing the panels therefore needs the repository rather
than an artefact; the test suite, which synthesises its own reads, does not.

## Citation

This source code was used in the analysis for the following paper.

> Dayrell-Armes, N. *et al.* (2026). Structural basis for reprogramming group II
> intron target specificity. *bioRxiv* 2026.11.13.765053.
> <https://doi.org/10.64898/2026.11.13.765053>
