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

It runs on a synthetic library with a planted preference, because the
sequencing data is not public; point its `read_counts` at your own count files
to run it on real data. It also shows why the significance call pairs a p-value
with a minimum count, which is not obvious and matters: on these ten-position
windows the p-value alone calls 80% of the library selected.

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

## What is not in this repository

- **The sequencing data and the measurement store.** The reads and the
  PostgreSQL database they were held in are not public, so neither the schema
  nor the `from_db` constructors are included: nobody outside the group could
  run them, and carrying a database layer that cannot be used is not what a
  minimal release should be. An `Experiment` is built from count tables
  directly, which is what the notebook does.
- **Figure composition.** The published figures are layered PDFs assembled from
  these outputs together with structural renders. The assembly is a separate
  toolchain and is not part of the analysis.
- **The rest of the group's analysis code.** This repository is the subset that
  the paper's sequencing figures depend on. The neural-network models are not
  part of it: the paper's logos are measured motifs, not predicted ones, so the
  one function that drew a predicted logo was removed along with them. Nothing
  shipped here refers to code that is absent.

The released modules are otherwise reproduced from the internal repository they
were run from, so that the released code is the code that produced the figures.
Three deliberate deviations, none of which touches a computation:

1. **The database layer is removed**, and with it the code that only existed to
   serve it: `db/`, `experiment/batch.py`, `config.py`, the `from_db` and
   `write_to_db` constructors on `Experiment` and `NormalizedExperiment`, and
   `ExperimentBatchVisualizer`. These read and wrote a database that is not
   public. Nothing that computes a background, a significance call, a mixture or
   a logo was touched.
2. `from __future__ import annotations` is removed throughout. The floor here is
   Python 3.14, where PEP 649 makes annotations lazy and the import is a no-op;
   upstream still targets 3.13, where it is load-bearing.
3. The `__init__.py` files, this README and the packaging were written for the
   release.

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

Everything is synthetic. The suite needs neither the sequencing data nor a
database, so a reader of the paper can run it. The end-to-end test needs BLAST+
and skips itself if `blastn` is not on `PATH`.

## Environment

The published analysis was run on Python 3.13 with NumPy 2.5.1, Polars 1.42.1,
SciPy 1.18.0, scikit-learn 1.9.0, Biopython 1.87, Matplotlib 3.11.0, Logomaker
0.8.7 and psycopg 3.3.4. This release raises the floor to Python 3.14 and the
suite passes there; `uv.lock` pins a resolved environment exactly, which `uv
sync` reproduces.

Polars is capped below 2.0 deliberately. The 2.x series changes behaviour this
code relies on when it builds the background probability matrix, and the test
suite fails against it rather than producing quietly different numbers.

## Citation

If you use this code, please cite the paper:

> Dayrell-Armes, N. *et al.* (2026). Structural basis for reprogramming group II
> intron target specificity. *bioRxiv* 2026.11.13.765053.
> <https://doi.org/10.64898/2026.11.13.765053>

## Licence

**Not settled — do not publish this repository until it is.**

[LICENSE](LICENSE) currently holds a *drafted* all-rights-reserved notice. It
was written as a placeholder, not chosen: no permission to use, copy, modify or
redistribute is granted by it, and the copyright holder named in it is inferred
from the organisation name rather than confirmed. Both the terms and the holder
need deciding by someone with the authority to decide them.

Two things to weigh. All-rights-reserved is a defensible position for code
published only to be read and checked, but it is in tension with a
code-availability statement, which readers generally take to mean they may run
and build on the code. And whichever way it goes, `pyproject.toml` has no
`license` field yet, so the published package metadata will not carry the terms.
