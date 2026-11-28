"""Sequence analysis for the Voyager-1 target-specificity study.

The modules under this package are the analysis half of the retrohoming
selection assay: they take the per-barcode sequence counts produced by
``scripts/process_fastq.py`` and turn them into position-specific background
models, significance calls, fitted motif components and motif logos.

They are reproduced unmodified from the group's internal analysis repository so
that the released code is the code that produced the published figures. Only
the ``__init__`` files and the packaging around them were written for this
release.
"""

__version__ = "1.0.0"
