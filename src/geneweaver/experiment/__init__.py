"""Experiment objects, count statistics, motif models and motif logos.

The surface here is only what the paper's motif panels need: pairing selected
reads against their input library, calling products significant under a
position-specific background, fitting a mixture over the significant products,
and drawing a logo. Analyses that do not feed a published panel are not part
of this release.
"""

from geneweaver.constants import (
    COUNT_MULTIPLIER,
    DEFAULT_P_VALUE_THRESHOLD,
    PSEUDO_COUNTS,
    nucleotides,
)

from .cluster_stability import bootstrap_membership
from .mixture import fit_mixture_model, sort_mixture_by_weight
from .models import Experiment
from .statistics import (
    add_background_probability,
    add_binomial_statistics,
    add_poisson_statistics,
    count_matrix,
    counts_to_information_content,
    nucleotide_column_format,
    one_hot_encode_sequences,
    unweighted_count_matrix,
)
from .target_sequence import TargetSequence
from .visualization import plot_motif_logo

__all__ = [
    "COUNT_MULTIPLIER",
    "DEFAULT_P_VALUE_THRESHOLD",
    "PSEUDO_COUNTS",
    "Experiment",
    "TargetSequence",
    "add_background_probability",
    "add_binomial_statistics",
    "add_poisson_statistics",
    "bootstrap_membership",
    "count_matrix",
    "counts_to_information_content",
    "fit_mixture_model",
    "nucleotide_column_format",
    "nucleotides",
    "one_hot_encode_sequences",
    "plot_motif_logo",
    "sort_mixture_by_weight",
    "unweighted_count_matrix",
]
