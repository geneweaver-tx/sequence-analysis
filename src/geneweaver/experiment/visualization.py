"""
Visualization functions for GeneWeaver experiments using Polars.

This module provides plotting and visualization functions for experiment data,
including count plots, motif logos, and comparative visualizations.
"""

import logging

import logomaker
import matplotlib.pyplot as plt
import polars as pl

logger = logging.getLogger(__name__)

from geneweaver.experiment.statistics import (
    count_matrix,
    counts_to_information_content,
    unweighted_count_matrix,
)


def plot_motif_logo(
    counts: pl.DataFrame,
    axis: plt.Axes | None = None,
    color_scheme: dict[str, str] | None = None,
    weighted: bool = True,
    **kwargs,
) -> plt.Axes:
    """
    Plot the logo for a motif.

    Parameters
    ----------
    counts : pl.DataFrame
        Sequences and counts to draw, with 'sequence' and 'count' columns.
        Significance filtering happens before this call, not inside it.
    axis : matplotlib.axes.Axes, optional
        Axis to plot on.
    color_scheme : dict, optional
        Color scheme for nucleotides.
    weighted : bool, optional
        Whether to use weighted counts.

    Returns
    -------
    matplotlib.axes.Axes
        The axis with the plot.
    """
    logger.info(f"Plotting motif logo: weighted={weighted}, sequences={counts.height}")
    if color_scheme is None:
        color_scheme = {
            "A": "green",
            "C": "blue",
            "G": "orange",
            "T": "red",
        }
        logger.debug("Using default color scheme for nucleotides")

    if weighted:
        logger.debug("Computing weighted count matrix")
        counts_matrix = count_matrix(counts)
    else:
        logger.debug("Computing unweighted count matrix")
        counts_matrix = unweighted_count_matrix(counts)

    # Handle both 'axis' and 'ax' parameter names for compatibility
    if axis is None:
        axis = kwargs.pop("ax", None)

    if axis is None:
        # Remove 'ax' from kwargs if it exists before passing to plt.subplots
        kwargs.pop("ax", None)
        _, axis = plt.subplots(**kwargs)

    logger.debug("Converting counts to information content and creating logo")
    try:
        logo = logomaker.Logo(
            counts_to_information_content(counts_matrix).to_pandas(),
            color_scheme=color_scheme,
            font_name="Arial",
            shade_below=0.01,
            fade_below=0.01,
            ax=axis,
        )

        # Style like WebLogo
        logo.style_spines(visible=False)
        logo.style_spines(spines=["left", "bottom"], visible=True)
        logo.ax.set_ylabel("bits")
        logo.ax.set_xlabel("Position")
        logo.ax.set_ylim((0.0, 2.0))  # 2 bits max for DNA
    except Exception as e:
        logger.warning(f"Could not render motif logo: {e}")
        axis.set_ylabel("bits")
        axis.set_xlabel("Position")
        axis.set_ylim((0.0, 2.0))
        axis.text(
            0.5,
            1.0,
            "Motif logo unavailable",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            color="gray",
        )

    return axis
