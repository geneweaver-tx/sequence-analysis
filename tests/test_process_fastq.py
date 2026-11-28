import gzip
from argparse import Namespace
from typing import TYPE_CHECKING

import polars as pl
import pytest
from Bio import SeqIO

from scripts.process_fastq import (
    CANONICAL_MIN_TARGET_BASE_QUALITY,
    SUITE_FLANK_LENGTH,
    SUITE_FLANK_MIN_RATIO,
    blast_options,
    configured_barcodes,
    convert_fastq_to_fasta,
    parse_blast_results,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_canonical_standard_counts_use_q0() -> None:
    assert CANONICAL_MIN_TARGET_BASE_QUALITY == 0


def _write_fastq(path: Path, record_id: str, sequence: str) -> None:
    content = f"@{record_id}\n{sequence}\n+\n{'I' * len(sequence)}\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as handle:
            handle.write(content)
    else:
        path.write_text(content)


def test_convert_fastq_to_fasta_merges_plain_and_gzip_shards(
    tmp_path: Path,
) -> None:
    barcode_dir = tmp_path / "raw_data" / "barcode01"
    barcode_dir.mkdir(parents=True)
    _write_fastq(barcode_dir / "a.fastq", "plain", "ACGT")
    _write_fastq(barcode_dir / "b.fastq.gz", "gzip", "TGCA")
    output_dir = tmp_path / "results" / "sequences"
    output_dir.mkdir(parents=True)

    outputs = convert_fastq_to_fasta(
        [1], tmp_path / "raw_data", output_dir, Namespace(overwrite=False)
    )

    assert outputs == [output_dir / "01_sequences.fa"]
    # Handed a path, SeqIO opens the file itself and leaves closing it to the
    # garbage collector; own the handle so it shuts at a defined point.
    with outputs[0].open() as handle:
        records = list(SeqIO.parse(handle, "fasta"))
    assert [(record.id, str(record.seq)) for record in records] == [
        ("plain", "ACGT"),
        ("gzip", "TGCA"),
    ]
    assert not outputs[0].with_suffix(".fa.partial").exists()


def test_convert_fastq_to_fasta_ignores_blank_normalization_barcode(
    tmp_path: Path,
) -> None:
    barcode_dir = tmp_path / "raw_data" / "barcode01"
    barcode_dir.mkdir(parents=True)
    _write_fastq(barcode_dir / "reads.fastq", "read", "ACGT")
    output_dir = tmp_path / "results" / "sequences"
    output_dir.mkdir(parents=True)

    outputs = convert_fastq_to_fasta(
        [1, None], tmp_path / "raw_data", output_dir, Namespace(overwrite=False)
    )

    assert outputs == [output_dir / "01_sequences.fa"]


def test_configured_barcodes_excludes_blank_normalization_cells() -> None:
    barcode_keys = pl.DataFrame(
        {
            "barcode": [57, 58],
            "normalization_barcode": [None, 90],
        }
    )

    assert configured_barcodes(barcode_keys) == {57, 58, 90}


def test_convert_fastq_to_fasta_reports_missing_raw_inputs(tmp_path: Path) -> None:
    output_dir = tmp_path / "results" / "sequences"
    output_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="No .fastq or .fastq.gz inputs"):
        convert_fastq_to_fasta(
            [7], tmp_path / "raw_data", output_dir, Namespace(overwrite=False)
        )


def test_suite_flank_gate_constants_mirror_database_builder() -> None:
    """These reproduce a filter owned by another repository.

    database_builder/_protein_samp_class.py compares an 8 bp window either side
    of the target against the reference and rejects below 0.9. Changing either
    number here silently changes what count_flank_matched means.
    """
    assert SUITE_FLANK_LENGTH == 8
    assert SUITE_FLANK_MIN_RATIO == 0.9


def _blast_row(query: str, subject: str) -> list[object]:
    """One BLAST CSV row in blast_options order."""
    return [
        "subject",
        1,
        len(query),
        1,
        len(subject),
        100.0,
        0,
        100,
        0.0,
        query,
        subject,
    ]


def _write_blast(path: Path, rows: list[list[object]]) -> None:
    pl.DataFrame(
        rows, schema=list(blast_options.values()), orient="row"
    ).write_csv(path, include_header=False)


def _parse(path: Path) -> pl.DataFrame:
    return parse_blast_results(
        path,
        length_threshold=0,
        limits={"low": 1, "high": 1},
        flank_length=0,
        query_length=4,
    )


def test_both_count_definitions_are_emitted(tmp_path: Path) -> None:
    """A clean read counts under Q0 and under the suite's gate."""
    flank = "ACGTACGT"
    query = flank + "NNNN" + flank
    subject = flank + "TTTT" + flank
    path = tmp_path / "blast.csv"
    _write_blast(path, [_blast_row(query, subject)])

    counts = _parse(path)

    assert counts.columns == ["sequence", "counts", "counts_flank_matched"]
    row = counts.row(0, named=True)
    assert row["sequence"] == "TTTT"
    assert row["counts"] == 1
    assert row["counts_flank_matched"] == 1


def test_q0_keeps_a_read_the_suite_gate_rejects(tmp_path: Path) -> None:
    """The whole point: Q0 is a superset, and the difference is visible.

    The flanks here share only 8 of 16 bases with the reference, which is below
    0.9, so the read is canonical Q0 data and not suite data. Before this
    column existed, the only way to see that was to query the other store.
    """
    flank = "ACGTACGT"
    query = flank + "NNNN" + flank
    subject = "TTTTTTTT" + "GGGG" + flank
    path = tmp_path / "blast.csv"
    _write_blast(path, [_blast_row(query, subject)])

    counts = _parse(path)

    row = counts.row(0, named=True)
    assert row["counts"] == 1
    assert row["counts_flank_matched"] == 0


def test_counts_aggregate_independently_per_sequence(tmp_path: Path) -> None:
    """Two reads of one sequence, one passing the gate and one not."""
    flank = "ACGTACGT"
    query = flank + "NNNN" + flank
    path = tmp_path / "blast.csv"
    _write_blast(
        path,
        [
            _blast_row(query, flank + "TTTT" + flank),
            _blast_row(query, "TTTTTTTT" + "TTTT" + flank),
        ],
    )

    counts = _parse(path)

    assert counts.height == 1
    row = counts.row(0, named=True)
    assert row["sequence"] == "TTTT"
    assert row["counts"] == 2
    assert row["counts_flank_matched"] == 1


def test_unverifiable_flank_does_not_count_as_passing(tmp_path: Path) -> None:
    """A window running off the end is unknown, so it must not inflate."""
    query = "AC" + "NNNN" + "AC"
    subject = "AC" + "TTTT" + "AC"
    path = tmp_path / "blast.csv"
    _write_blast(path, [_blast_row(query, subject)])

    counts = _parse(path)

    row = counts.row(0, named=True)
    assert row["counts"] == 1
    assert row["counts_flank_matched"] == 0
