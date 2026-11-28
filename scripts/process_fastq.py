#!/usr/bin/env python3
"""
Extract Sequence Count Information from Nanopore Sequencing Data using BLAST.

Usage:
    python process_fastq.py <path_to_sequencing_data>

Example:
    python process_fastq.py data/experiments/Library_scans/ExQ0028_1/

"""

import argparse
import gzip
import logging
import shutil
import subprocess
import sys
from collections.abc import Iterable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import polars as pl
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

blast_options = {
    "sacc": "subject_accession",
    "qstart": "query_start",
    "qend": "query_end",
    "sstart": "subject_start",
    "send": "subject_end",
    "pident": "percent_identity",
    "gaps": "gaps",
    "score": "score",
    "evalue": "e_value",
    "qseq": "query_sequence",
    "sseq": "subject_sequence",
}

file_extensions = {
    "blast": "blast_results",
    "counts": "counts",
    "fasta": "sequences",
}

invariant_fields = [
    "lower_range",
    "upper_range",
    "5_target_sequence",
    "3_target_sequence",
]

# Standard count tables have no quality-threshold dimension. Their canonical
# processing contract is therefore hard Q0: retain every successfully aligned
# A/C/G/T target-window call and aggregate it without persisting Phred scores.
CANONICAL_MIN_TARGET_BASE_QUALITY = 0

# The suite's database_builder derives its own counts from the same BLAST output
# and applies one filter this script does not: a fuzzy match of the read's
# flanking region against the reference, rejecting anything below 0.9. See
# database_builder/_protein_samp_class.py, blast_process():
#
#     flanking_region = str(seq[b1-8:b1]) + str(seq[b2:b2+8])
#     similar = SequenceMatcher(None, flanking_region, concat_flank).ratio()
#     if similar < 0.9:
#         flank_pass = False
#
# Measured over 24 barcodes, Q0 is larger in 24 of 24, median 1.179x, and the
# extra reads are almost all singletons -- the signature of sequencing error in
# the flank producing a unique target window.
#
# Both definitions are legitimate and neither replaces the other, so each read
# is counted under both. Q0 stays the canonical `counts` column, unchanged;
# `counts_flank_matched` is the subset that would also pass the suite's gate, so
# per-barcode aggregates the suite computes become derivable here without
# changing what Q0 means.
#
# These two constants mirror the suite and are deliberately not wired to
# --flank_length, which defaults to 0 and governs only the gap checks.
SUITE_FLANK_LENGTH = 8
SUITE_FLANK_MIN_RATIO = 0.9


def setup_logging(verbose: bool = False) -> None:
    """Set up logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def read_csv_file_to_polars(file_path: str | Path, **kwargs) -> pl.DataFrame:
    """
    Read a CSV file into a polars DataFrame with error handling.

    Args:
        file_path: Path to the CSV file

    Returns:
        polars DataFrame containing the CSV data
    """
    try:
        logging.info(f"Reading CSV file: {file_path}")
        df = pl.read_csv(file_path, **kwargs)
        logging.info(f"Successfully read CSV file. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logging.error(f"File not found: {file_path}")
        sys.exit(1)
    except pl.exceptions.NoDataError:
        logging.warning(f"File is empty: {file_path}")
        return pl.DataFrame()
    except Exception as e:
        logging.error(f"Unexpected error reading file: {e}")
        sys.exit(1)


def read_barcode_keys(file_path: str) -> pl.DataFrame:
    """
    Read a barcode keys CSV file into a polars DataFrame with error handling.

    Args:
        file_path: Path to the CSV file

    Returns:
        pandas DataFrame containing the CSV data
    """

    try:
        df = read_csv_file_to_polars(file_path)
        if not set(
            ["barcode", "protein_name", "protein_id"] + invariant_fields
        ).issubset(df.columns):
            logging.error(f"Incorrectly formatted barcode file: {file_path}")
            sys.exit(1)

        if df["barcode"].is_null().any():
            logging.error(f"Barcode column contains missing values: {file_path}")
            sys.exit(1)
        logging.info(
            f"Successfully read barcode file: {Path(file_path).name} Shape: {df.shape}."
        )
        return check_barcode_keys(df)
    except FileNotFoundError:
        logging.error(f"File not found: {file_path}")
        sys.exit(1)


def check_barcode_keys(df: pl.DataFrame) -> pl.DataFrame:
    for field in invariant_fields:
        if df[field].n_unique() != 1:
            raise ValueError(
                f"Multiple values for: {field} found. Only one value is supported."
            )
    return df


def convert_fastq_to_fasta(
    barcodes: Iterable[int | None],
    data_path: Path,
    output_path: Path,
    args: argparse.Namespace,
    *,
    optional_barcodes: Iterable[int] = (),
) -> list[Path]:
    """
    Convert barcodes in fastq format to fasta format using Biopython's convert() function.

    Args:
        barcodes: List of barcodes to convert
        data_path: Path to the data directory
        output_path: Path to the output directory
    """
    barcode_fasta_files: list[Path] = []
    optional = set(optional_barcodes)
    # Blank normalization-barcode cells are parsed as null. They do not name an
    # additional FASTQ stream and must not be formatted as barcode identifiers.
    for barcode in {value for value in barcodes if value is not None}:
        barcode_dir = f"barcode{barcode:02d}"
        fasta_file = output_path / f"{barcode:02d}_{file_extensions['fasta']}.fa"
        if fasta_file.exists() and not args.overwrite:
            logging.info(f"FASTA file exists, skipping: {fasta_file}")
            barcode_fasta_files.append(fasta_file)
            continue

        barcode_path = data_path / barcode_dir
        fastq_files = sorted(
            [*barcode_path.glob("*.fastq"), *barcode_path.glob("*.fastq.gz")]
        )
        if not fastq_files:
            if barcode in optional:
                logging.warning(
                    "No raw input for optional normalization barcode %02d; "
                    "leaving its library stream absent",
                    barcode,
                )
                continue
            raise ValueError(
                f"No .fastq or .fastq.gz inputs found for barcode {barcode:02d} "
                f"in {barcode_path}"
            )

        logging.info(
            "Converting %d FASTQ shard(s) for barcode %02d",
            len(fastq_files),
            barcode,
        )
        partial_fasta = fasta_file.with_suffix(fasta_file.suffix + ".partial")
        partial_fasta.unlink(missing_ok=True)
        record_count = 0
        try:
            with partial_fasta.open("w") as output_handle:
                for fastq_file in fastq_files:
                    opener = gzip.open if fastq_file.suffix == ".gz" else open
                    with opener(fastq_file, "rt") as input_handle:
                        record_count += SeqIO.write(
                            SeqIO.parse(input_handle, "fastq"), output_handle, "fasta"
                        )
            if record_count == 0:
                raise ValueError(
                    f"FASTQ inputs contain no records for barcode {barcode:02d}"
                )
            partial_fasta.replace(fasta_file)
        except Exception:
            partial_fasta.unlink(missing_ok=True)
            raise
        logging.info(
            "Wrote %d sequences for barcode %02d to %s",
            record_count,
            barcode,
            fasta_file,
        )
        barcode_fasta_files.append(fasta_file)
    return barcode_fasta_files


def configured_barcodes(bc_df: pl.DataFrame) -> set[int]:
    """Return real FASTQ barcode IDs, excluding blank normalization cells."""
    return {
        barcode
        for column in ("barcode", "normalization_barcode")
        for barcode in bc_df[column].drop_nulls().to_list()
    }


def check_blastn_available() -> str | None:
    """
    Check if blastn is available in the system PATH.

    Returns:
        Path to blastn executable if found, None otherwise
    """
    blastn_path = shutil.which("blastn")
    if blastn_path is None:
        logging.error(
            "blastn command not found in PATH. Please install BLAST+ or ensure it's in your PATH.\n"
            "BLAST+ can be installed from: https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Web&PAGE_TYPE=BlastDocs&DOC_TYPE=Download"
        )
    return blastn_path


def local_blast(query: str, subject: Path, out_file: Path, max_target: int):
    """
    Run local BLAST search using blastn.

    Args:
        query: Query sequence string
        subject: Path to subject sequence file
        out_file: Path to output file
        max_target: Maximum number of target sequences

    Returns:
        Return code from blastn command (0 for success, non-zero for failure)

    Raises:
        FileNotFoundError: If blastn is not found in PATH
    """
    blastn_path = check_blastn_available()
    if blastn_path is None:
        raise FileNotFoundError(
            "blastn command not found. Please install BLAST+ (https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Web&PAGE_TYPE=BlastDocs&DOC_TYPE=Download) "
            "or ensure it's in your PATH."
        )

    temp_file = out_file.parent / "temp_query.fasta"
    record = SeqRecord(Seq(query), "query", "", "")
    SeqIO.write(record, temp_file, "fasta")

    result = subprocess.run(
        f'blastn -query {temp_file} -subject {subject} -out {out_file} -max_target_seqs {max_target} -outfmt "10 {" ".join(blast_options.keys())}"',
        shell=True,
        capture_output=True,
        text=True,
    )
    Path(temp_file).unlink()

    if result.returncode != 0:
        logging.error(f"blastn command failed with return code {result.returncode}")
        if result.stderr:
            logging.error(f"blastn error output: {result.stderr}")

    return result.returncode


def parse_blast_results(
    blast_file: Path,
    length_threshold: int,
    limits: dict[str, int],
    flank_length: int,
    query_length: int,
) -> pl.DataFrame:
    """
    Parse BLAST results and extract counts from regions of interest

    Each retained read is counted twice: once under the canonical hard-Q0
    contract, and once under the suite's additional flanking-similarity gate.
    See SUITE_FLANK_LENGTH for why both exist.
    """
    empty_hit = {"sequence": "", "flank_matched": False}

    def flank_matches(query: str, subject: str, start: int, end: int) -> bool:
        """Whether the read's flanking region matches the reference closely.

        Reproduces the suite's check: concatenate the bases either side of the
        target window and compare read against reference. A window that runs off
        either end cannot be compared, and counts as not matching rather than as
        a pass, so the strict count is never inflated by a read we could not
        check.
        """
        left, right = start - SUITE_FLANK_LENGTH, end + 1 + SUITE_FLANK_LENGTH
        if left < 0 or right > min(len(query), len(subject)):
            return False
        reference_flank = query[left:start] + query[end + 1 : right]
        observed_flank = subject[left:start] + subject[end + 1 : right]
        ratio = SequenceMatcher(None, observed_flank, reference_flank).ratio()
        return ratio >= SUITE_FLANK_MIN_RATIO

    def process_blast_hit(row: dict[str, Any]) -> dict[str, Any]:
        if row["query_end"] - row["query_start"] < length_threshold:
            return empty_hit
        query = row["query_sequence"]
        start_index = query.find("N")
        end_index = query.rfind("N")

        if start_index == -1 or end_index == -1:
            return empty_hit
        if end_index - start_index + 1 != query_length:
            return empty_hit
        if start_index - flank_length < 0 or end_index + flank_length >= len(query):
            raise ValueError(f"Flanking region is out of bounds for query: {query}")
        if "-" in query[start_index - flank_length : end_index + 1 + flank_length]:
            return empty_hit
        if row["query_start"] > limits["low"] or row["query_end"] < limits["high"]:
            return empty_hit

        subject = row["subject_sequence"]
        if "-" in subject[start_index - flank_length : end_index + 1 + flank_length]:
            return empty_hit
        return {
            "sequence": subject[start_index : end_index + 1],
            "flank_matched": flank_matches(query, subject, start_index, end_index),
        }

    df = read_csv_file_to_polars(
        blast_file,
        has_header=False,
        new_columns=list(blast_options.values()),
        encoding="latin-1",
    )

    if df.height == 0:
        logging.warning(f"BLAST file is empty: {blast_file}")
        return pl.DataFrame()

    logging.info(f"Parsed BLAST results from: {blast_file}, found {df.height} matches")

    results = df.select(
        pl.struct(df.columns)
        .map_elements(
            process_blast_hit,
            return_dtype=pl.Struct(
                {"sequence": pl.Utf8, "flank_matched": pl.Boolean}
            ),
        )
        .alias("hit")
    ).unnest("hit")
    successful_results = results.filter(pl.col("sequence") != "")
    matched = int(successful_results["flank_matched"].sum())
    logging.info(
        "Found %d hits (%d also pass the suite's %.2f flank match)",
        successful_results.height,
        matched,
        SUITE_FLANK_MIN_RATIO,
    )

    return (
        successful_results.group_by("sequence")
        .agg(
            pl.len().alias("counts"),
            pl.col("flank_matched").sum().cast(pl.Int64).alias("counts_flank_matched"),
        )
        .sort("counts", descending=True)
    )


def blast_extract_counts(
    query_sequence: str,
    subject_sequence_file: Path,
    blast_file: Path,
    counts_file: Path,
    args: argparse.Namespace,
):
    # A completed count file is the durable unit of work. Checking it first
    # makes repeat scans cheap and avoids rerunning BLAST for empty-but-valid
    # result sets.
    if counts_file.exists() and not args.overwrite:
        logging.info(f"Counts file exists, skipping: {counts_file}")
        return

    if not blast_file.exists() or blast_file.stat().st_size == 0 or args.overwrite:
        logging.info("Running BLAST for query")
        partial_blast_file = blast_file.with_suffix(blast_file.suffix + ".partial")
        partial_blast_file.unlink(missing_ok=True)
        try:
            return_code = local_blast(
                query_sequence,
                subject_sequence_file,
                partial_blast_file,
                max_target=args.max_target,
            )
            if return_code != 0:
                logging.error(f"BLAST failed for query with return code: {return_code}")
                raise ValueError(f"BLAST command failed with return code {return_code}")
            partial_blast_file.replace(blast_file)
        except FileNotFoundError as e:
            logging.error(str(e))
            raise
    else:
        logging.info(f"BLAST file exists, skipping: {blast_file}")

    logging.info("Processing BLAST results")
    sequence_counts = parse_blast_results(
        blast_file,
        length_threshold=args.length_threshold,
        limits=args.limits,
        flank_length=args.flank_length,
        query_length=args.query_length,
    )
    top_hits = sequence_counts.head(3)
    logging.info(
        "Top hits: "
        + ", ".join(
            [
                f"{row['sequence']}:{row['counts']}"
                for row in top_hits.iter_rows(named=True)
            ]
        )
    )
    logging.info(f"Writing sequence counts to {counts_file}")
    partial_counts_file = counts_file.with_suffix(counts_file.suffix + ".partial")
    sequence_counts.write_csv(partial_counts_file, include_header=True)
    partial_counts_file.replace(counts_file)
    return


def process_barcode_list(
    query_sequences: pl.DataFrame,
    barcodes: Iterable[int],
    args: argparse.Namespace,
    identifier: str = "",
):
    search_parameters = query_sequences.with_columns(
        pl.col("query_sequence")
        .map_elements(lambda x: x.rfind("N") - x.find("N") + 1, return_dtype=pl.Int32)
        .alias("query_length"),
        pl.col("query_sequence")
        .map_elements(
            lambda x: int(args.alignment_fraction * len(x)), return_dtype=pl.Int32
        )
        .alias("length_threshold"),
    )
    limits = args.limits.clone()
    for index, bc_id in enumerate(barcodes):
        logging.info(f"Processing barcode: {bc_id}")
        bc_fasta_file = (
            args.results_subdirs["fasta"] / f"{bc_id:02d}_{file_extensions['fasta']}.fa"
        )
        blast_file = (
            args.results_subdirs["blast"]
            / f"{bc_id:02d}{identifier}_{file_extensions['blast']}.csv"
        )

        file_name = f"{bc_id:02d}{identifier}_{file_extensions['counts']}.csv"

        counts_file = args.results_subdirs["counts"] / file_name

        try:
            args.query_length = search_parameters["query_length"].item(index)
            args.length_threshold = search_parameters["length_threshold"].item(index)
            args.limits = dict(zip(limits.columns, limits.row(index), strict=False))

            blast_extract_counts(
                query_sequence=query_sequences["query_sequence"].item(index),
                subject_sequence_file=bc_fasta_file,
                blast_file=blast_file,
                counts_file=counts_file,
                args=args,
            )
        except ValueError:
            logging.warning(f"Could not process barcode: {bc_id}")
            continue
    return


def process_all_barcodes(bc_df: pl.DataFrame, args: argparse.Namespace):
    # set-up output directories
    args.results_dir = args.file_path / args.output_dir
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.results_subdirs = {}
    for key, value in file_extensions.items():
        args.results_subdirs[key] = args.results_dir / value
        args.results_subdirs[key].mkdir(parents=True, exist_ok=True)

    retro_homing_barcodes = set(bc_df["barcode"].to_list())
    all_barcodes = configured_barcodes(bc_df)

    # convert all fastq files to fasta files
    convert_fastq_to_fasta(
        barcodes=all_barcodes,
        data_path=args.file_path / "raw_data",
        output_path=args.results_subdirs["fasta"],
        args=args,
        optional_barcodes=args.allow_missing_barcode,
    )

    # process retro-homing barcodes
    limits = bc_df.select(
        pl.col("5_target_sequence")
        .map_elements(lambda x: len(x), return_dtype=pl.Int32)
        .alias("low"),
        pl.col("intron_sequence")
        .map_elements(lambda x: len(x), return_dtype=pl.Int32)
        .alias("intron_length"),
    )
    args.limits = limits.with_columns(
        (pl.col("low") + pl.col("intron_length")).alias("high")
    )
    query_sequences = bc_df.select(
        pl.concat_str(
            [
                pl.col("5_target_sequence"),
                pl.col("intron_sequence"),
                pl.col("3_target_sequence"),
            ]
        ).alias("query_sequence")
    )

    process_barcode_list(
        query_sequences=query_sequences,
        barcodes=retro_homing_barcodes,
        args=args,
    )

    # process library barcodes
    # assumes 5' and 3' target sequences are invariant
    assert (
        len({"5_target_sequence", "3_target_sequence"}.intersection(invariant_fields))
        == 2
    )

    target_sequence = bc_df["5_target_sequence"].item(0) + bc_df[
        "3_target_sequence"
    ].item(0)
    query_sequences = pl.DataFrame(
        {"query_sequence": [target_sequence] * len(all_barcodes)}
    )
    # ignore limits
    args.limits = pl.DataFrame(
        {
            "high": [0] * len(all_barcodes),
            "low": [len(target_sequence)] * len(all_barcodes),
        }
    )
    process_barcode_list(
        query_sequences=query_sequences,
        barcodes=all_barcodes,
        args=args,
        identifier="_lib",
    )
    return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract sequence counts from raw fastq sequencing files"
    )
    parser.add_argument(
        "file_path", help="Directory containing the raw fastq sequencing data"
    )
    parser.add_argument(
        "--max_target",
        "-m",
        type=int,
        default=1_000_000_000,
        help="Maximum number of target sequences to return",
    )

    parser.add_argument(
        "--alignment_fraction",
        "-a",
        type=float,
        default=0.9,
        help="Minimum fraction of the integrant that must be aligned to the barcode (between 0 and 1)",
    )

    parser.add_argument(
        "--output_dir",
        "-d",
        type=str,
        default="results",
        help="Output directory name",
    )

    parser.add_argument(
        "--flank_length",
        "-f",
        type=int,
        default=0,
        help="Length of flanking region to check for gaps",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
        default=False,
    )

    parser.add_argument(
        "--overwrite",
        "-o",
        action="store_true",
        help="Overwrite existing results",
        default=False,
    )
    parser.add_argument(
        "--allow-missing-barcode",
        type=int,
        action="append",
        default=[],
        help=(
            "Barcode with no raw FASTQ by documented acquisition omission; "
            "repeat as needed. Its affected count streams remain absent."
        ),
    )

    parser.add_argument(
        "--profile",
        choices=("default", "quality-observations"),
        default="default",
        help=(
            "Processing profile; default writes aggregate hard-Q0 counts without "
            "Phred storage, and quality-observations is an audit-only full-Phred "
            "route"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Checked study manifest required by the quality-observations profile",
    )
    args = parser.parse_args()

    if not 0 < args.alignment_fraction <= 1:
        parser.error("alignment_fraction must be between 0 and 1")

    if args.flank_length < 0:
        parser.error("flank_length must be non-negative")

    if args.max_target < 0:
        parser.error("max_target must be non-negative")

    args.file_path = Path(args.file_path)

    return args


def main():
    args = parse_args()
    setup_logging(args.verbose)

    if args.profile == "quality-observations":
        if args.manifest is None:
            raise ValueError(
                "--manifest is required for the quality-observations profile"
            )
        from process_quality_observations import process_dataset

        logging.warning(
            "Running the storage-heavy audit-only full-Phred profile; use the "
            "default profile for routine hard-Q0 count processing"
        )
        process_dataset(
            args.file_path,
            args.manifest,
            args.file_path / "results" / "quality_observations",
        )
        return 0

    root_dir = args.file_path
    logging.info(
        "Canonical standard-count policy: hard Q%d calls; Phred scores are not "
        "persisted",
        CANONICAL_MIN_TARGET_BASE_QUALITY,
    )
    # Find all barcode_keys.csv files in root directory
    barcode_keys_files = list(root_dir.rglob("barcode_keys.csv"))
    if not barcode_keys_files:
        logging.error(f"No barcode_keys.csv files found in {root_dir}")
        return 1

    # Get parent directories containing barcode_keys.csv
    experiment_dirs = [f.parent for f in barcode_keys_files]
    logging.info(
        f"Found {len(experiment_dirs)} experiment directories: {[e.name for e in experiment_dirs]}"
    )
    for dir in sorted(experiment_dirs):
        args.file_path = dir
        logging.info(f"Processing data in directory: {dir}")
        bc_df = read_barcode_keys(dir / "barcode_keys.csv")
        process_all_barcodes(bc_df, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
