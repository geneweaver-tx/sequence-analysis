#!/usr/bin/env python3
"""Build an audit-only full-Phred target-sequence source from FASTQ and PAF."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

import polars as pl
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from geneweaver.experiment.quality_observations import (
    PafAlignment,
    extract_target_observation,
    observation_record_bytes,
)

OBSERVATION_SCHEMA = pa.schema(
    [
        ("barcode_id", pa.int32()),
        ("molecule_class", pa.string()),
        ("sequence", pa.string()),
        ("base_qualities", pa.binary()),
        ("min_base_quality", pa.int16()),
        ("observation_count", pa.int64()),
    ]
)


def file_sha256(path: Path) -> str:
    """Return the streaming SHA-256 of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    """Hash one JSON-compatible object using a canonical encoding."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def parse_paf_line(line: str) -> tuple[str, PafAlignment]:
    """Parse one PAF record and its required CIGAR tag."""
    fields = line.rstrip("\n").split("\t")
    if len(fields) < 12:
        raise ValueError("PAF record has fewer than 12 fields")
    tags = {field[:2]: field[5:] for field in fields[12:] if len(field) > 5}
    if "cg" not in tags:
        raise ValueError("PAF record lacks cg:Z CIGAR tag")
    return fields[0], PafAlignment(
        query_start=int(fields[2]),
        query_end=int(fields[3]),
        strand=fields[4],
        target_name=fields[5],
        target_length=int(fields[6]),
        target_start=int(fields[7]),
        target_end=int(fields[8]),
        matches=int(fields[9]),
        block_length=int(fields[10]),
        cigar=tags["cg"],
    )


def load_best_alignments(
    path: Path, *, min_coverage: float, min_identity: float
) -> dict[str, PafAlignment | None]:
    """Load the best alignment per read, then apply classifier thresholds."""
    best: dict[str, tuple[int, PafAlignment | None]] = {}
    with path.open() as handle:
        for line in handle:
            query_name, alignment = parse_paf_line(line)
            accepted = (
                alignment.reference_coverage >= min_coverage
                and alignment.identity >= min_identity
            )
            candidate = alignment if accepted else None
            previous = best.get(query_name)
            if previous is None or alignment.matches > previous[0]:
                best[query_name] = (alignment.matches, candidate)
    return {query_name: value[1] for query_name, value in best.items()}


def open_fastq(path: Path) -> TextIO:
    """Open a plain or gzip-compressed FASTQ file."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open()


def process_barcode(
    fastq_path: Path,
    paf_path: Path,
    target_reference_classes: dict[str, str],
    *,
    variable_start: int,
    variable_end: int,
    min_coverage: float,
    min_identity: float,
) -> tuple[
    Counter[tuple[str, str, bytes]], Counter[tuple[str, str]]
]:
    """Return lossless quality signatures and assignment outcomes."""
    alignments = load_best_alignments(
        paf_path, min_coverage=min_coverage, min_identity=min_identity
    )
    observations: Counter[tuple[str, str, bytes]] = Counter()
    assignments: Counter[tuple[str, str]] = Counter()
    with open_fastq(fastq_path) as handle:
        while header := handle.readline():
            sequence = handle.readline().strip()
            plus = handle.readline().strip()
            quality_text = handle.readline().strip()
            if not plus.startswith("+") or len(sequence) != len(quality_text):
                raise ValueError(f"malformed FASTQ record: {header.strip()}")
            query_name = header[1:].split(maxsplit=1)[0]
            alignment = alignments.get(query_name)
            if alignment is None:
                continue
            molecule_class = target_reference_classes.get(alignment.target_name)
            if molecule_class is None:
                continue
            result = extract_target_observation(
                sequence,
                tuple(ord(character) - 33 for character in quality_text),
                alignment,
                variable_start=variable_start,
                variable_end=variable_end,
            )
            assignments[(molecule_class, result.status)] += 1
            if result.observation is not None:
                observation = result.observation
                observations[
                    (
                        molecule_class,
                        observation.sequence,
                        observation.packed_phred_scores,
                    )
                ] += 1
    return observations, assignments


def _single_fastq(dataset: Path, barcode: int) -> Path:
    paths = sorted(
        (dataset / "raw_data" / f"barcode{barcode:02d}").glob("*.fastq*")
    )
    if len(paths) != 1:
        raise ValueError(
            f"expected one FASTQ for barcode {barcode}, found {len(paths)}"
        )
    return paths[0]


def _write_frame(frame: pl.DataFrame, path: Path) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    frame.write_parquet(partial, compression="zstd")
    partial.replace(path)


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def process_dataset(
    dataset: Path, config_path: Path, output_dir: Path
) -> dict[str, Any]:
    """Process and reconcile one configured assay into hashed Parquet artifacts."""
    config: dict[str, Any] = json.loads(config_path.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("quality-observation config must use schema_version 1")
    barcodes = [int(value) for value in config["barcodes"]]
    variable_start = int(config["variable_start"])
    variable_end = int(config["variable_end"])
    min_coverage = float(config["min_reference_coverage"])
    min_identity = float(config["min_identity"])
    target_reference_classes = {
        str(key): str(value)
        for key, value in config["target_reference_classes"].items()
    }
    classification_columns = {
        str(key): str(value)
        for key, value in config["classification_columns"].items()
    }
    target_classes = set(target_reference_classes.values())
    sample_pattern = re.compile(str(config["sample_pattern"]))

    barcode_keys_path = dataset / "barcode_keys.csv"
    classifier_path = dataset / "classify_reads.py"
    class_counts_path = dataset / "analysis" / "read_classification_counts.csv"
    barcode_keys = {
        int(row["barcode"]): row
        for row in csv.DictReader(barcode_keys_path.open())
    }
    class_frame = pl.read_csv(class_counts_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    observation_path = output_dir / "sequence_quality_observations.parquet"
    observation_partial = observation_path.with_suffix(".parquet.partial")

    sample_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    assignment_rows: list[dict[str, object]] = []
    raw_hashes: list[dict[str, str]] = []
    paf_hashes: list[dict[str, str]] = []
    observation_rows = 0
    observation_count = 0
    observation_digest = hashlib.sha256()
    writer = pq.ParquetWriter(observation_partial, OBSERVATION_SCHEMA, compression="zstd")
    try:
        for barcode in barcodes:
            key = barcode_keys.get(barcode)
            if key is None:
                raise ValueError(f"barcode {barcode} is absent from barcode_keys.csv")
            descriptor = str(key["descriptor"])
            match = sample_pattern.fullmatch(descriptor)
            if match is None:
                raise ValueError(f"sample descriptor does not match pattern: {descriptor}")
            class_record = class_frame.filter(
                pl.col("barcode") == f"barcode{barcode}"
            )
            if class_record.height != 1:
                raise ValueError(f"expected one class-count row for barcode {barcode}")
            class_values = class_record.to_dicts()[0]
            total_reads = int(class_values["total_reads"])
            declared_class_total = sum(
                int(class_values[column]) for column in classification_columns
            )
            if declared_class_total != total_reads:
                raise ValueError(
                    f"classifier categories do not sum to total reads for barcode {barcode}"
                )
            sample_rows.append(
                {
                    "barcode_id": barcode,
                    "sample": str(class_values["sample"]),
                    "descriptor": descriptor,
                    "elapsed_minutes": int(match.group("time")),
                    "technical_replicate": int(match.group("replicate")),
                    "protein_id": int(key["protein_id"]),
                    "total_reads": total_reads,
                }
            )
            expected_target: Counter[str] = Counter()
            for label, molecule_class in classification_columns.items():
                count = int(class_values[label])
                class_rows.append(
                    {
                        "barcode_id": barcode,
                        "classification_label": label,
                        "molecule_class": molecule_class,
                        "count": count,
                    }
                )
                if molecule_class in target_classes:
                    expected_target[molecule_class] += count

            fastq_path = _single_fastq(dataset, barcode)
            paf_path = dataset / "analysis" / "minimap2" / f"barcode{barcode}.paf"
            if not paf_path.is_file():
                raise FileNotFoundError(paf_path)
            raw_hashes.append(
                {"path": str(fastq_path.relative_to(dataset)), "sha256": file_sha256(fastq_path)}
            )
            paf_hashes.append(
                {"path": str(paf_path.relative_to(dataset)), "sha256": file_sha256(paf_path)}
            )
            observations, assignments = process_barcode(
                fastq_path,
                paf_path,
                target_reference_classes,
                variable_start=variable_start,
                variable_end=variable_end,
                min_coverage=min_coverage,
                min_identity=min_identity,
            )
            observed_target: Counter[str] = Counter()
            for (molecule_class, status), count in sorted(assignments.items()):
                assignment_rows.append(
                    {
                        "barcode_id": barcode,
                        "molecule_class": molecule_class,
                        "assignment_status": status,
                        "count": count,
                    }
                )
                observed_target[molecule_class] += count
            if observed_target != expected_target:
                raise ValueError(
                    f"target-class reconciliation failed for barcode {barcode}: "
                    f"observed={dict(observed_target)}, expected={dict(expected_target)}"
                )
            rows: list[dict[str, object]] = []
            for (molecule_class, sequence, qualities), count in sorted(
                observations.items()
            ):
                minimum = min(qualities)
                rows.append(
                    {
                        "barcode_id": barcode,
                        "molecule_class": molecule_class,
                        "sequence": sequence,
                        "base_qualities": qualities,
                        "min_base_quality": minimum,
                        "observation_count": count,
                    }
                )
                observation_digest.update(
                    observation_record_bytes(
                        barcode,
                        molecule_class,
                        sequence,
                        qualities,
                        minimum,
                        count,
                    )
                )
            observation_rows += len(rows)
            observation_count += sum(observations.values())
            writer.write_table(pa.Table.from_pylist(rows, schema=OBSERVATION_SCHEMA))
    except Exception:
        writer.close()
        observation_partial.unlink(missing_ok=True)
        raise
    writer.close()
    observation_partial.replace(observation_path)

    artifacts = {
        "samples.parquet": pl.DataFrame(sample_rows),
        "class_counts.parquet": pl.DataFrame(class_rows),
        "sequence_assignment_counts.parquet": pl.DataFrame(assignment_rows),
    }
    for name, frame in artifacts.items():
        _write_frame(frame, output_dir / name)

    source = {
        "config_sha256": file_sha256(config_path),
        "barcode_keys_sha256": file_sha256(barcode_keys_path),
        "classifier_sha256": file_sha256(classifier_path),
        "class_counts_sha256": file_sha256(class_counts_path),
        "raw_fastq_manifest_sha256": canonical_sha256(raw_hashes),
        "alignment_manifest_sha256": canonical_sha256(paf_hashes),
        "processor_sha256": file_sha256(Path(__file__)),
        "quality_module_sha256": file_sha256(
            Path(__file__).parents[1]
            / "geneweaver"
            / "experiment"
            / "quality_observations.py"
        ),
        "processing_version": "quality-observations-v1",
    }
    output_metadata = []
    for path in sorted(output_dir.glob("*.parquet")):
        metadata = pq.read_metadata(path)
        output_metadata.append(
            {
                "path": path.name,
                "sha256": file_sha256(path),
                "rows": metadata.num_rows,
            }
        )
    manifest: dict[str, Any] = {
        "status": "complete",
        "schema_version": 1,
        "run_id": str(config["run_id"]),
        "expt_id": int(config["expt_id"]),
        "batch_id": int(config["batch_id"]),
        "source_locator": str(dataset.resolve()),
        "source_sha256": canonical_sha256(source),
        **source,
        "variable_start": variable_start,
        "variable_end": variable_end,
        "min_reference_coverage": min_coverage,
        "min_identity": min_identity,
        "observation_rows": observation_rows,
        "observation_count": observation_count,
        "observation_content_sha256": observation_digest.hexdigest(),
        "git_revision": _git_revision(),
        "outputs": output_metadata,
    }
    manifest_path = output_dir / "processing_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    """Process one quality-observation dataset."""
    args = parse_args()
    output_dir = args.output_dir or args.dataset / "results" / "quality_observations"
    manifest = process_dataset(args.dataset, args.config, output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
