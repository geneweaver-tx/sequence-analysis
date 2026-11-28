"""End-to-end: raw reads through BLAST to counts, and counts through to a motif.

Every other test in this suite exercises one function. This one runs the two
halves of the pipeline as a user would: it synthesises a sequencing run whose
answer is known by construction, drives `process_fastq` over it with a real
BLAST, and then takes the counts that come out and carries them through the
background model, the significance call, the mixture fit and the logo.

The run is synthetic on purpose. The published assay's reads are not public, and
a test that needed them could not be run by a reader of the paper; a run whose
planted multiplicities are known exactly is also a stricter check, because the
expected counts are known rather than merely reproduced.
"""

import gzip
import random
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("blastn") is None, reason="BLAST+ is not installed"
)

# The randomised target window, and how many reads carry each variant. The
# counts the pipeline reports must equal these exactly.
PLANTED = {"ACGTACGT": 5, "TTTTCCCC": 3, "GGGGAAAA": 1}
WINDOW = 8


def _random_sequence(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ACGT") for _ in range(n))


def _fastq(reads: list[str]) -> str:
    lines = []
    for i, read in enumerate(reads):
        lines += [f"@read{i}", read, "+", "I" * len(read)]
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def processed_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Build a run directory, process it, and return the paths and the truth."""
    root = tmp_path_factory.mktemp("run")
    rng = random.Random(20261127)

    five_fixed = _random_sequence(rng, 40)
    five = five_fixed + "N" * WINDOW  # the window occupies -8 .. -1
    intron = _random_sequence(rng, 30)
    three = _random_sequence(rng, 40)

    (root / "barcode_keys.csv").write_text(
        "barcode,protein_name,protein_id,lower_range,upper_range,"
        "5_target_sequence,3_target_sequence,intron_sequence,normalization_barcode\n"
        f"1,TestProtein,1001,-8,-1,{five},{three},{intron},2\n"
    )

    # Barcode 1: integrant reads, 5' target + window + intron + 3' target.
    integrant = []
    for variant, n in PLANTED.items():
        integrant += [five_fixed + variant + intron + three] * n

    # A read covering only the 5' half cannot show the intron junction, so it
    # must not be counted however well its window reads.
    truncated = (five_fixed + "AAAACCCC" + intron)[:50]
    integrant.append(truncated)

    # Two substitutions in the 8 bases flanking the window: still a valid Q0
    # call, but below the suite's 0.9 flank-similarity gate.
    flawed = list(five_fixed + "ACGTACGT" + intron + three)
    for pos in (36, 38):
        flawed[pos] = "A" if flawed[pos] != "A" else "C"
    integrant.append("".join(flawed))

    barcode01 = root / "raw_data" / "barcode01"
    barcode01.mkdir(parents=True)
    # Split across a plain and a gzipped shard: both must be read.
    (barcode01 / "reads_1.fastq").write_text(_fastq(integrant[: len(integrant) // 2]))
    with gzip.open(barcode01 / "reads_2.fastq.gz", "wt") as handle:
        handle.write(_fastq(integrant[len(integrant) // 2 :]))

    # Barcode 2: the input library, 5' target + window + 3' target, at twice
    # the depth, so the two streams cannot be confused with each other.
    library = []
    for variant, n in PLANTED.items():
        library += [five_fixed + variant + three] * (n * 2)
    barcode02 = root / "raw_data" / "barcode02"
    barcode02.mkdir(parents=True)
    (barcode02 / "reads.fastq").write_text(_fastq(library))

    result = subprocess.run(
        [sys.executable, "-m", "process_fastq", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:  # pragma: no cover - surfaced only on failure
        pytest.fail(f"process_fastq failed:\n{result.stderr[-3000:]}")

    counts = root / "results" / "counts"
    return {
        "root": root,
        "counts_dir": counts,
        "integrant": pl.read_csv(counts / "01_counts.csv"),
        "library": pl.read_csv(counts / "02_lib_counts.csv"),
    }


def _as_dict(frame: pl.DataFrame, column: str = "counts") -> dict[str, int]:
    return dict(zip(frame["sequence"].to_list(), frame[column].to_list(), strict=True))


class TestReadsToCounts:
    def test_integrant_counts_are_the_planted_multiplicities(self, processed_run):
        observed = _as_dict(processed_run["integrant"])
        # ACGTACGT gains one read: the flank-flawed read is a valid Q0 call.
        expected = dict(PLANTED)
        expected["ACGTACGT"] += 1
        assert observed == expected

    def test_library_counts_are_the_planted_multiplicities(self, processed_run):
        observed = _as_dict(processed_run["library"])
        assert observed == {k: v * 2 for k, v in PLANTED.items()}

    def test_a_read_that_misses_the_intron_junction_is_not_counted(
        self, processed_run
    ):
        # The truncated read carries AAAACCCC, which nothing else does.
        assert "AAAACCCC" not in _as_dict(processed_run["integrant"])

    def test_the_flank_gate_is_stricter_than_the_q0_count(self, processed_run):
        frame = processed_run["integrant"]
        q0 = _as_dict(frame, "counts")
        gated = _as_dict(frame, "counts_flank_matched")
        # Same reads, two definitions: the gate rejects the flawed flank only.
        assert q0["ACGTACGT"] == gated["ACGTACGT"] + 1
        for variant in ("TTTTCCCC", "GGGGAAAA"):
            assert q0[variant] == gated[variant]

    def test_both_shards_of_the_barcode_were_read(self, processed_run):
        # The planted total spans the plain and the gzipped file; recovering it
        # proves both were merged rather than one silently skipped.
        total = sum(_as_dict(processed_run["integrant"]).values())
        assert total == sum(PLANTED.values()) + 1

    def test_integrant_reads_do_not_register_as_library_reads(self, processed_run):
        # Barcode 1's reads carry the intron, so they cannot align across the
        # window of the library query. An empty file here is the correct answer.
        lib = processed_run["counts_dir"] / "01_lib_counts.csv"
        frame = pl.read_csv(lib) if lib.stat().st_size else pl.DataFrame()
        assert frame.height == 0


class TestCountsToMotif:
    """The analysis half, starting from the counts the pipeline just wrote."""

    def test_the_selected_window_is_recovered_as_a_motif(self, processed_run):
        from geneweaver.experiment import Experiment, plot_motif_logo

        selected = Experiment(
            name="end-to-end",
            counts=processed_run["integrant"].rename({"counts": "count"}).select(
                "sequence", "count"
            ),
            background_counts=processed_run["library"]
            .rename({"counts": "count"})
            .select("sequence", "count"),
            stats_model="poisson-site-dependent",
        )
        significant = selected.get_significant_counts(p_value_threshold=0.5)
        assert significant.height > 0
        assert set(significant["sequence"]) <= set(PLANTED)

        # The logo is drawn from the same frame the significance call produced.
        import matplotlib

        matplotlib.use("Agg")
        axis = plot_motif_logo(significant)
        assert axis is not None
