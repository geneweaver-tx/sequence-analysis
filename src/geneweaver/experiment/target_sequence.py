import warnings


def target_coordinate(index: int, five_prime_length: int) -> int:
    """Convert a concatenated-template index to a biological target coordinate.

    ``index`` is zero-based in ``5_target_sequence + 3_target_sequence``.  The
    final 5-prime base is -1, the first 3-prime base is +1, and zero is absent.
    """
    if index < 0:
        raise ValueError("target index must be nonnegative")
    if five_prime_length <= 0:
        raise ValueError("5-prime target length must be positive")
    if index < five_prime_length:
        return index - five_prime_length
    return index - five_prime_length + 1


class TargetSequence:
    """Represents a target sequence with homing region information."""

    def __init__(self, name: str, seq: str, splice_site: int | None = None):
        """
        Initialize a TargetSequence object.

        Parameters
        ----------
        name : str
            Name or identifier for the target sequence.
        seq : str
            The nucleotide sequence, with the randomized target window written
            as a run of 'N'.
        splice_site : int | None, optional
            Length of the 5-prime target field, which is where the -1/+1
            boundary falls. Required for any biological coordinate; omitting it
            falls back to the legacy midpoint, which warns and refuses to
            produce coordinates.

        Notes
        -----
        ``query_length`` is derived from the N-run rather than supplied.
        """
        self.name = name
        self.seq = seq
        self.query_length = seq.count("N")
        self.length = len(seq)
        self.splice_site_is_explicit = splice_site is not None
        self.splice_site = splice_site
        if splice_site is None:
            self.splice_site = (self.length // 2) - 1
            warnings.warn(
                f"No splice site provided for {self.name}; the legacy midpoint "
                "fallback cannot be used for biological coordinates",
                stacklevel=2,
            )
        elif splice_site <= 0 or splice_site >= self.length:
            raise ValueError(
                "splice site must separate nonempty 5-prime and 3-prime fields"
            )
        self.start_index, self.end_index = self._check_homing_seq()

    def _require_explicit_splice_site(self) -> int:
        """Return the barcode-derived boundary or reject coordinate inference."""
        if not self.splice_site_is_explicit or self.splice_site is None:
            raise ValueError(
                "biological target coordinates require the explicit barcode-key "
                "5-prime field length"
            )
        return self.splice_site

    def probe_region(self) -> tuple[int, int]:
        """
        Get the probe region for the target sequence.
        """
        splice_site = self._require_explicit_splice_site()
        return self.start_index - splice_site, self.end_index - splice_site

    def probe_coordinates(self) -> tuple[int, ...]:
        """Return biological coordinates for every randomized target base."""
        splice_site = self._require_explicit_splice_site()
        return tuple(
            target_coordinate(index, splice_site)
            for index in range(self.start_index, self.end_index)
        )

    @property
    def probe_side(self) -> str:
        """Return whether the randomized tract is wholly 5-prime or 3-prime."""
        splice_site = self._require_explicit_splice_site()
        if self.end_index <= splice_site:
            return "5prime"
        if self.start_index >= splice_site:
            return "3prime"
        raise ValueError("randomized target tract crosses the -1/+1 boundary")

    def _check_homing_seq(self) -> tuple[int, int]:
        """
        Check and locate the homing region (stretch of 'N's) in the sequence.

        Returns
        -------
        tuple of int
            Start and end indices of the homing region in the sequence.

        Raises
        ------
        ValueError
            If the number of homing regions or their length does not match expectations.
        """
        import re

        matches = list(re.finditer(r"N+", self.seq))
        if len(matches) != 1:
            raise ValueError(
                f"Expected 1 match for {self.name}, got {len(matches)} for {self.seq}"
            )
        match = matches[0]
        masked_length = len(match.group())
        if masked_length != self.query_length:
            raise ValueError(
                f"Expected sequence length {self.query_length} does not match homing sequence length {masked_length}"
            )
        return match.start(), match.end()

    def __repr__(self) -> str:
        """
        Return a string representation of the TargetSequence object.

        Returns
        -------
        str
            String describing the TargetSequence.
        """
        return f"TargetSequence(name={self.name}, query_length={self.query_length}, seq={self.seq}))"
