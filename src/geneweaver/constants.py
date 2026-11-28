# Centralized constants for geneweaver


# Standard DNA nucleotides
nucleotides = ("A", "C", "G", "T")
purines = ("A", "G")
pyrimidines = ("C", "T")

# 3-letter to 1-letter amino acid mapping for standard residues
standard_aa_3_to_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


# Define nucleotide residue names
standard_rna_residues = {"A": "A", "U": "U", "G": "G", "C": "C"}  # RNA nucleotides
standard_dna_residues = {"DA": "A", "DT": "T", "DG": "G", "DC": "C"}  # DNA nucleotides

# Mapping from nucleotide to integer
nucleotide_to_int = {n: i for i, n in enumerate(nucleotides)}

# Reverse mapping from integer to nucleotide
int_to_nucleotide = nucleotides

# Nucleotide to complement
nucleotide_to_complement = {
    "A": "T",
    "C": "G",
    "G": "C",
    "T": "A",
    "N": "N",
}

# Pre-compute powers of 4 for kmer_to_int optimization
powers_of_4 = [4**i for i in range(64)]  # Supports up to 64-mers

# Scientific constants - these should not be changed without good reason
# For user-configurable settings, see geneweaver.config

# Default p-value cutoff for statistical significance
DEFAULT_P_VALUE_THRESHOLD = 1e-6

# Default number of pseudocounts for score matrices
PSEUDO_COUNTS = 1

# ~1.2% of counts for the control (Bac4) are from the top hit.
# Multiplying by this constant gives a value of 1 for the top hit value for 6-mers
UNITY_CORRECTION = 85

# This re-scales normalized counts so that they match those of a typical Bac4
# experiment.
COUNT_MULTIPLIER = 200_000
