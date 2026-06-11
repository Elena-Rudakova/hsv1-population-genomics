"""
align_and_consensus.py
======================
Performs multiple sequence alignment of HSV-1 genomes and generates
per-sample consensus sequences.

REAL WORKFLOW (when MAFFT is installed)
-----------------------------------------
With real FASTA files and MAFFT installed:

  mafft --auto --thread 8 data/raw/genomes.fasta > data/processed/aligned.fasta

MAFFT is the standard aligner for viral whole genomes. The --auto flag
selects the algorithm based on input size:
  - <200 sequences: L-INS-i (most accurate)
  - 200–5000 sequences: FFT-NS-2 (fast)

For HSV-1 (~152 kb genomes), expect ~10-30 min per 50 genomes on a laptop.
On an HPC cluster with 8 cores, this drops to ~3-5 min.

After alignment, Snippy is used for variant calling against the reference:
  snippy --ref NC_001806.fasta --R1 sample_R1.fastq --R2 sample_R2.fastq
         --outdir snippy_output/sample1/

This script simulates these outputs so the full downstream analysis
(diversity metrics, phylogenetics, ML) can run without the tools installed.

WHAT IS A MULTIPLE SEQUENCE ALIGNMENT?
---------------------------------------
We take N genome sequences of roughly equal length (~152 kb) and arrange
them so that homologous positions are in the same column.

Input:
  Genome A:  ATCG--GATC...
  Genome B:  ATCGAAGATC...  ← insertion relative to A
  Genome C:  ATCG--GATC...

After alignment:
  Column 5 has a gap in A and C, filled by "AA" in B.

Columns with no gaps and no variation = conserved (no information for phylogenetics)
Columns with variation = SNP positions (informative)

CONSENSUS GENERATION
--------------------
A consensus sequence represents the "average" genome at each position.
We call the majority allele at each position across all samples.
This is useful as a reference for further analyses and for the SNP matrix.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def simulate_alignment_from_snp_matrix(snp_df: pd.DataFrame,
                                        snp_positions: np.ndarray,
                                        genome_length: int = 152_222) -> pd.DataFrame:
    """
    Reconstruct a simplified alignment-derived summary from the SNP matrix.

    In real analysis this function is replaced by parsing the MAFFT .fasta output.
    Here we create the same data structure (sample × position binary matrix)
    that downstream tools expect.

    Returns: DataFrame with per-sample SNP calls at informative positions.
    """
    return snp_df.copy()


def compute_consensus(snp_df: pd.DataFrame) -> pd.Series:
    """
    Compute the population consensus (majority allele at each SNP site).

    At each position, the consensus allele is whichever appears in >50% of samples.
    Positions where the alternative allele is at exactly 50% are treated as reference.

    Returns: Series of consensus alleles (0=ref, 1=alt) at each SNP position.
    """
    return (snp_df.mean(axis=0) > 0.5).astype(int)


def compute_allele_frequencies(snp_df: pd.DataFrame,
                                metadata: pd.DataFrame) -> pd.DataFrame:
    """
    Compute alternative allele frequency at each SNP position, overall and per phenotype.

    This is the foundation for:
    - FST calculation (population differentiation)
    - Tajima's D (selection test)
    - Plotting allele frequency spectra
    """
    freqs = {"overall": snp_df.mean(axis=0)}

    for phenotype in metadata["phenotype"].unique():
        samples = metadata.loc[metadata["phenotype"] == phenotype, "sample_id"].values
        shared = [s for s in samples if s in snp_df.index]
        if shared:
            freqs[phenotype] = snp_df.loc[shared].mean(axis=0)

    return pd.DataFrame(freqs)


def plot_snp_density(snp_positions: np.ndarray, genome_length: int,
                     save_path: Path, window_size: int = 5000):
    """
    Plot SNP density along the genome in sliding windows.

    This reveals which genomic regions are most variable — expected to show
    peaks at glycoprotein genes and immune evasion genes.
    Flat conserved regions = core replication machinery (UL5, UL30).
    """
    bins = np.arange(0, genome_length + window_size, window_size)
    counts, edges = np.histogram(snp_positions, bins=bins)
    midpoints = (edges[:-1] + edges[1:]) / 2

    # Annotate key HSV-1 genes
    gene_annotations = {
        "UL30\n(DNA pol)": 62_000,
        "gB\n(UL27)": 58_000,
        "gC\n(UL44)": 88_000,
        "ICP47\n(US12)": 125_000,
        "gE\n(US8)": 113_000,
        "ICP0": 6_000,
    }

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.fill_between(midpoints / 1000, counts, alpha=0.5, color="#1F6B75")
    ax.plot(midpoints / 1000, counts, color="#1F6B75", linewidth=1)

    for gene, pos in gene_annotations.items():
        ax.axvline(pos / 1000, color="#E91E63", linewidth=0.8, alpha=0.6, linestyle="--")
        ax.text(pos / 1000, counts.max() * 0.9, gene,
                fontsize=7, ha="center", color="#E91E63", va="top")

    ax.set_xlabel("Genomic position (kb)")
    ax.set_ylabel(f"SNPs per {window_size//1000} kb window")
    ax.set_title("SNP Density Along the HSV-1 Genome", fontsize=12, fontweight="bold")
    ax.set_xlim(0, genome_length / 1000)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_allele_frequency_spectrum(snp_df: pd.DataFrame, save_path: Path):
    """
    Allele Frequency Spectrum (AFS) / Site Frequency Spectrum (SFS).

    The AFS shows how many SNP sites have each alternative allele frequency.
    Under neutral evolution, most variants are rare (low frequency) — this
    produces an L-shaped distribution. Deviation from this shape informs
    selection analysis (Tajima's D).

    Many rare variants (excess low-frequency SNPs) → negative Tajima's D → purifying selection
    Many intermediate-frequency variants → positive Tajima's D → balancing selection
    """
    freqs = snp_df.mean(axis=0).values
    freqs = freqs[(freqs > 0) & (freqs < 1)]  # exclude fixed sites

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(freqs, bins=25, color="#1F6B75", alpha=0.8, edgecolor="white")
    ax.set_xlabel("Alternative allele frequency")
    ax.set_ylabel("Number of SNP sites")
    ax.set_title("Allele Frequency Spectrum", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    print("Loading SNP matrix...")
    snp_df = pd.read_csv("data/raw/snp_matrix.csv", index_col=0)
    metadata = pd.read_csv("data/raw/metadata.csv")
    snp_positions = np.load("data/raw/snp_positions.npy")

    print(f"  {snp_df.shape[0]} genomes × {snp_df.shape[1]:,} SNP sites")

    print("\nComputing consensus sequence...")
    consensus = compute_consensus(snp_df)
    consensus_df = pd.DataFrame({"position": snp_positions,
                                  "consensus_allele": consensus.values})
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    consensus_df.to_csv("data/processed/consensus.csv", index=False)
    print(f"  Consensus allele: {(consensus==0).sum():,} ref, {(consensus==1).sum():,} alt")

    print("\nComputing allele frequencies...")
    af = compute_allele_frequencies(snp_df, metadata)
    af.to_csv("data/processed/allele_frequencies.csv")
    print(f"  Overall mean MAF: {af['overall'].clip(0,0.5).mean():.3f}")

    Path("results/figures").mkdir(parents=True, exist_ok=True)

    print("\nPlotting...")
    plot_snp_density(snp_positions, 152_222,
                     Path("results/figures/snp_density.png"))
    plot_allele_frequency_spectrum(snp_df,
                                   Path("results/figures/allele_freq_spectrum.png"))

    print("\nDone! Now run: python src/diversity_metrics.py")


if __name__ == "__main__":
    main()
