"""
diversity_metrics.py
====================
Computes population genetics statistics for HSV-1 genomic diversity analysis.

METRICS COVERED
---------------
1. Nucleotide diversity (π)        — average pairwise differences
2. Tajima's D                      — test for selection vs drift
3. FST                             — population differentiation between phenotypes
4. Sliding window analysis         — variation across the genome
5. Pairwise distance matrix        — foundation for phylogenetics

NUCLEOTIDE DIVERSITY (π)
------------------------
π (pi) is the average number of nucleotide differences per site between
two randomly chosen sequences from a population.

  π = (2 / n(n-1)) × Σ_pairs d(i,j) / L

where d(i,j) = number of differences between genomes i and j, L = genome length.

For HSV-1:
  - Within-clade diversity: π ≈ 0.0005–0.002 (very low, conserved virus)
  - Between-clade diversity: π ≈ 0.005–0.015
  - Compare to HIV-1: π ≈ 0.01–0.1 (much faster evolution)
  - Compare to humans: π ≈ 0.001 (similar to within-clade HSV-1)

TAJIMA'S D
----------
Tajima's D compares two estimators of θ (= 4Nμ, the population mutation rate):
  - θ_π: estimated from nucleotide diversity (π)
  - θ_W: Watterson's estimator from the number of segregating sites (S)

  D = (π - θ_W) / sqrt(Var(π - θ_W))

Under neutral evolution: D ≈ 0
D < 0: excess rare variants → purifying selection or recent bottleneck
D > 0: excess intermediate-frequency variants → balancing selection or population expansion

For HSV-1, negative D values in conserved genes (UL5, UL30) suggest
purifying selection maintaining essential replication functions.

FST (FIXATION INDEX)
---------------------
FST measures how much genetic variation is explained by differences BETWEEN
populations (phenotype groups) vs WITHIN populations.

  FST = (HT - HS) / HT

where HT = total heterozygosity, HS = average within-group heterozygosity.

FST = 0: populations are genetically identical (no differentiation)
FST = 1: populations are completely separated (no shared variation)

High FST between encephalitis and labialis strains at specific loci would
suggest those positions are under phenotype-specific selection.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from pathlib import Path
from scipy.spatial.distance import pdist, squareform


# ── Nucleotide diversity ─────────────────────────────────────────────────────

def pairwise_distances(snp_df: pd.DataFrame) -> np.ndarray:
    """
    Compute pairwise Hamming distances between genomes.
    Hamming distance = number of positions where two sequences differ.
    """
    return squareform(pdist(snp_df.values, metric="hamming"))


def nucleotide_diversity(snp_df: pd.DataFrame, genome_length: int = 152_222) -> float:
    """
    Compute π — average pairwise nucleotide differences per site.

    We divide by genome_length (not just SNP sites) to get the per-site rate.
    """
    n = len(snp_df)
    dist_mat = pairwise_distances(snp_df)
    # Sum upper triangle (avoid double-counting pairs)
    upper = dist_mat[np.triu_indices(n, k=1)]
    mean_hamming = upper.mean()
    # Hamming distance is fraction of differing sites; multiply by n_snps/genome_length
    n_snps = snp_df.shape[1]
    pi = mean_hamming * (n_snps / genome_length)
    return pi


def watterson_theta(snp_df: pd.DataFrame, genome_length: int = 152_222) -> float:
    """
    Watterson's θ — based on the number of segregating (variable) sites S.

    θ_W = S / (a_n × L)
    where a_n = Σ(1/i) for i=1..n-1 (harmonic number), L = sequence length
    """
    n = len(snp_df)
    S = (snp_df.var(axis=0) > 0).sum()   # number of segregating sites
    a_n = sum(1/i for i in range(1, n))
    return S / (a_n * genome_length)


def tajimas_d(snp_df: pd.DataFrame, genome_length: int = 152_222) -> float:
    """
    Tajima's D statistic.
    Simplified version: sign and magnitude are meaningful;
    full variance calculation omitted for clarity.
    Returns D ≈ (π - θ_W) / normalisation
    """
    pi_val = nucleotide_diversity(snp_df, genome_length)
    theta_w = watterson_theta(snp_df, genome_length)

    n = len(snp_df)
    S = (snp_df.var(axis=0) > 0).sum()
    a1 = sum(1/i for i in range(1, n))
    a2 = sum(1/(i**2) for i in range(1, n))

    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n**2 + n + 3) / (9 * n * (n - 1))
    c1 = b1 - 1/a1
    c2 = b2 - (n + 2)/(a1 * n) + a2/a1**2

    e1 = c1 / a1
    e2 = c2 / (a1**2 + a2)

    if S == 0:
        return 0.0
    variance = e1 * S + e2 * S * (S - 1)
    if variance <= 0:
        return 0.0
    return (pi_val - theta_w) / np.sqrt(variance)


def sliding_window_diversity(snp_df: pd.DataFrame, snp_positions: np.ndarray,
                              genome_length: int = 152_222,
                              window: int = 10_000, step: int = 2_000) -> pd.DataFrame:
    """
    Compute nucleotide diversity (π) in sliding windows across the genome.

    This reveals which genomic regions are most variable — important for
    identifying candidate loci under selection.

    Parameters
    ----------
    window : window size in bp (default 10 kb)
    step   : step size in bp (default 2 kb)
    """
    records = []
    for start in range(0, genome_length - window, step):
        end = start + window
        mask = (snp_positions >= start) & (snp_positions < end)
        sites_in_window = snp_df.iloc[:, mask]

        if sites_in_window.shape[1] < 2:
            records.append({"window_start": start, "window_mid": start + window//2,
                             "pi": 0.0, "n_snps": 0})
            continue

        n = len(sites_in_window)
        dist = pairwise_distances(sites_in_window)
        upper = dist[np.triu_indices(n, k=1)]
        pi_w = upper.mean() * sites_in_window.shape[1] / window

        records.append({
            "window_start": start,
            "window_mid":   start + window//2,
            "pi":           pi_w,
            "n_snps":       sites_in_window.shape[1]
        })

    return pd.DataFrame(records)


# ── FST ──────────────────────────────────────────────────────────────────────

def compute_fst_per_site(snp_df: pd.DataFrame, metadata: pd.DataFrame,
                          group1: str, group2: str) -> np.ndarray:
    """
    Compute per-site FST between two phenotype groups.

    FST = 1 - (H_within / H_total)
    where H = 2p(1-p) is expected heterozygosity, p = allele frequency.
    """
    g1 = metadata.loc[metadata["phenotype"] == group1, "sample_id"].values
    g2 = metadata.loc[metadata["phenotype"] == group2, "sample_id"].values
    g1 = [s for s in g1 if s in snp_df.index]
    g2 = [s for s in g2 if s in snp_df.index]

    p1 = snp_df.loc[g1].mean(axis=0).values
    p2 = snp_df.loc[g2].mean(axis=0).values
    n1, n2 = len(g1), len(g2)

    p_total = (n1 * p1 + n2 * p2) / (n1 + n2)

    H_total  = 2 * p_total * (1 - p_total)
    H_within = (n1 * 2*p1*(1-p1) + n2 * 2*p2*(1-p2)) / (n1 + n2)

    with np.errstate(divide="ignore", invalid="ignore"):
        fst = np.where(H_total > 0, 1 - H_within / H_total, 0.0)

    return np.clip(fst, 0, 1)


def compute_fst_matrix(snp_df: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise mean FST between all phenotype groups."""
    phenotypes = sorted(metadata["phenotype"].unique())
    fst_mat = pd.DataFrame(np.zeros((len(phenotypes), len(phenotypes))),
                            index=phenotypes, columns=phenotypes)

    for i, p1 in enumerate(phenotypes):
        for j, p2 in enumerate(phenotypes):
            if i < j:
                fst_vals = compute_fst_per_site(snp_df, metadata, p1, p2)
                mean_fst = fst_vals.mean()
                fst_mat.loc[p1, p2] = mean_fst
                fst_mat.loc[p2, p1] = mean_fst

    return fst_mat


# ── Plotting ─────────────────────────────────────────────────────────────────

PHENO_COLORS = {
    "encephalitis": "#E91E63",
    "labialis":     "#2196F3",
    "ocular":       "#FF9800",
    "lab_strain":   "#9E9E9E",
}


def plot_diversity_window(window_df: pd.DataFrame, save_path: Path):
    """Sliding window π plot."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    ax1.fill_between(window_df["window_mid"]/1000, window_df["pi"],
                     alpha=0.5, color="#1F6B75")
    ax1.plot(window_df["window_mid"]/1000, window_df["pi"],
             color="#1F6B75", linewidth=1)
    ax1.set_ylabel("Nucleotide diversity (π)")
    ax1.set_title("HSV-1 Population Diversity — Sliding Window (10 kb)",
                  fontsize=12, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.fill_between(window_df["window_mid"]/1000, window_df["n_snps"],
                     alpha=0.5, color="#FF9800")
    ax2.plot(window_df["window_mid"]/1000, window_df["n_snps"],
             color="#FF9800", linewidth=1)
    ax2.set_xlabel("Genomic position (kb)")
    ax2.set_ylabel("SNPs per window")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_fst_heatmap(fst_matrix: pd.DataFrame, save_path: Path):
    """FST heatmap between phenotype groups."""
    fig, ax = plt.subplots(figsize=(6, 5))
    mask = np.eye(len(fst_matrix), dtype=bool)
    sns.heatmap(fst_matrix.astype(float), annot=True, fmt=".3f",
                cmap="YlOrRd", vmin=0, vmax=0.3,
                mask=mask, ax=ax, square=True,
                cbar_kws={"label": "Mean FST"})
    ax.set_title("Pairwise FST Between Clinical Groups", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_pairwise_distance_heatmap(snp_df: pd.DataFrame, metadata: pd.DataFrame,
                                    save_path: Path):
    """Pairwise Hamming distance heatmap, samples ordered by phenotype."""
    order = metadata.sort_values("phenotype")["sample_id"].values
    order = [s for s in order if s in snp_df.index]
    dist = pairwise_distances(snp_df.loc[order])

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(dist, cmap="viridis_r", aspect="auto")
    plt.colorbar(im, ax=ax, label="Hamming distance (fraction of SNPs)")

    # Add phenotype colour bar on side
    pheno_order = metadata.set_index("sample_id").loc[order, "phenotype"]
    for i, ph in enumerate(pheno_order):
        ax.add_patch(plt.Rectangle((-1.5, i-0.5), 0.8, 1,
                                    color=PHENO_COLORS.get(ph, "gray"),
                                    clip_on=False))

    ax.set_title("Pairwise Genomic Distance Matrix (ordered by phenotype)",
                 fontsize=11, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=6)

    from matplotlib.patches import Patch
    legend = [Patch(color=c, label=l) for l, c in PHENO_COLORS.items()]
    ax.legend(handles=legend, loc="upper right", bbox_to_anchor=(1.2, 1),
              frameon=False, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    print("Loading data...")
    snp_df  = pd.read_csv("data/raw/snp_matrix.csv", index_col=0)
    meta    = pd.read_csv("data/raw/metadata.csv")
    snp_pos = np.load("data/raw/snp_positions.npy")

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)

    print("\n=== Population-wide diversity metrics ===")
    pi   = nucleotide_diversity(snp_df)
    theta = watterson_theta(snp_df)
    D    = tajimas_d(snp_df)
    print(f"  Nucleotide diversity (π)  : {pi:.6f}")
    print(f"  Watterson's θ             : {theta:.6f}")
    print(f"  Tajima's D                : {D:.3f}")
    if D < -1:
        print(f"  Interpretation: D < -1 suggests purifying selection or recent expansion")
    elif D > 1:
        print(f"  Interpretation: D > 1 suggests balancing selection")
    else:
        print(f"  Interpretation: D ≈ 0 consistent with neutral evolution")

    print("\n=== Per-phenotype diversity ===")
    per_pheno = []
    for ph in meta["phenotype"].unique():
        samples = meta.loc[meta["phenotype"]==ph, "sample_id"].values
        samples = [s for s in samples if s in snp_df.index]
        ph_df = snp_df.loc[samples]
        pi_ph = nucleotide_diversity(ph_df)
        D_ph  = tajimas_d(ph_df)
        per_pheno.append({"phenotype": ph, "n": len(samples),
                          "pi": pi_ph, "tajimas_d": D_ph})
        print(f"  {ph:15s}: π={pi_ph:.6f}, D={D_ph:.3f}")

    per_pheno_df = pd.DataFrame(per_pheno)
    per_pheno_df.to_csv("data/processed/per_phenotype_diversity.csv", index=False)

    print("\n=== Sliding window diversity ===")
    window_df = sliding_window_diversity(snp_df, snp_pos)
    window_df.to_csv("data/processed/sliding_window_diversity.csv", index=False)
    print(f"  Computed {len(window_df)} windows")
    print(f"  Peak π at position: {window_df.loc[window_df['pi'].idxmax(),'window_mid']/1000:.0f} kb")

    print("\n=== FST between phenotype groups ===")
    fst_mat = compute_fst_matrix(snp_df, meta)
    fst_mat.to_csv("data/processed/fst_matrix.csv")
    print(fst_mat.round(3).to_string())

    print("\nPlotting...")
    plot_diversity_window(window_df, Path("results/figures/diversity_sliding_window.png"))
    plot_fst_heatmap(fst_mat, Path("results/figures/fst_heatmap.png"))
    plot_pairwise_distance_heatmap(snp_df, meta,
                                    Path("results/figures/pairwise_distance_heatmap.png"))

    # Save summary
    summary = {
        "n_genomes": len(snp_df),
        "n_snps": snp_df.shape[1],
        "pi_overall": pi,
        "watterson_theta": theta,
        "tajimas_d": D,
    }
    pd.Series(summary).to_csv("data/processed/diversity_summary.csv", header=False)
    print(f"\nDone! Now run: python src/phylogenetics.py")


if __name__ == "__main__":
    main()
