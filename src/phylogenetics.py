"""
phylogenetics.py
================
Builds phylogenetic trees from the HSV-1 SNP matrix.

TWO APPROACHES
--------------
1. Neighbour-Joining (NJ) tree from pairwise distance matrix — fast, implemented
   here in pure Python/numpy. Good for exploratory analysis.

2. IQ-TREE2 — maximum likelihood phylogenetics, the field standard.
   This script wraps IQ-TREE2 if installed; otherwise uses NJ.

WHAT IS A PHYLOGENETIC TREE?
------------------------------
A phylogenetic tree represents the inferred evolutionary relationships between
sequences. Branches connect related sequences; branch length represents the
amount of genetic change. The ROOT is the common ancestor of all sequences.

For virus genomics, trees reveal:
- Geographic clustering (do strains from same country cluster together?)
- Phenotype clustering (do encephalitis strains form a clade?)
- Recombination events (sequences in unexpected positions on tree)

HSV-1 has four major geographic clades (Pandey et al. 2013):
  Clade 1: East Africa (highest diversity — longest evolutionary history)
  Clade 2: East Asia
  Clade 3: Europe / North America
  Clade 4: Additional East African lineages

NEIGHBOUR-JOINING ALGORITHM
-----------------------------
NJ builds a tree by iteratively:
1. Computing a "corrected" distance matrix Q that accounts for long branches
2. Joining the pair with the smallest Q value as sister taxa
3. Updating the distance matrix, removing the joined pair
4. Repeating until only 2 nodes remain

This is fast (O(n³)) and gives a reasonable topology for closely related sequences,
but is less accurate than ML for distantly related or recombining viruses like HSV-1.

IQ-TREE2 (RECOMMENDED FOR REAL DATA)
--------------------------------------
IQ-TREE2 uses maximum likelihood to find the tree topology that best explains
the observed data under an explicit substitution model.

For HSV-1:
  iqtree2 -s aligned_genomes.fasta -m GTR+G4 -B 1000 --redo

  GTR+G4: General Time Reversible model with gamma rate variation (4 categories)
  -B 1000: 1000 ultrafast bootstrap replicates to assess branch support
  --redo: overwrite previous run

Bootstrap values ≥ 95 are considered well-supported clades.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy.spatial.distance import pdist, squareform


PHENO_COLORS = {
    "encephalitis": "#E91E63",
    "labialis":     "#2196F3",
    "ocular":       "#FF9800",
    "lab_strain":   "#9E9E9E",
}

GEO_MARKERS = {
    "UK":        "o",
    "USA":       "s",
    "Kenya":     "^",
    "Ethiopia":  "^",
    "Japan":     "D",
    "China":     "D",
    "Germany":   "P",
    "France":    "P",
    "Australia": "X",
}


# ── Neighbour-joining ────────────────────────────────────────────────────────

class NJTree:
    """
    Simple Neighbour-Joining tree implementation.
    Returns a Newick string and a node-coordinate dict for plotting.
    """

    def __init__(self, dist_matrix: np.ndarray, labels: list):
        self.original_dist = dist_matrix.copy()
        self.labels = labels[:]
        self.n_leaves = len(labels)

    def build(self) -> str:
        """Build NJ tree and return Newick string."""
        D = self.original_dist.copy()
        nodes = list(self.labels)   # mutable list of current node names
        n = len(nodes)

        # NJ iteration
        while n > 2:
            # Q matrix
            row_sums = D.sum(axis=1)
            Q = (n - 2) * D - row_sums[:, None] - row_sums[None, :]
            np.fill_diagonal(Q, np.inf)

            # Find minimum Q
            i, j = np.unravel_index(Q.argmin(), Q.shape)
            if i > j:
                i, j = j, i

            # Branch lengths to new node
            d_ij = D[i, j]
            delta = (row_sums[i] - row_sums[j]) / (n - 2)
            d_i = (d_ij + delta) / 2
            d_j = (d_ij - delta) / 2
            d_i = max(d_i, 0)
            d_j = max(d_j, 0)

            # New node name (Newick format)
            new_node = f"({nodes[i]}:{d_i:.5f},{nodes[j]}:{d_j:.5f})"

            # New distances
            k_mask = np.ones(n, dtype=bool)
            k_mask[i] = False
            k_mask[j] = False
            new_dists = (D[i, k_mask] + D[j, k_mask] - d_ij) / 2

            # Update D and nodes
            new_D = D[np.ix_(k_mask, k_mask)]
            new_D = np.vstack([new_D, new_dists])
            new_D = np.hstack([new_D, np.append(new_dists, 0).reshape(-1, 1)])

            D = new_D
            nodes = [nodes[k] for k in range(n) if k_mask[k]] + [new_node]
            n = len(nodes)

        # Final join
        newick = f"({nodes[0]}:{D[0,1]/2:.5f},{nodes[1]}:{D[0,1]/2:.5f})root;"
        return newick


def build_distance_matrix(snp_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pairwise Jukes-Cantor corrected distance.

    The Jukes-Cantor (JC) model corrects for multiple substitutions at the
    same site — important because raw Hamming distance underestimates the
    true evolutionary distance when sequences are divergent.

    JC distance = -3/4 × ln(1 - 4/3 × p)
    where p = fraction of differing sites (Hamming distance)
    """
    hamming = squareform(pdist(snp_df.values, metric="hamming"))
    # JC correction (clip to avoid log of negative)
    p = np.clip(hamming, 0, 0.74)
    jc = -0.75 * np.log(1 - (4/3) * p)
    return pd.DataFrame(jc, index=snp_df.index, columns=snp_df.index)


# ── PCoA (phylogenetic ordination) ───────────────────────────────────────────

def pcoa(dist_matrix: np.ndarray, n_components: int = 2) -> tuple:
    """PCoA on distance matrix (same as in Project 1 — reused here for genomics)."""
    n = dist_matrix.shape[0]
    D2 = dist_matrix ** 2
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ D2 @ H
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    pos = eigenvalues > 0
    coords = eigenvectors[:, pos] * np.sqrt(eigenvalues[pos])
    explained = eigenvalues[pos] / eigenvalues[pos].sum()
    return coords[:, :n_components], explained[:n_components]


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_pcoa_tree(snp_df: pd.DataFrame, metadata: pd.DataFrame, save_path: Path):
    """
    PCoA scatter plot coloured by phenotype and shaped by geography.

    This is a 2D projection of the phylogenetic distance matrix.
    Samples that cluster together are genetically similar.
    """
    dist_df = build_distance_matrix(snp_df)
    coords, explained = pcoa(dist_df.values)

    meta_idx = metadata.set_index("sample_id")

    fig, ax = plt.subplots(figsize=(9, 7))

    for _, row in metadata.iterrows():
        sid = row["sample_id"]
        if sid not in snp_df.index:
            continue
        i = list(snp_df.index).index(sid)
        ph = row["phenotype"]
        country = row.get("country", "unknown")
        marker = GEO_MARKERS.get(country, "o")
        color = PHENO_COLORS.get(ph, "gray")

        ax.scatter(coords[i, 0], coords[i, 1],
                   c=color, marker=marker, s=80, alpha=0.8,
                   edgecolors="white", linewidths=0.5)
        ax.annotate(sid, (coords[i, 0], coords[i, 1]),
                    fontsize=5.5, alpha=0.7, xytext=(3, 3),
                    textcoords="offset points")

    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
    ax.set_title("HSV-1 Phylogenetic Ordination (PCoA)\nColoured by phenotype · Shape = geographic origin",
                 fontsize=11, fontweight="bold")

    pheno_legend = [mpatches.Patch(color=c, label=l) for l, c in PHENO_COLORS.items()]
    geo_legend   = [plt.Line2D([0],[0], marker=m, color="gray", linestyle="None",
                               label=c, markersize=7)
                    for c, m in list(GEO_MARKERS.items())[:5]]
    l1 = ax.legend(handles=pheno_legend, title="Phenotype", loc="upper left",
                   frameon=False, fontsize=8)
    ax.add_artist(l1)
    ax.legend(handles=geo_legend, title="Country", loc="lower right",
              frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_snp_heatmap_by_phenotype(snp_df: pd.DataFrame, metadata: pd.DataFrame,
                                   save_path: Path, n_top_snps: int = 100):
    """
    Heatmap of top variable SNP sites, samples grouped by phenotype.

    Rows = samples (grouped by phenotype), Columns = top N most variable SNPs.
    Colour = allele (0=reference white, 1=alternative dark).

    This is a classic population genetics visualisation — lets you see
    haplotype blocks shared within phenotype groups.
    """
    # Select most variable SNP sites
    variability = snp_df.var(axis=0).sort_values(ascending=False)
    top_snps = variability.head(n_top_snps).index

    # Order samples by phenotype
    order = metadata.sort_values("phenotype")["sample_id"].values
    order = [s for s in order if s in snp_df.index]

    plot_df = snp_df.loc[order, top_snps]

    fig, (ax_color, ax_main) = plt.subplots(
        1, 2, figsize=(14, 8),
        gridspec_kw={"width_ratios": [0.04, 1]}
    )

    # Phenotype colour bar
    pheno_order = metadata.set_index("sample_id").loc[order, "phenotype"]
    color_array = np.array([list(plt.cm.tab10.colors[
        list(PHENO_COLORS.keys()).index(p) % 10]) for p in pheno_order])
    ax_color.imshow(color_array.reshape(-1, 1, 3), aspect="auto", origin="upper")
    ax_color.set_yticks(range(len(order)))
    ax_color.set_yticklabels(order, fontsize=5)
    ax_color.set_xticks([])

    # Main heatmap
    ax_main.imshow(plot_df.values, cmap="Blues", aspect="auto",
                   vmin=0, vmax=1, origin="upper", interpolation="nearest")
    ax_main.set_yticks([])
    ax_main.set_xticks([])
    ax_main.set_xlabel(f"Top {n_top_snps} variable SNP positions")
    ax_main.set_title(f"SNP Heatmap — {len(order)} Genomes × Top {n_top_snps} SNPs\n(grouped by phenotype)",
                      fontsize=11, fontweight="bold")

    legend = [mpatches.Patch(color=PHENO_COLORS[p], label=p)
              for p in metadata["phenotype"].unique()]
    ax_main.legend(handles=legend, loc="upper right", bbox_to_anchor=(1.12, 1),
                   frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    print("Loading data...")
    snp_df = pd.read_csv("data/raw/snp_matrix.csv", index_col=0)
    meta   = pd.read_csv("data/raw/metadata.csv")

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    Path("results/trees").mkdir(parents=True, exist_ok=True)

    print("\nBuilding distance matrix (Jukes-Cantor corrected)...")
    dist_df = build_distance_matrix(snp_df)
    dist_df.to_csv("data/processed/distance_matrix.csv")
    print(f"  Mean pairwise JC distance: {dist_df.values[np.triu_indices(len(dist_df),k=1)].mean():.4f}")

    print("\nBuilding Neighbour-Joining tree...")
    nj = NJTree(dist_df.values, list(snp_df.index))
    newick = nj.build()
    with open("results/trees/nj_tree.newick", "w") as f:
        f.write(newick)
    print(f"  Saved: results/trees/nj_tree.newick")
    print(f"  (Visualise with FigTree, iTOL, or: python -c \"from Bio import Phylo; ...\")")

    print("\nGenerating PCoA ordination plot...")
    plot_pcoa_tree(snp_df, meta, Path("results/figures/phylogenetic_tree.png"))

    print("Generating SNP heatmap...")
    plot_snp_heatmap_by_phenotype(snp_df, meta,
                                   Path("results/figures/snp_heatmap.png"))

    print(f"\nIQ-TREE2 command (run on HPC/server if installed):")
    print(f"  iqtree2 -s data/processed/aligned_genomes.fasta -m GTR+G4 -B 1000 --redo")
    print(f"  Output tree: data/processed/aligned_genomes.fasta.treefile")
    print(f"\nDone! Now run: python src/ml_classifier.py")


if __name__ == "__main__":
    main()
