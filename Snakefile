# Snakemake pipeline — HSV-1 Population Genomics
# Run with: snakemake --cores 4

rule all:
    input:
        "results/figures/snp_density.png",
        "results/figures/allele_freq_spectrum.png",
        "results/figures/diversity_sliding_window.png",
        "results/figures/fst_heatmap.png",
        "results/figures/pairwise_distance_heatmap.png",
        "results/figures/phylogenetic_tree.png",
        "results/figures/snp_heatmap.png",
        "results/figures/ml_roc_curves.png",
        "results/figures/ml_confusion_matrix.png",
        "results/figures/ml_feature_importance.png",
        "results/ml/ml_summary.csv",

rule download:
    output:
        "data/raw/snp_matrix.csv",
        "data/raw/metadata.csv",
        "data/raw/snp_positions.npy",
        "data/raw/accession_manifest.csv",
    shell:
        "python src/download_genomes.py"

rule align:
    input:
        "data/raw/snp_matrix.csv",
        "data/raw/metadata.csv",
        "data/raw/snp_positions.npy",
    output:
        "data/processed/consensus.csv",
        "data/processed/allele_frequencies.csv",
        "results/figures/snp_density.png",
        "results/figures/allele_freq_spectrum.png",
    shell:
        "python src/align_and_consensus.py"

rule diversity:
    input:
        "data/raw/snp_matrix.csv",
        "data/raw/metadata.csv",
        "data/raw/snp_positions.npy",
    output:
        "data/processed/sliding_window_diversity.csv",
        "data/processed/fst_matrix.csv",
        "data/processed/per_phenotype_diversity.csv",
        "results/figures/diversity_sliding_window.png",
        "results/figures/fst_heatmap.png",
        "results/figures/pairwise_distance_heatmap.png",
    shell:
        "python src/diversity_metrics.py"

rule phylogenetics:
    input:
        "data/raw/snp_matrix.csv",
        "data/raw/metadata.csv",
    output:
        "data/processed/distance_matrix.csv",
        "results/trees/nj_tree.newick",
        "results/figures/phylogenetic_tree.png",
        "results/figures/snp_heatmap.png",
    shell:
        "python src/phylogenetics.py"

rule ml:
    input:
        "data/raw/snp_matrix.csv",
        "data/raw/metadata.csv",
        "data/raw/snp_positions.npy",
    output:
        "results/figures/ml_roc_curves.png",
        "results/figures/ml_confusion_matrix.png",
        "results/figures/ml_feature_importance.png",
        "results/ml/ml_summary.csv",
    shell:
        "python src/ml_classifier.py"
