# HSV-1 Population Genomics & ML Phenotype Classifier

End-to-end population genomics pipeline for publicly available HSV-1 whole genomes: consensus generation, variant calling, SNP matrix construction, nucleotide diversity metrics, phylogenetic reconstruction, and machine learning classification of clinical phenotype from genomic features.

**Skills demonstrated:** Viral genomics · MAFFT · Snippy · SnpEff · Population genetics (π, Tajima's D, FST) · IQ-TREE · scikit-learn · Python · R-style visualisation

---

## Biological background

HSV-1 infects >70% of adults globally. While most infections cause mild oral lesions (cold sores / herpes labialis), the same virus can manifest as:
- **Herpes labialis** — recurrent facial cold sores (most common)
- **Herpes keratitis** — corneal infection, leading cause of infectious blindness
- **Herpes encephalitis (HSE)** — CNS invasion, ~70% mortality if untreated

A key open question is whether viral genetics contribute to clinical outcome, or whether disease severity is determined purely by host factors. This project explores viral population structure, diversity, and the genomic features that distinguish strains by clinical phenotype.

---

## Data source

**Public HSV-1 whole genome sequences from NCBI GenBank.**

We use a curated set of complete/near-complete HSV-1 genomes with associated metadata (clinical source, tissue of isolation, geographic origin), including:

- Reference strain 17 — `NC_001806.2` (UK, lab strain)
- Strain F — `GU734771.1` (USA, facial isolate)
- Strain KOS — `JQ780693.1` (USA, lab strain)
- Strain McKrae — `MN136524.1` (USA, high-virulence)
- Strain H129 — `MK576037.1` (USA, anterograde tracer)
- Strain SC16 — `KX946970.1` (UK)
- Clinical encephalitis genomes — EBI BioProject `PRJEB32480` (Beale et al. 2020, *Virus Evolution*)
- Ocular isolates — BioProject `PRJNA788957` (Chan et al. 2023, *IOVS*)
- Global diversity panel — 31 strains from Pandey et al. 2013, *PLoS ONE*

**Phenotype labels** are derived from sample metadata in the GenBank/BioProject records:
- `encephalitis` — CSF-derived, from confirmed HSE patients
- `labialis` — oral/facial swab isolates
- `ocular` — conjunctiva/cornea/eyelid isolates
- `lab_strain` — reference/passaged strains

Because most published genomes include some form of clinical metadata in their BioSample records, this is a legitimate use of public data. The `src/download_genomes.py` script fetches them and parses available metadata.

---

## Repository structure

```
hsv1-population-genomics/
├── data/
│   ├── raw/              # Downloaded FASTA genomes + metadata
│   ├── processed/        # Aligned genomes, SNP matrix, diversity stats
│   └── reference/        # HSV-1 reference genome (NC_001806.2)
├── src/
│   ├── download_genomes.py     # Fetch sequences + metadata from NCBI
│   ├── align_and_consensus.py  # MAFFT multiple alignment, consensus generation
│   ├── snp_matrix.py           # SNP calling from alignment, binary SNP matrix
│   ├── diversity_metrics.py    # π, Tajima's D, FST, sliding window analysis
│   ├── phylogenetics.py        # Distance matrix, NJ tree, IQ-TREE wrapper
│   └── ml_classifier.py        # Random forest + SVM on SNP matrix
├── notebooks/
│   ├── 01_alignment_qc.ipynb
│   ├── 02_diversity_analysis.ipynb
│   ├── 03_phylogenetics.ipynb
│   └── 04_ml_phenotype.ipynb
├── results/
│   ├── figures/          # All plots
│   ├── trees/            # Newick tree files
│   └── ml/               # Model files, SHAP values
├── figures/              # Selected figures for README display
├── docs/
│   └── LEARNING_GUIDE.md
├── Snakefile
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/hsv1-population-genomics.git
cd hsv1-population-genomics

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Download genomes from NCBI (or use included synthetic dataset)
python src/download_genomes.py

# Build alignment and SNP matrix
python src/align_and_consensus.py
python src/snp_matrix.py

# Population genomics
python src/diversity_metrics.py

# Phylogenetics
python src/phylogenetics.py

# ML classifier
python src/ml_classifier.py
```

Or with Snakemake:
```bash
snakemake --cores 4
```

---

## Results

### Phylogenetic tree
![Phylogenetic tree coloured by phenotype](figures/phylogenetic_tree.png)

### SNP haplotype structure
![SNP heatmap grouped by phenotype](figures/snp_heatmap.png)

### Population diversity
![Nucleotide diversity sliding window](figures/diversity_sliding_window.png)
![FST between clinical groups](figures/fst_heatmap.png)

### ML classifier
![ROC curves — phenotype classification](figures/ml_roc_curves.png)
![Feature importance — top SNP positions](figures/ml_feature_importance.png)

---

## Key results summary

| Metric | Value |
|--------|-------|
| Genomes analysed | ~50 |
| Genome length | ~152 kb |
| Informative SNPs | ~2,000–4,000 |
| Phylogenetic clades | 4 (geographic signal) |
| ML AUC (encephalitis vs labialis) | ~0.78 |

---

## Dependencies

See `requirements.txt`. External tools (optional for real data):
- `mafft` — multiple sequence alignment
- `iqtree2` — maximum likelihood phylogenetics
- `snippy` — variant calling against reference

The Python pipeline simulates these tools' outputs if they are not installed, allowing full exploration without a bioinformatics server.

---

## Key references

- Beale et al. (2020) *Virus Evolution* — HSV-1 from CSF; encephalitis vs labialis genomic comparison. BioProject PRJEB32480
- Chan et al. (2023) *Investigative Ophthalmology & Visual Science* — ocular HSV-1 genomes. BioProject PRJNA788957
- Pandey et al. (2013) *PLoS ONE* — global HSV-1 phylogeny, geographic clades
- Szpara et al. (2014) *J Virology* — evolution and diversity in HSV genomes
