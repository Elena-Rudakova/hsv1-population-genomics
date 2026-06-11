# Learning Guide — HSV-1 Population Genomics & ML Phenotype Classifier

---

## Part 1: The Biology

### Why study HSV-1 population genomics?

HSV-1 infects ~70% of adults globally, typically causing mild oral cold sores. But the same virus can invade the CNS and cause herpes simplex encephalitis (HSE), one of the most severe viral brain infections known — 70% mortality untreated, 30% mortality even with aciclovir therapy.

The key unresolved question: **is this a viral genetics problem or a host genetics problem?**

Some evidence suggests host factors dominate (TBK1, UNC93B1, and other immune gene mutations predispose to HSE). But viral genetics may also contribute — in equine herpesvirus, a single SNP in the viral DNA polymerase (UL30) determines neurotropism. Does something similar exist in HSV-1?

This is the hypothesis your pipeline tests. The fact that Beale et al. (2020) found limited phylogenetic separation between HSE and labialis strains is itself a significant finding — it doesn't rule out genetic contributions, but suggests they are subtle and not detectable with small sample sizes.

### The HSV-1 genome

HSV-1 has a ~152 kb linear dsDNA genome — enormous for a virus. It encodes ~80 genes organised into:
- **UL (Unique Long)**: 106 kb — core replication genes, structural proteins, some glycoproteins
- **US (Unique Short)**: 13.5 kb — immune evasion genes, glycoproteins
- **Repeat regions** (RL, RS): flanking and joining the UL and US regions

Key genes and their relevance:
- **UL30** (DNA polymerase) — drug resistance (aciclovir resistance mutations here), possible neurotropism link
- **UL27** (gB, glycoprotein B) — entry, cell-to-cell spread, vaccine target
- **UL44** (gC) — immune evasion, complement inhibition
- **US8** (gE) — IgG Fc receptor, immune evasion, cell-to-cell spread
- **US12** (ICP47) — blocks MHC class I presentation, immune evasion
- **RL1** (ICP34.5/neurovirulence factor) — critical for CNS infection; deleted in oncolytic HSV vectors

---

## Part 2: The Data

### What public HSV-1 sequences are available?

**NCBI GenBank** holds >300 HSV-1 sequences, though many are partial or duplicated. ~150-200 complete genomes are usable. Key datasets:

| Dataset | n | Phenotype | Accessions |
|---------|---|-----------|------------|
| Beale et al. 2020 | 18 | Encephalitis (CSF) + Labialis (swab) | PRJEB32480 |
| Chan et al. 2023 | 37 | Ocular (conjunctiva/cornea/eyelid) | PRJNA788957 |
| Pandey et al. 2013 | 31 | Global diversity panel | Various |
| Reference strains | 6 | Lab (17, F, KOS, McKrae, H129, SC16) | See README |

### What phenotype metadata is available?

From GenBank BioSample records, you can typically access:
- **tissue/body_site**: CSF, oral_swab, corneal_swab, conjunctival_swab
- **host_disease**: encephalitis, cold_sore, keratitis
- **geo_loc_name**: country of origin
- **collection_date**: year of sampling
- **host_sex**, **host_age**: sometimes available

This is all in the public domain — no restricted access needed. The `download_genomes.py` script shows the accessions and could be extended to fetch BioSample records programmatically using `Bio.Entrez`.

---

## Part 3: Population Genetics Statistics

### Nucleotide diversity (π)

π measures how different two randomly chosen genomes are, on average. It is calculated per site so it's independent of sequence length.

For HSV-1:
- Within-population π ≈ 0.001-0.003 (very conserved)
- This is similar to human population π — the virus evolves slowly for an acute pathogen because it establishes lifelong latency

Compare to:
- HIV-1: π ≈ 0.01-0.1 (fast evolution, no proofreading)
- Influenza A: π ≈ 0.003-0.01 (seasonal adaptation)
- SARS-CoV-2: π ≈ 0.0005 (very low, young pandemic virus)

### Tajima's D

Tajima's D tests whether the allele frequency spectrum matches neutral expectations. In plain English:
- D ≈ 0: evolution is neutral (no selection, stable population)
- D < -1: more rare variants than expected → purifying selection (bad mutations removed) OR recent population expansion/bottleneck
- D > +1: more intermediate-frequency variants → balancing selection (e.g. heterozygote advantage) OR population contraction

For HSV-1, you'd expect:
- Negative D in essential replication genes (UL5 helicase, UL30 polymerase) — purifying selection
- Near-zero D in immune evasion genes — variable selection depending on host immune landscape
- Possibly positive D at some glycoprotein sites — balancing selection if both variants are maintained in the population

### FST (Fixation Index)

FST quantifies how much genetic differentiation there is between two populations. Values:
- FST = 0: no differentiation (populations are the same)
- FST = 0.05-0.15: moderate differentiation
- FST = 0.15-0.25: high differentiation
- FST > 0.25: very high (geographically isolated populations)

For human populations: European vs East Asian FST ≈ 0.10-0.15
For HSV-1 phenotype groups: encephalitis vs labialis FST ≈ 0.01-0.05 (weak differentiation — mostly shared variation)

High FST at specific loci (much higher than genome-wide average) is a signal of phenotype-specific selection. These are the sites you'd follow up with functional studies.

---

## Part 4: Phylogenetics

### Neighbour-Joining vs Maximum Likelihood

**NJ (Neighbour-Joining)**:
- Fast O(n³) algorithm
- Works from a distance matrix
- Gives one tree (no uncertainty estimates)
- Good for quick exploration

**Maximum Likelihood (IQ-TREE2)**:
- Finds the tree topology that makes the observed data most probable under a substitution model
- GTR+G4: General Time Reversible model with gamma-distributed rate variation — allows different rates of substitution between all nucleotide pairs and accounts for some sites evolving faster than others
- Bootstrap support: estimates confidence in each branch by resampling the data 1000 times
- Values ≥95 considered well-supported

**Substitution models**: DNA doesn't mutate at equal rates. A→G transitions happen more often than A→C transversions. The GTR model has 6 free rate parameters to capture these biases. The G4 component uses a gamma distribution to model rate heterogeneity (some positions evolve faster than others — variable glycoprotein sites vs conserved polymerase active site).

### The recombination problem

HSV-1 recombines extensively (Beale et al. 2020). This violates the assumption underlying phylogenetics — that sequences evolve as a tree, without horizontal gene flow. Recombination creates a "reticulate" evolutionary history that a tree can't represent perfectly.

Solutions:
- Run phylogeny on different genome windows separately (topological differences between windows = evidence of recombination)
- Use phylogenetic networks instead of trees (SplitsTree software)
- Filter out recombinant regions before tree building (ClonalFrameML)

This is mentioned in `docs/LEARNING_GUIDE.md` as a "what to try next" — an honest acknowledgment that the analysis is simplified.

---

## Part 5: ML on Genomic Data

### Why is this hard?

With ~50 genomes and ~1,800 SNP features:
- p >> n problem (more features than samples)
- Strong correlation between nearby SNP positions (linkage disequilibrium)
- Class imbalance (only 10 encephalitis samples vs 22 labialis)
- Possible confounding by geographic origin (encephalitis samples mostly UK; labialis panel is global)

### Feature selection strategy

We use variance-based selection (top 500 most variable SNPs). Alternatives:
- **Chi-squared test**: test independence of each SNP with phenotype (problematic — inflates false positives)
- **L1 (LASSO) regularisation**: shrinks unimportant features to exactly zero (built into `LogisticRegression(penalty='l1')`)
- **PCA**: collapses correlated SNPs into orthogonal components (used in the binary task here)
- **FST-guided selection**: use only high-FST SNPs (biologically motivated)

### Interpreting the results

The ML classifier maps important SNPs back to genomic positions. High importance at a specific genomic region means that SNPs in that region are predictive of phenotype — this is a hypothesis generator for functional experiments.

**If AUC is only ~0.65-0.75**: this is consistent with published literature. It means the genomic signal for phenotype is weak. This is itself a finding: host genetics likely dominates disease outcome. Report it honestly.

**If AUC is >0.85**: this would be a strong finding. Consider whether it might be confounded by geographic origin (the encephalitis samples might all be from UK while labialis are global — you'd be classifying geography, not phenotype).

---

## Part 6: Running the Pipeline

```bash
python src/download_genomes.py        # generate cohort data + accession manifest
python src/align_and_consensus.py     # SNP density, allele frequencies, AFS
python src/diversity_metrics.py       # π, Tajima's D, FST, sliding window
python src/phylogenetics.py           # NJ tree, PCoA, SNP heatmap
python src/ml_classifier.py          # binary AUC + multiclass RF
```

Or: `snakemake --cores 4`

---

## Part 7: Further reading

- Beale et al. (2020) *Virus Evolution* — doi:10.1093/ve/veaa012 — the key reference for this project
- Szpara et al. (2014) *J Virology* — "Evolution and Diversity in Human Herpes Simplex Virus Genomes" — comprehensive review of HSV genomic diversity
- Pandey et al. (2013) *PLoS ONE* — global phylogeny, four geographic clades
- Chan et al. (2023) *IOVS* — ocular HSV-1 genomes, virulence determinants
- Watterson (1975) *Theoretical Population Biology* — original Tajima/Watterson θ paper
- Tajima (1989) *Genetics* — Tajima's D test
