# Maximally activating proteins per SAE feature (test, 2416 proteins, 630034 residues, 3 draws)

Illustrative, as in Luo et al. Table 5. Marked residues are the top 8 by the unit's activation within that protein (`*` = labelled with the concept); the window is centred on the peak.

## Summary

Over 110 concepts x top-3 proteins. `carries` = the protein has >= 1 residue labelled with the unit's concept; chance is the mean per-concept share of proteins that carry it (**0.033**). 4/110 units are higher OFF the concept (negative orientation), so their raw-ranked table cannot show it.

| ranking | carries concept | peak residue on concept |
|---|---|---|
| raw (Luo et al.) | 0.467 | 0.348 |
| oriented | 0.448 | 0.352 |

## Domain_DHHC

- probe test AUC **0.998** (val 0.974), u=0.0
- unit 2101 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.65 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **P22804** max 0.992 (±0.000 across draws) at M79 — carries concept: **no**, 0/8 top residues on it
    - top residues: M79 S76 L104 F97 F108 I90 I83 L93
    - window @64: `AMGQRIKALKSLSLKMGDEIRGSNQTIDQLG`
    - Protein transport protein BET1 (Suppressor of loss of YPT1 protein 12) (Protein SLY12)
  - **P28791** max 0.970 (±0.000 across draws) at S227 — carries concept: **no**, 0/8 top residues on it
    - top residues: S227 N230 Y248 L234 L220 G216 T258 G223
    - window @212: `NLVRGNQILQSGILQSDLNLDELRAQTNSLT`
    - Protein transport protein SEC20
  - **Q9FFK1** max 0.906 (±0.000 across draws) at M289 — carries concept: **no**, 0/8 top residues on it
    - top residues: M289 F268 L303 V296 V275 I261 A282 L264
    - window @274: `MVTQQGELAIRIDDNMDESLVNVEGARSALL`
    - Syntaxin-31 (AtSED5) (AtSYP31)

## Motif_Switch 2

- probe test AUC **0.997** (val 0.993), u=0.0
- unit 4889 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.27 (p0.1 / median / p99.9)
- orientation +1; 0.6% of proteins carry the concept

  - **Q9LQK0** max 0.974 (±0.000 across draws) at G122 — carries concept: **no**, 0/8 top residues on it
    - top residues: G122 A123 E121 E125 S124 K127 R129 G126
    - window @107: `NDTKIQLLDLPGIIEGASEGKGRGRQVIAVA`
    - Developmentally-regulated G protein 1 (AtDRG1) (Developmentally-regulated G protein 2A) (AtDRG2a)
  - **P32233** max 0.971 (±0.000 across draws) at G124 — carries concept: **no**, 0/8 top residues on it
    - top residues: G124 A125 K126 D127 E123 K129 R131 G132
    - window @109: `KGAKIQLLDLPGIIEGAKDGKGRGRQVIAVA`
    - Developmentally-regulated GTP-binding protein 1 (DRG-1) (Neural precursor cell expressed developmentally down-regulated protein 3) (NEDD-3) (Translation factor GTPase DRG1) (TRAFAC GTPase DRG1) (EC 3.6.5.-)
  - **P55039** max 0.967 (±0.000 across draws) at G122 — carries concept: **no**, 0/8 top residues on it
    - top residues: G122 A123 E121 A124 Q125 K127 R129 G130
    - window @107: `KGANIQLLDLPGIIEGAAQGKGRGRQVIAVA`
    - Developmentally-regulated GTP-binding protein 2 (DRG-2) (Translation factor GTPase DRG2) (TRAFAC GTPase DRG2) (EC 3.6.5.-)

## Region_NMP

- probe test AUC **0.996** (val 0.998), u=0.0
- unit 1677 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.69 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P32233** max 0.980 (±0.000 across draws) at G104 — carries concept: **no**, 0/8 top residues on it
    - top residues: G104 V105 P103 I106 V102 T101 R107 T100
    - window @89: `SEVAAYEFTTLTTVPGVIRYKGAKIQLLDLP`
    - Developmentally-regulated GTP-binding protein 1 (DRG-1) (Neural precursor cell expressed developmentally down-regulated protein 3) (NEDD-3) (Translation factor GTPase DRG1) (TRAFAC GTPase DRG1) (EC 3.6.5.-)
  - **Q9LQK0** max 0.971 (±0.000 across draws) at G102 — carries concept: **no**, 0/8 top residues on it
    - top residues: G102 P101 V103 I104 I100 C99 H105 T98
    - window @87: `SEAASYEFTTLTCIPGVIHYNDTKIQLLDLP`
    - Developmentally-regulated G protein 1 (AtDRG1) (Developmentally-regulated G protein 2A) (AtDRG2a)
  - **P55039** max 0.956 (±0.000 across draws) at G102 — carries concept: **no**, 0/8 top residues on it
    - top residues: G102 I104 P101 V103 I100 C99 E105 T98
    - window @87: `SEAASYEFTTLTCIPGVIEYKGANIQLLDLP`
    - Developmentally-regulated GTP-binding protein 2 (DRG-2) (Translation factor GTPase DRG2) (TRAFAC GTPase DRG2) (EC 3.6.5.-)

## Domain_v-SNARE coiled-coil homology

- probe test AUC **0.995** (val 0.993), u=0.0
- unit 2101 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.65 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P22804** max 0.992 (±0.000 across draws) at M79 — carries concept: **no**, 0/8 top residues on it
    - top residues: M79 S76 L104 F97 F108 I90 I83 L93
    - window @64: `AMGQRIKALKSLSLKMGDEIRGSNQTIDQLG`
    - Protein transport protein BET1 (Suppressor of loss of YPT1 protein 12) (Protein SLY12)
  - **P28791** max 0.970 (±0.000 across draws) at S227 — carries concept: **no**, 0/8 top residues on it
    - top residues: S227 N230 Y248 L234 L220 G216 T258 G223
    - window @212: `NLVRGNQILQSGILQSDLNLDELRAQTNSLT`
    - Protein transport protein SEC20
  - **Q9FFK1** max 0.906 (±0.000 across draws) at M289 — carries concept: **no**, 0/8 top residues on it
    - top residues: M289 F268 L303 V296 V275 I261 A282 L264
    - window @274: `MVTQQGELAIRIDDNMDESLVNVEGARSALL`
    - Syntaxin-31 (AtSED5) (AtSYP31)

## Region_Switch-II

- probe test AUC **0.995** (val 0.994), u=0.0
- unit 4889 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.27 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **Q9LQK0** max 0.974 (±0.000 across draws) at G122 — carries concept: **no**, 0/8 top residues on it
    - top residues: G122 A123 E121 E125 S124 K127 R129 G126
    - window @107: `NDTKIQLLDLPGIIEGASEGKGRGRQVIAVA`
    - Developmentally-regulated G protein 1 (AtDRG1) (Developmentally-regulated G protein 2A) (AtDRG2a)
  - **P32233** max 0.971 (±0.000 across draws) at G124 — carries concept: **no**, 0/8 top residues on it
    - top residues: G124 A125 K126 D127 E123 K129 R131 G132
    - window @109: `KGAKIQLLDLPGIIEGAKDGKGRGRQVIAVA`
    - Developmentally-regulated GTP-binding protein 1 (DRG-1) (Neural precursor cell expressed developmentally down-regulated protein 3) (NEDD-3) (Translation factor GTPase DRG1) (TRAFAC GTPase DRG1) (EC 3.6.5.-)
  - **P55039** max 0.967 (±0.000 across draws) at G122 — carries concept: **no**, 0/8 top residues on it
    - top residues: G122 A123 E121 A124 Q125 K127 R129 G130
    - window @107: `KGANIQLLDLPGIIEGAAQGKGRGRQVIAVA`
    - Developmentally-regulated GTP-binding protein 2 (DRG-2) (Translation factor GTPase DRG2) (TRAFAC GTPase DRG2) (EC 3.6.5.-)

## Domain_t-SNARE coiled-coil homology

- probe test AUC **0.994** (val 0.977), u=0.0
- unit 2101 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.65 (p0.1 / median / p99.9)
- orientation +1; 0.6% of proteins carry the concept

  - **P22804** max 0.992 (±0.000 across draws) at M79 — carries concept: **yes**, 8/8 top residues on it
    - top residues: M79* S76* L104* F97* F108* I90* I83* L93*
    - window @64: `AMGQRIKALKSLSLKMGDEIRGSNQTIDQLG`
    - Protein transport protein BET1 (Suppressor of loss of YPT1 protein 12) (Protein SLY12)
  - **P28791** max 0.970 (±0.000 across draws) at S227 — carries concept: **no**, 0/8 top residues on it
    - top residues: S227 N230 Y248 L234 L220 G216 T258 G223
    - window @212: `NLVRGNQILQSGILQSDLNLDELRAQTNSLT`
    - Protein transport protein SEC20
  - **Q9FFK1** max 0.906 (±0.000 across draws) at M289 — carries concept: **yes**, 8/8 top residues on it
    - top residues: M289* F268* L303* V296* V275* I261* A282* L264*
    - window @274: `MVTQQGELAIRIDDNMDESLVNVEGARSALL`
    - Syntaxin-31 (AtSED5) (AtSYP31)

## Motif_Effector region

- probe test AUC **0.993** (val 0.990), u=0.0
- unit 1290 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.36 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **P30679** max 0.939 (±0.000 across draws) at E72 — carries concept: **no**, 0/8 top residues on it
    - top residues: E72 S71 E73 Y70 E74 R75 G69 K76
    - window @57: `TFIKQMRIIHGAGYSEEERKGFRPLVYQNIF`
    - Guanine nucleotide-binding protein subunit alpha-15 (G alpha-15) (G protein subunit alpha-15) (Epididymis tissue protein Li 17E) (Guanine nucleotide-binding protein subunit alpha-16) (G alpha-16) (G protein subunit alpha-16)
  - **P18064** max 0.932 (±0.000 across draws) at D67 — carries concept: **no**, 0/8 top residues on it
    - top residues: D67 G69 E68 F66 E70 L71 G65 K72
    - window @52: `STIFKQIKLLFQTGFDEGELKSYVPVIHANV`
    - Guanine nucleotide-binding protein alpha-1 subunit (GP-alpha-1)
  - **P50148** max 0.930 (±0.000 across draws) at D69 — carries concept: **no**, 0/8 top residues on it
    - top residues: D69 S68 E70 Y67 D71 K72 G66 R73
    - window @54: `TFIKQMRIIHGSGYSDEDKRGFTKLVYQNIF`
    - Guanine nucleotide-binding protein G(q) subunit alpha (EC 3.6.5.-) (Guanine nucleotide-binding protein alpha-q)

## Region_Alpha-3

- probe test AUC **0.993** (val 0.995), u=0.0
- unit 2641 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.71 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q6U7R4** max 0.952 (±0.000 across draws) at T261 — carries concept: **no**, 0/8 top residues on it
    - top residues: T261 S248 T239 T257 N242 T254 T258 S250
    - window @246: `LPSTSQLTTQKTTLTTSESLQKTTKSHQINS`
    - T-cell immunoglobulin and mucin domain-containing protein 4 (TIMD-4) (Spleen, mucin-containing, knockout of lymphotoxin protein) (SMUCKLER) (T-cell immunoglobulin mucin receptor 4) (TIM-4) (T-cell membrane protein 4)
  - **Q29983** max 0.938 (±0.000 across draws) at L89 — carries concept: **no**, 0/8 top residues on it
    - top residues: L89 D83 K175 W82 G91 G78 E85 A73
    - window @74: `EDVLGNKTWDRETRDLTGNGKDLRMTLAHIK`
    - MHC class I polypeptide-related sequence A (MIC-A)
  - **Q3U497** max 0.926 (±0.000 across draws) at V140 — carries concept: **no**, 0/8 top residues on it
    - top residues: V140 G142 D145 W137 D141 P138 V147 S143
    - window @125: `GKDTMSTSNQLPWPTVDGSTDMVSSDLQKRT`
    - CMRF35-like molecule 7 (CLM-7) (CD300 antigen-like family member B) (Immune receptor expressed on myeloid cells 3) (IREM-3) (Leukocyte mono-Ig-like receptor 5) (CD antigen CD300b)

## Domain_MARVEL

- probe test AUC **0.992** (val 0.992), u=0.0
- unit 2508 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.30 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P21145** max 0.994 (±0.000 across draws) at L97 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L97* I32* L137* G35* L100* F29* V64* F61*
    - window @82: `TSWVTLDAAYHCTAALFYLSASVLEALATIT`
    - Myelin and lymphocyte protein (T-lymphocyte maturation-associated protein)
  - **O43760** max 0.985 (±0.000 across draws) at F117 — carries concept: **yes**, 8/8 top residues on it
    - top residues: F117* V34* F157* G160* L37* L80* A83* F120*
    - window @102: `KYLVIGDLLFSALWTFLWFVGFCFLTNQWAV`
    - Synaptogyrin-2 (Cellugyrin)
  - **Q9Y342** max 0.958 (±0.000 across draws) at V113 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V113* V46* I152* L49* I116* L78* L43* G155*
    - window @98: `VPWPLVLMIFNISATVLYITAFIACSAAVDL`
    - Plasmolipin (Plasma membrane proteolipid)

## Domain_C1q

- probe test AUC **0.990** (val 0.990), u=0.0
- unit 1674 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.52 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **P51749** max 0.996 (±0.000 across draws) at G144 — carries concept: **no**, 0/8 top residues on it
    - top residues: G144 Y146 V137 Y145 N150 L138 K143 T147
    - window @129: `EASSKTTSVLQWAPKGYYTLSNNLVTLENGK`
    - CD40 ligand (CD40-L) (Tumor necrosis factor ligand superfamily member 5) (CD antigen CD154) [Cleaved into: CD40 ligand, membrane form; CD40 ligand, soluble form (sCD40L)]
  - **O43508** max 0.992 (±0.000 across draws) at R137 — carries concept: **no**, 0/8 top residues on it
    - top residues: R137 A136 I138 E135 G132 N139 E134 S141
    - window @122: `AQAGVDGTVSGWEEARINSSSPLRYNRQIGE`
    - Tumor necrosis factor ligand superfamily member 12 (APO3 ligand) (TNF-related weak inducer of apoptosis) (TWEAK) [Cleaved into: Tumor necrosis factor ligand superfamily member 12, membrane form; Tumor necrosis factor ligand superfamily member 12, secreted form]
  - **P36940** max 0.982 (±0.000 across draws) at Y163 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y163 G164 D161 L157 W159 T162 E160 L167
    - window @148: `GNPRSRSIPLEWEDTYGTALISGVKYKKGGL`
    - Tumor necrosis factor ligand superfamily member 6 (CD95 ligand) (CD95-L) (Fas antigen ligand) (Fas ligand) (FasL) (CD antigen CD178) [Cleaved into: Tumor necrosis factor ligand superfamily member 6, membrane form; Tumor necrosis factor ligand superfamily member 6, soluble form (Receptor-binding FasL ectodomain) (Soluble Fas ligand) (sFasL); ADAM10-processed FasL form (APL); FasL intracellular domain (FasL ICD) (SPPL2A-processed FasL form) (SPA)]

## Domain_Globin

- probe test AUC **0.989** (val 0.991), u=0.0
- unit 1675 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.50 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q575S8** max 0.939 (±0.000 across draws) at L78 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L78* H81* R84* S75* V85* S76* Q77* E73*
    - window @63: `FQDMEDPEEMEKSSQLRKHARRVMNAINTVV`
    - Cytoglobin-2 (Nitric oxygen dioxygenase CYGB) (EC 1.14.12.-) (Nitrite reductase CYGB) (EC 1.7.-.-) (Pseudoperoxidase CYGB) (EC 1.11.1.-) (Superoxide dismutase CYGB) (EC 1.15.1.1)
  - **Q8UUR3** max 0.918 (±0.000 across draws) at L75 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L75* H78* N72* R81* G79* Q70* Q74* A73*
    - window @60: `FRELQDPAEMQQNAQLKEHGQRVLNALNTLV`
    - Cytoglobin-1 (Nitric oxygen dioxygenase CYGB) (EC 1.14.12.-) (Nitrite reductase CYGB) (EC 1.7.-.-) (Pseudoperoxidase CYGB) (EC 1.11.1.-) (Superoxide dismutase CYGB) (EC 1.15.1.1)
  - **P68082** max 0.905 (±0.000 across draws) at H65 — carries concept: **yes**, 8/8 top residues on it
    - top residues: H65* L62* E55* K63* K64* K57* L70* G66*
    - window @50: `LKTEAEMKASEDLKKHGTVVLTALGGILKKK`
    - Myoglobin (Nitrite reductase MB) (EC 1.7.-.-) (Pseudoperoxidase MB) (EC 1.11.1.-)

## Domain_J

- probe test AUC **0.989** (val 0.987), u=0.0
- unit 2334 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.29 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q9NXW2** max 0.944 (±0.000 across draws) at K166 — carries concept: **yes**, 7/8 top residues on it
    - top residues: K166* S162* N163* G155* Y111 E165* T156* L161*
    - window @151: `FKAIGTAYAVLSNPEKRKQYDQFGDDKSQAA`
    - DnaJ homolog subfamily B member 12
  - **Q8TBM8** max 0.926 (±0.000 across draws) at K164 — carries concept: **yes**, 8/8 top residues on it
    - top residues: K164* S160* N161* G153* N154* L159* Y110* P162*
    - window @149: `FKKIGNAYAVLSNPEKRKQYDLTGNEEQACN`
    - DnaJ homolog subfamily B member 14
  - **P08622** max 0.908 (±0.000 across draws) at T58 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T58* K51* Q61* D59* L57* K62* Y32* I50*
    - window @43: `AEAKFKEIKEAYEVLTDSQKRAAYDQYGHAA`
    - Chaperone protein DnaJ (HSP40) (Heat shock protein J)

## Domain_H15

- probe test AUC **0.988** (val 0.987), u=0.0
- unit 2631 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.32 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q8K339** max 1.022 (±0.000 across draws) at L115 — carries concept: **no**, 0/8 top residues on it
    - top residues: L115 T114 W112 F118 E113 L122 T116 Q111
    - window @100: `SHREHIHMNATQWETLTDFTKWLGREGLCKV`
    - DNA/RNA-binding protein KIN17 (Binding to curved DNA) (KIN, antigenic determinant of recA protein)
  - **P10412** max 0.943 (±0.000 across draws) at K81 — carries concept: **yes**, 8/8 top residues on it
    - top residues: K81* I80* G83* S78* R79* N77* L84* L82*
    - window @66: `LAAAGYDVEKNNSRIKLGLKSLVSKGTLVQT`
    - Histone H1.4 (Histone H1b) (Histone H1s-4)
  - **P02253** max 0.938 (±0.000 across draws) at K81 — carries concept: **yes**, 8/8 top residues on it
    - top residues: K81* I80* G83* S78* N77* R79* L84* L82*
    - window @66: `LAAAGYDVEKNNSRIKLGLKSLVSKGTLVQT`
    - Histone H1.2 (CTL-1)

## Domain_SOCS box

- probe test AUC **0.987** (val 0.984), u=0.0
- unit 5301 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.08 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **Q8TCJ0** max 0.971 (±0.000 across draws) at T256 — carries concept: **no**, 0/8 top residues on it
    - top residues: T256 L252 T258 L259 V255 T251 I250 I249
    - window @241: `YRFSDGWDIITLGQVTPTLYMLSEDRQLWKK`
    - F-box only protein 25
  - **Q7XAK4** max 0.874 (±0.000 across draws) at G102 — carries concept: **no**, 0/8 top residues on it
    - top residues: G102 S100 R101 C98 V99 L93 A96 A97
    - window @87: `RAEARTLAAAACVSRGWRQLAEDERLWEAAC`
    - F-box protein GID2 (Gibberellin-insensitive dwarf protein 2) (Protein GIBBERELLIN INSENSITIVE DWARF2)
  - **Q9QZN4** max 0.863 (±0.000 across draws) at V31 — carries concept: **no**, 0/8 top residues on it
    - top residues: V31 L34 C32 L25 N27 C28 R33 L30
    - window @16: `FIHIPAPQLLRNCRLVCRLWRDLIDVVSLWK`
    - F-box only protein 6 (F-box only protein 6b) (F-box protein that recognizes sugar chains 2) (F-box/G-domain protein 2)

## Domain_F-box

- probe test AUC **0.986** (val 0.982), u=0.0
- unit 5301 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.08 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q8TCJ0** max 0.971 (±0.000 across draws) at T256 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T256* L252* T258* L259* V255* T251* I250* I249*
    - window @241: `YRFSDGWDIITLGQVTPTLYMLSEDRQLWKK`
    - F-box only protein 25
  - **Q7XAK4** max 0.874 (±0.000 across draws) at G102 — carries concept: **yes**, 8/8 top residues on it
    - top residues: G102* S100* R101* C98* V99* L93* A96* A97*
    - window @87: `RAEARTLAAAACVSRGWRQLAEDERLWEAAC`
    - F-box protein GID2 (Gibberellin-insensitive dwarf protein 2) (Protein GIBBERELLIN INSENSITIVE DWARF2)
  - **Q9QZN4** max 0.863 (±0.000 across draws) at V31 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V31* L34* C32* L25* N27* C28* R33* L30*
    - window @16: `FIHIPAPQLLRNCRLVCRLWRDLIDVVSLWK`
    - F-box only protein 6 (F-box only protein 6b) (F-box protein that recognizes sugar chains 2) (F-box/G-domain protein 2)

## Domain_MADS-box

- probe test AUC **0.981** (val 0.982), u=0.0
- unit 4239 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.60 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **Q07279** max 0.787 (±0.000 across draws) at R271 — carries concept: **no**, 0/8 top residues on it
    - top residues: R271 R268 I270 V267 D269 G274 R272 L266
    - window @256: `QYPLTESQLALVRDIRRRGKNKVAAQNCRKR`
    - Transcription factor NF-E2 45 kDa subunit (Leucine zipper protein NF-E2) (Nuclear factor, erythroid-derived 2 45 kDa subunit) (p45 NF-E2)
  - **Q9LS08** max 0.785 (±0.000 across draws) at H150 — carries concept: **no**, 0/8 top residues on it
    - top residues: H150 E145 L154 L151 I157 A132 S135 A152
    - window @135: `SHSEAERRRRERINTHLAKLRSILPNTTKTD`
    - Transcription factor AIG1 (AtAIG1) (Basic helix-loop-helix protein 32) (AtbHLH32) (bHLH 32) (Protein TARGET OF MOOPTEROS 5) (Transcription factor EN 54) (bHLH transcription factor bHLH032)
  - **Q9C707** max 0.770 (±0.000 across draws) at L224 — carries concept: **no**, 0/8 top residues on it
    - top residues: L224 R220 L227 L221 N212 V228 E219 P205
    - window @209: `AAKNRRERISERLKILQELVPNGTKVDLVTM`
    - Transcription factor RHD6 (Basic helix-loop-helix protein 83) (AtbHLH83) (bHLH 83) (Protein ROOT HAIR DEFECTIVE 6) (AtRHD6) (Transcription factor EN 112) (Transcription factor bHLH83) (bHLH transcription factor bHLH083)

## Domain_sHSP

- probe test AUC **0.980** (val 0.969), u=0.0
- unit 4338 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.48 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q9CXW3** max 1.036 (±0.000 across draws) at V105 — carries concept: **no**, 0/8 top residues on it
    - top residues: V105 R112 V107 E111 F109 D115 H108 T110
    - window @90: `IYITLTGVHQVPTENVQVHFTERSFDLLVKN`
    - Calcyclin-binding protein (CacyBP) (Siah-interacting protein)
  - **Q9LV09** max 0.991 (±0.000 across draws) at C173 — carries concept: **no**, 0/8 top residues on it
    - top residues: C173 P235 C229 I175 R179 N178 V171 E234
    - window @158: `VNIPVPTGTKARTVVCEIKKNRLKVGLKGQD`
    - Protein BOBBER 1
  - **Q9VH95** max 0.981 (±0.000 across draws) at N47 — carries concept: **no**, 0/8 top residues on it
    - top residues: N47 G45 K101 L102 F41 H103 L95 V46
    - window @32: `IEHKVTEKTFTFKGVNVLDPSKKYEVTLNFL`
    - Cytosolic Prostaglandin E synthase (EC 5.3.99.3) (Prostaglandin E synthase 3 homolog)

## Domain_bHLH

- probe test AUC **0.978** (val 0.977), u=0.0
- unit 3836 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.76 (p0.1 / median / p99.9)
- orientation +1; 1.4% of proteins carry the concept

  - **O09113** max 0.986 (±0.000 across draws) at R110 — carries concept: **no**, 0/8 top residues on it
    - top residues: R110 T109 R108 H107 F111 P113 T112 A114
    - window @95: `AGQQQGQQKQKRHRTRFTPAQLNELERSFAK`
    - Homeobox protein orthopedia
  - **P50207** max 0.973 (±0.000 across draws) at P264 — carries concept: **no**, 0/8 top residues on it
    - top residues: P264 V263 R262 K267 Y265 T266 K261 V268
    - window @249: `QPEVSSYRRGRKKRVPYTKVQLKELEKEYAA`
    - Homeobox protein Hox-C13
  - **Q8TEY5** max 0.973 (±0.000 across draws) at R235 — carries concept: **no**, 0/8 top residues on it
    - top residues: R235 R236 S234 K228 N227 K238 R223 Q232
    - window @220: `KVRRKIRNKQSAQDSRRRKKEYIDGLESRVA`
    - Cyclic AMP-responsive element-binding protein 3-like protein 4 (cAMP-responsive element-binding protein 3-like protein 4) (Androgen-induced basic leucine zipper protein) (AIbZIP) (Attaching to CRE-like 1) (ATCE1) (Cyclic AMP-responsive element-binding protein 4) (CREB-4) (cAMP-responsive element-binding protein 4) (Transcript induced in spermiogenesis protein 40) (Tisp40) (hJAL) [Cleaved into: Processed cyclic AMP-responsive element-binding protein 3-like protein 4]

## Domain_PPIase cyclophilin-type

- probe test AUC **0.978** (val 0.981), u=0.0
- unit 5390 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.08 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P24369** max 0.262 (±0.000 across draws) at G136 — carries concept: **yes**, 8/8 top residues on it
    - top residues: G136* G134* G114* R122* G112* K131* W137* F107*
    - window @121: `ERFPDENFKLKHYGPGWVSMANAGKDTNGSQ`
    - Peptidyl-prolyl cis-trans isomerase B (PPIase B) (EC 5.2.1.8) (CYP-S1) (Cyclophilin B) (Rotamase B) (S-cyclophilin) (SCYLP)
  - **P53691** max 0.243 (±0.000 across draws) at K103 — carries concept: **yes**, 8/8 top residues on it
    - top residues: K103* G83* K91* A110* T82* M109* S108* F105*
    - window @88: `YDEKFEDENFTVKHDKPFLLSMANAGPNTNG`
    - Peptidyl-prolyl cis-trans isomerase CPR6 (PPIase CPR6) (EC 5.2.1.8) (Rotamase CPR6)
  - **Q9C566** max 0.242 (±0.000 across draws) at G104 — carries concept: **yes**, 8/8 top residues on it
    - top residues: G104* M108* K90* G82* I75* G80* M105* M69*
    - window @89: `LKFDDENFELKHERKGMLSMANSGPNTNGSQ`
    - Peptidyl-prolyl cis-trans isomerase CYP40 (PPIase CYP40) (EC 5.2.1.8) (Cyclophilin of 40 kDa) (AtCYP40) (Cyclophilin-40) (Protein SQUINT) (Rotamase CYP40)

## Glycosylation_N-linked (GlcNAc...) asparagine

- probe test AUC **0.976** (val 0.976), u=0.0
- unit 5575 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.41 (p0.1 / median / p99.9)
- orientation +1; 15.3% of proteins carry the concept

  - **Q8BWU1** max 0.820 (±0.000 across draws) at N107 — carries concept: **yes**, 1/8 top residues on it
    - top residues: N107* N2 W117 W119 R86 L79 R87 S83
    - window @92: `GELGLEDDENGAMGGNGTDRGVYSYWAWTSG`
    - Shadow of prion protein (Protein shadoo)
  - **Q9R0L9** max 0.800 (±0.000 across draws) at N33 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N33* N120* N26* N69* N146* N75* N103* N98*
    - window @18: `LCVSAAQPNITTLAPNVTEVPTTTTKVVPTT`
    - Sialomucin core protein 24 (MUC-24) (Endolyn) (Multi-glycosylated core protein 24) (MGC-24) (MGC-24v) (CD antigen CD164)
  - **P48145** max 0.776 (±0.000 across draws) at N25 — carries concept: **yes**, 3/8 top residues on it
    - top residues: N25* N13* N3* S5 S22 Q187 R185 E182
    - window @10: `WPANASGPDPALSCSNASTLAPLPAPLAVAV`
    - Neuropeptides B/W receptor type 1 (G protein-coupled receptor 7)

## Domain_GST C-terminal

- probe test AUC **0.974** (val 0.975), u=0.0
- unit 1229 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.59 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **P36156** max 0.955 (±0.000 across draws) at I288 — carries concept: **yes**, 8/8 top residues on it
    - top residues: I288* R296* Y291* I295* L290* T284* V294* F297*
    - window @273: `LGEFFTVGDQLTEADIRLYTTVIRFDPVYVQ`
    - Glutathione S-transferase omega-like 2 (EC 2.5.1.18) (Extracellular mutant protein 4) (Glutathione-dependent dehydroascorbate reductase) (EC 1.8.5.1)
  - **O64471** max 0.934 (±0.000 across draws) at L199 — carries concept: **no**, 0/8 top residues on it
    - top residues: L199 S194 L195 F198 A197 I203 F205 L204
    - window @184: `QKFLFEDRPSSLDAFLLSHILFIIQALPVTS`
    - Mitochondrial outer membrane import complex protein METAXIN
  - **Q8LE52** max 0.922 (±0.000 across draws) at Y204 — carries concept: **yes**, 8/8 top residues on it
    - top residues: Y204* S193* A194* L203* H205* A200* L197* M206*
    - window @189: `GEKISAADLSLAPKLYHMKIALGHYKNWSVP`
    - Glutathione S-transferase DHAR3, chloroplastic (EC 2.5.1.18) (Chloride intracellular channel homolog 3) (CLIC homolog 3) (Glutathione-dependent dehydroascorbate reductase 3) (AtDHAR3) (ChlDHAR) (GSH-dependent dehydroascorbate reductase 3) (EC 1.8.5.1)

## Disulfide bond

- probe test AUC **0.972** (val 0.968), u=0.0
- unit 1213 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.43 (p0.1 / median / p99.9)
- orientation +1; 17.9% of proteins carry the concept

  - **P27467** max 1.009 (±0.000 across draws) at C88 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C88* C205* C155* C297* C307* C281* C138* C77*
    - window @73: `GIQECQHQFRGRRWNCTTVSNSLAIFGPVLD`
    - Protein Wnt-3a
  - **P17553** max 0.984 (±0.000 across draws) at C91 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C91* C208* C158* C300* C310* C284* C80* C314*
    - window @76: `GIQECQHQFRGRRWNCTTIDDSLAIFGPVLD`
    - Proto-oncogene Wnt-3 (Proto-oncogene Int-4)
  - **P28465** max 0.961 (±0.000 across draws) at C76 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C76* C198* C148* C297* C307* C125* C65* C281*
    - window @61: `GAQECQHQFRGHRWNCSEVWQRNVFAHVIPT`
    - Protein Wnt-2 (dWnt-2)

## Domain_G-alpha

- probe test AUC **0.972** (val 0.967), u=0.0
- unit 739 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.79 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **P30679** max 0.990 (±0.000 across draws) at K309 — carries concept: **yes**, 8/8 top residues on it
    - top residues: K309* A308* A305* L313* D304* I312* Y320* Q303*
    - window @294: `YFPSFQGPKQDAEAAKRFILDMYTRMYTGCV`
    - Guanine nucleotide-binding protein subunit alpha-15 (G alpha-15) (G protein subunit alpha-15) (Epididymis tissue protein Li 17E) (Guanine nucleotide-binding protein subunit alpha-16) (G alpha-16) (G protein subunit alpha-16)
  - **P18064** max 0.980 (±0.000 across draws) at Y324 — carries concept: **yes**, 8/8 top residues on it
    - top residues: Y324* I320* K317* G316* S314* S315* E319* E321*
    - window @309: `DYQPVSSGKQEIEHAYEFVKKKFEELYYQNT`
    - Guanine nucleotide-binding protein alpha-1 subunit (GP-alpha-1)
  - **P50148** max 0.975 (±0.000 across draws) at A305 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A305* R306* L310* I309* A302* R300* Q299* P298*
    - window @290: `DYFPEYDGPQRDAQAAREFILKMFVDLNPDS`
    - Guanine nucleotide-binding protein G(q) subunit alpha (EC 3.6.5.-) (Guanine nucleotide-binding protein alpha-q)

## Modified residue_N6-succinyllysine

- probe test AUC **0.971** (val 0.961), u=0.0
- unit 2559 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.65 (p0.1 / median / p99.9)
- orientation +1; 3.4% of proteins carry the concept

  - **Q9M8R4** max 0.881 (±0.000 across draws) at K214 — carries concept: **no**, 0/8 top residues on it
    - top residues: K214 K114 K307 K198 K153 K107 K337 K81
    - window @199: `RILFLCGDYMEDYEVKVPFQSLQALGCQVDA`
    - Protein DJ-1 homolog D (AtDJ1D) (Lactoylglutathione lyase DJ1D) (EC 4.4.1.5)
  - **Q9QXY8** max 0.844 (±0.000 across draws) at K68 — carries concept: **no**, 0/8 top residues on it
    - top residues: K68 K67 K79 K37 K51 K47 K65 K38
    - window @53: `TSSRCPWEAVIFKTKKGMEVCAEAHQKWVEE`
    - C-C motif chemokine 7 (Monocyte chemoattractant protein 3) (Monocyte chemotactic protein 3) (MCP-3) (Small-inducible cytokine A7)
  - **P0AAN3** max 0.822 (±0.000 across draws) at K164 — carries concept: **no**, 0/8 top residues on it
    - top residues: K164 K252 K37 K129 K39 K44 K207 K103
    - window @149: `RIRATGTPAIQVNTGKGCHLDAQMIADAAPR`
    - Hydrogenase maturation factor HypB (Hydrogenase isoenzymes nickel incorporation protein HypB)

## Region_Basic motif

- probe test AUC **0.971** (val 0.991), u=0.0
- unit 3836 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.76 (p0.1 / median / p99.9)
- orientation +1; 1.2% of proteins carry the concept

  - **O09113** max 0.986 (±0.000 across draws) at R110 — carries concept: **no**, 0/8 top residues on it
    - top residues: R110 T109 R108 H107 F111 P113 T112 A114
    - window @95: `AGQQQGQQKQKRHRTRFTPAQLNELERSFAK`
    - Homeobox protein orthopedia
  - **P50207** max 0.973 (±0.000 across draws) at P264 — carries concept: **no**, 0/8 top residues on it
    - top residues: P264 V263 R262 K267 Y265 T266 K261 V268
    - window @249: `QPEVSSYRRGRKKRVPYTKVQLKELEKEYAA`
    - Homeobox protein Hox-C13
  - **Q8TEY5** max 0.973 (±0.000 across draws) at R235 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R235* R236* S234* K228* N227* K238* R223* Q232*
    - window @220: `KVRRKIRNKQSAQDSRRRKKEYIDGLESRVA`
    - Cyclic AMP-responsive element-binding protein 3-like protein 4 (cAMP-responsive element-binding protein 3-like protein 4) (Androgen-induced basic leucine zipper protein) (AIbZIP) (Attaching to CRE-like 1) (ATCE1) (Cyclic AMP-responsive element-binding protein 4) (CREB-4) (cAMP-responsive element-binding protein 4) (Transcript induced in spermiogenesis protein 40) (Tisp40) (hJAL) [Cleaved into: Processed cyclic AMP-responsive element-binding protein 3-like protein 4]

## Transit peptide_Chloroplast

- probe test AUC **0.966** (val 0.970), u=0.0
- unit 66 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.61 (p0.1 / median / p99.9)
- orientation +1; 1.5% of proteins carry the concept

  - **Q9SJ50** max 0.881 (±0.000 across draws) at S11 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S11* S7* H18* S10* M1* S15* P14* S12*
    - window @1: `MQQEALSFLSSSLPSLHHNFPSLSRL`
    - Protein SEEDLING LETHAL 1, chloroplastic (Mitochondrial transcription termination factor 3) (mTERF 3) (Protein EMBRYO DEFECTIVE 3114) (Transcription termination factor mTERF3)
  - **Q94BT2** max 0.841 (±0.000 across draws) at M1 — carries concept: **no**, 0/8 top residues on it
    - top residues: M1 L9 V13 L11 A12 C15 A14 V17
    - window @1: `MASSSSSLLILAVACF`
    - Auxin-induced in root cultures protein 12
  - **Q8H8C7** max 0.815 (±0.000 across draws) at A13 — carries concept: **no**, 0/8 top residues on it
    - top residues: A13 M1 A12 P11 A6 A14 T10 L19
    - window @1: `MASLTAALATPAAAALLLLVLLAAPASA`
    - Chitin elicitor-binding protein (CEBiP) (OsCEBiP) (Lysin motif-containing protein 1) (Os-LYP1)

## Motif_Switch 1

- probe test AUC **0.965** (val 0.976), u=0.0
- unit 1290 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.36 (p0.1 / median / p99.9)
- orientation +1; 0.6% of proteins carry the concept

  - **P30679** max 0.939 (±0.000 across draws) at E72 — carries concept: **no**, 0/8 top residues on it
    - top residues: E72 S71 E73 Y70 E74 R75 G69 K76
    - window @57: `TFIKQMRIIHGAGYSEEERKGFRPLVYQNIF`
    - Guanine nucleotide-binding protein subunit alpha-15 (G alpha-15) (G protein subunit alpha-15) (Epididymis tissue protein Li 17E) (Guanine nucleotide-binding protein subunit alpha-16) (G alpha-16) (G protein subunit alpha-16)
  - **P18064** max 0.932 (±0.000 across draws) at D67 — carries concept: **no**, 0/8 top residues on it
    - top residues: D67 G69 E68 F66 E70 L71 G65 K72
    - window @52: `STIFKQIKLLFQTGFDEGELKSYVPVIHANV`
    - Guanine nucleotide-binding protein alpha-1 subunit (GP-alpha-1)
  - **P50148** max 0.930 (±0.000 across draws) at D69 — carries concept: **no**, 0/8 top residues on it
    - top residues: D69 S68 E70 Y67 D71 K72 G66 R73
    - window @54: `TFIKQMRIIHGSGYSDEDKRGFTKLVYQNIF`
    - Guanine nucleotide-binding protein G(q) subunit alpha (EC 3.6.5.-) (Guanine nucleotide-binding protein alpha-q)

## Domain_bZIP

- probe test AUC **0.963** (val 0.964), u=0.0
- unit 24 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.59 (p0.1 / median / p99.9)
- orientation +1; 1.0% of proteins carry the concept

  - **Q84JS6** max 0.880 (±0.000 across draws) at Q292 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q292 N294 N295 H304 W296 R303 K291 A260
    - window @277: `GDKIALADATGLDQKQINNWFINQRKRHWKP`
    - Homeobox protein knotted-1-like 6 (Protein KNAT6)
  - **P47902** max 0.856 (±0.000 across draws) at Q197 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q197 K208 K199 A207 E172 I200 R205 E209
    - window @182: `RRKSELAANLGLTERQVKIWFQNRRAKERKV`
    - Homeobox protein CDX-1 (Caudal-type homeobox protein 1)
  - **P31270** max 0.852 (±0.000 across draws) at Q284 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q284 K286 K295 M294 I287 E259 V285 Q252
    - window @269: `EKRLQLSRMLNLTDRQVKIWFQNRRMKEKKI`
    - Homeobox protein Hox-A11 (Homeobox protein Hox-1I)

## Domain_PH

- probe test AUC **0.961** (val 0.892), u=0.0
- unit 2270 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.31 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **O75563** max 0.940 (±0.000 across draws) at K125 — carries concept: **yes**, 7/8 top residues on it
    - top residues: K125* L123* D129* K119* G121* P115 F132* G134*
    - window @110: `AAQDLPFVLKAGYLEKRRKDHSFLGFEWQKR`
    - Src kinase-associated phosphoprotein 2 (Pyk2/RAFTK-associated protein) (Retinoic acid-induced protein 70) (SKAP55 homolog) (SKAP-55HOM) (SKAP-HOM) (Src family-associated phosphoprotein 2) (Src kinase-associated phosphoprotein 55-related protein) (Src-associated adapter protein with PH and SH3 domains)
  - **Q8N4B1** max 0.922 (±0.000 across draws) at G22 — carries concept: **yes**, 6/8 top residues on it
    - top residues: G22* N20* A21* L24* K27* F10 F23* L8
    - window @7: `SLAFYATCDAPVDNAGFLYKKGGRHAAYHRR`
    - Sesquipedalian-1 (Ses1) (27 kDa inositol polyphosphate phosphatase-interacting protein A) (IPIP27A) (PH domain-containing endocytic trafficking adaptor 1)
  - **Q6ICB4** max 0.908 (±0.000 across draws) at F23 — carries concept: **yes**, 8/8 top residues on it
    - top residues: F23* L24* G22* G29* T26* H20* M21* G28*
    - window @8: `VAHYALSDSPADHMGFLRTWGGPGTPPTPSG`
    - Sesquipedalian-2 (Ses2) (27 kDa inositol polyphosphate phosphatase interacting protein B) (IPIP27B) (PH domain-containing endocytic trafficking adaptor 2)

## Compositional bias_Acidic residues

- probe test AUC **0.959** (val 0.963), u=0.0
- unit 5467 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.44 (p0.1 / median / p99.9)
- orientation +1; 3.7% of proteins carry the concept

  - **Q2WG76** max 1.031 (±0.000 across draws) at S112 — carries concept: **no**, 0/8 top residues on it
    - top residues: S112 S114 D113 D116 D111 E115 I118 E117
    - window @97: `LKNFPIQATISFYEDSDSEDEIEGLACENQS`
    - Protein ripply2
  - **P41391** max 0.838 (±0.000 across draws) at E351 — carries concept: **yes**, 8/8 top residues on it
    - top residues: E351* E349* E352* D348* E350* T347* L346* D353*
    - window @336: `ELDELDDMEELTDEEEEDEEEEAESQSPEPE`
    - Ran GTPase-activating protein 1 (Protein rna1)
  - **Q95Y72** max 0.821 (±0.000 across draws) at W57 — carries concept: **no**, 0/8 top residues on it
    - top residues: W57 W53 D55 D48 E32 E47 E29 F31
    - window @42: `RAEGEEDDVNVWEDNWDDETHESEFSKQLKE`
    - Probable 26S proteasome complex subunit dss-1 (Deleted in split hand/split foot protein 1 homolog)

## Motif_Nudix box

- probe test AUC **0.959** (val 0.965), u=0.0
- unit 2358 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.28 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **P15496** max 0.630 (±0.000 across draws) at A166 — carries concept: **no**, 0/8 top residues on it
    - top residues: A166 L151 V167 A162 D147 L149 G150 I163
    - window @151: `LKGKLDDKIKGAITAAVRKLDHELGIPEDET`
    - Isopentenyl-diphosphate delta-isomerase (EC 5.3.3.2) (Isopentenyl pyrophosphate isomerase) (IPP isomerase)
  - **P17618** max 0.598 (±0.000 across draws) at A65 — carries concept: **no**, 0/8 top residues on it
    - top residues: A65 L71 I67 T70 E72 G64 D66 V69
    - window @50: `AEVHAIHMAGAHAEGADIYVTLEPCSHYGKT`
    - Riboflavin biosynthesis protein RibD [Includes: Diaminohydroxyphosphoribosylaminopyrimidine deaminase (DRAP deaminase) (EC 3.5.4.26) (Riboflavin-specific deaminase); 5-amino-6-(5-phosphoribosylamino)uracil reductase (EC 1.1.1.193) (HTP reductase)]
  - **P53370** max 0.571 (±0.000 across draws) at I198 — carries concept: **yes**, 7/8 top residues on it
    - top residues: I198 E191* E195* G197* T187* T196* R190* V189*
    - window @183: `DIGDTAVREVFEETGIKSEFRSVLSIRQQHT`
    - Nudix hydrolase 6 (Antisense basic fibroblast growth factor) (FAD diphosphatase NUDT6) (EC 3.6.1.18) (NADH pyrophosphatase NUDT6) (EC 3.6.1.22) (Nucleoside diphosphate-linked moiety X motif 6) (Nudix motif 6) (Protein GFG)

## Domain_K-box

- probe test AUC **0.958** (val 0.960), u=0.0
- unit 9870 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.53 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **Q8K0X8** max 0.951 (±0.000 across draws) at E263 — carries concept: **no**, 0/8 top residues on it
    - top residues: E263 N268 F270 V266 R256 K264 I271 L274
    - window @248: `EELVHQLARRDELEFEKEVKNSFITVLIEVQ`
    - Fasciculation and elongation protein zeta-1 (Zygin I) (Zygin-1)
  - **Q9Z104** max 0.948 (±0.000 across draws) at A230 — carries concept: **no**, 0/8 top residues on it
    - top residues: A230 E237 M227 H223 Q216 R244 E235 R233
    - window @215: `EQNAVLQRHTQSMSSARERLEQELALEERRT`
    - SWI/SNF-related matrix-associated actin-dependent regulator of chromatin subfamily E member 1-related (SMARCE1-related protein) (BRCA2-associated factor 35) (HMG box-containing protein 20B) (Structural DNA-binding protein BRAF35)
  - **P08057** max 0.933 (±0.000 across draws) at K119 — carries concept: **no**, 0/8 top residues on it
    - top residues: K119 I124 E126 E112 I127 E117 N131 L130
    - window @104: `ARVDKVDEERYDVEAKVTKNITEIADLNQKI`
    - Troponin I, cardiac muscle (Cardiac troponin I)

## Domain_MPN

- probe test AUC **0.954** (val 0.949), u=0.0
- unit 399 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.55 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P43588** max 0.957 (±0.000 across draws) at E56 — carries concept: **yes**, 8/8 top residues on it
    - top residues: E56* E48* M50* L54* F57* G51* G55* M53*
    - window @41: `GRAGVPMEVMGLMLGEFVDDYTVNVVDVFAM`
    - Ubiquitin C-terminal hydrolase RPN11 (EC 3.4.19.12) (26S proteasome regulatory subunit RPN11) (Protein MPR1)
  - **A0A8M3B525** max 0.923 (±0.000 across draws) at M56 — carries concept: **yes**, 8/8 top residues on it
    - top residues: M56* E62* G57* N66* D64* I60* V55* L58*
    - window @41: `LVCMNHALSTEKEEVMGLCIGEVDTNRIVHI`
    - Lys-63-specific deubiquitinase (EC 3.4.19.-)
  - **P46737** max 0.903 (±0.000 across draws) at E58 — carries concept: **yes**, 8/8 top residues on it
    - top residues: E58* V62* T68* K65* Y54* D67* M59* Q63*
    - window @43: `NDDIRSDSKFTYTGTEMRTVQEKMDTIRIVH`
    - Lys-63-specific deubiquitinase BRCC36 (EC 3.4.19.-) (BRCA1-A complex subunit BRCC36) (BRCA1/BRCA2-containing complex subunit 3) (BRCA1/BRCA2-containing complex subunit 36) (BRISC complex subunit BRCC36)

## Transit peptide_any

- probe test AUC **0.952** (val 0.953), u=0.0
- unit 2499 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.74 (p0.1 / median / p99.9)
- orientation +1; 5.0% of proteins carry the concept

  - **Q94519** max 0.926 (±0.000 across draws) at I26 — carries concept: **no**, 0/8 top residues on it
    - top residues: I26 G25 A18 A23 Q29 V22 Q31 M35
    - window @11: `SRLAATLAPRRVASGILIQSQASRMMHRIAV`
    - Acyl carrier protein, mitochondrial (ACP) (mtACP) (NADH dehydrogenase (ubiquinone) acyl carrier protein) (NADH-ubiquinone oxidoreductase 9.6 kDa subunit) (NADH-ubiquinone oxidoreductase acyl-carrier subunit)
  - **Q9UJA2** max 0.923 (±0.000 across draws) at C41 — carries concept: **no**, 0/8 top residues on it
    - top residues: C41 L42 C40 W32 C31 P39 W49 A46
    - window @26: `SKRRACWALLPPVPCCLGCLAERWRLRPAAL`
    - Cardiolipin synthase (CMP-forming) (CLS) (EC 2.7.8.41) (Protein GCD10 homolog)
  - **Q8BGY7** max 0.899 (±0.000 across draws) at P35 — carries concept: **no**, 0/8 top residues on it
    - top residues: P35 H28 Q21 W30 K22 L37 T8 E19
    - window @20: `AQKARLFDHHWRIKGPLLVHRGEYRVAWTPH`
    - Mitochondrial inner membrane scaffold 1 (Protein FAM210A)

## Domain_THD

- probe test AUC **0.950** (val 0.931), u=0.0
- unit 1674 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.52 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P51749** max 0.996 (±0.000 across draws) at G144 — carries concept: **yes**, 8/8 top residues on it
    - top residues: G144* Y146* V137* Y145* N150* L138* K143* T147*
    - window @129: `EASSKTTSVLQWAPKGYYTLSNNLVTLENGK`
    - CD40 ligand (CD40-L) (Tumor necrosis factor ligand superfamily member 5) (CD antigen CD154) [Cleaved into: CD40 ligand, membrane form; CD40 ligand, soluble form (sCD40L)]
  - **O43508** max 0.992 (±0.000 across draws) at R137 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R137* A136* I138* E135* G132* N139* E134* S141*
    - window @122: `AQAGVDGTVSGWEEARINSSSPLRYNRQIGE`
    - Tumor necrosis factor ligand superfamily member 12 (APO3 ligand) (TNF-related weak inducer of apoptosis) (TWEAK) [Cleaved into: Tumor necrosis factor ligand superfamily member 12, membrane form; Tumor necrosis factor ligand superfamily member 12, secreted form]
  - **P36940** max 0.982 (±0.000 across draws) at Y163 — carries concept: **yes**, 8/8 top residues on it
    - top residues: Y163* G164* D161* L157* W159* T162* E160* L167*
    - window @148: `GNPRSRSIPLEWEDTYGTALISGVKYKKGGL`
    - Tumor necrosis factor ligand superfamily member 6 (CD95 ligand) (CD95-L) (Fas antigen ligand) (Fas ligand) (FasL) (CD antigen CD178) [Cleaved into: Tumor necrosis factor ligand superfamily member 6, membrane form; Tumor necrosis factor ligand superfamily member 6, soluble form (Receptor-binding FasL ectodomain) (Soluble Fas ligand) (sFasL); ADAM10-processed FasL form (APL); FasL intracellular domain (FasL ICD) (SPPL2A-processed FasL form) (SPA)]

## Transit peptide_Mitochondrion

- probe test AUC **0.950** (val 0.940), u=0.0
- unit 2499 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.74 (p0.1 / median / p99.9)
- orientation +1; 3.4% of proteins carry the concept

  - **Q94519** max 0.926 (±0.000 across draws) at I26 — carries concept: **no**, 0/8 top residues on it
    - top residues: I26 G25 A18 A23 Q29 V22 Q31 M35
    - window @11: `SRLAATLAPRRVASGILIQSQASRMMHRIAV`
    - Acyl carrier protein, mitochondrial (ACP) (mtACP) (NADH dehydrogenase (ubiquinone) acyl carrier protein) (NADH-ubiquinone oxidoreductase 9.6 kDa subunit) (NADH-ubiquinone oxidoreductase acyl-carrier subunit)
  - **Q9UJA2** max 0.923 (±0.000 across draws) at C41 — carries concept: **no**, 0/8 top residues on it
    - top residues: C41 L42 C40 W32 C31 P39 W49 A46
    - window @26: `SKRRACWALLPPVPCCLGCLAERWRLRPAAL`
    - Cardiolipin synthase (CMP-forming) (CLS) (EC 2.7.8.41) (Protein GCD10 homolog)
  - **Q8BGY7** max 0.899 (±0.000 across draws) at P35 — carries concept: **no**, 0/8 top residues on it
    - top residues: P35 H28 Q21 W30 K22 L37 T8 E19
    - window @20: `AQKARLFDHHWRIKGPLLVHRGEYRVAWTPH`
    - Mitochondrial inner membrane scaffold 1 (Protein FAM210A)

## Region_Alpha-1

- probe test AUC **0.950** (val 0.961), u=0.0
- unit 5775 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.20 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P11686** max 0.816 (±0.000 across draws) at L101 — carries concept: **no**, 0/8 top residues on it
    - top residues: L101 V103 G100 T99 V102 D105 Y104 I111
    - window @86: `EHLVTTATFSIGSTGLVVYDYQQLLIAYKPA`
    - Surfactant protein C (SP-C) (Pulmonary surfactant-associated protein C) (Pulmonary surfactant-associated proteolipid SPL(Val)) (SP5)
  - **Q9Y287** max 0.802 (±0.000 across draws) at A138 — carries concept: **no**, 0/8 top residues on it
    - top residues: A138 E136 F137 D141 D139 D148 V146 I130
    - window @123: `EEEEVEFISVPVPEFADSDPANIVHDFNKKL`
    - Integral membrane protein 2B (Immature BRI2) (imBRI2) (Protein E25B) (Transmembrane protein BRI) (Bri) [Cleaved into: BRI2, membrane form (Mature BRI2) (mBRI2); BRI2 intracellular domain (BRI2 ICD); BRI2C, soluble form; Bri23 peptide (Bri2-23) (ABri23) (C-terminal peptide) (P23 peptide)]
  - **Q9CQS6** max 0.749 (±0.000 across draws) at S60 — carries concept: **no**, 0/8 top residues on it
    - top residues: S60 T62 I63 C58 T61 S73 S59 F64
    - window @45: `QQNTATINIHSGSCSSTTIFDYKHGYIASRV`
    - Gastrokine-2 (Blottin)

## Domain_SH3

- probe test AUC **0.948** (val 0.920), u=0.0
- unit 4014 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.61 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **O55033** max 0.940 (±0.000 across draws) at D170 — carries concept: **no**, 0/8 top residues on it
    - top residues: D170 A169 E168 Y164 K63 E167 S61 N70
    - window @155: `GQIGWFPSNYVLEEADEAAAEAPSFLSLRRG`
    - Cytoplasmic protein NCK2 (Growth factor receptor-bound protein 4) (NCK adaptor protein 2) (Nck-2) (SH2/SH3 adaptor protein NCK-beta)
  - **Q8K352** max 0.908 (±0.000 across draws) at A178 — carries concept: **yes**, 2/8 top residues on it
    - top residues: A178* Q169 G172 A236 E235 F174* T171 Y170
    - window @163: `EESPAPQYTGPFCGRARVHTDFTPSPYDHDS`
    - SAM and SH3 domain-containing protein 3 (SH3 protein expressed in lymphocytes)
  - **Q63768** max 0.896 (±0.000 across draws) at N298 — carries concept: **no**, 0/8 top residues on it
    - top residues: N298 D295 L294 Q297 Q296 S194 Y190 R241
    - window @283: `RGHFPFTHVRLLDQQNPEEDFS`
    - Adapter molecule crk (Proto-oncogene c-Crk) (p38)

## Region_Helix-loop-helix motif

- probe test AUC **0.947** (val 0.960), u=0.0
- unit 6872 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.52 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **Q07279** max 0.969 (±0.000 across draws) at L298 — carries concept: **no**, 0/8 top residues on it
    - top residues: L298 E299 S302 R300 E297 E304 L301 S303
    - window @283: `CRKRKLETIVQLERELERLSSERERLLRARG`
    - Transcription factor NF-E2 45 kDa subunit (Leucine zipper protein NF-E2) (Nuclear factor, erythroid-derived 2 45 kDa subunit) (p45 NF-E2)
  - **Q8TEY5** max 0.816 (±0.000 across draws) at V249 — carries concept: **no**, 0/8 top residues on it
    - top residues: V249 A250 E246 R248 L245 A251 S247 C252
    - window @234: `SRRRKKEYIDGLESRVAACSAQNQELQKKVQ`
    - Cyclic AMP-responsive element-binding protein 3-like protein 4 (cAMP-responsive element-binding protein 3-like protein 4) (Androgen-induced basic leucine zipper protein) (AIbZIP) (Attaching to CRE-like 1) (ATCE1) (Cyclic AMP-responsive element-binding protein 4) (CREB-4) (cAMP-responsive element-binding protein 4) (Transcript induced in spermiogenesis protein 40) (Tisp40) (hJAL) [Cleaved into: Processed cyclic AMP-responsive element-binding protein 3-like protein 4]
  - **Q5JUK2** max 0.800 (±0.000 across draws) at R87 — carries concept: **no**, 0/8 top residues on it
    - top residues: R87 G85 R86 E88 D84 P81 F83 A91
    - window @72: `SCERLRALLPQFDGRREDMASVLEMSVQFLR`
    - Spermatogenesis- and oogenesis-specific basic helix-loop-helix-containing protein 1

## Domain_RRM

- probe test AUC **0.947** (val 0.944), u=0.0
- unit 7471 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.42 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **Q12046** max 0.864 (±0.000 across draws) at S178 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S178* I173* V176* K179* R174* R172* E177* Y175*
    - window @163: `VFSRLGDIDRIRYVESKNCGFVKFKYQANAE`
    - Pre-mRNA-splicing factor CWC2 (Complexed with CEF1 protein 2) (PRP19-associated complex protein 40) (Synthetic lethal with CLF1 protein 3)
  - **Q9Z1D1** max 0.849 (±0.000 across draws) at D273 — carries concept: **yes**, 8/8 top residues on it
    - top residues: D273* K272* A271* K274* G277* S279* T275* I268*
    - window @258: `LFRPFGSISRIYLAKDKTTGQSKGFAFISFH`
    - Eukaryotic translation initiation factor 3 subunit G (eIF3g) (Eukaryotic translation initiation factor 3 RNA-binding subunit) (eIF-3 RNA-binding subunit) (Eukaryotic translation initiation factor 3 subunit 4) (eIF-3-delta) (eIF3 p42) (eIF3 p44)
  - **Q9D883** max 0.843 (±0.000 across draws) at C102 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C102* D103* M99* N104* L105* D107* V101* G106*
    - window @87: `TEMEEKYGEVEEMNVCDNLGDHLVGNVYVKF`
    - Splicing factor U2AF 35 kDa subunit (U2 auxiliary factor 35 kDa subunit) (U2 snRNP auxiliary factor small subunit)

## Domain_GST N-terminal

- probe test AUC **0.945** (val 0.983), u=0.0
- unit 1229 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.59 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P36156** max 0.955 (±0.000 across draws) at I288 — carries concept: **no**, 0/8 top residues on it
    - top residues: I288 R296 Y291 I295 L290 T284 V294 F297
    - window @273: `LGEFFTVGDQLTEADIRLYTTVIRFDPVYVQ`
    - Glutathione S-transferase omega-like 2 (EC 2.5.1.18) (Extracellular mutant protein 4) (Glutathione-dependent dehydroascorbate reductase) (EC 1.8.5.1)
  - **O64471** max 0.934 (±0.000 across draws) at L199 — carries concept: **no**, 0/8 top residues on it
    - top residues: L199 S194 L195 F198 A197 I203 F205 L204
    - window @184: `QKFLFEDRPSSLDAFLLSHILFIIQALPVTS`
    - Mitochondrial outer membrane import complex protein METAXIN
  - **Q8LE52** max 0.922 (±0.000 across draws) at Y204 — carries concept: **yes**, 0/8 top residues on it
    - top residues: Y204 S193 A194 L203 H205 A200 L197 M206
    - window @189: `GEKISAADLSLAPKLYHMKIALGHYKNWSVP`
    - Glutathione S-transferase DHAR3, chloroplastic (EC 2.5.1.18) (Chloride intracellular channel homolog 3) (CLIC homolog 3) (Glutathione-dependent dehydroascorbate reductase 3) (AtDHAR3) (ChlDHAR) (GSH-dependent dehydroascorbate reductase 3) (EC 1.8.5.1)

## Modified residue_N6-acetyllysine

- probe test AUC **0.945** (val 0.956), u=0.0
- unit 8909 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.43 (p0.1 / median / p99.9)
- orientation +1; 7.6% of proteins carry the concept

  - **P38143** max 0.853 (±0.000 across draws) at K130 — carries concept: **no**, 0/8 top residues on it
    - top residues: K130 K26 K52 K11 K162 K56 K14 K24
    - window @115: `KAGLLGFKGIKWNFEKFLVDSNGKVVQRFSS`
    - Glutathione peroxidase-like peroxiredoxin 2 (EC 1.11.1.24) (Glutathione peroxidase homolog 2) (GPx 2)
  - **P42565** max 0.721 (±0.000 across draws) at K160 — carries concept: **no**, 0/8 top residues on it
    - top residues: K160 K133 K169 K178 K259 K325 K205 K277
    - window @145: `PFLRFGRSDPFLRFGKSDPFLRFGKSDPFLR`
    - FMRFamide-related neuropeptides [Cleaved into: EFFPL-amide; GDPFLRF-amide 1; GDPFLRF-amide 2; GDPFLRF-amide 3; GDPFLRF-amide 4; GDPFLRF-amide 5; GDPFLRF-amide 6; GDPFLRF-amide 7; SDPFLRF-amide 1; SDPFLRF-amide 2; SDPFLRF-amide 3; SDPFLRF-amide 4; SDPFLRF-amide 5; SDPFLRF-amide 6; SDPYLRF-amide; SDPFFRF-amide; SKPYMRF-amide; SSFPRY-amide; HDYMRF-amide]
  - **Q91Z92** max 0.699 (±0.000 across draws) at K150 — carries concept: **no**, 0/8 top residues on it
    - top residues: K150 K131 K2 K50 K189 K285 K297 K321
    - window @135: `MLTWLDERVDFEFVLKADDDSFARLDAILVD`
    - Beta-1,3-galactosyltransferase 6 (Beta-1,3-GalTase 6) (Beta3Gal-T6) (Beta3GalT6) (EC 2.4.1.134) (GAG GalTII) (Galactosyltransferase II) (Galactosylxylosylprotein 3-beta-galactosyltransferase) (UDP-Gal:betaGal beta 1,3-galactosyltransferase polypeptide 6)

## Domain_CTCK

- probe test AUC **0.940** (val 0.934), u=0.0
- unit 9418 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.27 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q19AV6** max 0.951 (±0.000 across draws) at A45 — carries concept: **no**, 0/8 top residues on it
    - top residues: A45 F38 S41 L34 L46 A42 G39 S40
    - window @30: `YLLSLKFLFGSSATQALDLVDRQSITLISSP`
    - Zinc finger SWIM domain-containing protein 7 (SWIM domain-containing and Srs2-interacting protein 1 homolog) (SWIM-type zinc finger domain-containing protein 7)
  - **P56851** max 0.473 (±0.000 across draws) at H78 — carries concept: **no**, 0/8 top residues on it
    - top residues: H78 I79 S72 E77 S82 I76 K75 I71
    - window @63: `KSSHMFIYISWYKIEHICTSDNWMDRFRNAY`
    - Epididymal secretory protein E3-beta (Human epididymis-specific protein 3-beta) (HE3-beta)
  - **A5HAK0** max 0.468 (±0.000 across draws) at V83 — carries concept: **no**, 0/8 top residues on it
    - top residues: V83 G86 T82 T85 G88 H79 S100 C84
    - window @68: `EVNTFIQANGNHVRTVCTGGGTRQTDNRDLY`
    - Ribonuclease-like 3 (RNase ZF-3) (RNase-like 3) (ZF-RNase-3) (EC 3.1.27.-) (Dr-RNase 1) [Cleaved into: N-terminal peptide; LF-ZF3]

## Domain_SH2

- probe test AUC **0.939** (val 0.936), u=0.0
- unit 6699 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.58 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q12517** max 1.048 (±0.000 across draws) at D151 — carries concept: **no**, 0/8 top residues on it
    - top residues: D151 Y140 G156 N146 N149 I143 Y138 P150
    - window @136: `DIYNYGLIILNRINPDNFSMGIVPNSVVNKR`
    - mRNA-decapping enzyme subunit 1
  - **O14543** max 0.913 (±0.000 across draws) at G99 — carries concept: **yes**, 8/8 top residues on it
    - top residues: G99* C97* E98* Q112* S101* Q96* L123* G100*
    - window @84: `VKTQSGTKNLRIQCEGGSFSLQSDPRSTQPV`
    - Suppressor of cytokine signaling 3 (SOCS-3) (Cytokine-inducible SH2 protein 3) (CIS-3) (STAT-induced STAT inhibitor 3) (SSI-3)
  - **Q96JZ2** max 0.887 (±0.000 across draws) at D86 — carries concept: **yes**, 8/8 top residues on it
    - top residues: D86* L85* V82* L84* G88* M91* H99* T100*
    - window @71: `YKAQSSCCHFMVKLLDDGTFMIPGEKVAHTS`
    - Hematopoietic SH2 domain-containing protein (Hematopoietic SH2 protein) (Adaptor in lymphocytes of unknown function X)

## Modified residue_Phosphothreonine

- probe test AUC **0.939** (val 0.934), u=0.0
- unit 9915 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.57 (p0.1 / median / p99.9)
- orientation +1; 9.0% of proteins carry the concept

  - **Q99757** max 0.854 (±0.000 across draws) at T135 — carries concept: **no**, 0/8 top residues on it
    - top residues: T135 T122 T51 T79 T43 T54 T34 T55
    - window @120: `DHTDLAIEYEVSAVPTVLAMKNGDVVDKFVG`
    - Thioredoxin, mitochondrial (MTRX) (Mt-Trx) (Thioredoxin-2)
  - **Q13825** max 0.811 (±0.000 across draws) at T175 — carries concept: **no**, 0/8 top residues on it
    - top residues: T175 T126 T221 T73 T210 T303 T315 T318
    - window @160: `KIRAVINDIANLPVPTIAAIDGLALGGGLEL`
    - Methylglutaconyl-CoA hydratase, mitochondrial (3-MG-CoA hydratase) (EC 4.2.1.18) (AU-specific RNA-binding enoyl-CoA hydratase) (AU-binding protein/enoyl-CoA hydratase) (Itaconyl-CoA hydratase) (EC 4.2.1.56)
  - **P51452** max 0.782 (±0.000 across draws) at T57 — carries concept: **no**, 0/8 top residues on it
    - top residues: T57 T84 T34 T133 T93 T73 S152 S149
    - window @42: `ASVAQDIPKLQKLGITHVLNAAEGRSFMHVN`
    - Dual specificity protein phosphatase 3 (EC 3.1.3.16) (EC 3.1.3.48) (Dual specificity protein phosphatase VHR) (Vaccinia H1-related phosphatase) (VHR)

## Domain_C-type lectin

- probe test AUC **0.938** (val 0.931), u=0.0
- unit 4486 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.60 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **Q8IWL2** max 0.979 (±0.000 across draws) at W211 — carries concept: **yes**, 8/8 top residues on it
    - top residues: W211* C224* E222* E226* P216* Q223* G218* R219*
    - window @196: `GDFRYSDGTPVNYTNWYRGEPAGRGKEQCVE`
    - Pulmonary surfactant-associated protein A1 (PSP-A) (PSPA) (SP-A) (SP-A1) (35 kDa pulmonary surfactant-associated protein) (Alveolar proteinosis protein) (Collectin-4)
  - **Q3SXB8** max 0.969 (±0.000 across draws) at N235 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N235* W229* E241* C243* D242* N227* E240* R230*
    - window @220: `RSPMQTFNKWRSGEPNNAYDEEDCVEMVASG`
    - Collectin-11 (Collectin kidney protein 1) (CL-K1)
  - **Q9H2X3** max 0.915 (±0.000 across draws) at W355 — carries concept: **yes**, 8/8 top residues on it
    - top residues: W355* C368* E366* G358* N365* P360* N362* N361*
    - window @340: `QWVDGSPLSPSFQRYWNSGEPNNSGNEDCAE`
    - C-type lectin domain family 4 member M (CD209 antigen-like protein 1) (DC-SIGN-related protein) (DC-SIGNR) (Dendritic cell-specific ICAM-3-grabbing non-integrin 2) (DC-SIGN2) (Liver/lymph node-specific ICAM-3-grabbing non-integrin) (L-SIGN) (CD antigen CD299)

## Modified residue_Phosphotyrosine

- probe test AUC **0.937** (val 0.933), u=0.0
- unit 1775 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.50 (p0.1 / median / p99.9)
- orientation +1; 3.6% of proteins carry the concept

  - **O43805** max 0.912 (±0.000 across draws) at Y82 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y82 Y11 Q3 M1 G5 A6 A7 T2
    - window @67: `SRNEFDRTIAETEAAYLKILESSQTLLSVLK`
    - Microtubule nucleation factor SSNA1 (Nuclear autoantigen of 14 kDa) (Sjoegren syndrome nuclear autoantigen 1)
  - **Q9NYV7** max 0.797 (±0.000 across draws) at Y103 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y103 Y239 Y266 Y149 Y176 Y71 Y76 Y14
    - window @88: `FNILTFWLNSLLTVFYCIKVSSFTHHIFLWL`
    - Taste receptor type 2 member 16 (T2R16)
  - **Q921J2** max 0.746 (±0.000 across draws) at Y81 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y81 Y85 Y54 Y74 Y67 Y35 Y131 Y14
    - window @66: `EYSIFPQTYSIDINGYILVYSVTSIKSFEVI`
    - GTP-binding protein Rheb (EC 3.6.5.-) (Ras homolog enriched in brain)

## Domain_Orange

- probe test AUC **0.937** (val 0.945), u=0.0
- unit 3993 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.46 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q8K2H1** max 0.956 (±0.000 across draws) at L352 — carries concept: **no**, 0/8 top residues on it
    - top residues: L352 G356 L363 C359 L348 I355 V360 I367
    - window @337: `DPSLEKSVQFALRQNLHEIGERCVEELKRFI`
    - Periphilin-1
  - **Q6AVI1** max 0.889 (±0.000 across draws) at L65 — carries concept: **no**, 0/8 top residues on it
    - top residues: L65 A69 A72 L68 Q75 P86 I71 M82
    - window @50: `KVEECARNQAKLQHNLMYLAAIADSQPPQTA`
    - GRF-interacting factor 1 (OsGIF1) (Protein ANGUSTIFOLIA 3 homolog) (Protein MAKIBA 3)
  - **Q96G25** max 0.842 (±0.000 across draws) at L56 — carries concept: **no**, 0/8 top residues on it
    - top residues: L56 I77 V80 L79 P78 S82 V75 I76
    - window @41: `TWPSVLDSFALLSGQLNTLNKVLKHEKTPLF`
    - Mediator of RNA polymerase II transcription subunit 8 (Activator-recruited cofactor 32 kDa component) (ARC32) (Mediator complex subunit 8)

## Domain_PB1

- probe test AUC **0.937** (val 0.943), u=0.0
- unit 4005 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.45 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **O00273** max 0.924 (±0.000 across draws) at Q31 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q31 V34 H32 E30 G33 A35 S28 R29
    - window @16: `RTLKPCLLRRNYSREQHGVAASCLEDLRSKA`
    - DNA fragmentation factor subunit alpha (DNA fragmentation factor 45 kDa subunit) (DFF-45) (Inhibitor of CAD) (ICAD)
  - **O54786** max 0.897 (±0.000 across draws) at Q31 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q31 V34 D30 H32 G33 A35 R29 S28
    - window @16: `RPLKPCLLRRNHSRDQHGVAASSLEELRSKA`
    - DNA fragmentation factor subunit alpha (DNA fragmentation factor 45 kDa subunit) (DFF-45) (Inhibitor of CAD) (ICAD)
  - **Q9M1R4** max 0.850 (±0.000 across draws) at D99 — carries concept: **yes**, 8/8 top residues on it
    - top residues: D99* I98* L101* R96* K97* I94* L100* S102*
    - window @84: `YVKVNMEGVPIGRKIDLLSLNGYHDLITTLD`
    - Auxin-responsive protein IAA30 (Indoleacetic acid-induced protein 30)

## Domain_Ig-like C1-type

- probe test AUC **0.934** (val 0.965), u=0.0
- unit 2641 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.71 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **Q6U7R4** max 0.952 (±0.000 across draws) at T261 — carries concept: **no**, 0/8 top residues on it
    - top residues: T261 S248 T239 T257 N242 T254 T258 S250
    - window @246: `LPSTSQLTTQKTTLTTSESLQKTTKSHQINS`
    - T-cell immunoglobulin and mucin domain-containing protein 4 (TIMD-4) (Spleen, mucin-containing, knockout of lymphotoxin protein) (SMUCKLER) (T-cell immunoglobulin mucin receptor 4) (TIM-4) (T-cell membrane protein 4)
  - **Q29983** max 0.938 (±0.000 across draws) at L89 — carries concept: **yes**, 0/8 top residues on it
    - top residues: L89 D83 K175 W82 G91 G78 E85 A73
    - window @74: `EDVLGNKTWDRETRDLTGNGKDLRMTLAHIK`
    - MHC class I polypeptide-related sequence A (MIC-A)
  - **Q3U497** max 0.926 (±0.000 across draws) at V140 — carries concept: **no**, 0/8 top residues on it
    - top residues: V140 G142 D145 W137 D141 P138 V147 S143
    - window @125: `GKDTMSTSNQLPWPTVDGSTDMVSSDLQKRT`
    - CMRF35-like molecule 7 (CLM-7) (CD300 antigen-like family member B) (Immune receptor expressed on myeloid cells 3) (IREM-3) (Leukocyte mono-Ig-like receptor 5) (CD antigen CD300b)

## Glycosylation_any

- probe test AUC **0.927** (val 0.922), u=0.0
- unit 5575 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.41 (p0.1 / median / p99.9)
- orientation +1; 16.3% of proteins carry the concept

  - **Q8BWU1** max 0.820 (±0.000 across draws) at N107 — carries concept: **yes**, 1/8 top residues on it
    - top residues: N107* N2 W117 W119 R86 L79 R87 S83
    - window @92: `GELGLEDDENGAMGGNGTDRGVYSYWAWTSG`
    - Shadow of prion protein (Protein shadoo)
  - **Q9R0L9** max 0.800 (±0.000 across draws) at N33 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N33* N120* N26* N69* N146* N75* N103* N98*
    - window @18: `LCVSAAQPNITTLAPNVTEVPTTTTKVVPTT`
    - Sialomucin core protein 24 (MUC-24) (Endolyn) (Multi-glycosylated core protein 24) (MGC-24) (MGC-24v) (CD antigen CD164)
  - **P48145** max 0.776 (±0.000 across draws) at N25 — carries concept: **yes**, 3/8 top residues on it
    - top residues: N25* N13* N3* S5 S22 Q187 R185 E182
    - window @10: `WPANASGPDPALSCSNASTLAPLPAPLAVAV`
    - Neuropeptides B/W receptor type 1 (G protein-coupled receptor 7)

## Domain_HTH myb-type 1

- probe test AUC **0.922** (val 0.934), u=0.0
- unit 5656 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.18 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q8GV05** max 0.653 (±0.000 across draws) at V23 — carries concept: **no**, 0/8 top residues on it
    - top residues: V23 D19 H18 S20 L17 E27 K14 F30
    - window @8: `RRRKQHKIALHDSEEVSSIEWEFINMTEQEE`
    - Transcription factor TRY (Protein TRIPTYCHON)
  - **Q9SCU7** max 0.587 (±0.000 across draws) at G10 — carries concept: **yes**, 8/8 top residues on it
    - top residues: G10* P16* K14* K13* W17* G11* V12* G15*
    - window @1: `MVRPPCCDKGGVKKGPWTPEEDIIL`
    - Transcription factor MYB30 (Myb-related protein 30) (AtMYB30)
  - **O23160** max 0.577 (±0.000 across draws) at P15 — carries concept: **yes**, 8/8 top residues on it
    - top residues: P15* K13* M9* I12* W16* N8* G14* E10*
    - window @1: `MSNPTRKNMERIKGPWSPEEDDLLQRLVQK`
    - Transcription factor MYB73 (Myb-related protein 73) (AtMYB73)

## Domain_TSP type-1

- probe test AUC **0.922** (val 0.929), u=0.0
- unit 9380 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.36 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **O00622** max 1.025 (±0.000 across draws) at R265 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R265* C267* I266* V269* E268* R270* E263* P271*
    - window @250: `RVTNDNPECRLVKETRICEVRPCGQPVYSSL`
    - CCN family member 1 (Cellular communication network factor 1) (Cysteine-rich angiogenic inducer 61) (Insulin-like growth factor-binding protein 10) (IBP-10) (IGF-binding protein 10) (IGFBP-10) (Protein CYR61) (Protein GIG1)
  - **P18406** max 1.024 (±0.000 across draws) at R263 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R263* C265* I264* V267* E266* R268* E261* P269*
    - window @248: `RVTNDNPECRLVKETRICEVRPCGQPVYSSL`
    - CCN family member 1 (3CH61) (Cellular communication network factor 1) (Cysteine-rich angiogenic inducer 61) (Insulin-like growth factor-binding protein 10) (IBP-10) (IGF-binding protein 10) (IGFBP-10) (Protein CYR61)
  - **Q9R1E9** max 1.004 (±0.000 across draws) at R233 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R233* C235* M236* L234* V237* Q231* R238* P239*
    - window @218: `RVTNDNTFCRLEKQSRLCMVRPCEADLEENI`
    - CCN family member 2 (Cellular communication network factor 2) (Connective tissue growth factor) (Connective tissue growth-related protein)

## Modified residue_Phosphoserine

- probe test AUC **0.919** (val 0.918), u=0.0
- unit 2996 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.60 (p0.1 / median / p99.9)
- orientation +1; 25.4% of proteins carry the concept

  - **P46683** max 0.878 (±0.000 across draws) at S51 — carries concept: **yes**, 0/8 top residues on it
    - top residues: S51 S49 S101 S137 S27 S47 S42 S5
    - window @36: `VSPELLSTCKESESDSTALHMAAANGHIETV`
    - Ankyrin repeat-containing protein YAR1
  - **P50171** max 0.846 (±0.000 across draws) at S148 — carries concept: **yes**, 0/8 top residues on it
    - top residues: S148 S19 S154 S153 S169 S240 S100 S9
    - window @133: `TQAAAQALVSSGGRGSIINISSIIGKVGNIG`
    - (3R)-3-hydroxyacyl-CoA dehydrogenase (EC 1.1.1.n12) (17-beta-hydroxysteroid dehydrogenase 8) (17-beta-HSD 8) (3-ketoacyl-[acyl-carrier-protein] reductase alpha subunit) (KAR alpha subunit) (3-oxoacyl-[acyl-carrier-protein] reductase) (Estradiol 17-beta-dehydrogenase 8) (EC 1.1.1.62) (Protein Ke6) (Ke-6) (Testosterone 17-beta-dehydrogenase 8) (EC 1.1.1.239)
  - **Q93V58** max 0.812 (±0.000 across draws) at S295 — carries concept: **yes**, 1/8 top residues on it
    - top residues: S295 S292 S261* S118 S249 S274 S116 S259
    - window @280: `FTAPECCLGITYSGRSADTWAVGVTLYCMIL`
    - Serine/threonine-protein kinase GRIK1 (EC 2.7.11.1) (Protein GEMINIVIRUS REP INTERACTING KINASE 1) (Protein GRIK1) (SnRK1-activating protein kinase 2) (AtSnAK2)

## Domain_IGFBP N-terminal

- probe test AUC **0.915** (val 0.901), u=0.0
- unit 9743 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.51 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **P05484** max 0.829 (±0.000 across draws) at K52 — carries concept: **no**, 0/8 top residues on it
    - top residues: K52 G50 S54 G48 R55 C46 R45 M57
    - window @37: `TTKLSTSTRCKGKGAKCSRLMYDCCTGSCRS`
    - Omega-conotoxin MVIIA (SNX-111) (Ziconotide)
  - **Q9R1E9** max 0.737 (±0.000 across draws) at V45 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V45* S46* A43* G44* L47* P42* F82* R40*
    - window @30: `QCQCAAEAAPRCPAGVSLVLDGCGCCRVCAK`
    - CCN family member 2 (Cellular communication network factor 2) (Connective tissue growth factor) (Connective tissue growth-related protein)
  - **Q99PP0** max 0.730 (±0.000 across draws) at V66 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V66* S67* L64* G65* L68* D106* R45* Y103*
    - window @51: `WPCECPQAPPRCPLGVSLITDGCECCKICAQ`
    - CCN family member 4 (ELM-1) (WNT1-inducible-signaling pathway protein 1) (WISP-1)

## Zinc finger_RING-type

- probe test AUC **0.914** (val 0.918), u=0.0
- unit 7342 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.28 (p0.1 / median / p99.9)
- orientation +1; 1.0% of proteins carry the concept

  - **O82239** max 0.999 (±0.000 across draws) at A70 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A70* F71* S69* N72* M73* K74* G75* A76*
    - window @55: `KLQCGHQFHLDCIGSAFNMKGAMQCPNCRNV`
    - E3 ubiquitin-protein ligase RFI2 (EC 2.3.2.27) (Protein RED AND FAR-RED INSENSITIVE 2)
  - **Q12157** max 0.978 (±0.000 across draws) at W81 — carries concept: **yes**, 8/8 top residues on it
    - top residues: W81* L82* R80* D83* T84* P85* T86* Y79*
    - window @66: `IGLCHHNFHDHCIYRWLDTPTSKGLCPMCRQ`
    - Anaphase-promoting complex subunit 11 (EC 6.3.2.-)
  - **Q91YL2** max 0.978 (±0.000 across draws) at W261 — carries concept: **yes**, 8/8 top residues on it
    - top residues: W261* L262* P260* E263* Q264* H265* D266* V259*
    - window @246: `QLPCNHLFHDSCIVPWLEQHDSCPVCRKSLT`
    - E3 ubiquitin-protein ligase RNF126 (EC 2.3.2.27) (RING finger protein 126)

## Domain_Ig-like

- probe test AUC **0.914** (val 0.818), u=0.0
- unit 2641 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.71 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **Q6U7R4** max 0.952 (±0.000 across draws) at T261 — carries concept: **no**, 0/8 top residues on it
    - top residues: T261 S248 T239 T257 N242 T254 T258 S250
    - window @246: `LPSTSQLTTQKTTLTTSESLQKTTKSHQINS`
    - T-cell immunoglobulin and mucin domain-containing protein 4 (TIMD-4) (Spleen, mucin-containing, knockout of lymphotoxin protein) (SMUCKLER) (T-cell immunoglobulin mucin receptor 4) (TIM-4) (T-cell membrane protein 4)
  - **Q29983** max 0.938 (±0.000 across draws) at L89 — carries concept: **no**, 0/8 top residues on it
    - top residues: L89 D83 K175 W82 G91 G78 E85 A73
    - window @74: `EDVLGNKTWDRETRDLTGNGKDLRMTLAHIK`
    - MHC class I polypeptide-related sequence A (MIC-A)
  - **Q3U497** max 0.926 (±0.000 across draws) at V140 — carries concept: **no**, 0/8 top residues on it
    - top residues: V140 G142 D145 W137 D141 P138 V147 S143
    - window @125: `GKDTMSTSNQLPWPTVDGSTDMVSSDLQKRT`
    - CMRF35-like molecule 7 (CLM-7) (CD300 antigen-like family member B) (Immune receptor expressed on myeloid cells 3) (IREM-3) (Leukocyte mono-Ig-like receptor 5) (CD antigen CD300b)

## Region_LID

- probe test AUC **0.914** (val 0.936), u=0.0
- unit 219 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.24 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q9BZX2** max 0.836 (±0.000 across draws) at R174 — carries concept: **no**, 0/8 top residues on it
    - top residues: R174 G175 I171 E173 S172 R176 D177 V167
    - window @159: `ADTRLSRRVLRDISERGRDLEQILSQYITFV`
    - Uridine-cytidine kinase 2 (UCK 2) (EC 2.7.1.48) (Cytidine monophosphokinase 2) (Testis-specific protein TSA903) (Uridine monophosphokinase 2)
  - **Q9M682** max 0.813 (±0.000 across draws) at L267 — carries concept: **no**, 0/8 top residues on it
    - top residues: L267 G271 R270 E273 T272 E275 R268 T274
    - window @252: `FIFVCPPSMKELEDRLRARGTETEEQIQKRL`
    - Guanylate kinase 2 (AtGK2) (EC 2.7.4.8) (GMP kinase 2)
  - **P0A6E1** max 0.730 (±0.000 across draws) at L119 — carries concept: **no**, 0/8 top residues on it
    - top residues: L119 D118 E117 L111 P121 R120 T122 Q112
    - window @104: `VSVLVNRLQAAPEEDLRPTLTGKPLSEEVQE`
    - Shikimate kinase 2 (SK 2) (EC 2.7.1.71) (Shikimate kinase II) (SKII)

## Domain_Fe2OG dioxygenase

- probe test AUC **0.911** (val 0.920), u=0.0
- unit 7612 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.35 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **Q8LGZ9** max 0.978 (±0.000 across draws) at V222 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V222* H223* I221* T220* L218* D227* Q224* D217*
    - window @207: `GFGLCPHTDSDLLTIVHQQQDTVGGLQLLKG`
    - Gibberellin 2-beta-dioxygenase 5 (EC 1.14.11.13) (Gibberellin 2-beta-hydroxylase 5) (Gibberellin 2-oxidase 5) (GA 2-oxidase 5) (OsGA2ox5)
  - **Q0JH50** max 0.969 (±0.000 across draws) at I257 — carries concept: **yes**, 8/8 top residues on it
    - top residues: I257* T256* L258* L255* L259* P252* T253* A254*
    - window @242: `RTLGTGPHCDPTALTILLQDDVGGLEVLVDG`
    - Gibberellin 20 oxidase 2 (OsGA20ox2) (EC 1.14.11.-) (GA 20-oxidase 2) (Gibberellin C-20 oxidase 2) (Os20ox2) (Protein semidwarf-1)
  - **O80449** max 0.959 (±0.000 across draws) at I234 — carries concept: **yes**, 8/8 top residues on it
    - top residues: I234* L235* L236* T233* I232* A242* G231* L244*
    - window @219: `LTLGLSSHSDPGGITILLPDEKVAGLQVRRG`
    - Jasmonate-induced oxygenase 4 (EC 1.14.11.-) (2-oxoglutarate-dependent dioxygenase JOX4) (Anthocyanidin synthase) (Jasmonic acid oxidase 4)

## Lipidation

- probe test AUC **0.908** (val 0.902), u=0.0
- unit 691 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.30 (p0.1 / median / p99.9)
- orientation +1; 6.5% of proteins carry the concept

  - **O75781** max 0.996 (±0.000 across draws) at C384 — carries concept: **yes**, 3/8 top residues on it
    - top residues: C384* C383* S385 I386 K382 M387 C381* R380
    - window @369: `SDPQDLDMKKHRCKCCSIM`
    - Paralemmin-1 (Paralemmin)
  - **Q95ZG8** max 0.787 (±0.000 across draws) at C66 — carries concept: **yes**, 1/8 top residues on it
    - top residues: C66* S67 V68 L69 N64 G65 G63 K62
    - window @51: `WSGENEWTKPLKGNGCSVL`
    - Guanine nucleotide-binding protein subunit gamma
  - **P35293** max 0.787 (±0.000 across draws) at C203 — carries concept: **yes**, 2/8 top residues on it
    - top residues: C203* C199* Y202 G201 S204 V205 G200 L206
    - window @188: `SHREESRGGGACGGYCSVL`
    - Ras-related protein Rab-18 (EC 3.6.5.2)

## Domain_PDZ

- probe test AUC **0.903** (val 0.863), u=0.0
- unit 5083 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.52 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **O60759** max 1.051 (±0.000 across draws) at F88 — carries concept: **yes**, 8/8 top residues on it
    - top residues: F88* F90* G89* Q93* E86* N99* T87* Q100*
    - window @73: `SQRKLVTVEKQDNETFGFEIQSYRPQNQNAC`
    - Cytohesin-interacting protein (Cytohesin binder and regulator) (CYBR) (Cytohesin-associated scaffolding protein) (CASP) (Cytohesin-binding protein HE) (Cbp HE) (Pleckstrin homology Sec7 and coiled-coil domains-binding protein)
  - **Q66HS7** max 0.865 (±0.000 across draws) at F15 — carries concept: **yes**, 8/8 top residues on it
    - top residues: F15* W13* S18* G14* T30* P12* V28* D22*
    - window @1: `MPQNVVLPGPAPWGFRLSGGIDFNQPLVIT`
    - PDZ and LIM domain protein 3 (Actinin-associated LIM protein) (Alpha-actinin-2-associated LIM protein) (SK-2)
  - **Q8K352** max 0.830 (±0.000 across draws) at T212 — carries concept: **no**, 0/8 top residues on it
    - top residues: T212 G277 H291 G215 W213 P209 G211 R288
    - window @197: `QKGDVIQIVEKPPVGTWLGLLNGKLGSFKFI`
    - SAM and SH3 domain-containing protein 3 (SH3 protein expressed in lymphocytes)

## Domain_UBC core

- probe test AUC **0.903** (val 0.930), u=0.0
- unit 1702 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.34 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q9LD44** max 1.005 (±0.000 across draws) at F75 — carries concept: **no**, 0/8 top residues on it
    - top residues: F75 F76 W73 S77 Q71 E72 L54 E70
    - window @60: `WELPAKASFGEQEWYFFSPRDRKYPNGARPN`
    - NAC transcription factor 56 (AtNAC056) (NAC domain-containing protein 2) (AtNAC2) (Protein NAC-REGULATED SEED MORPHOLOGY 1)
  - **Q7F2L3** max 0.984 (±0.000 across draws) at F68 — carries concept: **no**, 0/8 top residues on it
    - top residues: F68 F67 W65 S69 Q53 G61 L46 K63
    - window @53: `QLPRMALYGEKEWYFFSPRDRKYPNGSRPNR`
    - NAC domain-containing protein 48 (ONAC048) (OsNAC6) (Protein STRESS-RESPONSIVE NAC 2)
  - **Q9FH59** max 0.968 (±0.000 across draws) at F73 — carries concept: **no**, 0/8 top residues on it
    - top residues: F73 F74 S75 R77 H76 W71 Q58 G64
    - window @58: `QERCRIGYEEQTEWYFFSHRDKKYPTGTRTN`
    - NAC domain-containing protein 105 (ANAC105) (Protein VASCULAR RELATED NAC-DOMAIN 3)

## Domain_Ubiquitin-like

- probe test AUC **0.896** (val 0.913), u=0.0
- unit 4005 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.45 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **O00273** max 0.924 (±0.000 across draws) at Q31 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q31 V34 H32 E30 G33 A35 S28 R29
    - window @16: `RTLKPCLLRRNYSREQHGVAASCLEDLRSKA`
    - DNA fragmentation factor subunit alpha (DNA fragmentation factor 45 kDa subunit) (DFF-45) (Inhibitor of CAD) (ICAD)
  - **O54786** max 0.897 (±0.000 across draws) at Q31 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q31 V34 D30 H32 G33 A35 R29 S28
    - window @16: `RPLKPCLLRRNHSRDQHGVAASSLEELRSKA`
    - DNA fragmentation factor subunit alpha (DNA fragmentation factor 45 kDa subunit) (DFF-45) (Inhibitor of CAD) (ICAD)
  - **Q9M1R4** max 0.850 (±0.000 across draws) at D99 — carries concept: **no**, 0/8 top residues on it
    - top residues: D99 I98 L101 R96 K97 I94 L100 S102
    - window @84: `YVKVNMEGVPIGRKIDLLSLNGYHDLITTLD`
    - Auxin-responsive protein IAA30 (Indoleacetic acid-induced protein 30)

## Domain_Sm

- probe test AUC **0.895** (val 0.898), u=0.0
- unit 4409 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.59 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **P27048** max 0.984 (±0.000 across draws) at L77 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L77* L69* K64* R65* R73* G74* L72* G68*
    - window @62: `EEKRVLGLVLLRGENLVSMTVEGPPPKDTGI`
    - Small nuclear ribonucleoprotein-associated protein B (snRNP-B) (snRPB) (Sm protein B) (Sm-B) (SmB)
  - **P17136** max 0.984 (±0.000 across draws) at L77 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L77* L69* K64* R65* R73* G74* L72* G68*
    - window @62: `EEKRVLGLVLLRGENLVSMTVEGPPPKDTGI`
    - Small nuclear ribonucleoprotein-associated protein B (snRNP-B) (snRPB) (SM11) (Sm protein B) (Sm-B) (SmB)
  - **Q9UK45** max 0.931 (±0.000 across draws) at V81 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V81* L71* R77* L73* G78* C76* V75* Q70*
    - window @66: `EDTRQLGLVVCRGTSVVLICPQDGMEAIPNP`
    - U6 snRNA-associated Sm-like protein LSm7

## Domain_Peptidase S1

- probe test AUC **0.890** (val 0.908), u=0.0
- unit 553 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.84 (p0.1 / median / p99.9)
- orientation +1; 1.0% of proteins carry the concept

  - **P35030** max 0.978 (±0.000 across draws) at T204 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T204* S181* V180* G202* T182* L205* S184* N203*
    - window @189: `PPAAGTECLISGWGNTLSFGADYPDELKCLD`
    - Trypsin-3 (EC 3.4.21.4) (Brain trypsinogen) (Mesotrypsin) (Mesotrypsinogen) (Serine protease 3) (Serine protease 4) (Trypsin III) (Trypsin IV)
  - **Q9VB68** max 0.965 (±0.000 across draws) at T268 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T268* G266* T247* D248* C243* N270* E249* P245*
    - window @253: `KAEQISTYFVTGWGTTENGSSSDVLLQANVP`
    - Serine protease grass (EC 3.4.21.-) (Gram-positive specific serine protease)
  - **P07478** max 0.963 (±0.000 across draws) at T147 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T147* N146* L148* S124* A125* G145* L128* P129*
    - window @132: `PPAAGTESLISGWGNTLSSGADYPDELQCLD`
    - Trypsin-2 (EC 3.4.21.4) (Anionic trypsinogen) (Serine protease 2) (Trypsin II)

## Domain_EF-hand 4

- probe test AUC **0.875** (val 0.854), u=0.0
- unit 1200 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.55 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **Q9D3N2** max 0.885 (±0.000 across draws) at C17 — carries concept: **no**, 0/8 top residues on it
    - top residues: C17 D21 N16 E24 F20 L13 T14 L9
    - window @2: `NRKKLQKLTDTLTKNCKHFDKFEVKCLITLF`
    - Calaxin (EF-hand calcium-binding domain-containing protein 1)
  - **Q9JJ57** max 0.865 (±0.000 across draws) at T41 — carries concept: **yes**, 0/8 top residues on it
    - top residues: T41 R46 E39 M42 L38 H45 P47 C44
    - window @26: `YYQYQRDKIEDELEMTMVCHRPEGLEQLEAQ`
    - A-type potassium channel modulatory protein KCNIP1 (Kv channel-interacting protein 1) (KChIP1) (Potassium channel-interacting protein 1)
  - **O81223** max 0.816 (±0.000 across draws) at V28 — carries concept: **yes**, 0/8 top residues on it
    - top residues: V28 T32 T29 L25 P30 F31 S27 P22
    - window @13: `AMRPPGYEDPELLASVTPFTVEEVEALYELF`
    - Calcineurin B-like protein 4 (Protein SALT OVERLY SENSITIVE 3)

## Domain_Ig-like V-type

- probe test AUC **0.875** (val 0.852), u=0.0
- unit 2641 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.71 (p0.1 / median / p99.9)
- orientation +1; 0.7% of proteins carry the concept

  - **Q6U7R4** max 0.952 (±0.000 across draws) at T261 — carries concept: **yes**, 0/8 top residues on it
    - top residues: T261 S248 T239 T257 N242 T254 T258 S250
    - window @246: `LPSTSQLTTQKTTLTTSESLQKTTKSHQINS`
    - T-cell immunoglobulin and mucin domain-containing protein 4 (TIMD-4) (Spleen, mucin-containing, knockout of lymphotoxin protein) (SMUCKLER) (T-cell immunoglobulin mucin receptor 4) (TIM-4) (T-cell membrane protein 4)
  - **Q29983** max 0.938 (±0.000 across draws) at L89 — carries concept: **no**, 0/8 top residues on it
    - top residues: L89 D83 K175 W82 G91 G78 E85 A73
    - window @74: `EDVLGNKTWDRETRDLTGNGKDLRMTLAHIK`
    - MHC class I polypeptide-related sequence A (MIC-A)
  - **Q3U497** max 0.926 (±0.000 across draws) at V140 — carries concept: **yes**, 0/8 top residues on it
    - top residues: V140 G142 D145 W137 D141 P138 V147 S143
    - window @125: `GKDTMSTSNQLPWPTVDGSTDMVSSDLQKRT`
    - CMRF35-like molecule 7 (CLM-7) (CD300 antigen-like family member B) (Immune receptor expressed on myeloid cells 3) (IREM-3) (Leukocyte mono-Ig-like receptor 5) (CD antigen CD300b)

## Region_Leucine-zipper

- probe test AUC **0.870** (val 0.879), u=0.0
- unit 9870 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.53 (p0.1 / median / p99.9)
- orientation +1; 1.3% of proteins carry the concept

  - **Q8K0X8** max 0.951 (±0.000 across draws) at E263 — carries concept: **no**, 0/8 top residues on it
    - top residues: E263 N268 F270 V266 R256 K264 I271 L274
    - window @248: `EELVHQLARRDELEFEKEVKNSFITVLIEVQ`
    - Fasciculation and elongation protein zeta-1 (Zygin I) (Zygin-1)
  - **Q9Z104** max 0.948 (±0.000 across draws) at A230 — carries concept: **no**, 0/8 top residues on it
    - top residues: A230 E237 M227 H223 Q216 R244 E235 R233
    - window @215: `EQNAVLQRHTQSMSSARERLEQELALEERRT`
    - SWI/SNF-related matrix-associated actin-dependent regulator of chromatin subfamily E member 1-related (SMARCE1-related protein) (BRCA2-associated factor 35) (HMG box-containing protein 20B) (Structural DNA-binding protein BRAF35)
  - **P08057** max 0.933 (±0.000 across draws) at K119 — carries concept: **no**, 0/8 top residues on it
    - top residues: K119 I124 E126 E112 I127 E117 N131 L130
    - window @104: `ARVDKVDEERYDVEAKVTKNITEIADLNQKI`
    - Troponin I, cardiac muscle (Cardiac troponin I)

## Domain_EGF-like

- probe test AUC **0.870** (val 0.919), u=0.0
- unit 3310 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.38 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **P18406** max 0.616 (±0.000 across draws) at C351 — carries concept: **no**, 0/8 top residues on it
    - top residues: C351 V208 K204 R205 L203 E193 P207 N191
    - window @336: `EDGEMFSKNVMMIQSCKCNYNCPHPNEASFR`
    - CCN family member 1 (3CH61) (Cellular communication network factor 1) (Cysteine-rich angiogenic inducer 61) (Insulin-like growth factor-binding protein 10) (IBP-10) (IGF-binding protein 10) (IGFBP-10) (Protein CYR61)
  - **Q9R1E9** max 0.609 (±0.000 across draws) at C321 — carries concept: **no**, 0/8 top residues on it
    - top residues: C321 A179 C33 Q32 V14 A12 A178 T320
    - window @306: `PDGEIMKKNMMFIKTCACHYNCPGDNDIFES`
    - CCN family member 2 (Cellular communication network factor 2) (Connective tissue growth factor) (Connective tissue growth-related protein)
  - **O00622** max 0.605 (±0.000 across draws) at C353 — carries concept: **no**, 0/8 top residues on it
    - top residues: C353 E197 I199 V212 P211 N196 A200 S206
    - window @338: `EDGETFSKNVMMIQSCKCNYNCPHANEAAFP`
    - CCN family member 1 (Cellular communication network factor 1) (Cysteine-rich angiogenic inducer 61) (Insulin-like growth factor-binding protein 10) (IBP-10) (IGF-binding protein 10) (IGFBP-10) (Protein CYR61) (Protein GIG1)

## Domain_UPAR/Ly6

- probe test AUC **0.862** (val 0.848), u=0.0
- unit 5341 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.50 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q9UJJ9** max 0.926 (±0.000 across draws) at W108 — carries concept: **no**, 0/8 top residues on it
    - top residues: W108 H109 W111 N115 E110 E112 I113 G106
    - window @93: `EQTFRWNAYSGILGIWHEWEIANNTFTGMWM`
    - N-acetylglucosamine-1-phosphotransferase subunit gamma (GlcNAc-1-phosphotransferase subunit gamma) (UDP-N-acetylglucosamine-1-phosphotransferase subunit gamma)
  - **P58019** max 0.883 (±0.000 across draws) at C49 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C49* Y51* A52* L50* R56* V53* V58* Q57*
    - window @34: `SSCKINTTCSPNLDSCLYAVAGRQVYQQCWK`
    - CD59B glycoprotein (MAC-inhibitory protein) (MAC-IP) (Membrane attack complex inhibition factor) (MACIF) (Protectin) (CD antigen CD59)
  - **Q8N2G4** max 0.876 (±0.000 across draws) at C54 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C54* K56* Q61* E57* V58* E60* Q55* M53*
    - window @39: `SPEFIVNCTVNVQDMCQKEVMEQSAGIMYRK`
    - Ly6/PLAUR domain-containing protein 1 (Putative HeLa tumor suppressor) (PHTS)

## Compositional bias_Gly residues

- probe test AUC **0.859** (val 0.850), u=0.0
- unit 3027 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.24 (p0.1 / median / p99.9)
- orientation +1; 2.5% of proteins carry the concept

  - **Q03250** max 0.823 (±0.000 across draws) at E163 — carries concept: **yes**, 0/8 top residues on it
    - top residues: E163 S170 S117 S147 Y167 S112 S105 Y159
    - window @148: `YGGGRREGGGGYGGGEGGGYGGSGGGGGW`
    - Glycine-rich RNA-binding protein 7 (AtGR-RBP7) (AtRBG7) (Glycine-rich protein 7) (AtGRP7) (Protein COLD, CIRCADIAN RHYTHM, AND RNA BINDING 2) (Protein CCR2) (Small RNA binding protein 1) (AtSRBP1)
  - **P50207** max 0.657 (±0.000 across draws) at A37 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A37* A40* S28* C44* G34* S45* G33* G35*
    - window @22: `SAAESGSGGGGGGGGAGGAGGGCSGASPGKA`
    - Homeobox protein Hox-C13
  - **A7VJC2** max 0.612 (±0.000 across draws) at P274 — carries concept: **yes**, 3/8 top residues on it
    - top residues: P274 P251 S344* S259 P260 P338* S341* N255
    - window @259: `SPGYGGGRGGYGGGGPGYGNQGGGYGGGYDN`
    - Heterogeneous nuclear ribonucleoproteins A2/B1 (hnRNP A2/B1)

## Domain_HTH myb-type 2

- probe test AUC **0.858** (val 0.855), u=0.0
- unit 6780 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.49 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P25042 carries=no, Q9FG68 carries=yes, Q5UG13 carries=no)

  - **Q7Z6J8** max -0.000 (±0.000 across draws) at R377 — carries concept: **no**, 0/8 top residues on it
    - top residues: R377 R378 V379 N380 S381 F382 Q383 V384
    - window @362: `LLILSKSNANLPSSLRRVNSFQVAFLKM`
    - E3 ubiquitin-protein ligase E3D (EC 2.3.2.26) (HECT-type E3 ubiquitin transferase E3D) (UbcH10-binding protein with a HECT-like domain) (Ubiquitin-conjugating enzyme E2C-binding protein)
  - **Q9LSV0** max -0.000 (±0.000 across draws) at I281 — carries concept: **no**, 0/8 top residues on it
    - top residues: I281 E282 A283 V284 K285 F286 S287 R288
    - window @266: `KARSLGLGDLDFSAVIEAVKFSRE`
    - Glyoxylate/succinic semialdehyde reductase 1 (AtGLYR1) (AtGR1) (SSA reductase 1) (EC 1.1.1.79) (EC 1.1.1.n11) (Gamma-hydroxybutyrate dehydrogenase) (AtGHBDH)
  - **P0DI82** max -0.000 (±0.000 across draws) at M1 — carries concept: **no**, 0/8 top residues on it
    - top residues: M1 S2 G3 S4 F5 Y6 F7 V8
    - window @1: `MSGSFYFVIVGHHDNP`
    - Trafficking protein particle complex subunit 2B (MBP-1-interacting protein 2A) (MIP-2A)

## Domain_N-acetyltransferase

- probe test AUC **0.851** (val 0.837), u=0.0
- unit 1932 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.10 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q6IB77** max 0.837 (±0.000 across draws) at V265 — carries concept: **no**, 0/8 top residues on it
    - top residues: V265 D266 H264 S268 Y267 M272 S263 Y262
    - window @250: `HAQKLGKLGFPVYSHVDYSNEAMQKMSYTLQ`
    - Glycine N-acyltransferase (EC 2.3.1.13) (Acyl-CoA:glycine N-acyltransferase) (AAc) (Aralkyl acyl-CoA N-acyltransferase) (Aralkyl acyl-CoA:amino acid N-acyltransferase) (Benzoyl-coenzyme A:glycine N-acyltransferase) (Glycine N-benzoyltransferase) (EC 2.3.1.71) (HRP-1(CLP))
  - **O45100** max 0.757 (±0.000 across draws) at S147 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S147* L151* L143* D144* V148* T149* N145* L150*
    - window @132: `SQEHTEPYQLALDNPSVTLLGFMSQKYGLIK`
    - Alpha-tubulin N-acetyltransferase 1 (Alpha-TAT 1) (TAT 1) (EC 2.3.1.108) (Mechanosensory abnormality protein 17)
  - **Q17QK9** max 0.749 (±0.000 across draws) at V139 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V139* H138* I135* L140* L137* Y136* T141* A134*
    - window @124: `ISTTAQDHCKAIYLHVLTTNNTAISFYENRD`
    - N-alpha-acetyltransferase 60 (EC 2.3.1.259) (Histone acetyltransferase type B protein 4) (HAT4) (EC 2.3.1.48) (N-acetyltransferase 15) (N-alpha-acetyltransferase F) (NatF)

## Compositional bias_Pro residues

- probe test AUC **0.843** (val 0.830), u=0.0
- unit 7172 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.16 (p0.1 / median / p99.9)
- orientation +1; 3.1% of proteins carry the concept

  - **Q2TA49** max 0.856 (±0.000 across draws) at P176 — carries concept: **yes**, 7/8 top residues on it
    - top residues: P176* P186* P180* P182* P211 P183* P177* P181*
    - window @161: `NAGGPPAASAGAPPPPPGPPPPPGPPPPPGL`
    - Vasodilator-stimulated phosphoprotein (VASP)
  - **Q55FT9** max 0.760 (±0.000 across draws) at P299 — carries concept: **yes**, 6/8 top residues on it
    - top residues: P299* P298* P328 P265 P233* P242* P300* P222*
    - window @284: `GLPPPPTLGDDFPPPPPPPVGSYDFPPPPAR`
    - Abl interactor homolog
  - **Q94901** max 0.576 (±0.000 across draws) at P219 — carries concept: **yes**, 8/8 top residues on it
    - top residues: P219* P220* P218* P221* P217* P222* P265* P276*
    - window @204: `GYRDRMYGRDPYPPPPPPPPFLRDRIMDGFR`
    - RNA-binding protein lark

## Domain_GOLD

- probe test AUC **0.834** (val 0.859), u=0.0
- unit 481 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.59 (p0.1 / median / p99.9)
- orientation +1; 0.0% of proteins carry the concept

  - **P21533** max 0.928 (±0.000 across draws) at L191 — carries concept: **no**, 0/8 top residues on it
    - top residues: L191 L189 P188 A190 R193 T186 L175 R197
    - window @176: `KQLGSGLLLVTGPLALNRVPLRRTHQKFVIA`
    - Large ribosomal subunit protein eL6 (60S ribosomal protein L6) (Neoplasm-related protein C140)
  - **Q02326** max 0.889 (±0.000 across draws) at K70 — carries concept: **no**, 0/8 top residues on it
    - top residues: K70 V71 F69 G73 P68 S66 R77 V74
    - window @55: `LKHLEDNTLLISGPFKVNGVPLRRVNARYVI`
    - Large ribosomal subunit protein eL6A (60S ribosomal protein L6-A) (L17) (RP18) (YL16)
  - **Q9NXG2** max 0.864 (±0.000 across draws) at R157 — carries concept: **no**, 0/8 top residues on it
    - top residues: R157 V127 K154 L160 H142 G123 K153 P137
    - window @142: `HHILQDMYKTKKKKTRVILRMLPISGTCKAF`
    - THUMP domain-containing protein 1

## Domain_Collagen-like

- probe test AUC **0.822** (val 0.826), u=0.0
- unit 1674 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.52 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P51749** max 0.996 (±0.000 across draws) at G144 — carries concept: **no**, 0/8 top residues on it
    - top residues: G144 Y146 V137 Y145 N150 L138 K143 T147
    - window @129: `EASSKTTSVLQWAPKGYYTLSNNLVTLENGK`
    - CD40 ligand (CD40-L) (Tumor necrosis factor ligand superfamily member 5) (CD antigen CD154) [Cleaved into: CD40 ligand, membrane form; CD40 ligand, soluble form (sCD40L)]
  - **O43508** max 0.992 (±0.000 across draws) at R137 — carries concept: **no**, 0/8 top residues on it
    - top residues: R137 A136 I138 E135 G132 N139 E134 S141
    - window @122: `AQAGVDGTVSGWEEARINSSSPLRYNRQIGE`
    - Tumor necrosis factor ligand superfamily member 12 (APO3 ligand) (TNF-related weak inducer of apoptosis) (TWEAK) [Cleaved into: Tumor necrosis factor ligand superfamily member 12, membrane form; Tumor necrosis factor ligand superfamily member 12, secreted form]
  - **P36940** max 0.982 (±0.000 across draws) at Y163 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y163 G164 D161 L157 W159 T162 E160 L167
    - window @148: `GNPRSRSIPLEWEDTYGTALISGVKYKKGGL`
    - Tumor necrosis factor ligand superfamily member 6 (CD95 ligand) (CD95-L) (Fas antigen ligand) (Fas ligand) (FasL) (CD antigen CD178) [Cleaved into: Tumor necrosis factor ligand superfamily member 6, membrane form; Tumor necrosis factor ligand superfamily member 6, soluble form (Receptor-binding FasL ectodomain) (Soluble Fas ligand) (sFasL); ADAM10-processed FasL form (APL); FasL intracellular domain (FasL ICD) (SPPL2A-processed FasL form) (SPA)]

## Zinc finger_C2H2-type 1

- probe test AUC **0.822** (val 0.835), u=0.0
- unit 3836 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.76 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **O09113** max 0.986 (±0.000 across draws) at R110 — carries concept: **no**, 0/8 top residues on it
    - top residues: R110 T109 R108 H107 F111 P113 T112 A114
    - window @95: `AGQQQGQQKQKRHRTRFTPAQLNELERSFAK`
    - Homeobox protein orthopedia
  - **P50207** max 0.973 (±0.000 across draws) at P264 — carries concept: **no**, 0/8 top residues on it
    - top residues: P264 V263 R262 K267 Y265 T266 K261 V268
    - window @249: `QPEVSSYRRGRKKRVPYTKVQLKELEKEYAA`
    - Homeobox protein Hox-C13
  - **Q8TEY5** max 0.973 (±0.000 across draws) at R235 — carries concept: **no**, 0/8 top residues on it
    - top residues: R235 R236 S234 K228 N227 K238 R223 Q232
    - window @220: `KVRRKIRNKQSAQDSRRRKKEYIDGLESRVA`
    - Cyclic AMP-responsive element-binding protein 3-like protein 4 (cAMP-responsive element-binding protein 3-like protein 4) (Androgen-induced basic leucine zipper protein) (AIbZIP) (Attaching to CRE-like 1) (ATCE1) (Cyclic AMP-responsive element-binding protein 4) (CREB-4) (cAMP-responsive element-binding protein 4) (Transcript induced in spermiogenesis protein 40) (Tisp40) (hJAL) [Cleaved into: Processed cyclic AMP-responsive element-binding protein 3-like protein 4]

## Region_Alpha-2

- probe test AUC **0.815** (val 0.866), u=0.0
- unit 6396 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.19 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P01901** max 0.307 (±0.000 across draws) at H166 — carries concept: **yes**, 8/8 top residues on it
    - top residues: H166* T155* W154* I163* L162* N148* K167* A161*
    - window @151: `LKTWTAADMAALITKHKWEQAGEAERLRAYL`
    - H-2 class I histocompatibility antigen, K-B alpha chain (H-2K(B))
  - **P15978** max 0.296 (±0.000 across draws) at N151 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N151* A164* L150* S169* Q172* W165* W157* K155*
    - window @136: `GYEQHAYDGRDYIALNEDLKTWAVADFAAWI`
    - Class I histocompatibility antigen, Non-RT1.A alpha-1 chain
  - **O19477** max 0.294 (±0.000 across draws) at A154 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A154* W147* N152* A160* D143* A149* T157* N164*
    - window @139: `VFDKDTLSWLAMDNVAHITKRAWEANLHELQ`
    - Major histocompatibility complex class I-related protein 1 (MHC class I-related protein 1)

## Compositional bias_Basic residues

- probe test AUC **0.795** (val 0.783), u=0.0
- unit 9147 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.26 (p0.1 / median / p99.9)
- orientation +1; 4.4% of proteins carry the concept

  - **P45978** max 0.957 (±0.000 across draws) at G305 — carries concept: **no**, 0/8 top residues on it
    - top residues: G305 G293 G295 G299 G302 G307 G289 G311
    - window @290: `LGRGRGNYRGNRGNRGRGGQRGNYQNRNNYQ`
    - Protein SCD6 (Suppressor of clathrin deficiency protein 6)
  - **P10080** max 0.916 (±0.000 across draws) at G132 — carries concept: **no**, 0/8 top residues on it
    - top residues: G132 G154 G136 G138 G150 G156 G146 G160
    - window @117: `ARTPGQMQRGGFRGRGGFRGRGGFRGGFRGG`
    - Single-stranded nucleic acid-binding protein
  - **F4K4E3** max 0.757 (±0.000 across draws) at G108 — carries concept: **no**, 0/8 top residues on it
    - top residues: G108 G110 G98 G96 G112 G123 G127 G100
    - window @93: `VGRGRGRGVDDGGARGRGRGTSMGKMGGNRG`
    - Sm-like protein LSM4 (AtLSM4) (Protein EMBRYO DEFECTIVE 1644) (U6 snRNA-associated Sm-like protein LSM4)

## Domain_RRM 2

- probe test AUC **0.789** (val 0.773), u=0.0
- unit 2476 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.35 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q6IN33** max 0.781 (±0.000 across draws) at V156 — carries concept: **no**, 0/8 top residues on it
    - top residues: V156 L146 T152 Y144 P154 A148 V158 R189
    - window @141: `GEKYELHAATDTTPSVVVHVCESDQEEEEEE`
    - Calcipressin-1 (Down syndrome critical region protein 1 homolog) (Myocyte-enriched calcineurin-interacting protein 1) (MCIP1) (Regulator of calcineurin 1)
  - **Q9JHG6** max 0.761 (±0.000 across draws) at T205 — carries concept: **no**, 0/8 top residues on it
    - top residues: T205 V209 L199 Y197 P207 A201 V211 R241
    - window @190: `KLGPGEKYELHAATDTTPSVVVHVCESDQEN`
    - Calcipressin-1 (Down syndrome critical region protein 1 homolog) (Myocyte-enriched calcineurin-interacting protein 1) (MCIP1) (Regulator of calcineurin 1)
  - **P52298** max 0.634 (±0.000 across draws) at L5 — carries concept: **no**, 0/8 top residues on it
    - top residues: L5 L9 L6 R10 S11 G4 Y14 A8
    - window @1: `MSGGLLKALRSDSYVELSQY`
    - Nuclear cap-binding protein subunit 2 (20 kDa nuclear cap-binding protein) (Cell proliferation-inducing gene 55 protein) (NCBP 20 kDa subunit) (CBP20) (NCBP-interacting protein 1) (NIP1)

## Domain_Protein kinase

- probe test AUC **0.786** (val 0.821), u=0.0
- unit 9762 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.74 (p0.1 / median / p99.9)
- orientation +1; 2.0% of proteins carry the concept

  - **Q7XQP4** max 0.953 (±0.000 across draws) at H153 — carries concept: **yes**, 8/8 top residues on it
    - top residues: H153* P156* V160* K155* K157* S150* S158* K148*
    - window @138: `RLKICDFGYSKSSLLHSKPKSTVGTPAYIAP`
    - Serine/threonine-protein kinase SAPK7 (EC 2.7.11.1) (Osmotic stress/abscisic acid-activated protein kinase 7) (RK4 kinase) (stress-activated protein kinase 7) (OsSAPK7)
  - **Q9C958** max 0.933 (±0.000 across draws) at H153 — carries concept: **yes**, 8/8 top residues on it
    - top residues: H153* P156* V160* M155* K148* S158* S150* K157*
    - window @138: `RLKICDFGYSKSSLLHSMPKSTVGTPAYIAP`
    - Serine/threonine-protein kinase SRK2B (EC 2.7.11.1) (OST1-kinase-like 6) (SNF1-related kinase 2.10) (SnRK2.10)
  - **Q93V58** max 0.900 (±0.000 across draws) at R273 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R273* F264* R272* D267* D269* P275* V260* L271*
    - window @258: `FSVSQVFKDDDDQLRRSPGTPVFTAPECCLG`
    - Serine/threonine-protein kinase GRIK1 (EC 2.7.11.1) (Protein GEMINIVIRUS REP INTERACTING KINASE 1) (Protein GRIK1) (SnRK1-activating protein kinase 2) (AtSnAK2)

## Domain_LIM zinc-binding 1

- probe test AUC **0.782** (val 0.823), u=0.0
- unit 2750 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.70 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **Q9UPM6** max 0.960 (±0.000 across draws) at A132 — carries concept: **yes**, 1/8 top residues on it
    - top residues: A132 G135 Q137 C131 T129 W143 R136 R105*
    - window @117: `IFCKMDYFSRFGTKCARCGRQIYASDWVRRA`
    - LIM/homeobox protein Lhx6 (LIM homeobox protein 6) (LIM/homeobox protein Lhx6.1)
  - **P61372** max 0.948 (±0.000 across draws) at A80 — carries concept: **yes**, 0/8 top residues on it
    - top residues: A80 D90 I77 G85 C79 S83 I84 F91
    - window @65: `TYCKRDYIRLYGIKCAKCSIGFSKNDFVMRA`
    - Insulin gene enhancer protein ISL-1 (Islet-1)
  - **P09088** max 0.948 (±0.000 across draws) at A90 — carries concept: **yes**, 0/8 top residues on it
    - top residues: A90 V102 M101 G95 K93 C89 H87 Y103
    - window @75: `YCSQHYYKDHSIHRCAGCKKGVSPTDMVYKL`
    - Mechanosensory protein 3

## Domain_Thioredoxin

- probe test AUC **0.781** (val 0.812), u=0.0
- unit 6485 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.13 (p0.1 / median / p99.9)
- orientation +1; 0.6% of proteins carry the concept

  - **Q9Y320** max 0.774 (±0.000 across draws) at N101 — carries concept: **yes**, 0/8 top residues on it
    - top residues: N101 V99 A100 I103 S97 T102 F96 M95
    - window @86: `VEQHIGNIFMFSKVANTILFFRLDIRMGLLY`
    - Thioredoxin-related transmembrane protein 2 (Cell proliferation-inducing gene 26 protein) (Thioredoxin domain-containing protein 14)
  - **Q8BVF2** max 0.610 (±0.000 across draws) at A34 — carries concept: **no**, 0/8 top residues on it
    - top residues: A34 E38 L14 L29 E33 E31 E35 L57
    - window @19: `ILPPKESLKELEEEEAEKEEQLLQQSVVKTY`
    - Phosducin-like protein 3 (Viral IAP-associated factor 1) (VIAF-1)
  - **Q13162** max 0.446 (±0.000 across draws) at E63 — carries concept: **yes**, 0/8 top residues on it
    - top residues: E63 G57 Q58 A64 G62 H52 V59 G56
    - window @48: `EEECHFYAGGQVYPGEASRVSVADHSLHLSK`
    - Peroxiredoxin-4 (EC 1.11.1.24) (Antioxidant enzyme AOE372) (AOE37-2) (Peroxiredoxin IV) (Prx-IV) (Thioredoxin peroxidase AO372) (Thioredoxin-dependent peroxide reductase A0372) (Thioredoxin-dependent peroxiredoxin 4)

## Zinc finger_C2H2-type 2

- probe test AUC **0.779** (val 0.804), u=0.0
- unit 3836 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.76 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **O09113** max 0.986 (±0.000 across draws) at R110 — carries concept: **no**, 0/8 top residues on it
    - top residues: R110 T109 R108 H107 F111 P113 T112 A114
    - window @95: `AGQQQGQQKQKRHRTRFTPAQLNELERSFAK`
    - Homeobox protein orthopedia
  - **P50207** max 0.973 (±0.000 across draws) at P264 — carries concept: **no**, 0/8 top residues on it
    - top residues: P264 V263 R262 K267 Y265 T266 K261 V268
    - window @249: `QPEVSSYRRGRKKRVPYTKVQLKELEKEYAA`
    - Homeobox protein Hox-C13
  - **Q8TEY5** max 0.973 (±0.000 across draws) at R235 — carries concept: **no**, 0/8 top residues on it
    - top residues: R235 R236 S234 K228 N227 K238 R223 Q232
    - window @220: `KVRRKIRNKQSAQDSRRRKKEYIDGLESRVA`
    - Cyclic AMP-responsive element-binding protein 3-like protein 4 (cAMP-responsive element-binding protein 3-like protein 4) (Androgen-induced basic leucine zipper protein) (AIbZIP) (Attaching to CRE-like 1) (ATCE1) (Cyclic AMP-responsive element-binding protein 4) (CREB-4) (cAMP-responsive element-binding protein 4) (Transcript induced in spermiogenesis protein 40) (Tisp40) (hJAL) [Cleaved into: Processed cyclic AMP-responsive element-binding protein 3-like protein 4]

## Zinc finger_C4-type

- probe test AUC **0.773** (val 0.766), u=0.0
- unit 9194 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.20 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **P0AB58** max 0.702 (±0.000 across draws) at S378 — carries concept: **no**, 0/8 top residues on it
    - top residues: S378 T379 C374 S373 I380 K381 P382 A376
    - window @363: `TAYTLYWHCPSCRAWSTIKPIRGLDGL`
    - Lipopolysaccharide assembly protein B (Lipopolysaccharide regulatory protein) (LpxC degradation adapter protein B)
  - **Q91YL2** max 0.519 (±0.000 across draws) at C32 — carries concept: **yes**, 3/8 top residues on it
    - top residues: C32* E38 E33 G35 F36 P30* E39 Y27*
    - window @17: `SVEIVPRLPDYICPRCESGFIEELPEETRNT`
    - E3 ubiquitin-protein ligase RNF126 (EC 2.3.2.27) (RING finger protein 126)
  - **P51402** max 0.504 (±0.000 across draws) at G38 — carries concept: **yes**, 6/8 top residues on it
    - top residues: G38 C37* H28* C34* S41 S36* K31* F27*
    - window @23: `GRRSFHVQKKTCSSCGYPSAKTRSHNWAAKA`
    - Large ribosomal subunit protein eL37B (60S ribosomal protein L37-B) (L43) (YL35) (YP55)

## Coiled coil

- probe test AUC **0.772** (val 0.760), u=0.0
- unit 9870 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.53 (p0.1 / median / p99.9)
- orientation +1; 5.4% of proteins carry the concept

  - **Q8K0X8** max 0.951 (±0.000 across draws) at E263 — carries concept: **yes**, 8/8 top residues on it
    - top residues: E263* N268* F270* V266* R256* K264* I271* L274*
    - window @248: `EELVHQLARRDELEFEKEVKNSFITVLIEVQ`
    - Fasciculation and elongation protein zeta-1 (Zygin I) (Zygin-1)
  - **Q9Z104** max 0.948 (±0.000 across draws) at A230 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A230* E237* M227* H223* Q216* R244* E235* R233*
    - window @215: `EQNAVLQRHTQSMSSARERLEQELALEERRT`
    - SWI/SNF-related matrix-associated actin-dependent regulator of chromatin subfamily E member 1-related (SMARCE1-related protein) (BRCA2-associated factor 35) (HMG box-containing protein 20B) (Structural DNA-binding protein BRAF35)
  - **P08057** max 0.933 (±0.000 across draws) at K119 — carries concept: **no**, 0/8 top residues on it
    - top residues: K119 I124 E126 E112 I127 E117 N131 L130
    - window @104: `ARVDKVDEERYDVEAKVTKNITEIADLNQKI`
    - Troponin I, cardiac muscle (Cardiac troponin I)

## Zinc finger_C2H2-type 3

- probe test AUC **0.770** (val 0.793), u=0.0
- unit 4024 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.45 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **Q9WTJ2** max 1.085 (±0.000 across draws) at M105 — carries concept: **yes**, 0/8 top residues on it
    - top residues: M105 K104 K106 V107 T103 L101 R102 L109
    - window @90: `LTDPQSRDQGFLRTKMKVTLGDSPNGDLFTC`
    - Putative transcription factor Ovo-like 1 (mOvo1) (mOvo1a)
  - **O95863** max 0.929 (±0.000 across draws) at A145 — carries concept: **yes**, 0/8 top residues on it
    - top residues: A145 L142 S143 Q138 L148 D147 E144 Q141
    - window @130: `PGLGQVPKQLAQLSEAKDLQARKAFNCKYCN`
    - Zinc finger protein SNAI1 (Protein snail homolog 1) (Protein sna)
  - **G5EFY4** max 0.923 (±0.000 across draws) at V160 — carries concept: **yes**, 0/8 top residues on it
    - top residues: V160 A157 K169 V162 Y159 T163 I170 E161
    - window @145: `ELQKEADLLDETAAYVEVTEESRQKIDEIPN`
    - Transcription factor egl-46 (Egg-laying defective protein 46)

## Domain_RRM 1

- probe test AUC **0.761** (val 0.773), u=0.0
- unit 9077 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.26 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **P08758** max 0.785 (±0.000 across draws) at S46 — carries concept: **no**, 0/8 top residues on it
    - top residues: S46 R45 S44 I53 T118 N47 R117 L41
    - window @31: `LGTDEESILTLLTSRSNAQRQEISAAFKTLF`
    - Annexin A5 (Anchorin CII) (Annexin V) (Annexin-5) (Calphobindin I) (CPB-I) (Endonexin II) (Lipocortin V) (Placental anticoagulant protein 4) (PP4) (Placental anticoagulant protein I) (PAP-I) (Thromboplastin inhibitor) (Vascular anticoagulant-alpha) (VAC-alpha)
  - **P0A9K7** max 0.691 (±0.000 across draws) at V91 — carries concept: **no**, 0/8 top residues on it
    - top residues: V91 K94 A97 M90 L88 S93 D104 R87
    - window @76: `IAKRQPTASDLRLVMVISKTIAELERIGDVA`
    - Phosphate-specific transport system accessory protein PhoU (Pst system accessory protein PhoU) (Negative regulator of Pho regulon)
  - **Q9ZU77** max 0.628 (±0.000 across draws) at I126 — carries concept: **no**, 0/8 top residues on it
    - top residues: I126 H127 E124 L131 M125 T128 M129 A122
    - window @111: `GEESVALPAACAVEMIHTMSLIHDDLPCMDN`
    - Geranylgeranyl pyrophosphate synthase 7, chloroplastic (GGPP synthase 7) (GGPS7) (EC 2.5.1.-) ((2E,6E)-farnesyl diphosphate synthase 7) (Dimethylallyltranstransferase 7) (EC 2.5.1.1) (Farnesyl diphosphate synthase 7) (Farnesyltranstransferase 7) (EC 2.5.1.29) (Geranyltranstransferase 7) (EC 2.5.1.10)

## Domain_Tyrosine-protein phosphatase

- probe test AUC **0.759** (val 0.765), u=0.0
- unit 2769 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.43 (p0.1 / median / p99.9)
- orientation -1; 0.6% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P62137 carries=no, Q9DBB1 carries=yes, Q8BFV3 carries=yes)

  - **Q7Z6J8** max -0.000 (±0.000 across draws) at I254 — carries concept: **no**, 0/8 top residues on it
    - top residues: I254 S266 R265 A264 S263 S262 L261 Q260
    - window @239: `RSFPIIPRSWFVQSVIAQCLVQLSSARSTFR`
    - E3 ubiquitin-protein ligase E3D (EC 2.3.2.26) (HECT-type E3 ubiquitin transferase E3D) (UbcH10-binding protein with a HECT-like domain) (Ubiquitin-conjugating enzyme E2C-binding protein)
  - **Q9LSV0** max -0.000 (±0.000 across draws) at I281 — carries concept: **no**, 0/8 top residues on it
    - top residues: I281 E282 A283 V284 K285 F286 S287 R288
    - window @266: `KARSLGLGDLDFSAVIEAVKFSRE`
    - Glyoxylate/succinic semialdehyde reductase 1 (AtGLYR1) (AtGR1) (SSA reductase 1) (EC 1.1.1.79) (EC 1.1.1.n11) (Gamma-hydroxybutyrate dehydrogenase) (AtGHBDH)
  - **P0DI82** max -0.000 (±0.000 across draws) at M1 — carries concept: **no**, 0/8 top residues on it
    - top residues: M1 S2 G3 S4 F5 Y6 F7 V8
    - window @1: `MSGSFYFVIVGHHDNP`
    - Trafficking protein particle complex subunit 2B (MBP-1-interacting protein 2A) (MIP-2A)

## Zinc finger_C2H2-type

- probe test AUC **0.758** (val 0.802), u=0.0
- unit 4298 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.33 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q6ICG8** max 0.778 (±0.000 across draws) at L51 — carries concept: **no**, 0/8 top residues on it
    - top residues: L51 T54 Y56 V58 S55 R57 G281 A282
    - window @36: `RSEGSNVFSGRKTGTLFLTSYRVIFITSCSI`
    - Postacrosomal sheath WW domain-binding protein (WW domain-binding protein 2-like)
  - **Q54JH6** max 0.761 (±0.000 across draws) at Y10 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y10 G12 D34 F33 S11 G15 Q28 G14
    - window @1: `MEQLRVLEFYSGIGGMHYGLQESGV`
    - DNA (cytosine-5)-methyltransferase (EC 2.1.1.37)
  - **P14908** max 0.721 (±0.000 across draws) at Y54 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y54 G56 E77 P55 G58 L76 P102 R100
    - window @39: `TKTYKHPEELKVLDLYPGVGIQSAIFYNKYC`
    - Mitochondrial transcription factor 1 (EC 2.1.1.-) (Mitochondrial transcription factor mtTFB) (Mitochondrial-specificity factor) (RF1023)

## Domain_Ig-like C2-type 2

- probe test AUC **0.748** (val 0.721), u=0.0
- unit 4297 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.58 (p0.1 / median / p99.9)
- orientation -1; 0.7% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P08508 carries=yes, P27645 carries=yes, P0DTU4 carries=no)

  - **Q7Z6J8** max -0.000 (±0.000 across draws) at F249 — carries concept: **no**, 0/8 top residues on it
    - top residues: F249 Q260 V259 L258 C257 Q256 A255 I254
    - window @234: `IQSSERSFPIIPRSWFVQSVIAQCLVQLSSA`
    - E3 ubiquitin-protein ligase E3D (EC 2.3.2.26) (HECT-type E3 ubiquitin transferase E3D) (UbcH10-binding protein with a HECT-like domain) (Ubiquitin-conjugating enzyme E2C-binding protein)
  - **Q9LSV0** max -0.000 (±0.000 across draws) at A191 — carries concept: **no**, 0/8 top residues on it
    - top residues: A191 D199 S198 S197 L196 G195 S194 K193
    - window @176: `IMGSMMNAFSEGLVLADKSGLSSDTLLDILD`
    - Glyoxylate/succinic semialdehyde reductase 1 (AtGLYR1) (AtGR1) (SSA reductase 1) (EC 1.1.1.79) (EC 1.1.1.n11) (Gamma-hydroxybutyrate dehydrogenase) (AtGHBDH)
  - **P0DI82** max -0.000 (±0.000 across draws) at M1 — carries concept: **no**, 0/8 top residues on it
    - top residues: M1 S2 G3 S4 F5 Y6 F7 V8
    - window @1: `MSGSFYFVIVGHHDNP`
    - Trafficking protein particle complex subunit 2B (MBP-1-interacting protein 2A) (MIP-2A)

## Domain_Ig-like C2-type

- probe test AUC **0.741** (val 0.779), u=0.0
- unit 9683 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.61 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **P17790** max 1.015 (±0.000 across draws) at G285 — carries concept: **yes**, 1/8 top residues on it
    - top residues: G285 N286 T284 R283 T288 N91 H93 I194*
    - window @270: `VPLESSAGIYNISRTGNKTELRILKLNIEQD`
    - Basigin (5A11 antigen) (Blood-brain barrier HT7 antigen) (Neurothelin)
  - **Q9Y639** max 1.004 (±0.000 across draws) at E295 — carries concept: **no**, 0/8 top residues on it
    - top residues: E295 N293 M201 N296 K294 G94 N200 Y297
    - window @280: `MDIVNTSGRFFIINKENYTELNIVNLQITED`
    - Neuroplastin (Stromal cell-derived receptor 1) (SDR-1)
  - **Q9BX67** max 1.000 (±0.000 across draws) at S199 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S199* L197* N198* H196* G202* E200* F195* T201*
    - window @184: `SRANPRFRNSSFHLNSETGTLVFTAVHKDDS`
    - Junctional adhesion molecule C (JAM-C) (JAM-2) (Junctional adhesion molecule 3) (JAM-3) [Cleaved into: Soluble form of JAM-C (sJAM-C)]

## Domain_EF-hand 1

- probe test AUC **0.740** (val 0.763), u=0.0
- unit 9644 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.42 (p0.1 / median / p99.9)
- orientation +1; 1.2% of proteins carry the concept

  - **Q641Z8** max 0.905 (±0.000 across draws) at H129 — carries concept: **yes**, 8/8 top residues on it
    - top residues: H129* A141* N146* N144* V143* W147* L142* Q140*
    - window @114: `VDPEAYSWFQSVDADHSGYISLKELKQALVN`
    - Peflin (PEF protein with a long N-terminal hydrophobic domain) (Penta-EF hand domain-containing protein 1)
  - **O14593** max 0.896 (±0.000 across draws) at D114 — carries concept: **no**, 0/8 top residues on it
    - top residues: D114 K107 K112 N115 R111 G113 Q105 L110
    - window @99: `AQGELDQLKEHLRKGDNLVNKPDERGFTPLI`
    - DNA-binding protein RFXANK (Ankyrin repeat family A protein 1) (Regulatory factor X subunit B) (RFX-B) (Regulatory factor X-associated ankyrin-containing protein)
  - **Q9BR61** max 0.893 (±0.000 across draws) at T175 — carries concept: **no**, 0/8 top residues on it
    - top residues: T175 V183 K181 I178 S180 N182 H173 D172
    - window @160: `KNIFDYCRENNIDHITKAIKSKNVDVNVKDE`
    - Acyl-CoA-binding domain-containing protein 6

## Zinc finger_C2H2-type 4

- probe test AUC **0.737** (val 0.771), u=0.0
- unit 7943 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.36 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q9BR61** max 0.879 (±0.000 across draws) at T252 — carries concept: **no**, 0/8 top residues on it
    - top residues: T252 P251 G248 E263 C259 R254 G258 D250
    - window @237: `FLDIVELLLQSGADPTLRDQDGCLPEEVTGC`
    - Acyl-CoA-binding domain-containing protein 6
  - **O00170** max 0.847 (±0.000 across draws) at F288 — carries concept: **no**, 0/8 top residues on it
    - top residues: F288 Q285 A289 L292 W279 K273 A276 A284
    - window @273: `KAHAAVWNAQEAQADFAKVLELDPALAPVVS`
    - AH receptor-interacting protein (AIP) (Aryl-hydrocarbon receptor-interacting protein) (HBV X-associated protein 2) (XAP-2) (Immunophilin homolog ARA9)
  - **Q91XW8** max 0.840 (±0.000 across draws) at L276 — carries concept: **no**, 0/8 top residues on it
    - top residues: L276 R273 V277 A272 Q280 L264 Q261 T267
    - window @261: `QACLLLTEYERARDFLVRAQKEQPCNHDINN`
    - Inactive peptidyl-prolyl cis-trans isomerase FKBP6 (Inactive PPIase FKBP6) (36 kDa FK506-binding protein) (36 kDa FKBP) (FKBP-36) (FK506-binding protein 6) (FKBP-6) (Immunophilin FKBP36)

## Domain_LIM zinc-binding 2

- probe test AUC **0.736** (val 0.792), u=0.0
- unit 2750 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.70 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **Q9UPM6** max 0.960 (±0.000 across draws) at A132 — carries concept: **yes**, 6/8 top residues on it
    - top residues: A132* G135* Q137* C131* T129 W143* R136* R105
    - window @117: `IFCKMDYFSRFGTKCARCGRQIYASDWVRRA`
    - LIM/homeobox protein Lhx6 (LIM homeobox protein 6) (LIM/homeobox protein Lhx6.1)
  - **P61372** max 0.948 (±0.000 across draws) at A80 — carries concept: **yes**, 7/8 top residues on it
    - top residues: A80* D90* I77 G85* C79* S83* I84* F91*
    - window @65: `TYCKRDYIRLYGIKCAKCSIGFSKNDFVMRA`
    - Insulin gene enhancer protein ISL-1 (Islet-1)
  - **P09088** max 0.948 (±0.000 across draws) at A90 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A90* V102* M101* G95* K93* C89* H87* Y103*
    - window @75: `YCSQHYYKDHSIHRCAGCKKGVSPTDMVYKL`
    - Mechanosensory protein 3

## Domain_Nudix hydrolase

- probe test AUC **0.731** (val 0.785), u=0.0
- unit 9595 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.50 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **P15496** max 0.998 (±0.000 across draws) at I211 — carries concept: **yes**, 8/8 top residues on it
    - top residues: I211* Y210* D209* F213* G204* L212* Y214* K215*
    - window @196: `MAPSNEPWGEHEIDYILFYKINAKENLTVNP`
    - Isopentenyl-diphosphate delta-isomerase (EC 5.3.3.2) (Isopentenyl pyrophosphate isomerase) (IPP isomerase)
  - **P53370** max 0.927 (±0.000 across draws) at C227 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C227* Q240* T235* C239* N237* F238* I225* Y232*
    - window @212: `HTNPGAFGKSDMYIICRLKPYSFTINFCQEE`
    - Nudix hydrolase 6 (Antisense basic fibroblast growth factor) (FAD diphosphatase NUDT6) (EC 3.6.1.18) (NADH pyrophosphatase NUDT6) (EC 3.6.1.22) (Nucleoside diphosphate-linked moiety X motif 6) (Nudix motif 6) (Protein GFG)
  - **Q96G61** max 0.869 (±0.000 across draws) at V100 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V100* T99* V97* Y96* L98* E102* T101* V95*
    - window @85: `QNQDRKHRTYVYVLTVTELLEDWEDSVSIGR`
    - Diphosphoinositol polyphosphate phosphohydrolase 3-beta (DIPP-3-beta) (DIPP3-beta) (hDIPP3beta) (EC 3.6.1.52) (Diadenosine 5',5'''-P1,P6-hexaphosphate hydrolase 3-beta) (Diadenosine hexaphosphate hydrolase (AMP-forming)) (EC 3.6.1.60) (Nucleoside diphosphate-linked moiety X motif 11) (Nudix motif 11) (hAps1)

## Compositional bias_Low complexity

- probe test AUC **0.711** (val 0.721), u=0.0
- unit 9952 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.44 (p0.1 / median / p99.9)
- orientation +1; 10.6% of proteins carry the concept

  - **P43276** max 0.844 (±0.000 across draws) at A7 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A7* T9* E8* P6* A5* T4* A11* S2*
    - window @1: `MSETAPAETAAPAPVEKSPAKK`
    - Histone H1.5 (H1 VAR.5) (H1b)
  - **P02253** max 0.819 (±0.000 across draws) at P9 — carries concept: **yes**, 8/8 top residues on it
    - top residues: P9* A8* P6* A10* A7* A5* A11* T4*
    - window @1: `MSETAPAAPAAAPPAEKTPVKKKA`
    - Histone H1.2 (CTL-1)
  - **P67809** max 0.814 (±0.000 across draws) at E319 — carries concept: **yes**, 0/8 top residues on it
    - top residues: E319 A323 P11 E324 A318 G322 E317 T7
    - window @304: `KAADPPAENSSAPEAEQGGAE`
    - Y-box-binding protein 1 (YB-1) (CCAAT-binding transcription factor I subunit A) (CBF-A) (DNA-binding protein B) (DBPB) (Enhancer factor I subunit A) (EFI-A) (Nuclease-sensitive element-binding protein 1) (Y-box transcription factor)

## Zinc finger_any

- probe test AUC **0.700** (val 0.703), u=0.0
- unit 8899 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.45 (p0.1 / median / p99.9)
- orientation +1; 1.9% of proteins carry the concept

  - **Q84ME1** max 0.996 (±0.000 across draws) at L240 — carries concept: **yes**, 0/8 top residues on it
    - top residues: L240 L221 I219 E235 I242 Y238 F223 V237
    - window @225: `SLDDLSKPSPEEVYPLVISAETVISPSSVSE`
    - Probable E3 ubiquitin-protein ligase LUL3 (EC 2.3.2.27) (Probable RING-type E3 ubiquitin transferase LUL3) (Protein LOG2-LIKE UBIQUITIN LIGASE 3) (RING finger protein 398)
  - **Q91YL2** max 0.730 (±0.000 across draws) at L153 — carries concept: **yes**, 0/8 top residues on it
    - top residues: L153 L146 G156 P164 V154 I150 I149 I157
    - window @138: `GRHEGVPTLEGIIQQLVNGIISPAAVPSLGL`
    - E3 ubiquitin-protein ligase RNF126 (EC 2.3.2.27) (RING finger protein 126)
  - **Q8T913** max 0.694 (±0.000 across draws) at V230 — carries concept: **no**, 0/8 top residues on it
    - top residues: V230 D228 L226 R229 Y231 K227 H219 T221
    - window @215: `ISSKHKTRLFPLKDRVYLKLTIADPFACIAS`
    - E3 ubiquitin-protein ligase Fancl (EC 2.3.2.27) (Fanconi anemia group L protein homolog)

## Domain_EF-hand 3

- probe test AUC **0.699** (val 0.690), u=0.0
- unit 1200 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.55 (p0.1 / median / p99.9)
- orientation +1; 0.7% of proteins carry the concept

  - **Q9D3N2** max 0.885 (±0.000 across draws) at C17 — carries concept: **yes**, 0/8 top residues on it
    - top residues: C17 D21 N16 E24 F20 L13 T14 L9
    - window @2: `NRKKLQKLTDTLTKNCKHFDKFEVKCLITLF`
    - Calaxin (EF-hand calcium-binding domain-containing protein 1)
  - **Q9JJ57** max 0.865 (±0.000 across draws) at T41 — carries concept: **yes**, 0/8 top residues on it
    - top residues: T41 R46 E39 M42 L38 H45 P47 C44
    - window @26: `YYQYQRDKIEDELEMTMVCHRPEGLEQLEAQ`
    - A-type potassium channel modulatory protein KCNIP1 (Kv channel-interacting protein 1) (KChIP1) (Potassium channel-interacting protein 1)
  - **O81223** max 0.816 (±0.000 across draws) at V28 — carries concept: **yes**, 0/8 top residues on it
    - top residues: V28 T32 T29 L25 P30 F31 S27 P22
    - window @13: `AMRPPGYEDPELLASVTPFTVEEVEALYELF`
    - Calcineurin B-like protein 4 (Protein SALT OVERLY SENSITIVE 3)

## Active site_Proton acceptor

- probe test AUC **0.694** (val 0.704), u=0.0
- unit 2292 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.30 (p0.1 / median / p99.9)
- orientation +1; 6.4% of proteins carry the concept

  - **Q66H21** max 0.930 (±0.000 across draws) at D114 — carries concept: **yes**, 0/8 top residues on it
    - top residues: D114 D111 D132 D136 L377 H378 L379 S380
    - window @99: `LCALGLFIYQSLDAIDGKQARRTNSCSPLGE`
    - Cholinephosphotransferase 1 (EC 2.7.8.2) (Diacylglycerol cholinephosphotransferase 1)
  - **Q9UJA2** max 0.928 (±0.000 across draws) at D169 — carries concept: **no**, 0/8 top residues on it
    - top residues: D169 D150 D147 D173 D202 A172 T281 A282
    - window @154: `ARNWANQRSALGSALDPLADKILISILYVSL`
    - Cardiolipin synthase (CMP-forming) (CLS) (EC 2.7.8.41) (Protein GCD10 homolog)
  - **Q9Z1N4** max 0.925 (±0.000 across draws) at D117 — carries concept: **yes**, 0/8 top residues on it
    - top residues: D117 D120 S281 A282 G283 V284 L285 A286
    - window @102: `SQYSAIKEEDLVVWVDPVDGTKEYTEGLLDN`
    - 3'(2'),5'-bisphosphate nucleotidase 1 (EC 3.1.3.7) (3'-phosphoadenosine 5'-phosphate phosphatase) (PAP phosphatase) (Bisphosphate 3'-nucleotidase 1) (BPntase 1) (Inositol-polyphosphate 1-phosphatase) (EC 3.1.3.57) (RnPIP) (scHAL2 analogous 3)

## Domain_Ig-like C2-type 1

- probe test AUC **0.692** (val 0.706), u=0.0
- unit 8137 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.65 (p0.1 / median / p99.9)
- orientation +1; 0.7% of proteins carry the concept

  - **P04440** max 0.985 (±0.000 across draws) at T228 — carries concept: **no**, 0/8 top residues on it
    - top residues: T228 G231 G229 F233 L227 T226 G232 A230
    - window @213: `VEWKAQSDSARSKTLTGAGGFVLGLIICGVG`
    - HLA class II histocompatibility antigen, DP beta 1 chain (HLA class II histocompatibility antigen, DP(W4) beta chain) (MHC class II antigen DPB1)
  - **P79483** max 0.969 (±0.000 across draws) at S230 — carries concept: **no**, 0/8 top residues on it
    - top residues: S230 G233 G231 F235 L229 G234 L237 Q225
    - window @215: `VEWRARSESAQSKMLSGVGGFVLGLLFLGAG`
    - HLA class II histocompatibility antigen, DR beta 3 chain (MHC class II antigen DRB3)
  - **P13762** max 0.969 (±0.000 across draws) at S230 — carries concept: **no**, 0/8 top residues on it
    - top residues: S230 G233 G231 F235 L229 G234 L237 V232
    - window @215: `VQWSARSESAQSKMLSGVGGFVLGLLFLGTG`
    - HLA class II histocompatibility antigen, DR beta 4 chain (MHC class II antigen DRB4)

## Region_Disordered

- probe test AUC **0.682** (val 0.688), u=0.0
- unit 9952 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.44 (p0.1 / median / p99.9)
- orientation +1; 38.9% of proteins carry the concept

  - **P43276** max 0.844 (±0.000 across draws) at A7 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A7* T9* E8* P6* A5* T4* A11* S2*
    - window @1: `MSETAPAETAAPAPVEKSPAKK`
    - Histone H1.5 (H1 VAR.5) (H1b)
  - **P02253** max 0.819 (±0.000 across draws) at P9 — carries concept: **yes**, 8/8 top residues on it
    - top residues: P9* A8* P6* A10* A7* A5* A11* T4*
    - window @1: `MSETAPAAPAAAPPAEKTPVKKKA`
    - Histone H1.2 (CTL-1)
  - **P67809** max 0.814 (±0.000 across draws) at E319 — carries concept: **yes**, 8/8 top residues on it
    - top residues: E319* A323* P11* E324* A318* G322* E317* T7*
    - window @304: `KAADPPAENSSAPEAEQGGAE`
    - Y-box-binding protein 1 (YB-1) (CCAAT-binding transcription factor I subunit A) (CBF-A) (DNA-binding protein B) (DBPB) (Enhancer factor I subunit A) (EFI-A) (Nuclease-sensitive element-binding protein 1) (Y-box transcription factor)

## Compositional bias_Polar residues

- probe test AUC **0.679** (val 0.685), u=0.0
- unit 9340 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.47 (p0.1 / median / p99.9)
- orientation +1; 10.1% of proteins carry the concept

  - **Q9UJD0** max 0.705 (±0.000 across draws) at S116 — carries concept: **no**, 0/8 top residues on it
    - top residues: S116 T108 T112 S306 N115 P305 S117 T120
    - window @101: `RQGSRESTDGSTNSNSSDGTFIFPTTRLGAE`
    - Regulating synaptic membrane exocytosis protein 3 (Nim3) (RIM3 gamma) (Rab-3-interacting molecule 3) (RIM 3)
  - **Q8K352** max 0.697 (±0.000 across draws) at T147 — carries concept: **yes**, 1/8 top residues on it
    - top residues: T147* T103 S117 S153 P114 P154 M100 S120
    - window @132: `EQEEREPPSLSRQTSTGSELCSPGPGSGSFL`
    - SAM and SH3 domain-containing protein 3 (SH3 protein expressed in lymphocytes)
  - **Q92597** max 0.696 (±0.000 across draws) at S332 — carries concept: **yes**, 2/8 top residues on it
    - top residues: S332* S326 S344 T335* T340 S347 S342 T375
    - window @317: `SASMTRLMRSRTASGSSVTSLDGTRSRSHTS`
    - Protein NDRG1 (Differentiation-related gene 1 protein) (DRG-1) (N-myc downstream-regulated gene 1 protein) (Nickel-specific induction protein Cap43) (Reducing agents and tunicamycin-responsive protein) (RTP) (Rit42)

## Motif_Nuclear localization signal

- probe test AUC **0.675** (val 0.685), u=0.0
- unit 2141 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.35 (p0.1 / median / p99.9)
- orientation +1; 1.9% of proteins carry the concept

  - **Q8K352** max 0.934 (±0.000 across draws) at W76 — carries concept: **no**, 0/8 top residues on it
    - top residues: W76 A78 T83 N85 S81 M84 I80 V79
    - window @61: `TPEDSGKSGKKLGKKWRAVISRTMNRKMGKM`
    - SAM and SH3 domain-containing protein 3 (SH3 protein expressed in lymphocytes)
  - **O88667** max 0.892 (±0.000 across draws) at A278 — carries concept: **no**, 0/8 top residues on it
    - top residues: A278 I285 F281 G283 D21 L282 S273 N289
    - window @263: `RRQAGTRRRESLGKKAKRFLGRIVARNSRKM`
    - GTP-binding protein RAD
  - **O60759** max 0.809 (±0.000 across draws) at V337 — carries concept: **no**, 0/8 top residues on it
    - top residues: V337 S332 L342 G335 L341 Q340 R333 R338
    - window @322: `SSMFGTLPRKSRKGSVRKQLLKFIPGLHRAV`
    - Cytohesin-interacting protein (Cytohesin binder and regulator) (CYBR) (Cytohesin-associated scaffolding protein) (CASP) (Cytohesin-binding protein HE) (Cbp HE) (Pleckstrin homology Sec7 and coiled-coil domains-binding protein)

## Domain_EF-hand 2

- probe test AUC **0.668** (val 0.685), u=0.0
- unit 8459 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.61 (p0.1 / median / p99.9)
- orientation +1; 1.2% of proteins carry the concept

  - **Q7FZF1** max 0.946 (±0.000 across draws) at Y179 — carries concept: **yes**, 0/8 top residues on it
    - top residues: Y179 P180 T178 V176 F175 A177 P189 L191
    - window @164: `DGIIDLEEWENFVATYPLTLKNMTIPFLKDI`
    - Calcineurin B-like protein 5 (SOS3-like calcium-binding protein 4)
  - **P50117** max 0.929 (±0.000 across draws) at L86 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L86* R85* V87* M83* A84* L82* A89* H88*
    - window @71: `DKQLSFEEFVILMARLVHASHEEMHKNAPHD`
    - Protein S100-A9 (Calgranulin-B) (Migration inhibitory factor-related protein 14) (MRP-14) (p14) (S100 calcium-binding protein A9)
  - **P06702** max 0.929 (±0.000 across draws) at L86 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L86* R85* T87* M83* L82* A84* W88* A89*
    - window @71: `DKQLSFEEFIMLMARLTWASHEKMHEGDEGP`
    - Protein S100-A9 (Calgranulin-B) (Calprotectin L1H subunit) (Leukocyte L1 complex heavy chain) (Migration inhibitory factor-related protein 14) (MRP-14) (p14) (S100 calcium-binding protein A9)

## Compositional bias_Basic and acidic residues

- probe test AUC **0.664** (val 0.664), u=0.0
- unit 7929 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.37 (p0.1 / median / p99.9)
- orientation +1; 13.0% of proteins carry the concept

  - **Q5HZ36** max 0.861 (±0.000 across draws) at S176 — carries concept: **no**, 0/8 top residues on it
    - top residues: S176 P128 N309 H178 P180 A333 K174 Y179
    - window @161: `NKQLIDQTNNNNHKESDHYPLNHKTNFDEDH`
    - GATA transcription factor 21 (Protein GATA, NITRATE-INDUCIBLE, CARBON-METABOLISM INVOLVED) (AtGNC)
  - **P31270** max 0.814 (±0.000 across draws) at K210 — carries concept: **yes**, 7/8 top residues on it
    - top residues: K210* R212* T203 R214* P216* R213* E211* E209*
    - window @195: `GGGGGCRETAAAAEEKERRRRPESSSSPESS`
    - Homeobox protein Hox-A11 (Homeobox protein Hox-1I)
  - **Q9ER42** max 0.808 (±0.000 across draws) at T237 — carries concept: **yes**, 7/8 top residues on it
    - top residues: T237* R233* K235* Q231* A241* K239* G245* T229
    - window @222: `IPTSEQLTEQERAKETEKPAETPGEPSDRNC`
    - Homeobox protein BarH-like 1

## Active site_any

- probe test AUC **0.620** (val 0.631), u=0.0
- unit 4069 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.29 (p0.1 / median / p99.9)
- orientation +1; 14.9% of proteins carry the concept

  - **Q6E1M8** max 0.903 (±0.000 across draws) at Y223 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y223 P221 P108 T140 G142 F225 V283 S165
    - window @208: `FVRTALKHGVSLIPAYAFGETDLYDQHIFTP`
    - Acyl-CoA wax alcohol acyltransferase 2 (EC 2.3.1.75) (11-cis-specific retinyl-ester synthase) (11-cis-RE-synthase) (Acyl-CoA retinol O-fatty-acyltransferase) (ARAT) (Retinol O-fatty-acyltransferase) (EC 2.3.1.76) (Diacylglycerol O-acyltransferase 2-like protein 4) (EC 2.3.1.20) (Long-chain-alcohol O-fatty-acyltransferase 2) (Wax synthase) (mWS)
  - **O15120** max 0.868 (±0.000 across draws) at V203 — carries concept: **no**, 0/8 top residues on it
    - top residues: V203 P201 Q144 A119 E229 K120 P171 S205
    - window @188: `AFYLAVQAQVPIVPVVYSSFSSFYNTKKKFF`
    - 1-acyl-sn-glycerol-3-phosphate acyltransferase beta (EC 2.3.1.51) (1-acylglycerol-3-phosphate O-acyltransferase 2) (1-AGP acyltransferase 2) (1-AGPAT 2) (Lysophosphatidic acid acyltransferase beta) (LPAAT-beta)
  - **P10599** max 0.829 (±0.000 across draws) at D58 — carries concept: **yes**, 0/8 top residues on it
    - top residues: D58 E56 K81 S28 W31 D60 L55 V57
    - window @43: `HSLSEKYSNVIFLEVDVDDCQDVASECEVKC`
    - Thioredoxin (Trx) (ATL-derived factor) (ADF) (Surface-associated sulphydryl protein) (SASP) (allergen Hom s Trx)

## Beta strand

- probe test AUC **0.555** (val 0.559), u=0.0
- unit 1514 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.39 (p0.1 / median / p99.9)
- orientation +1; 31.0% of proteins carry the concept

  - **F4JAU3** max 0.887 (±0.000 across draws) at L125 — carries concept: **no**, 0/8 top residues on it
    - top residues: L125 Q126 V127 D124 E123 L210 L128 A209
    - window @110: `KLSTWTFLPKENGEDLQVLRYEHGQKYDAHF`
    - Prolyl 4-hydroxylase 2 (AtP4H-2) (AtP4H2) (EC 1.14.11.2)
  - **Q24JN5** max 0.875 (±0.000 across draws) at L167 — carries concept: **no**, 0/8 top residues on it
    - top residues: L167 Q168 V169 E213 S224 G166 F284 A249
    - window @152: `RISDFTFIPVENGEGLQVLHYQVGQKYEPHY`
    - Prolyl 4-hydroxylase 5 (AtP4H5) (EC 1.14.11.2)
  - **Q8H113** max 0.772 (±0.000 across draws) at G235 — carries concept: **no**, 0/8 top residues on it
    - top residues: G235 L237 L249 T247 V300 T238 D257 A248
    - window @220: `VNQENVIGCGAHTDYGLLTLINQDDDKTALQ`
    - Homoarginine-6-hydroxylase 2-ODD-C23.2 (EC 1.14.11.-) (2-oxoglutarate-dependent dioxygenase C23.2) (At2-ODD-C23.2) (EC 1.14.11.-) (Arginine-5-hydroxylase 2-ODD-C23.2) (EC 1.14.11.-) (Protein DARK-INDUCIBLE 11)

## Helix

- probe test AUC **0.553** (val 0.562), u=0.0
- unit 9340 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.47 (p0.1 / median / p99.9)
- orientation -1; 34.1% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9UJD0 carries=no, Q8K352 carries=yes, Q92597 carries=yes)

  - **Q7Z6J8** max -0.000 (±0.000 across draws) at S366 — carries concept: **no**, 0/8 top residues on it
    - top residues: S366 D289 Y228 M229 T230 E231 I232 I233
    - window @351: `LTLPSATCLELLLILSKSNANLPSSLRRVNS`
    - E3 ubiquitin-protein ligase E3D (EC 2.3.2.26) (HECT-type E3 ubiquitin transferase E3D) (UbcH10-binding protein with a HECT-like domain) (Ubiquitin-conjugating enzyme E2C-binding protein)
  - **Q9LSV0** max -0.000 (±0.000 across draws) at I281 — carries concept: **yes**, 5/8 top residues on it
    - top residues: I281* E282* A283* V284* K285* F286 S287 R288
    - window @266: `KARSLGLGDLDFSAVIEAVKFSRE`
    - Glyoxylate/succinic semialdehyde reductase 1 (AtGLYR1) (AtGR1) (SSA reductase 1) (EC 1.1.1.79) (EC 1.1.1.n11) (Gamma-hydroxybutyrate dehydrogenase) (AtGHBDH)
  - **P0DI82** max -0.000 (±0.000 across draws) at M1 — carries concept: **no**, 0/8 top residues on it
    - top residues: M1 S2 G3 S4 F5 Y6 F7 V8
    - window @1: `MSGSFYFVIVGHHDNP`
    - Trafficking protein particle complex subunit 2B (MBP-1-interacting protein 2A) (MIP-2A)

## Turn

- probe test AUC **0.535** (val 0.540), u=0.0
- unit 5914 = block None, neuron None; corpus tails +0.00 / +0.00 / +0.36 (p0.1 / median / p99.9)
- orientation +1; 26.2% of proteins carry the concept

  - **O14543** max 0.728 (±0.000 across draws) at R77 — carries concept: **no**, 0/8 top residues on it
    - top residues: R77 Q76 S88 G89 H78 S101 T111 G100
    - window @62: `AEPAGTFLIRDSSDQRHFFTLSVKTQSGTKN`
    - Suppressor of cytokine signaling 3 (SOCS-3) (Cytokine-inducible SH2 protein 3) (CIS-3) (STAT-induced STAT inhibitor 3) (SSI-3)
  - **Q63768** max 0.721 (±0.000 across draws) at R56 — carries concept: **no**, 0/8 top residues on it
    - top residues: R56 Q168 P44 S43 V57 S55 P69 T42
    - window @41: `STSPGDYVLSVSENSRVSHYIINSSGPRPPV`
    - Adapter molecule crk (Proto-oncogene c-Crk) (p38)
  - **O35717** max 0.715 (±0.000 across draws) at D79 — carries concept: **no**, 0/8 top residues on it
    - top residues: D79 A90 S78 G91 Y80 K103 G102 S89
    - window @64: `EAPEGTFLIRDSSHSDYLLTISVKTSAGPTN`
    - Suppressor of cytokine signaling 2 (SOCS-2)
