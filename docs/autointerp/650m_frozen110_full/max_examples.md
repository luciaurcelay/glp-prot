# Maximally activating proteins per GLP meta-neuron (test, 2416 proteins, 630034 residues, 3 draws)

Illustrative, as in Luo et al. Table 5. Marked residues are the top 8 by the unit's activation within that protein (`*` = labelled with the concept); the window is centred on the peak.

## Summary

Over 110 concepts x top-3 proteins. `carries` = the protein has >= 1 residue labelled with the unit's concept; chance is the mean per-concept share of proteins that carry it (**0.033**). 61/110 units are higher OFF the concept (negative orientation), so their raw-ranked table cannot show it.

| ranking | carries concept | peak residue on concept |
|---|---|---|
| raw (Luo et al.) | 0.158 | 0.115 |
| oriented | 0.303 | 0.239 |

## Motif_Effector region

- probe test AUC **1.000** (val 1.000), u=0.5
- unit 101965 = block 19, neuron 4685; corpus tails -9.88 / -0.03 / +0.66 (p0.1 / median / p99.9)
- orientation -1; 0.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P53829 carries=no, O81902 carries=no, Q80X86 carries=no)

  - **P32233** max 17.583 (±0.655 across draws) at E95 — carries concept: **no**, 0/8 top residues on it
    - top residues: E95 F96 T97 Y94 T100 L99 T98 A93
    - window @80: `LLSNLAGVYSEVAAYEFTTLTTVPGVIRYKG`
    - Developmentally-regulated GTP-binding protein 1 (DRG-1) (Neural precursor cell expressed developmentally down-regulated protein 3) (NEDD-3) (Translation factor GTPase DRG1) (TRAFAC GTPase DRG1) (EC 3.6.5.-)
  - **Q9JJM9** max 17.063 (±0.738 across draws) at S77 — carries concept: **no**, 0/8 top residues on it
    - top residues: S77 E79 L75 R81 A78 L76 E80 R73
    - window @62: `HSLFLTDLYKDRKLLSAEERINQTVEILKHT`
    - Septin-5 (Cell division control-related protein 1) (CDCrel-1) (Peanut-like protein 1)
  - **Q9WU34** max 16.942 (±0.695 across draws) at E97 — carries concept: **no**, 0/8 top residues on it
    - top residues: E97 E96 R95 N94 S92 K98 W93 S91
    - window @82: `FKSQVSRKASSWNREEKIPKTVEIKAIGHVI`
    - Neuronal-specific septin-3 (G-septin) (P40)

## Region_Alpha-3

- probe test AUC **0.999** (val 0.998), u=0.9
- unit 68058 = block 13, neuron 1498; corpus tails -2.37 / -0.00 / +0.27 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P18287 carries=no, P0DI82 carries=no, Q9UL33 carries=no)

  - **Q5UKY4** max 5.004 (±0.095 across draws) at V261 — carries concept: **no**, 0/8 top residues on it
    - top residues: V261 F263 L259 I260 V252 I249 F265 S245
    - window @246: `LLSILYVKLAVTVLIVGFAFFQKRNYFSSRD`
    - Cell surface glycoprotein CD200 receptor 3 (CD200 cell surface glycoprotein receptor-like 3) (CD200 receptor-like 3) (CD200 cell surface glycoprotein receptor-like b) (CD200RLb) (Cell surface glycoprotein OX2 receptor 3)
  - **Q8TD46** max 4.960 (±0.218 across draws) at F283 — carries concept: **no**, 0/8 top residues on it
    - top residues: F283 I280 L286 G282 L287 I284 W285 T279
    - window @268: `IPYIILTIIILTIVGFIWLLKVNGCRKYKLN`
    - Cell surface glycoprotein CD200 receptor 1 (CD200 cell surface glycoprotein receptor) (Cell surface glycoprotein OX2 receptor 1)
  - **Q9JKE2** max 4.465 (±0.023 across draws) at I223 — carries concept: **no**, 0/8 top residues on it
    - top residues: I223 L221 S202 V224 I219 V198 F218 D196
    - window @208: `ICGLLSKSLVFIILFIVTKRTFG`
    - Triggering receptor expressed on myeloid cells 1 (TREM-1) (CD antigen CD354)

## Domain_DHHC

- probe test AUC **0.998** (val 0.988), u=0.9
- unit 122551 = block 23, neuron 4791; corpus tails -1.26 / +0.03 / +3.72 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q9H0W9** max 9.569 (±0.028 across draws) at T267 — carries concept: **no**, 0/8 top residues on it
    - top residues: T267 F269 H268 S271 E265 D286 F270 H266
    - window @252: `VFVSRDPGFDLRLEHTHFFSRHGEGGHYHYD`
    - Beta-keto L-gulonate decarboxylase (BKGD) (EC 4.1.1.34)
  - **O75367** max 8.198 (±0.079 across draws) at I306 — carries concept: **no**, 0/8 top residues on it
    - top residues: I306 I81 P309 C294 N316 G314 G312 S313
    - window @291: `VKNCLALADDKKLKSIAFPSIGSGRNGFPKQ`
    - Core histone macro-H2A.1 (Histone macroH2A1) (mH2A1) (Histone H2A.y) (H2A/y) (Medulloblastoma antigen MU-MB-50.205)
  - **Q02874** max 8.157 (±0.078 across draws) at I305 — carries concept: **no**, 0/8 top residues on it
    - top residues: I305 I81 P308 C293 N315 G313 G311 S312
    - window @290: `VKNCLALADDRKLKSIAFPSIGSGRNGFPKQ`
    - Core histone macro-H2A.1 (Histone macroH2A1) (mH2A1) (H2A.y) (H2A/y)

## Region_NMP

- probe test AUC **0.998** (val 0.997), u=0.5
- unit 68765 = block 13, neuron 2205; corpus tails -9.99 / +0.02 / +0.55 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P22760 carries=no, Q6L545 carries=no, Q99PG0 carries=no)

  - **P52920** max 21.551 (±0.398 across draws) at I112 — carries concept: **no**, 0/8 top residues on it
    - top residues: I112 C113 G114 S116 P115 D111 H119 L117
    - window @97: `LSADEDLQVGAMDLDICGPSLPHMLGCIKET`
    - Cytosolic Fe-S cluster assembly factor NBP35 (Nucleotide-binding protein 35)
  - **O54984** max 17.076 (±0.466 across draws) at A76 — carries concept: **no**, 0/8 top residues on it
    - top residues: A76 T73 D74 I79 N78 H77 P75 S72
    - window @61: `LSKGRESVLIISTDPAHNISDAFDQKFSKVP`
    - ATPase GET3 (EC 3.6.4.-) (Arsenical pump-driving ATPase) (Arsenite-stimulated ATPase) (Guided entry of tail-anchored proteins factor 3, ATPase)
  - **P18064** max 16.168 (±0.908 across draws) at V77 — carries concept: **no**, 0/8 top residues on it
    - top residues: V77 I78 H79 P76 Y74 T85 V75 Q84
    - window @62: `FQTGFDEGELKSYVPVIHANVYQTIKLLHDG`
    - Guanine nucleotide-binding protein alpha-1 subunit (GP-alpha-1)

## Domain_H15

- probe test AUC **0.997** (val 0.996), u=0.9
- unit 107273 = block 20, neuron 4873; corpus tails -0.86 / +0.01 / +3.66 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P02263** max 7.423 (±0.123 across draws) at N95 — carries concept: **no**, 0/8 top residues on it
    - top residues: N95 N69 L98 L97 K96 G68 R72 A71
    - window @80: `IPRHLQLAIRNDEELNKLLGKVTIAQGGVLP`
    - Histone H2A-IV
  - **Q99878** max 7.333 (±0.197 across draws) at N95 — carries concept: **no**, 0/8 top residues on it
    - top residues: N95 L98 N69 L97 G68 K96 R72 A71
    - window @80: `IPRHLQLAIRNDEELNKLLGKVTIAQGGVLP`
    - Histone H2A type 1-J (Histone H2A/e)
  - **Q5M8Q2** max 6.716 (±0.098 across draws) at R90 — carries concept: **no**, 0/8 top residues on it
    - top residues: R90 L89 V65 T68 Q91 T69 G63 A66
    - window @75: `APEDVRLVVQNNEQLRQLFKPGGTSVNEDDN`
    - Histone H2A-like 1 (H2A.L.1) (H2AL1) (Histone H2Alike 1)

## Domain_v-SNARE coiled-coil homology

- probe test AUC **0.997** (val 0.997), u=0.9
- unit 97425 = block 19, neuron 145; corpus tails -0.78 / +0.01 / +1.85 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **O70534** max 6.453 (±0.093 across draws) at G199 — carries concept: **no**, 0/8 top residues on it
    - top residues: G199 G118 G161 G79 G48 T116 P238 P159
    - window @184: `VCTDIGGDFRCRCPAGFVDKTCSRPVSNCAS`
    - Protein delta homolog 1 (DLK-1) (Preadipocyte factor 1) (Pref-1) [Cleaved into: Fetal antigen 1 (FA1)]
  - **Q9WV75** max 5.015 (±0.006 across draws) at R305 — carries concept: **no**, 0/8 top residues on it
    - top residues: R305 V306 Q307 A309 Y303 T301 P308 N310
    - window @290: `GPCGKLGAKSRTRYVRVQPANNGTPCPELEE`
    - Spondin-2 (Mindin)
  - **P12025** max 4.446 (±0.064 across draws) at R108 — carries concept: **no**, 0/8 top residues on it
    - top residues: R108 A107 Q61 S94 T103 T57 K105 Q101
    - window @93: `GSTGTKARQGTLKKARYNAQCQETIRVTKPC`
    - Midkine (MK) (Retanoic acid-responsive protein) (Retinoic acid-induced differentiation factor)

## Domain_GST N-terminal

- probe test AUC **0.997** (val 0.998), u=0.5
- unit 99426 = block 19, neuron 2146; corpus tails -1.33 / -0.00 / +2.54 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P21369 carries=no, P55034 carries=no, P53184 carries=no)

  - **P32173** max 4.514 (±0.529 across draws) at D101 — carries concept: **no**, 0/8 top residues on it
    - top residues: D101 P103 P106 W94 L113 C100 T102 R112
    - window @86: `VMQQEAGEWFLFCPCDTPYIPPDLAARLNHQ`
    - Molybdenum cofactor guanylyltransferase (MoCo guanylyltransferase) (EC 2.7.7.77) (GTP:molybdopterin guanylyltransferase) (Mo-MPT guanylyltransferase) (Molybdopterin guanylyltransferase) (Molybdopterin-guanine dinucleotide biosynthesis protein A) (Molybdopterin-guanine dinucleotide synthase) (MGD synthase) (Protein FA)
  - **Q05852** max 3.369 (±0.147 across draws) at D132 — carries concept: **no**, 0/8 top residues on it
    - top residues: D132 D133 I134 P125 G131 I38 V135 L129
    - window @117: `ARNFIGDEPFAVLLGDDIVQAETPGLRQLMD`
    - UTP--glucose-1-phosphate uridylyltransferase (EC 2.7.7.9) (Alpha-D-glucosyl-1-phosphate uridylyltransferase) (General stress protein 33) (GSP33) (UDP-glucose pyrophosphorylase) (UDPGP) (UGPase) (Uridine diphosphoglucose pyrophosphorylase)
  - **P0AEP3** max 3.142 (±0.134 across draws) at D137 — carries concept: **no**, 0/8 top residues on it
    - top residues: D137 I139 P130 V138 I134 V45 I42 P136
    - window @122: `AHPVVGDEPVAVILPDVILDEYESDLSQDNL`
    - UTP--glucose-1-phosphate uridylyltransferase (EC 2.7.7.9) (Alpha-D-glucosyl-1-phosphate uridylyltransferase) (UDP-Glc PPase) (UDP-glucose pyrophosphorylase) (UDPGP) (Uridine diphosphoglucose pyrophosphorylase)

## Domain_MARVEL

- probe test AUC **0.996** (val 0.996), u=0.5
- unit 101188 = block 19, neuron 3908; corpus tails -4.21 / +0.00 / +2.62 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9D6H2 carries=no, Q9Z1D1 carries=no, O43396 carries=no)

  - **O43760** max 9.603 (±0.749 across draws) at V39 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V39* G122* E46* C42* G45* Y44* L126* I43*
    - window @24: `PQVVARAVCLVFALIVFSCIYGEGYSNAHES`
    - Synaptogyrin-2 (Cellugyrin)
  - **P21145** max 9.100 (±0.328 across draws) at V37 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V37* V41* L40* A42* A102* W38* E106* A109*
    - window @22: `LPDLLFIFEFIFGGLVWILVASSLVPWPLVQ`
    - Myelin and lymphocyte protein (T-lymphocyte maturation-associated protein)
  - **Q9Y342** max 9.011 (±0.172 across draws) at V51 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V51* A118* L54* I55* W52* A56* A121* C122*
    - window @36: `RLGALMLLQLVLGLLVWALIADTPYHLYPAY`
    - Plasmolipin (Plasma membrane proteolipid)

## Domain_MPN

- probe test AUC **0.996** (val 0.996), u=0.9
- unit 97262 = block 18, neuron 5102; corpus tails -0.55 / +0.01 / +1.36 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P76318** max 2.431 (±0.011 across draws) at G102 — carries concept: **no**, 0/8 top residues on it
    - top residues: G102 A100 D101 F104 A82 C98 M86 W103
    - window @87: `FKPLWQHGRAICFADGWFEWKKEGDKKQPFF`
    - Abasic site processing protein YedK (EC 4.-.-.-) (Peptidase YedK) (EC 3.4.-.-)
  - **P14741** max 2.326 (±0.006 across draws) at V194 — carries concept: **no**, 0/8 top residues on it
    - top residues: V194 G200 G197 V196 E199 G206 I126 V128
    - window @179: `IVDSAVGAVIDKVDKVFVGAEGVAESGGIIN`
    - Translation initiation factor eIF2B subunit alpha (GCD complex subunit GCN3) (Guanine nucleotide exchange factor subunit GCN3) (Translational activator GCN3) (eIF2B GDP-GTP exchange factor subunit alpha)
  - **P43588** max 2.301 (±0.029 across draws) at D85 — carries concept: **yes**, 8/8 top residues on it
    - top residues: D85* V86* Y108* F69* D67* A82* W107* A70*
    - window @70: `AMPQSGTGVSVEAVDDVFQAKMMDMLKQTGR`
    - Ubiquitin C-terminal hydrolase RPN11 (EC 3.4.19.12) (26S proteasome regulatory subunit RPN11) (Protein MPR1)

## Domain_SH3

- probe test AUC **0.996** (val 0.988), u=0.5
- unit 61844 = block 12, neuron 404; corpus tails -7.28 / -0.05 / +1.48 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q3SXB8 carries=no, Q15848 carries=no, O00602 carries=no)

  - **Q8H8C7** max 18.588 (±2.146 across draws) at S186 — carries concept: **no**, 0/8 top residues on it
    - top residues: S186 G180 V128 D122 A123 A187 A125 V179
    - window @171: `NVMHLAYSVGKGENTSAIAAKYGVTESTLLT`
    - Chitin elicitor-binding protein (CEBiP) (OsCEBiP) (Lysin motif-containing protein 1) (Os-LYP1)
  - **O75791** max 16.176 (±0.891 across draws) at K26 — carries concept: **no**, 0/8 top residues on it
    - top residues: K26 V298 E299 L25 I27 L28 V300 P306
    - window @11: `ASGEDELSFHTGDVLKILSNQEEWFKAELGS`
    - GRB2-related adapter protein 2 (Adapter protein GRID) (GRB-2-like protein) (GRB2L) (GRBLG) (GRBX) (Grf40 adapter protein) (Grf-40) (Growth factor receptor-binding protein) (Hematopoietic cell-associated adapter protein GrpL) (P38) (Protein GADS) (SH3-SH2-SH3 adapter Mona)
  - **Q62420** max 14.490 (±0.712 across draws) at T318 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T318* I317* N326* L319* D324* N321* F311* G334*
    - window @303: `PENEGELGFKEGDIITLTNQIDENWYEGMLH`
    - Endophilin-A1 (Endophilin-1) (SH3 domain protein 2A) (SH3 domain-containing GRB2-like protein 2) (SH3p4)

## Domain_MADS-box

- probe test AUC **0.995** (val 0.996), u=0.9
- unit 114054 = block 22, neuron 1414; corpus tails -4.69 / -0.00 / +1.77 (p0.1 / median / p99.9)
- orientation -1; 0.1% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O49627 carries=no, Q9FKA4 carries=no, Q9LDN9 carries=no)

  - **Q22717** max 9.761 (±0.107 across draws) at L48 — carries concept: **no**, 0/8 top residues on it
    - top residues: L48 L49 Q44 V47 Q50 F46 E51 N43
    - window @33: `ERERKRVDQVNQGFVLLQERVPKAAGNKAKL`
    - Helix-loop-helix protein 3
  - **Q64279** max 9.300 (±0.067 across draws) at E116 — carries concept: **no**, 0/8 top residues on it
    - top residues: E116 E119 A115 N123 C120 A113 L117 R118
    - window @101: `KKERRRTESINSAFAELRECIPNVPADTKLS`
    - Heart- and neural crest derivatives-expressed protein 1 (Extraembryonic tissues, heart, autonomic nervous system and neural crest derivatives-expressed protein 1) (eHAND) (Helix-loop-helix transcription factor expressed in extraembryonic mesoderm and trophoblast) (Thing-1) (Th1)
  - **P41137** max 9.284 (±0.098 across draws) at D41 — carries concept: **no**, 0/8 top residues on it
    - top residues: D41 K45 S44 C42 E48 N38 L49 K47
    - window @26: `KTPVDDPMSLLYNMNDCYSKLKELVPSIPQN`
    - DNA-binding protein inhibitor ID-2 (Inhibitor of DNA binding 2) (Inhibitor of differentiation 2)

## Region_Switch-II

- probe test AUC **0.995** (val 0.996), u=0.9
- unit 56209 = block 10, neuron 5009; corpus tails -2.17 / -0.01 / +0.24 (p0.1 / median / p99.9)
- orientation -1; 0.5% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P16290 carries=no, P21829 carries=no, Q9H008 carries=no)

  - **P17505** max 5.814 (±0.063 across draws) at N83 — carries concept: **no**, 0/8 top residues on it
    - top residues: N83 N82 L81 G80 D79 A84 P78 L85
    - window @68: `SVVKGFTPEEPDGLNNALKDTDMVLIPAGVP`
    - Malate dehydrogenase, mitochondrial (EC 1.1.1.37)
  - **P14152** max 5.552 (±0.120 across draws) at E75 — carries concept: **no**, 0/8 top residues on it
    - top residues: E75 I76 E74 A77 K73 D72 F78 T71
    - window @60: `CALPLLQDVIATDKEEIAFKDLDVAVLVGSM`
    - Malate dehydrogenase, cytoplasmic (EC 1.1.1.37) (Aromatic alpha-keto acid reductase) (KAR) (Cytosolic malate dehydrogenase)
  - **P32419** max 5.329 (±0.266 across draws) at E63 — carries concept: **no**, 0/8 top residues on it
    - top residues: E63 N64 I62 S61 T65 D60 L66 S67
    - window @48: `INTNSSCVGYDKDSIENTLSNAQVVLIPAGV`
    - Malate dehydrogenase, peroxisomal (EC 1.1.1.37)

## Domain_J

- probe test AUC **0.995** (val 0.996), u=0.5
- unit 73308 = block 14, neuron 1628; corpus tails -0.54 / +0.01 / +7.95 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q9NXW2** max 20.437 (±0.404 across draws) at K141 — carries concept: **yes**, 8/8 top residues on it
    - top residues: K141* N142* P139* F137* H138* D140* R131* H143*
    - window @126: `LKKAYRRLALKFHPDKNHAPGATEAFKAIGT`
    - DnaJ homolog subfamily B member 12
  - **O75190** max 19.401 (±1.012 across draws) at N35 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N35* K34* W30* D33* P32* H31* P36* E37*
    - window @20: `KKAYRKLALKWHPDKNPENKEEAERKFKQVA`
    - DnaJ homolog subfamily B member 6 (HHDJ1) (Heat shock protein J2) (HSJ-2) (MRJ) (MSJ-1)
  - **Q8TBM8** max 19.047 (±1.467 across draws) at N140 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N140* P137* K139* F135* D138* H136* A132* H141*
    - window @125: `KKAYRKLALKFHPDKNHAPGATDAFKKIGNA`
    - DnaJ homolog subfamily B member 14

## Domain_Globin

- probe test AUC **0.995** (val 0.996), u=0.5
- unit 46287 = block 9, neuron 207; corpus tails -1.84 / +0.01 / +0.34 (p0.1 / median / p99.9)
- orientation -1; 0.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P04425 carries=no, Q10PL5 carries=no, P28052 carries=no)

  - **Q64559** max 4.243 (±0.856 across draws) at T251 — carries concept: **no**, 0/8 top residues on it
    - top residues: T251 I81 D256 E82 M255 G85 R91 I77
    - window @236: `GPSDCTLHGFVHGGVTMKLMDEVAGIVAARH`
    - Cytosolic acyl coenzyme A thioester hydrolase (EC 3.1.2.2) (ACH1) (ACT) (Acyl-CoA thioesterase 7) (Brain acyl-CoA hydrolase) (BACH) (CTE-IIa) (CTE-IIb) (CTE-II) (LACH1) (Long chain acyl-CoA thioester hydrolase) (MTE-II)
  - **P69905** max 3.983 (±0.497 across draws) at L67 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L67* K57* G60* V63* V56* H51* F44* K62*
    - window @52: `GSAQVKGHGKKVADALTNAVAHVDDMPNALS`
    - Hemoglobin subunit alpha (Alpha-globin) (Hemoglobin alpha chain) [Cleaved into: Hemopressin]
  - **P86397** max 3.804 (±0.391 across draws) at I88 — carries concept: **no**, 0/8 top residues on it
    - top residues: I88 G85 L87 H84 I82 T81 L91 G79
    - window @73: `AKHTKFGNTIVHGVLINGLISALLGTKMPGP`
    - Hydroxyacyl-thioester dehydratase type 2, mitochondrial (HsHTD2) (EC 4.2.1.59) (3-hydroxyacyl-[acyl-carrier-protein] dehydratase)

## Modified residue_Phosphotyrosine

- probe test AUC **0.995** (val 0.987), u=0.9
- unit 67281 = block 13, neuron 721; corpus tails -22.61 / +0.54 / +1.06 (p0.1 / median / p99.9)
- orientation -1; 3.6% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9SPK4 carries=no, P25323 carries=no, O94737 carries=yes)

  - **Q641Z8** max 36.131 (±0.287 across draws) at Y10 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y10 Y45 Y36 Y56 Y54 Y4 Y97 Y105
    - window @1: `MASYPDGQSYPGAAGQVPGPHPGGY`
    - Peflin (PEF protein with a long N-terminal hydrophobic domain) (Penta-EF hand domain-containing protein 1)
  - **Q945P1** max 34.270 (±0.426 across draws) at Y103 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y103 Y40 Y59 Y78 Y113 Y110 Y73 Y49
    - window @88: `FGHVSHVGHQSPNESYPPEHHRYGGYQQPSN`
    - Ricin B-like lectin EULS3 (Euonymus lectin S3) (AtEULS3)
  - **P52906** max 34.109 (±0.183 across draws) at Y234 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y234 Y225 Y223 Y235 Y314 Y54 Y319 Y58
    - window @219: `SSSFYGYGGAWQQNPYYSRNNQTTFNWQIKP`
    - Homeobox protein unc-30 (Uncoordinated protein 30)

## Domain_G-alpha

- probe test AUC **0.995** (val 0.994), u=0.5
- unit 85466 = block 16, neuron 3546; corpus tails -4.08 / +0.02 / +0.60 (p0.1 / median / p99.9)
- orientation -1; 0.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O00602 carries=no, Q15848 carries=no, P02745 carries=no)

  - **Q8CGK7** max 6.453 (±0.491 across draws) at L289 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L289* I328* K294* A303* E301* D314* A324* A315*
    - window @274: `IILFLNKQDMLAEKVLAGKSKIEDYFPEYAN`
    - Guanine nucleotide-binding protein G(olf) subunit alpha (EC 3.6.5.-) (Adenylate cyclase-stimulating G alpha protein, olfactory type)
  - **B8JLQ9** max 6.257 (±0.316 across draws) at S294 — carries concept: **no**, 0/8 top residues on it
    - top residues: S294 A255 G251 D169 E200 E161 E298 S148
    - window @279: `SGSSRDFARLIGIPYSFTFELRDEGQHGFIL`
    - Carboxypeptidase O (EC 3.4.17.-)
  - **P18064** max 6.044 (±0.356 across draws) at Q318 — carries concept: **yes**, 8/8 top residues on it
    - top residues: Q318* Q311* D298* L297* E332* G316* V327* S314*
    - window @303: `VCEWFRDYQPVSSGKQEIEHAYEFVKKKFEE`
    - Guanine nucleotide-binding protein alpha-1 subunit (GP-alpha-1)

## Disulfide bond

- probe test AUC **0.993** (val 0.995), u=0.9
- unit 83112 = block 16, neuron 1192; corpus tails -27.62 / +0.98 / +1.42 (p0.1 / median / p99.9)
- orientation -1; 17.9% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P19079 carries=no, O43852 carries=no, Q96LR9 carries=no)

  - **Q8WXH4** max 42.565 (±0.426 across draws) at C106 — carries concept: **no**, 0/8 top residues on it
    - top residues: C106 C139 C204 C146 C178 C113 C211 C140
    - window @91: `VNLVTINRVSSLHEACLGGHVACAKALLENG`
    - Ankyrin repeat and SOCS box protein 11 (ASB-11)
  - **Q94BN2** max 41.929 (±0.086 across draws) at C11 — carries concept: **no**, 0/8 top residues on it
    - top residues: C11 C33 C39 C47 C32 C173 C302 C255
    - window @1: `MEGDVGIGLVCQNTMDGKASNGNGLE`
    - Spermine synthase (SPMSY) (EC 2.5.1.22) (Spermidine aminopropyltransferase)
  - **Q64244** max 41.872 (±0.215 across draws) at C257 — carries concept: **yes**, 6/8 top residues on it
    - top residues: C257* C183* C204 C102* C176* C122 C163* C299*
    - window @242: `QAWVMHDIKGTSSNACSSPSINELKSIVNKR`
    - ADP-ribosyl cyclase/cyclic ADP-ribose hydrolase 1 (EC 3.2.2.-) (EC 3.2.2.6) (2'-phospho-ADP-ribosyl cyclase) (2'-phospho-ADP-ribosyl cyclase/2'-phospho-cyclic-ADP-ribose transferase) (EC 2.4.99.20) (2'-phospho-cyclic-ADP-ribose transferase) (ADP-ribosyl cyclase 1) (ADPRC 1) (CD38H) (Cyclic ADP-ribose hydrolase 1) (cADPR hydrolase 1) (CD antigen CD38)

## Domain_Protein kinase

- probe test AUC **0.993** (val 0.993), u=0.9
- unit 15087 = block 2, neuron 4847; corpus tails -0.31 / -0.02 / +1.34 (p0.1 / median / p99.9)
- orientation +1; 2.0% of proteins carry the concept

  - **P59895** max 1.587 (±0.001 across draws) at R218 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R218* G223* I219* H220* P216* M214* L207* G209*
    - window @203: `AAHSLVGTPYYMSPERIHENGYNFKSDIWSL`
    - Serine/threonine-protein kinase Nek6 (EC 2.7.11.34) (Never in mitosis A-related kinase 6) (NimA-related protein kinase 6)
  - **P36507** max 1.569 (±0.014 across draws) at R238 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R238* Q240* Y244* P236* L239* V246* G229* H243*
    - window @223: `MANSFVGTRSYMAPERLQGTHYSVQSDIWSM`
    - Dual specificity mitogen-activated protein kinase kinase 2 (MAP kinase kinase 2) (MAPKK 2) (EC 2.7.12.2) (ERK activator kinase 2) (MAPK/ERK kinase 2) (MEK 2)
  - **O42781** max 1.563 (±0.008 across draws) at W183 — carries concept: **yes**, 8/8 top residues on it
    - top residues: W183* V179* I189* Y178* Y184* R185* P187* E177*
    - window @168: `TEDSSSFMTEYVATRWYRAPEIMLTFKEYTK`
    - Mitogen-activated protein kinase 2 (EC 2.7.11.24) (PCM)

## Glycosylation_N-linked (GlcNAc...) asparagine

- probe test AUC **0.993** (val 0.993), u=0.9
- unit 55841 = block 10, neuron 4641; corpus tails -6.06 / -0.03 / +0.37 (p0.1 / median / p99.9)
- orientation -1; 15.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q02013 carries=yes, P47864 carries=yes, P25818 carries=no)

  - **P34980** max 22.454 (±0.158 across draws) at N16 — carries concept: **yes**, 2/8 top residues on it
    - top residues: N16* N193* I186 N314 N225 N284 P180 F185
    - window @1: `MAGVWAPEHSVEAHSNQSSAADGCGSVSVAF`
    - Prostaglandin E2 receptor EP3 subtype (PGE receptor EP3 subtype) (PGE2 receptor EP3 subtype) (Prostanoid EP3 receptor)
  - **Q9BXA5** max 21.869 (±0.113 across draws) at N8 — carries concept: **yes**, 2/8 top residues on it
    - top residues: N8* N168* N13 N173 N287 N291 G169 N64
    - window @1: `MLGIMAWNATCKNWLAAEAALEK`
    - Succinate receptor 1 (G protein-coupled receptor 91) (P2Y purinoceptor 1-like)
  - **Q3KNA1** max 21.106 (±0.127 across draws) at N23 — carries concept: **yes**, 3/8 top residues on it
    - top residues: N23* N18* N9* W15 N278 N282 I28 D29
    - window @8: `KNLSTSAWKTNITVLNGSYYIDTSVCVTRNQ`
    - Mas-related G protein-coupled receptor member B2

## Domain_C1q

- probe test AUC **0.993** (val 0.998), u=0.5
- unit 112591 = block 21, neuron 5071; corpus tails -0.80 / +0.00 / +2.48 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **O43320** max 5.008 (±0.338 across draws) at R131 — carries concept: **no**, 0/8 top residues on it
    - top residues: R131 R179 H180 H88 T177 R90 K178 R172
    - window @116: `GMNERGELYGSKKLTRECVFREQFEENWYNT`
    - Fibroblast growth factor 16 (FGF-16)
  - **Q06143** max 4.857 (±0.083 across draws) at Q185 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q185 I279 R85 V186 R271 R177 A282 F280
    - window @170: `GWKPNMVRGILMTASQVVTYDVFKNYLVTKL`
    - Mitochondrial dicarboxylate transporter (DTP) (Dicarboxylate carrier 1)
  - **Q9ESS2** max 4.781 (±0.391 across draws) at R147 — carries concept: **no**, 0/8 top residues on it
    - top residues: R147 V102 H149 R148 S101 D103 Q61 Q150
    - window @132: `LALDSQGIPRQGRRTRRHQLSTHFLPVLVSS`
    - Fibroblast growth factor 22 (FGF-22)

## Domain_Ubiquitin-like

- probe test AUC **0.993** (val 0.989), u=0.5
- unit 83760 = block 16, neuron 1840; corpus tails -0.85 / -0.00 / +1.54 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **Q9SHE7** max 3.487 (±0.180 across draws) at I99 — carries concept: **no**, 0/8 top residues on it
    - top residues: I99 L147 L143 K27 I23 L71 E110 K103
    - window @84: `LTGKEIEIDIEPTDTIDRIKERVEEKEGIPP`
    - Ubiquitin-NEDD8-like protein RUB1 [Cleaved into: Ubiquitin; NEDD8-like protein RUB1 (Ubiquitin-related protein 1) (AtRUB1)]
  - **P48510** max 3.406 (±0.103 across draws) at N35 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N35* D53* V39* Q42* V68* G36* I45* Y46*
    - window @20: `PESTVLQFKEAINKANGIPVANQRLIYSGKI`
    - Ubiquitin domain-containing protein DSK2
  - **P15992** max 3.399 (±0.470 across draws) at I162 — carries concept: **no**, 0/8 top residues on it
    - top residues: I162 D166 P165 K159 R160 V170 P111 T163
    - window @147: `KVKVKESSSGKFKRVITLPDYPGVDADNIKA`
    - Heat shock protein 26 (26 kDa heat shock protein)

## Domain_F-box

- probe test AUC **0.993** (val 0.993), u=0.5
- unit 79119 = block 15, neuron 2319; corpus tails -0.55 / +0.02 / +0.79 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q8TCJ0** max 6.828 (±0.701 across draws) at T251 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T251* L252* L259* I249* G246* R242* I250* W247*
    - window @236: `LNNILYRFSDGWDIITLGQVTPTLYMLSEDR`
    - F-box only protein 25
  - **Q9QZN4** max 5.799 (±0.538 across draws) at A21 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A21* P22* W35* H18* N27* Q23* L30* L25*
    - window @6: `ELPENILLELFIHIPAPQLLRNCRLVCRLWR`
    - F-box only protein 6 (F-box only protein 6b) (F-box protein that recognizes sugar chains 2) (F-box/G-domain protein 2)
  - **Q7XAK4** max 5.175 (±0.383 across draws) at W103 — carries concept: **yes**, 8/8 top residues on it
    - top residues: W103* R91* R87* E89* A90* A88* V84* T92*
    - window @88: `AEARTLAAAACVSRGWRQLAEDERLWEAACV`
    - F-box protein GID2 (Gibberellin-insensitive dwarf protein 2) (Protein GIBBERELLIN INSENSITIVE DWARF2)

## Motif_Switch 2

- probe test AUC **0.993** (val 0.996), u=0.9
- unit 56209 = block 10, neuron 5009; corpus tails -2.17 / -0.01 / +0.24 (p0.1 / median / p99.9)
- orientation -1; 0.6% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P16290 carries=no, P21829 carries=no, Q9H008 carries=no)

  - **P17505** max 5.814 (±0.063 across draws) at N83 — carries concept: **no**, 0/8 top residues on it
    - top residues: N83 N82 L81 G80 D79 A84 P78 L85
    - window @68: `SVVKGFTPEEPDGLNNALKDTDMVLIPAGVP`
    - Malate dehydrogenase, mitochondrial (EC 1.1.1.37)
  - **P14152** max 5.552 (±0.120 across draws) at E75 — carries concept: **no**, 0/8 top residues on it
    - top residues: E75 I76 E74 A77 K73 D72 F78 T71
    - window @60: `CALPLLQDVIATDKEEIAFKDLDVAVLVGSM`
    - Malate dehydrogenase, cytoplasmic (EC 1.1.1.37) (Aromatic alpha-keto acid reductase) (KAR) (Cytosolic malate dehydrogenase)
  - **P32419** max 5.329 (±0.266 across draws) at E63 — carries concept: **no**, 0/8 top residues on it
    - top residues: E63 N64 I62 S61 T65 D60 L66 S67
    - window @48: `INTNSSCVGYDKDSIENTLSNAQVVLIPAGV`
    - Malate dehydrogenase, peroxisomal (EC 1.1.1.37)

## Domain_PPIase cyclophilin-type

- probe test AUC **0.992** (val 0.994), u=0.9
- unit 120064 = block 23, neuron 2304; corpus tails -1.87 / +0.01 / +2.80 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P24369** max 5.845 (±0.078 across draws) at T159 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T159* A143* K158* S160* G144* T156* K145* T155*
    - window @144: `GKDTNGSQFFITTVKTSWLDGKHVVFGKVLE`
    - Peptidyl-prolyl cis-trans isomerase B (PPIase B) (EC 5.2.1.8) (CYP-S1) (Cyclophilin B) (Rotamase B) (S-cyclophilin) (SCYLP)
  - **P62935** max 5.789 (±0.108 across draws) at T119 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T119* A103* K118* E120* G104* A101* A117* M100*
    - window @104: `GPNTNGSQFFICTAKTEWLDGKHVVFGKVKE`
    - Peptidyl-prolyl cis-trans isomerase A (PPIase A) (EC 5.2.1.8) (Cyclophilin A) (Cyclosporin A-binding protein) (Rotamase A) [Cleaved into: Peptidyl-prolyl cis-trans isomerase A, N-terminally processed]
  - **Q9C566** max 5.682 (±0.038 across draws) at T127 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T127* S111* R126* T125* S128* G112* G138* T124*
    - window @112: `GPNTNGSQFFITTTRTSHLDGKHVVFGRVTK`
    - Peptidyl-prolyl cis-trans isomerase CYP40 (PPIase CYP40) (EC 5.2.1.8) (Cyclophilin of 40 kDa) (AtCYP40) (Cyclophilin-40) (Protein SQUINT) (Rotamase CYP40)

## Domain_sHSP

- probe test AUC **0.991** (val 0.990), u=0.5
- unit 84548 = block 16, neuron 2628; corpus tails -1.31 / +0.00 / +3.58 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q6ICG8** max 14.801 (±0.153 across draws) at V58 — carries concept: **no**, 0/8 top residues on it
    - top residues: V58 R57 I59 F60 C64 I66 I61 S63
    - window @43: `FSGRKTGTLFLTSYRVIFITSCSISDPMLSF`
    - Postacrosomal sheath WW domain-binding protein (WW domain-binding protein 2-like)
  - **O14713** max 12.275 (±1.007 across draws) at I119 — carries concept: **no**, 0/8 top residues on it
    - top residues: I119 V121 K120 G118 S122 Y117 T123 S153
    - window @104: `VPPEEEFIMGVSKYGIKVSTSDQYDVLHRHA`
    - Integrin beta-1-binding protein 1 (Integrin cytoplasmic domain-associated protein 1) (ICAP-1)
  - **Q9CXW3** max 9.819 (±0.077 across draws) at L116 — carries concept: **no**, 0/8 top residues on it
    - top residues: L116 F114 V118 R112 I90 D115 E111 L117
    - window @101: `PTENVQVHFTERSFDLLVKNLNGKNYSMIVN`
    - Calcyclin-binding protein (CacyBP) (Siah-interacting protein)

## Motif_Switch 1

- probe test AUC **0.990** (val 0.993), u=0.5
- unit 68547 = block 13, neuron 1987; corpus tails -0.54 / +0.03 / +8.45 (p0.1 / median / p99.9)
- orientation +1; 0.6% of proteins carry the concept

  - **Q64008** max 14.365 (±0.832 across draws) at N80 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N80* I85* G86* Y81* D88* A83* K79* K82*
    - window @65: `KTCLINRFCKDTFDKNYKATIGVDFEMERFE`
    - Ras-related protein Rab-34 (EC 3.6.5.2) (Ras-related homolog) (Ras-related protein Rab-39) (Ras-related protein Rah)
  - **P55039** max 13.763 (±0.723 across draws) at T96 — carries concept: **no**, 0/8 top residues on it
    - top residues: T96 S91 A90 Y92 A89 L97 T95 F94
    - window @81: `LMTSTASEAASYEFTTLTCIPGVIEYKGANI`
    - Developmentally-regulated GTP-binding protein 2 (DRG-2) (Translation factor GTPase DRG2) (TRAFAC GTPase DRG2) (EC 3.6.5.-)
  - **P57729** max 13.680 (±0.596 across draws) at H37 — carries concept: **yes**, 8/8 top residues on it
    - top residues: H37* A40* Y38* G43* D45* V44* T41* I42*
    - window @22: `KTSIIKRYVHQNFSSHYRATIGVDFALKVLH`
    - Ras-related protein Rab-38 (EC 3.6.5.2) (Melanoma antigen NY-MEL-1)

## Domain_bHLH

- probe test AUC **0.990** (val 0.991), u=0.9
- unit 72276 = block 14, neuron 596; corpus tails -3.29 / -0.09 / +2.71 (p0.1 / median / p99.9)
- orientation -1; 1.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q94901 carries=no, Q63635 carries=no, O75251 carries=no)

  - **P43639** max 5.637 (±0.108 across draws) at L221 — carries concept: **no**, 0/8 top residues on it
    - top residues: L221 H217 K216 T208 G212 L215 S209 E226
    - window @206: `WGTSFPGVFLKHFKELEEYVERKSKESYELK`
    - Casein kinase II subunit beta (CK II beta)
  - **P28548** max 5.423 (±0.054 across draws) at G161 — carries concept: **no**, 0/8 top residues on it
    - top residues: G161 P171 D172 T160 F168 L166 R176 H164
    - window @146: `RSSRHQHTDGSYFGTGFPHMLFFVHPDLRPR`
    - Casein kinase II subunit beta (CK II beta)
  - **Q9VVR6** max 5.015 (±0.081 across draws) at A143 — carries concept: **no**, 0/8 top residues on it
    - top residues: A143 S139 T144 R141 L142 S135 R140 I137
    - window @128: `MGMGRISSRIASRRLATKEGATSAHLHSSGN`
    - SAGA-associated factor 11 homolog

## Domain_bZIP

- probe test AUC **0.990** (val 0.990), u=0.5
- unit 89178 = block 17, neuron 2138; corpus tails -1.33 / -0.00 / +1.12 (p0.1 / median / p99.9)
- orientation +1; 1.0% of proteins carry the concept

  - **P77567** max 2.236 (±0.263 across draws) at W14 — carries concept: **no**, 0/8 top residues on it
    - top residues: W14 A18 A17 V20 I36 R11 S15 N40
    - window @1: `MTPILNHYFARINWSGAAAVNIDTLRALH`
    - Arylamine N-acetyltransferase (EC 2.3.1.5) (Arylhydroxamate N,O-acetyltransferase) (N-hydroxyarylamine O-acetyltransferase) (EC 2.3.1.118)
  - **P69783** max 2.003 (±0.151 across draws) at V114 — carries concept: **no**, 0/8 top residues on it
    - top residues: V114 V157 R113 V120 T119 E122 T158 K115
    - window @99: `LKGEGFKRIAEEGQRVKVGDTVIEFDLPLLE`
    - PTS system glucose-specific EIIA component (EIIA-Glc) (EIII-Glc) (Glucose-specific phosphotransferase enzyme IIA component)
  - **P11245** max 1.971 (±0.165 across draws) at L24 — carries concept: **no**, 0/8 top residues on it
    - top residues: L24 K13 I32 I27 E22 N14 D26 R16
    - window @9: `RIGYKNSRNKLDLETLTDILEHQIRAVPFEN`
    - Arylamine N-acetyltransferase 2 (EC 2.3.1.5) (Arylamide acetylase 2) (N-acetyltransferase type 2) (NAT-2) (N-hydroxyarylamine O-acetyltransferase) (EC 2.3.1.118) (Polymorphic arylamine N-acetyltransferase) (PNAT)

## Domain_Sm

- probe test AUC **0.990** (val 0.989), u=0.9
- unit 122396 = block 23, neuron 4636; corpus tails -2.62 / -0.00 / +0.59 (p0.1 / median / p99.9)
- orientation -1; 0.5% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q16831 carries=no, P37672 carries=no, Q84LH3 carries=no)

  - **Q9UBR1** max 8.587 (±0.138 across draws) at V202 — carries concept: **no**, 0/8 top residues on it
    - top residues: V202 N197 H198 I199 R201 R195 P200 G203
    - window @187: `SGAVLGKTRKNHIPRVGDFNESTYYMEGNLG`
    - Beta-ureidopropionase (EC 3.5.1.6) (BUP-1) (Beta-alanine synthase) (N-carbamoyl-beta-alanine amidohydrolase)
  - **P19669** max 6.710 (±0.038 across draws) at V83 — carries concept: **no**, 0/8 top residues on it
    - top residues: V83 K84 P86 I85 M87 T82 T88 S89
    - window @68: `IEEGKELAKIAPNITVKIPMTSDGLKAVRAL`
    - Transaldolase (EC 2.2.1.2) (20 kDa phosphoprotein OrfU) (CSI9)
  - **P0A870** max 6.579 (±0.032 across draws) at I131 — carries concept: **no**, 0/8 top residues on it
    - top residues: I131 K132 A134 L133 L130 S135 W137 R128
    - window @116: `IKLYNDAGISNDRILIKLASTWQGIRAAEQL`
    - Transaldolase B (EC 2.2.1.2)

## Domain_Collagen-like

- probe test AUC **0.989** (val 0.988), u=0.5
- unit 28600 = block 5, neuron 3000; corpus tails -0.37 / +0.00 / +1.48 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **O00602** max 3.258 (±0.103 across draws) at G94 — carries concept: **yes**, 6/8 top residues on it
    - top residues: G94 G100 G91* G88* G70* G64* G61* G76*
    - window @79: `GAPGKAGPVGPKGDRGEKGMRGEKGDAGQSQ`
    - Ficolin-1 (Collagen/fibrinogen domain-containing protein 1) (Ficolin-A) (Ficolin-alpha) (M-ficolin)
  - **Q9LH52** max 3.217 (±0.053 across draws) at N221 — carries concept: **no**, 0/8 top residues on it
    - top residues: N221 N245 N173 N149 N268 N291 L175 N198
    - window @206: `ESLSKYDFNAVDLSGNGFEGDAFMFFGRNKT`
    - Leucine-rich repeat protein FLOR 1 (Protein FLORAL TRANSITION AT THE MERISTEM 4)
  - **Q3SXB8** max 3.098 (±0.183 across draws) at G84 — carries concept: **yes**, 7/8 top residues on it
    - top residues: G84* G75* G69* G66* G105 G90* G96* G72*
    - window @69: `GDMGDKGQKGTVGRHGKIGPIGAKGEKGDSG`
    - Collectin-11 (Collectin kidney protein 1) (CL-K1)

## Domain_THD

- probe test AUC **0.988** (val 0.991), u=0.5
- unit 121203 = block 23, neuron 3443; corpus tails -2.29 / -0.02 / +1.47 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P36402 carries=no, P36394 carries=no, F4HT77 carries=no)

  - **Q9NRA1** max 5.175 (±0.260 across draws) at W75 — carries concept: **no**, 0/8 top residues on it
    - top residues: W75 L77 R76 V78 R93 A79 D91 T268
    - window @60: `SPRFPHTYPRNTVLVWRLVAVEENVWIQLTF`
    - Platelet-derived growth factor C (PDGF-C) (Fallotein) (Spinal cord-derived growth factor) (SCDGF) (VEGF-E) [Cleaved into: Platelet-derived growth factor C, latent form (PDGFC latent form); Platelet-derived growth factor C, receptor-binding form (PDGFC receptor-binding form)]
  - **P0ABJ1** max 3.940 (±0.110 across draws) at E152 — carries concept: **no**, 0/8 top residues on it
    - top residues: E152 T159 V161 N151 A157 T149 V165 K164
    - window @137: `KWFFIYPEQGIATVNEIAFPANTPVYFKVTS`
    - Cytochrome bo(3) ubiquinol oxidase subunit 2 (Cytochrome b562-o complex subunit II) (Cytochrome o ubiquinol oxidase subunit 2) (Cytochrome o subunit 2) (Oxidase bo(3) subunit 2) (Ubiquinol oxidase chain B) (Ubiquinol oxidase polypeptide II) (Ubiquinol oxidase subunit 2)
  - **Q8VEK0** max 3.781 (±0.100 across draws) at Y122 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y122 L124 V118 N126 S125 Y300 M120 D139
    - window @107: `NFTLKQSFEGNVFMYYGLSNFYQNHRRYVKS`
    - Cell cycle control protein 50A (P4-ATPase flippase complex beta subunit TMEM30A) (Transmembrane protein 30A)

## Domain_PH

- probe test AUC **0.988** (val 0.968), u=0.9
- unit 71688 = block 14, neuron 8; corpus tails -6.80 / -0.00 / +0.46 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: A3KQH2 carries=no, O88819 carries=no, Q62007 carries=no)

  - **O00273** max 21.590 (±0.320 across draws) at Y27 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y27 N26 R25 R24 R16 R29 G33 K19
    - window @12: `SGEIRTLKPCLLRRNYSREQHGVAASCLEDL`
    - DNA fragmentation factor subunit alpha (DNA fragmentation factor 45 kDa subunit) (DFF-45) (Inhibitor of CAD) (ICAD)
  - **O54786** max 21.428 (±0.186 across draws) at H27 — carries concept: **no**, 0/8 top residues on it
    - top residues: H27 N26 R25 R24 K19 L18 R16 R29
    - window @12: `PDDVRPLKPCLLRRNHSRDQHGVAASSLEEL`
    - DNA fragmentation factor subunit alpha (DNA fragmentation factor 45 kDa subunit) (DFF-45) (Inhibitor of CAD) (ICAD)
  - **P62862** max 21.393 (±0.207 across draws) at E9 — carries concept: **no**, 0/8 top residues on it
    - top residues: E9 Q8 H11 L10 A7 F4 E14 T12
    - window @1: `MQLFVRAQELHTLEVTGQETVAQI`
    - Ubiquitin-like FUBI-ribosomal protein eS30 fusion protein (FAU ubiquitin-like and ribosomal protein S30) [Cleaved into: Ubiquitin-like protein FUBI; Small ribosomal subunit protein eS30 (40S ribosomal protein S30)]

## Domain_t-SNARE coiled-coil homology

- probe test AUC **0.987** (val 0.988), u=0.9
- unit 116768 = block 22, neuron 4128; corpus tails -0.86 / +0.01 / +1.49 (p0.1 / median / p99.9)
- orientation +1; 0.6% of proteins carry the concept

  - **P28737** max 4.363 (±0.051 across draws) at D192 — carries concept: **no**, 0/8 top residues on it
    - top residues: D192 E193 I191 I189 N236 T235 Q185 K183
    - window @177: `MFSLANKLQPCIIFIDEIDSFLRERSSTDHE`
    - Outer mitochondrial transmembrane helix translocase (EC 7.4.2.-) (Mitochondrial sorting of proteins) (Tat-binding homolog 4)
  - **P62333** max 4.282 (±0.040 across draws) at D233 — carries concept: **no**, 0/8 top residues on it
    - top residues: D233 T279 E234 N280 I230 Q226 M232 D224
    - window @218: `MFNYARDHQPCIIFMDEIDAIGGRRFSEGTS`
    - 26S proteasome regulatory subunit 10B (26S proteasome AAA-ATPase subunit RPT4) (Proteasome 26S subunit ATPase 6) (Proteasome subunit p42)
  - **Q3ZCQ8** max 3.181 (±0.069 across draws) at E153 — carries concept: **no**, 0/8 top residues on it
    - top residues: E153 L154 L152 T155 C249 L150 P161 H160
    - window @138: `PLQEPYYQPPYTLVLELTGVLLHPEWSLATG`
    - Mitochondrial import inner membrane translocase subunit TIM50

## Motif_Nudix box

- probe test AUC **0.987** (val 0.995), u=0.5
- unit 96366 = block 18, neuron 4206; corpus tails -2.42 / -0.03 / +1.31 (p0.1 / median / p99.9)
- orientation -1; 0.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9FEN9 carries=no, P61148 carries=no, P10749 carries=no)

  - **Q15024** max 7.609 (±1.209 across draws) at S153 — carries concept: **no**, 0/8 top residues on it
    - top residues: S153 L160 K157 I152 F149 I154 A159 A155
    - window @138: `DVLLLECGGNLFDAISIAVKAALFNTRIPRV`
    - Exosome complex component RRP42 (Exosome component 7) (Ribosomal RNA-processing protein 42) (p8)
  - **Q921I9** max 7.068 (±0.450 across draws) at V139 — carries concept: **no**, 0/8 top residues on it
    - top residues: V139 T143 V146 C138 N140 Y135 T134 A145
    - window @124: `YVQVLQADGGTYAACVNAATLAVMDAGIPMR`
    - Exosome complex component RRP41 (Exosome component 4) (Ribosomal RNA-processing protein 41)
  - **Q96B26** max 7.015 (±0.362 across draws) at T153 — carries concept: **no**, 0/8 top residues on it
    - top residues: T153 L160 L157 F154 A159 A155 L149 C152
    - window @138: `DLICLDYDGNILDACTFALLAALKNVQLPEV`
    - Exosome complex component RRP43 (Exosome component 8) (Opa-interacting protein 2) (OIP-2) (Ribosomal RNA-processing protein 43) (p9)

## Domain_C-type lectin

- probe test AUC **0.986** (val 0.985), u=0.9
- unit 97573 = block 19, neuron 293; corpus tails -0.84 / +0.01 / +1.87 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **Q2MHE4** max 5.208 (±0.063 across draws) at L203 — carries concept: **no**, 0/8 top residues on it
    - top residues: L203 I196 I209 P145 L139 I147 I319 V148
    - window @188: `TVLRLALDISRGMEYLHSQGVIHRDLKSNNL`
    - Serine/threonine/tyrosine-protein kinase HT1 (EC 2.7.10.1) (EC 2.7.11.1) (High leaf temperature protein 1)
  - **Q67EQ1** max 5.098 (±0.158 across draws) at F138 — carries concept: **yes**, 8/8 top residues on it
    - top residues: F138* Y139* E137* M183* L128* M112* G141* I140*
    - window @123: `EEQEFLFRTKPRKKEFYIGLTDQVVEGQWRW`
    - C-type lectin domain family 4 member E (C-type lectin superfamily member 9) (Macrophage-inducible C-type lectin) (Mincle)
  - **Q9FGB1** max 4.971 (±0.091 across draws) at L218 — carries concept: **no**, 0/8 top residues on it
    - top residues: L218 L211 M335 L215 V224 P144 V146 T147
    - window @203: `IVVQLALDLARGLSYLHSQKIVHRDVKTENM`
    - Serine/threonine-protein kinase 52 (EC 2.7.11.1) (Protein CONVERGENCE OF BLUE LIGHT AND CO2 2)

## Domain_K-box

- probe test AUC **0.985** (val 0.987), u=0.9
- unit 81692 = block 15, neuron 4892; corpus tails -0.33 / -0.01 / +1.00 (p0.1 / median / p99.9)
- orientation +1; 0.1% of proteins carry the concept

  - **Q12173** max 4.928 (±0.040 across draws) at Y231 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y231 N229 L226 E223 D224 V232 Q228 G230
    - window @216: `YDSDYDSEDNLTQNGYVHTVRTRRSYNKPMS`
    - Transposon Ty3-G Gag polyprotein (Gag3) (Transposon Ty3-1 protein A) (TY3A) [Cleaved into: Capsid protein (CA) (p24); Spacer peptide p3; Nucleocapsid protein p9 (NC) (NCp9) (p7)]
  - **Q16612** max 2.274 (±0.066 across draws) at L7 — carries concept: **no**, 0/8 top residues on it
    - top residues: L7 P5 F16 E6 F8 N18 Y4 V2
    - window @1: `MVYYPELFVWVSQEPFPNKDME`
    - Neuronal regeneration-related protein (Neuronal protein 3.1) (Protein p311)
  - **Q9WV31** max 2.180 (±0.037 across draws) at T380 — carries concept: **no**, 0/8 top residues on it
    - top residues: T380 T376 Q323 D374 T384 Q330 L333 L370
    - window @365: `PSGTPLPTEDETEALTPALTSESVASDRTQP`
    - Activity-regulated cytoskeleton-associated protein (mArc) (Activity-regulated gene 3.1 protein) (ARC/ARG3.1) (Arg3.1)

## Compositional bias_Acidic residues

- probe test AUC **0.983** (val 0.986), u=0.9
- unit 11530 = block 2, neuron 1290; corpus tails -0.08 / +0.00 / +1.01 (p0.1 / median / p99.9)
- orientation +1; 3.7% of proteins carry the concept

  - **Q9EST5** max 1.869 (±0.017 across draws) at E193 — carries concept: **yes**, 8/8 top residues on it
    - top residues: E193* E194* E202* E192* E201* E191* E250* E183*
    - window @178: `VDKEEEDEEGEDEEEEEDEDGEEEEDEDEED`
    - Acidic leucine-rich nuclear phosphoprotein 32 family member B (Proliferation-related acidic leucine-rich protein PAL31)
  - **P41391** max 1.763 (±0.009 across draws) at D353 — carries concept: **yes**, 8/8 top residues on it
    - top residues: D353* E351* E354* E352* E355* E350* E356* E357*
    - window @338: `DELDDMEELTDEEEEDEEEEAESQSPEPETS`
    - Ran GTPase-activating protein 1 (Protein rna1)
  - **Q60829** max 1.745 (±0.004 across draws) at E118 — carries concept: **yes**, 8/8 top residues on it
    - top residues: E118* E122* E124* D121* E126* D119* D125* E120*
    - window @103: `LGELRELGYPQEDDEEDEDEEEDEEEDSQAE`
    - Protein phosphatase 1 regulatory subunit 1B (DARPP-32) (Dopamine- and cAMP-regulated neuronal phosphoprotein)

## Modified residue_Phosphothreonine

- probe test AUC **0.980** (val 0.976), u=0.9
- unit 54458 = block 10, neuron 3258; corpus tails -0.96 / -0.46 / +17.99 (p0.1 / median / p99.9)
- orientation +1; 9.0% of proteins carry the concept

  - **P52744** max 26.029 (±0.103 across draws) at T146 — carries concept: **no**, 0/8 top residues on it
    - top residues: T146 T236 T217 T189 T245 T161 T133 T105
    - window @131: `IHTRENFYKCEECGKTFNWSTNLSKPKKIHT`
    - Zinc finger protein 138
  - **Q00587** max 24.899 (±0.074 across draws) at T235 — carries concept: **yes**, 0/8 top residues on it
    - top residues: T235 T249 T224 T265 T239 T248 T267 T148
    - window @220: `PAAETPAPAANPPAPTANPTGPAANPPATTA`
    - Cdc42 effector protein 1 (Binder of Rho GTPases 5) (Serum protein MSE55)
  - **P27654** max 24.813 (±0.314 across draws) at T137 — carries concept: **no**, 0/8 top residues on it
    - top residues: T137 T172 T173 T183 T178 T180 T21 T26
    - window @122: `SEAASSSKAASSSEATSSAAPSSSAAPSSSA`
    - Temperature shock-inducible protein 1 (EC 3.1.1.-)

## Domain_Peptidase S1

- probe test AUC **0.979** (val 0.978), u=0.9
- unit 47359 = block 9, neuron 1279; corpus tails -0.85 / -0.02 / +1.17 (p0.1 / median / p99.9)
- orientation +1; 1.0% of proteins carry the concept

  - **P19079** max 2.187 (±0.057 across draws) at S49 — carries concept: **no**, 0/8 top residues on it
    - top residues: S49 Y48 M50 C53 A46 A47 N45 N52
    - window @34: `DGKVYRGCNIENAAYSMCNCAERTALFKAVS`
    - Cytidine deaminase (CDA) (EC 3.5.4.5) (Cytidine aminohydrolase)
  - **P77493** max 2.114 (±0.046 across draws) at R163 — carries concept: **no**, 0/8 top residues on it
    - top residues: R163 A162 Q159 K161 I166 Q164 C168 I167
    - window @148: `LDGKALTEIFTQAKARQMIICADMIKPRLNE`
    - L-glycero-L-galacto-octuluronate kinase (EC 2.7.1.-)
  - **Q9BRQ8** max 2.012 (±0.020 across draws) at S262 — carries concept: **no**, 0/8 top residues on it
    - top residues: S262 G264 L260 S263 L266 A261 R259 A265
    - window @247: `INSSAYRKAFESRLASSGALRVNEHLQVEGH`
    - Ferroptosis suppressor protein 1 (FSP1) (EC 1.6.5.-) (Apoptosis-inducing factor homologous mitochondrion-associated inducer of death) (AMID) (p53-responsive gene 3 protein)

## Region_Basic motif

- probe test AUC **0.979** (val 0.992), u=0.5
- unit 116499 = block 22, neuron 3859; corpus tails -6.56 / +0.02 / +0.53 (p0.1 / median / p99.9)
- orientation -1; 1.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P23485 carries=no, Q8WVF1 carries=no, P41391 carries=no)

  - **P15408** max 13.438 (±0.551 across draws) at C141 — carries concept: **yes**, 0/8 top residues on it
    - top residues: C141 R142 N134 A139 A137 R131 R130 E132
    - window @126: `KRRIRRERNKLAAAKCRNRRRELTEKLQAET`
    - Fos-related antigen 2 (FRA-2)
  - **P97876** max 13.424 (±1.011 across draws) at S45 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S45* N38* Q43* R46* R39* R44* V40* E36*
    - window @30: `RKVRRREKNRVAAQRSRKKQTQKSDKLHEEH`
    - Basic leucine zipper transcriptional factor ATF-like 3 (B-ATF-3) (Jun dimerization protein 1) (JDP-1)
  - **Q8K1L0** max 13.214 (±0.657 across draws) at C241 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C241* T239* R242* N234* Q243* A237* A236* E232*
    - window @226: `RRRKFLERNRAAATRCRQKRKVWVMSLEKKA`
    - Cyclic AMP-responsive element-binding protein 5 (CREB-5) (cAMP-responsive element-binding protein 5) (CRE-BPa)

## Domain_GST C-terminal

- probe test AUC **0.979** (val 0.977), u=0.5
- unit 70308 = block 13, neuron 3748; corpus tails -3.83 / -0.00 / +0.97 (p0.1 / median / p99.9)
- orientation -1; 0.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9Y320 carries=no, G5EE06 carries=no, Q11126 carries=no)

  - **Q9SRY5** max 8.383 (±0.985 across draws) at D130 — carries concept: **yes**, 8/8 top residues on it
    - top residues: D130* V134* K131* T132* M127* E137* Y125* T180*
    - window @115: `LVWEQVLKPLYGMTTDKTVVEEEEAKLAKVL`
    - Glutathione S-transferase F7 (EC 2.5.1.18) (AtGSTF8) (GST class-phi member 7) (Glutathione S-transferase 11)
  - **O35543** max 8.243 (±0.330 across draws) at L120 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L120* F116* N117* L119* P125* P165* A124* Q123*
    - window @105: `AEENQDLKERTFNDLLTRQAPHLLKDLDTYL`
    - Hematopoietic prostaglandin D synthase (H-PGDS) (EC 5.3.99.2) (GST class-sigma) (Glutathione S-transferase) (EC 2.5.1.18) (Glutathione-dependent PGD synthase) (Glutathione-requiring prostaglandin D synthase) (Prostaglandin-H2 D-isomerase)
  - **P30115** max 7.620 (±0.424 across draws) at I124 — carries concept: **yes**, 8/8 top residues on it
    - top residues: I124* R129* A122* T128* E169* S120* L121* E168*
    - window @109: `YPHMPPEEKEASLAKIKEQTRNRYFPAFEKV`
    - Glutathione S-transferase A3 (EC 2.5.1.18) (GST class-alpha member 3) (Glutathione S-transferase Ya3) (Glutathione S-transferase Yc)

## Region_Alpha-1

- probe test AUC **0.978** (val 0.984), u=0.5
- unit 81090 = block 15, neuron 4290; corpus tails -2.45 / -0.01 / +1.65 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q8NCU7 carries=no, P26992 carries=no, P38332 carries=no)

  - **Q6Z784** max 4.608 (±0.461 across draws) at K91 — carries concept: **no**, 0/8 top residues on it
    - top residues: K91 L28 N21 Q99 L32 L34 F84 E92
    - window @76: `LLDAELDKFNFFFLEKEEEYVIKQKELRERK`
    - SPX domain-containing protein 2 (Protein SPX DOMAIN GENE 2) (OsSPX2)
  - **A0AVX7** max 4.468 (±0.889 across draws) at L35 — carries concept: **no**, 0/8 top residues on it
    - top residues: L35 N36 L28 R31 Q34 R43 F32 K33
    - window @20: `FTSEQIEQLHRRFKQLNHNRKTIRKEDFDTI`
    - Calcineurin B homologous protein 3 (Tescalcin) (TSC)
  - **Q8N0S2** max 4.436 (±0.365 across draws) at A66 — carries concept: **no**, 0/8 top residues on it
    - top residues: A66 D73 R59 R52 I101 I80 K69 Q64
    - window @51: `PRVEVLINRINEVQQAKKKANKDLGEARTIC`
    - Synaptonemal complex central element protein 1 (Cancer/testis antigen 76) (CT76)

## Region_Helix-loop-helix motif

- probe test AUC **0.977** (val 0.991), u=0.5
- unit 105763 = block 20, neuron 3363; corpus tails -3.09 / -0.03 / +0.69 (p0.1 / median / p99.9)
- orientation -1; 0.1% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P53368 carries=no, Q8TCD5 carries=no, Q8BG93 carries=no)

  - **Q5VT99** max 6.321 (±0.192 across draws) at R179 — carries concept: **no**, 0/8 top residues on it
    - top residues: R179 G211 S206 K207 K210 A205 P209 L212
    - window @164: `LRSLSVAALAALPALRSLRLDGNPWLCDCDF`
    - Leucine-rich repeat-containing protein 38 (BK channel auxiliary gamma subunit LRRC38)
  - **Q9C707** max 5.321 (±0.277 across draws) at V228 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V228* P229* G231* E226* N230* Q225* D235* T232*
    - window @213: `RRERISERLKILQELVPNGTKVDLVTMLEKA`
    - Transcription factor RHD6 (Basic helix-loop-helix protein 83) (AtbHLH83) (bHLH 83) (Protein ROOT HAIR DEFECTIVE 6) (AtRHD6) (Transcription factor EN 112) (Transcription factor bHLH83) (bHLH transcription factor bHLH083)
  - **Q9LH52** max 5.295 (±0.171 across draws) at E307 — carries concept: **no**, 0/8 top residues on it
    - top residues: E307 F306 T305 E284 P308 S309 Q304 L283
    - window @292: `HLCGKIPSGGLLQTFEPSAFAHNICLCGTPL`
    - Leucine-rich repeat protein FLOR 1 (Protein FLORAL TRANSITION AT THE MERISTEM 4)

## Domain_CTCK

- probe test AUC **0.977** (val 0.979), u=0.5
- unit 73234 = block 14, neuron 1554; corpus tails -3.93 / -0.12 / +0.32 (p0.1 / median / p99.9)
- orientation -1; 0.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O75223 carries=no, Q8GY54 carries=no, O60928 carries=no)

  - **Q4FZT0** max 7.694 (±1.445 across draws) at R74 — carries concept: **no**, 0/8 top residues on it
    - top residues: R74 S78 Q77 K80 L79 I82 E81 S90
    - window @59: `LEPGLNVLIPVLDRIRYVQSLKEIVINVPEQ`
    - Stomatin-like protein 2, mitochondrial (SLP-2)
  - **P50085** max 7.405 (±0.537 across draws) at P95 — carries concept: **no**, 0/8 top residues on it
    - top residues: P95 N106 I96 A102 G84 I97 V100 F87
    - window @80: `IFNEGTHFIFPWLDTPIIYDVRAKPRNVASL`
    - Prohibitin-2
  - **O04331** max 7.017 (±0.136 across draws) at P69 — carries concept: **no**, 0/8 top residues on it
    - top residues: P69 T76 R68 I74 D73 H70 I71 P64
    - window @54: `TVGEGTHFLIPILQRPHIFDIRTKPHTFSSI`
    - Prohibitin-3, mitochondrial (Atphb3) (Protein ENHANCED ETHYLENE RESPONSE 3)

## Domain_PDZ

- probe test AUC **0.976** (val 0.970), u=0.5
- unit 91189 = block 17, neuron 4149; corpus tails -3.49 / +0.01 / +0.59 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q50H32 carries=no, Q08686 carries=no, P97532 carries=no)

  - **O70209** max 9.696 (±0.090 across draws) at S36 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S36* N42* A41* K37* A40* R31* Q66* G35*
    - window @21: `IDFNQPLVITRITPGSKAAAANLCPGDVILA`
    - PDZ and LIM domain protein 3 (Actinin-associated LIM protein) (Alpha-actinin-2-associated LIM protein)
  - **Q66HS7** max 9.639 (±0.453 across draws) at S36 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S36* N42* K37* A41* A40* G35* R31* L43*
    - window @21: `IDFNQPLVITRITPGSKAEAANLCPGDVILA`
    - PDZ and LIM domain protein 3 (Actinin-associated LIM protein) (Alpha-actinin-2-associated LIM protein) (SK-2)
  - **O60759** max 9.328 (±0.354 across draws) at S118 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S118* G124* P119* K113* A123* V147* I151* D117*
    - window @103: `CSSEMFTLICKIQEDSPAHCAGLQAGDVLAN`
    - Cytohesin-interacting protein (Cytohesin binder and regulator) (CYBR) (Cytohesin-associated scaffolding protein) (CASP) (Cytohesin-binding protein HE) (Cbp HE) (Pleckstrin homology Sec7 and coiled-coil domains-binding protein)

## Domain_Ig-like C1-type

- probe test AUC **0.976** (val 0.981), u=0.9
- unit 120561 = block 23, neuron 2801; corpus tails -2.86 / -0.02 / +2.70 (p0.1 / median / p99.9)
- orientation +1; 0.5% of proteins carry the concept

  - **Q8TBN0** max 4.665 (±0.050 across draws) at A122 — carries concept: **no**, 0/8 top residues on it
    - top residues: A122 A129 S305 K93 L118 Q133 R312 S330
    - window @107: `LEQELEELTASLFEEAHKMVREANMKQAASE`
    - Guanine nucleotide exchange factor for Rab-3A (Rab-3A-interacting-like protein 1) (Rab3A-interacting-like protein 1) (Rabin3-like 1)
  - **Q9BQ89** max 4.636 (±0.030 across draws) at N274 — carries concept: **no**, 0/8 top residues on it
    - top residues: N274 G295 R143 K50 R273 R261 A287 V277
    - window @259: `RARERVPYGVSVVERNARVIKWLYGLRQARE`
    - Protein FAM110A
  - **P26785** max 4.434 (±0.037 across draws) at V34 — carries concept: **no**, 0/8 top residues on it
    - top residues: V34 I8 V7 V35 R36 V33 V6 A37
    - window @19: `ASTIAKQVLNGQKIVVVRAEALNISGEFFRN`
    - Large ribosomal subunit protein uL13B (60S ribosomal protein L16-B) (L21) (RP23) (YL15)

## Domain_Fe2OG dioxygenase

- probe test AUC **0.975** (val 0.990), u=0.5
- unit 112923 = block 22, neuron 283; corpus tails -4.06 / -0.02 / +1.20 (p0.1 / median / p99.9)
- orientation -1; 0.5% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P05737 carries=no, Q9GYV5 carries=no, Q38896 carries=no)

  - **O55033** max 15.117 (±0.295 across draws) at V41 — carries concept: **no**, 0/8 top residues on it
    - top residues: V41 G151 C237 W235 R150 R40 R42 K236
    - window @26: `NERLWLLDDSKTWWRVRNAANRTGYVPSNYV`
    - Cytoplasmic protein NCK2 (Growth factor receptor-bound protein 4) (NCK adaptor protein 2) (Nck-2) (SH2/SH3 adaptor protein NCK-beta)
  - **Q60898** max 14.605 (±0.077 across draws) at A61 — carries concept: **no**, 0/8 top residues on it
    - top residues: A61 I62 K60 W59 S63 L64 F119 W58
    - window @46: `GEKLRVISDEGGWWKAISLSTGRESYIPGIC`
    - Src-like-adapter (Src-like-adapter protein 1) (SLAP-1) (mSLAP)
  - **Q8K352** max 14.580 (±0.344 across draws) at G215 — carries concept: **no**, 0/8 top residues on it
    - top residues: G215 L214 L216 W213 T212 L217 N218 G211
    - window @200: `DVIQIVEKPPVGTWLGLLNGKLGSFKFIYVD`
    - SAM and SH3 domain-containing protein 3 (SH3 protein expressed in lymphocytes)

## Transit peptide_any

- probe test AUC **0.975** (val 0.977), u=0.9
- unit 9131 = block 1, neuron 4011; corpus tails -0.03 / +0.01 / +3.13 (p0.1 / median / p99.9)
- orientation +1; 5.0% of proteins carry the concept

  - **A1Z8R8** max 3.719 (±0.003 across draws) at N31 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N31* C19* L28* R29* N24* H20* P26* N22*
    - window @16: `ARRCHANVNVPILRINSGHPAARSCRQIHSN`
    - Presenilins-associated rhomboid-like protein, mitochondrial (EC 3.4.21.105) (Mitochondrial intramembrane-cleaving protease Parl) (Rhomboid-7)
  - **Q94519** max 3.610 (±0.003 across draws) at I26 — carries concept: **no**, 0/8 top residues on it
    - top residues: I26 L27 Q29 R53 G25 A32 M36 R55
    - window @11: `SRLAATLAPRRVASGILIQSQASRMMHRIAV`
    - Acyl carrier protein, mitochondrial (ACP) (mtACP) (NADH dehydrogenase (ubiquinone) acyl carrier protein) (NADH-ubiquinone oxidoreductase 9.6 kDa subunit) (NADH-ubiquinone oxidoreductase acyl-carrier subunit)
  - **Q04837** max 3.586 (±0.007 across draws) at V9 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V9* L7* L10* V6* F13* R11* V14* Q12*
    - window @1: `MFRRPVLQVLRQFVRHESETTTSL`
    - Single-stranded DNA-binding protein, mitochondrial (Mt-SSB) (MtSSB) (PWP1-interacting protein 17)

## Modified residue_Phosphoserine

- probe test AUC **0.974** (val 0.971), u=0.9
- unit 92366 = block 18, neuron 206; corpus tails -19.95 / +0.83 / +1.30 (p0.1 / median / p99.9)
- orientation -1; 25.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P41391 carries=no, P53996 carries=yes, P62634 carries=yes)

  - **Q00587** max 28.738 (±0.195 across draws) at S260 — carries concept: **yes**, 3/8 top residues on it
    - top residues: S260 S279 S106 S280 S80 S350* S101* S190*
    - window @245: `PPATTANPPAPAANPSAPAATPTGPAANPPA`
    - Cdc42 effector protein 1 (Binder of Rho GTPases 5) (Serum protein MSE55)
  - **Q91VJ5** max 28.634 (±0.152 across draws) at S117 — carries concept: **yes**, 0/8 top residues on it
    - top residues: S117 S103 S127 S120 S193 S216 S205 S206
    - window @102: `KSDRNLEKVDRNHEKSDRSHEKPDRSHEKAD`
    - Polyglutamine-binding protein 1 (PQBP-1) (38 kDa nuclear protein containing a WW domain) (Npw38) (Polyglutamine tract-binding protein 1)
  - **Q99MQ4** max 27.754 (±0.321 across draws) at S151 — carries concept: **no**, 0/8 top residues on it
    - top residues: S151 S196 S165 S120 S316 S48 S227 S156
    - window @136: `PKTFLTTKKLRRLYLSHNQLSEIPLNLPKSL`
    - Asporin (Periodontal ligament-associated protein 1) (PLAP-1)

## Transit peptide_Mitochondrion

- probe test AUC **0.974** (val 0.976), u=0.9
- unit 20153 = block 3, neuron 4793; corpus tails -0.86 / +0.01 / +0.43 (p0.1 / median / p99.9)
- orientation -1; 3.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O60936 carries=no, P78560 carries=no, O95238 carries=no)

  - **Q9FJW4** max 1.070 (±0.009 across draws) at R19 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R19* R18* R12* A21* I13* A14* I11* V20*
    - window @4: `CATTQRTIRIAATLRRVARPFATDAVVESDY`
    - NADH dehydrogenase [ubiquinone] iron-sulfur protein 4, mitochondrial (Protein FROSTBITE1)
  - **Q9CR84** max 1.066 (±0.005 across draws) at G20 — carries concept: **yes**, 8/8 top residues on it
    - top residues: G20* R23* I22* L21* L29* L30* C42* T18*
    - window @5: `KALLISPALIRSCTRGLIRPVSASLLSRPEA`
    - ATP synthase F(0) complex subunit C1, mitochondrial (ATP synthase lipid-binding protein) (ATP synthase membrane subunit c locus 1) (ATP synthase proteolipid P1) (ATPase protein 9) (ATPase subunit c) (Proton-conducting channel, ATP synthase F(0) complex subunit c)
  - **P07926** max 1.054 (±0.007 across draws) at L25 — carries concept: **yes**, 8/8 top residues on it
    - top residues: L25* R49* L44* L21* L55* L51* V46* T56*
    - window @10: `TPSLIRRTSTVLSRSLSAVVVRRPETLTDES`
    - ATP synthase F(0) complex subunit C2, mitochondrial (ATP synthase lipid-binding protein) (ATP synthase membrane subunit c locus 2) (ATP synthase proteolipid P2) (ATPase protein 9) (ATPase subunit c)

## Domain_RRM

- probe test AUC **0.973** (val 0.984), u=0.5
- unit 57148 = block 11, neuron 828; corpus tails -0.39 / -0.02 / +2.19 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **Q9H3H3** max 5.725 (±0.360 across draws) at M172 — carries concept: **no**, 0/8 top residues on it
    - top residues: M172 L174 H173 A175 L171 K169 P176 G168
    - window @157: `RQLAITHHVLSGKWLMHLAPGFKLDHAWAGI`
    - UPF0696 protein C11orf68 (Basophilic leukemia-expressed protein Bles03) (Protein p5326)
  - **P06721** max 5.423 (±0.300 across draws) at F313 — carries concept: **no**, 0/8 top residues on it
    - top residues: F313 F311 L315 V314 Y338 S312 Y343 W340
    - window @298: `EFWKRDFTGSSGLFSFVLKKKLNNEELANYL`
    - Cystathionine beta-lyase MetC (CBL) (CL) (EC 4.4.1.13) (Beta-cystathionase MetC) (Cysteine desulfhydrase MetC) (CD) (EC 4.4.1.28) (Cysteine lyase MetC) (Cysteine-S-conjugate beta-lyase MetC)
  - **Q9S7N2** max 5.339 (±0.894 across draws) at A328 — carries concept: **no**, 0/8 top residues on it
    - top residues: A328 W329 Y324 F327 L330 G331 S323 P325
    - window @313: `FCNYFGKSLESYPAFAWLGTKEETDLVSELR`
    - L-tryptophan--pyruvate aminotransferase 1 (EC 2.6.1.27) (EC 2.6.1.99) (Protein CYTOKININ INDUCED ROOT CURLING 1) (Protein SHADE AVOIDANCE 3) (Protein TRANSPORT INHIBITOR RESPONSE 2) (Protein TRYPTOPHAN AMINOTRANSFERASE OF ARABIDOPSIS 1) (Protein WEAK ETHYLENE INSENSITIVE 8) (Tryptophan transaminase)

## Region_LID

- probe test AUC **0.972** (val 0.982), u=0.9
- unit 102022 = block 19, neuron 4742; corpus tails -2.34 / -0.00 / +1.55 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9NPF4 carries=no, Q86XF0 carries=no, Q9H008 carries=no)

  - **Q05871** max 5.789 (±0.128 across draws) at C177 — carries concept: **no**, 0/8 top residues on it
    - top residues: C177 F180 T173 C190 Y175 N181 P183 K182
    - window @162: `TVSLPLKFGTNTTYECLMFNKPFKYDIMCEN`
    - 3,2-trans-enoyl-CoA isomerase (EC 5.3.3.8) (Delta(3),Delta(2)-enoyl-CoA isomerase) (D3,D2-enoyl-CoA isomerase) (Dodecenoyl-CoA isomerase)
  - **Q13825** max 5.778 (±0.163 across draws) at A240 — carries concept: **no**, 0/8 top residues on it
    - top residues: A240 S239 V242 E235 S231 I237 F238 K234
    - window @225: `PRAIGMSLAKELIFSARVLDGKEAKAVGLIS`
    - Methylglutaconyl-CoA hydratase, mitochondrial (3-MG-CoA hydratase) (EC 4.2.1.18) (AU-specific RNA-binding enoyl-CoA hydratase) (AU-binding protein/enoyl-CoA hydratase) (Itaconyl-CoA hydratase) (EC 4.2.1.56)
  - **Q63009** max 5.708 (±0.058 across draws) at K194 — carries concept: **no**, 0/8 top residues on it
    - top residues: K194 D192 Y193 I195 K191 W198 W197 H196
    - window @179: `TLYVTAIEDRQYKDYKIHWWENVYGFDMSCI`
    - Protein arginine N-methyltransferase 1 (EC 2.1.1.319) (Histone-arginine N-methyltransferase PRMT1)

## Domain_SOCS box

- probe test AUC **0.972** (val 0.983), u=0.9
- unit 101187 = block 19, neuron 3907; corpus tails -2.46 / -0.01 / +1.00 (p0.1 / median / p99.9)
- orientation -1; 0.1% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q15649 carries=no, Q8TD22 carries=no, Q60860 carries=no)

  - **P19075** max 6.843 (±0.214 across draws) at S196 — carries concept: **no**, 0/8 top residues on it
    - top residues: S196 I195 K199 I198 D200 A203 F197 E192
    - window @181: `CQSYNGKQVYKETCISFIKDFLAKNLIIVIG`
    - Tetraspanin-8 (Tspan-8) (Transmembrane 4 superfamily member 3) (Tumor-associated antigen CO-029)
  - **Q9XVM9** max 6.522 (±0.023 across draws) at E218 — carries concept: **no**, 0/8 top residues on it
    - top residues: E218 N222 Q221 L220 L225 P219 Y217 D204
    - window @203: `FDQDAPPPYYTSTCYEPLQNDLLHVMNVASW`
    - Tetraspanin-15
  - **P40237** max 5.990 (±0.055 across draws) at E217 — carries concept: **no**, 0/8 top residues on it
    - top residues: E217 A221 A219 K218 Q220 S198 M216 Q224
    - window @202: `ENNPEDWPVNTEGCMEKAQAWLQENFGILLG`
    - CD82 antigen (C33 antigen) (IA4) (Inducible membrane protein R2) (Metastasis suppressor Kangai-1 homolog) (CD antigen CD82)

## Modified residue_N6-succinyllysine

- probe test AUC **0.972** (val 0.956), u=0.9
- unit 69339 = block 13, neuron 2779; corpus tails -19.13 / +0.62 / +1.19 (p0.1 / median / p99.9)
- orientation -1; 3.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P49138 carries=no, Q9ZVJ5 carries=no, Q9URQ3 carries=no)

  - **P25042** max 25.413 (±0.145 across draws) at K115 — carries concept: **no**, 0/8 top residues on it
    - top residues: K115 K109 K317 K263 K308 K361 K159 K133
    - window @100: `IEQQQQQQQKEQQQQKQSQPQLQQPFNNNIV`
    - Repressor ROX1 (Heme-dependent repression factor) (Hypoxic function repressor)
  - **Q8BW96** max 25.183 (±0.102 across draws) at K52 — carries concept: **no**, 0/8 top residues on it
    - top residues: K52 K253 K200 K170 K56 K47 K146 K235
    - window @37: `VVLAEEKATGKLFAVKCIPKKALKGKESSIE`
    - Calcium/calmodulin-dependent protein kinase type 1D (EC 2.7.11.17) (CaM kinase I delta) (CaM-KI delta) (CaMKI delta) (CaM kinase ID) (CaMKI-like protein kinase) (CKLiK) (mCKLiK)
  - **P49137** max 24.927 (±0.223 across draws) at K93 — carries concept: **no**, 0/8 top residues on it
    - top residues: K93 K77 K242 K204 K299 K188 K212 K89
    - window @78: `VLQIFNKRTQEKFALKMLQDCPKARREVELH`
    - MAP kinase-activated protein kinase 2 (MAPK-activated protein kinase 2) (MAPKAP kinase 2) (MAPKAP-K2) (MAPKAPK-2) (MK-2) (MK2) (EC 2.7.11.1)

## Transit peptide_Chloroplast

- probe test AUC **0.971** (val 0.976), u=0.5
- unit 65807 = block 12, neuron 4367; corpus tails -4.90 / -0.00 / +0.28 (p0.1 / median / p99.9)
- orientation -1; 1.5% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P0AE88 carries=no, P21514 carries=no, D2Z030 carries=no)

  - **Q8H0V5** max 10.017 (±0.659 across draws) at S20 — carries concept: **no**, 0/8 top residues on it
    - top residues: S20 S23 S22 S24 S25 P18 P19 P41
    - window @5: `MALSSAGVVSHLHPPSFSSSSGLSVNRVLFR`
    - Protein OVEREXPRESSOR OF CATIONIC PEROXIDASE 3
  - **Q04836** max 9.832 (±0.685 across draws) at S28 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S28* S19* T32* S35* S36* S20* S21* S34*
    - window @13: `LAMADSSSSTIFSHPSISSTISSSRIRSSSV`
    - 31 kDa ribonucleoprotein, chloroplastic (RNA-binding protein 1/2/3) (AtRBP33) (RNA-binding protein CP31A) (RNA-binding protein RNP-T) (RNA-binding protein cp31)
  - **Q949U7** max 9.675 (±0.518 across draws) at T28 — carries concept: **yes**, 8/8 top residues on it
    - top residues: T28* P27* S30* S36* S26* P34* T32* T38*
    - window @13: `SSATVISVAKPLLSPTVSFTAPLSFTRSLAP`
    - Peroxiredoxin-2E, chloroplastic (EC 1.11.1.25) (Glutaredoxin-dependent peroxiredoxin) (Peroxiredoxin IIE) (Thioredoxin peroxidase 2E)

## Domain_PB1

- probe test AUC **0.971** (val 0.978), u=0.5
- unit 84499 = block 16, neuron 2579; corpus tails -0.53 / +0.00 / +7.93 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **P10412** max 19.464 (±1.011 across draws) at V73 — carries concept: **no**, 0/8 top residues on it
    - top residues: V73 G70 Y71 A69 E74 D72 A68 L59
    - window @58: `SLAALKKALAAAGYDVEKNNSRIKLGLKSLV`
    - Histone H1.4 (Histone H1b) (Histone H1s-4)
  - **P54671** max 17.462 (±0.431 across draws) at N56 — carries concept: **no**, 0/8 top residues on it
    - top residues: N56 V59 N58 A60 P61 Y57 D62 A55
    - window @41: `RTGSSQPAIIKYIEANYNVAPDTFKTQLKLA`
    - Histone H1
  - **P43276** max 17.338 (±0.918 across draws) at V73 — carries concept: **no**, 0/8 top residues on it
    - top residues: V73 G70 G69 Y71 D72 E74 A68 L59
    - window @58: `SLPALKKALAAGGYDVEKNNSRIKLGLKSLV`
    - Histone H1.5 (H1 VAR.5) (H1b)

## Zinc finger_C2H2-type

- probe test AUC **0.971** (val 0.959), u=0.5
- unit 40483 = block 7, neuron 4643; corpus tails -0.48 / -0.04 / +4.43 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **O54998** max 8.093 (±0.496 across draws) at L161 — carries concept: **no**, 0/8 top residues on it
    - top residues: L161 I205 D198 D156 R159 S162 D154 Q160
    - window @146: `SIETFKQIDTDNDRQLSKAEIELYLQKDFEK`
    - Peptidyl-prolyl cis-trans isomerase FKBP7 (PPIase FKBP7) (EC 5.2.1.8) (23 kDa FK506-binding protein) (23 kDa FKBP) (FKBP-23) (FK506-binding protein 7) (FKBP-7) (Rotamase)
  - **O43852** max 7.981 (±0.295 across draws) at V124 — carries concept: **no**, 0/8 top residues on it
    - top residues: V124 M249 I208 A171 V88 L285 D164 D201
    - window @109: `VERQWKGHDLNEDGLVSWEEYKNATYGYVLD`
    - Calumenin (Crocalbin) (IEF SSP 9302)
  - **P06815** max 7.541 (±0.375 across draws) at L193 — carries concept: **no**, 0/8 top residues on it
    - top residues: L193 M223 V288 I149 V258 G221 G191 L147
    - window @178: `CRSMVNLMDRDGNGKLGLVEFNILWNRIRNY`
    - Calpain-1 catalytic subunit (EC 3.4.22.52) (Calcium-activated neutral proteinase 1) (CANP 1) (Calpain mu-type) (Calpain-1 large subunit) (Micromolar-calpain) (muCANP)

## Domain_SH2

- probe test AUC **0.967** (val 0.964), u=0.5
- unit 102973 = block 20, neuron 573; corpus tails -1.50 / -0.00 / +1.04 (p0.1 / median / p99.9)
- orientation -1; 0.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q05789 carries=no, Q6PF05 carries=no, P27348 carries=no)

  - **P16290** max 5.159 (±0.180 across draws) at H186 — carries concept: **no**, 0/8 top residues on it
    - top residues: H186 A185 N188 G187 S58 V59 A184 H196
    - window @171: `IAPKIKAGKRVLIAAHGNSLRGIVKHLEGMS`
    - Phosphoglycerate mutase 2 (EC 5.4.2.11) (EC 5.4.2.4) (BPG-dependent PGAM 2) (Muscle-specific phosphoglycerate mutase) (Phosphoglycerate mutase isozyme M) (PGAM-M)
  - **P62137** max 4.125 (±0.044 across draws) at H248 — carries concept: **no**, 0/8 top residues on it
    - top residues: H248 D64 H173 G123 A247 N124 D92 H125
    - window @233: `AKFLHKHDLDLICRAHQVVEDGYEFFAKRQL`
    - Serine/threonine-protein phosphatase PP1-alpha catalytic subunit (PP-1A) (EC 3.1.3.16)
  - **O02658** max 4.076 (±0.496 across draws) at H247 — carries concept: **no**, 0/8 top residues on it
    - top residues: H247 D62 A246 H172 G121 N122 H123 Q248
    - window @232: `ADVCSRLDIDLVARAHQVVQDGYEFFASKKM`
    - Serine/threonine-protein phosphatase PP1-gamma (EC 3.1.3.16) (CeGLC-7-gamma) (Glc seven-like phosphatase 3)

## Zinc finger_RING-type

- probe test AUC **0.966** (val 0.968), u=0.5
- unit 57394 = block 11, neuron 1074; corpus tails -0.66 / +0.01 / +2.04 (p0.1 / median / p99.9)
- orientation +1; 1.0% of proteins carry the concept

  - **Q84ME1** max 5.893 (±0.991 across draws) at Q352 — carries concept: **yes**, 7/8 top residues on it
    - top residues: Q352* F351* R350* L349* T353* N354* K355* G317
    - window @337: `RHLCLCSDCAEELRFQTNKCPICRQPIHELV`
    - Probable E3 ubiquitin-protein ligase LUL3 (EC 2.3.2.27) (Probable RING-type E3 ubiquitin transferase LUL3) (Protein LOG2-LIKE UBIQUITIN LIGASE 3) (RING finger protein 398)
  - **Q91YL2** max 4.958 (±0.329 across draws) at Q264 — carries concept: **yes**, 8/8 top residues on it
    - top residues: Q264* W261* H265* E263* D266* L262* F253* V259*
    - window @249: `CNHLFHDSCIVPWLEQHDSCPVCRKSLTGQN`
    - E3 ubiquitin-protein ligase RNF126 (EC 2.3.2.27) (RING finger protein 126)
  - **Q9QZS2** max 4.521 (±0.186 across draws) at N173 — carries concept: **yes**, 8/8 top residues on it
    - top residues: N173* S170* A174* K172* N175* L171* T176* T179*
    - window @158: `CGHVFCSQCLRDSLKNANTCPTCRKKINHKR`
    - E3 ubiquitin-protein ligase RNF4 (EC 2.3.2.27) (RING finger protein 4)

## Domain_TSP type-1

- probe test AUC **0.966** (val 0.976), u=0.5
- unit 97425 = block 19, neuron 145; corpus tails -1.20 / +0.01 / +3.14 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q9UIK5** max 9.717 (±0.524 across draws) at G294 — carries concept: **no**, 0/8 top residues on it
    - top residues: G294 D292 A293 S281 Y295 I83 D174 G199
    - window @279: `EHSINMQEPSCRCDAGYTGQHCEKKDYSVLY`
    - Tomoregulin-2 (TR-2) (Hyperplastic polyposis protein 1) (Transmembrane protein with EGF-like and two follistatin-like domains)
  - **O70534** max 9.430 (±0.293 across draws) at G48 — carries concept: **no**, 0/8 top residues on it
    - top residues: G48 G79 G199 P238 G118 G161 P47 P159
    - window @33: `QHGFCEADNVCRCEPGWEGPLCEKCVTSPGC`
    - Protein delta homolog 1 (DLK-1) (Preadipocyte factor 1) (Pref-1) [Cleaved into: Fetal antigen 1 (FA1)]
  - **L7N6F8** max 8.314 (±0.707 across draws) at N79 — carries concept: **no**, 0/8 top residues on it
    - top residues: N79 G78 P77 S67 W69 R50 D75 C66
    - window @64: `YICSNWEAVHKDCPGNTRWNEDEETCT`
    - Major mite allergen Der p 23 (Major house dust mite allergen Der p 23) (Major HDM allergen Der p 23) (Peritrophin-like protein Der p 23) (allergen Der p 23)

## Glycosylation_any

- probe test AUC **0.964** (val 0.951), u=0.5
- unit 85138 = block 16, neuron 3218; corpus tails -0.99 / -0.29 / +25.08 (p0.1 / median / p99.9)
- orientation +1; 16.3% of proteins carry the concept

  - **P51678** max 33.991 (±1.284 across draws) at N56 — carries concept: **no**, 0/8 top residues on it
    - top residues: N56 N301 N260 N79 N74 N208 N4 N101
    - window @41: `LPPLYSLVFIIGLLGNMMVVLILIKYRKLQI`
    - Probable C-C chemokine receptor type 3 (C-C CKR-3) (CC-CKR-3) (CCR-3) (CCR3) (CKR3) (Macrophage inflammatory protein 1-alpha receptor-like 2) (MIP-1 alpha RL2) (CD antigen CD193)
  - **Q6PDY0** max 33.341 (±1.786 across draws) at N134 — carries concept: **no**, 0/8 top residues on it
    - top residues: N134 N74 N67 N50 T12 G55 G20 E133
    - window @119: `KLAELEGRQEELLRENLALKELCLALGEEWG`
    - Coiled-coil domain-containing protein 85B (Hepatitis delta antigen-interacting protein A homolog) (Delta-interacting protein A homolog)
  - **O13437** max 32.913 (±0.624 across draws) at N255 — carries concept: **no**, 0/8 top residues on it
    - top residues: N255 N228 N119 N240 N84 N137 N214 N187
    - window @240: `NKELLSKFKKGAWLVNTARGAICVAEDVAAA`
    - Formate dehydrogenase (FDH) (EC 1.17.1.9) (NAD-dependent formate dehydrogenase)

## Modified residue_N6-acetyllysine

- probe test AUC **0.963** (val 0.974), u=0.9
- unit 69339 = block 13, neuron 2779; corpus tails -19.13 / +0.62 / +1.19 (p0.1 / median / p99.9)
- orientation -1; 7.6% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P49138 carries=no, Q9ZVJ5 carries=no, Q9URQ3 carries=no)

  - **P25042** max 25.413 (±0.145 across draws) at K115 — carries concept: **no**, 0/8 top residues on it
    - top residues: K115 K109 K317 K263 K308 K361 K159 K133
    - window @100: `IEQQQQQQQKEQQQQKQSQPQLQQPFNNNIV`
    - Repressor ROX1 (Heme-dependent repression factor) (Hypoxic function repressor)
  - **Q8BW96** max 25.183 (±0.102 across draws) at K52 — carries concept: **no**, 0/8 top residues on it
    - top residues: K52 K253 K200 K170 K56 K47 K146 K235
    - window @37: `VVLAEEKATGKLFAVKCIPKKALKGKESSIE`
    - Calcium/calmodulin-dependent protein kinase type 1D (EC 2.7.11.17) (CaM kinase I delta) (CaM-KI delta) (CaMKI delta) (CaM kinase ID) (CaMKI-like protein kinase) (CKLiK) (mCKLiK)
  - **P49137** max 24.927 (±0.223 across draws) at K93 — carries concept: **no**, 0/8 top residues on it
    - top residues: K93 K77 K242 K204 K299 K188 K212 K89
    - window @78: `VLQIFNKRTQEKFALKMLQDCPKARREVELH`
    - MAP kinase-activated protein kinase 2 (MAPK-activated protein kinase 2) (MAPKAP kinase 2) (MAPKAP-K2) (MAPKAPK-2) (MK-2) (MK2) (EC 2.7.11.1)

## Domain_Ig-like

- probe test AUC **0.957** (val 0.908), u=0.9
- unit 97542 = block 19, neuron 262; corpus tails -2.02 / +0.00 / +1.28 (p0.1 / median / p99.9)
- orientation -1; 0.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q5BL29 carries=no, Q9NX47 carries=no, P51676 carries=no)

  - **O70534** max 3.879 (±0.072 across draws) at D123 — carries concept: **no**, 0/8 top residues on it
    - top residues: D123 F166 L53 T204 F84 T243 D187 K246
    - window @108: `KGQYECSCTPGFSGKDCQHKAGPCVINGSPC`
    - Protein delta homolog 1 (DLK-1) (Preadipocyte factor 1) (Pref-1) [Cleaved into: Fetal antigen 1 (FA1)]
  - **P59990** max 3.445 (±0.007 across draws) at P47 — carries concept: **no**, 0/8 top residues on it
    - top residues: P47 P27 P57 P17 P37 A67 P87 P62
    - window @32: `SSVCVPVSFKPAVCVPVRCQSSVCVPVSCRP`
    - Keratin-associated protein 12-1 (High sulfur keratin-associated protein 12.1) (Keratin-associated protein 12.1)
  - **Q08431** max 3.373 (±0.074 across draws) at N325 — carries concept: **no**, 0/8 top residues on it
    - top residues: N325 L164 N165 D326 N329 H213 H375 H65
    - window @310: `FGSVQFVASYKVAYSNDSANWTEYQDPRTGS`
    - Lactadherin (Breast epithelial antigen BA46) (HMFG) (MFGM) (Milk fat globule-EGF factor 8) (MFG-E8) (SED1) [Cleaved into: Lactadherin short form; Medin]

## Domain_Orange

- probe test AUC **0.955** (val 0.963), u=0.9
- unit 109052 = block 21, neuron 1532; corpus tails -0.93 / +0.00 / +3.18 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **O35205** max 5.303 (±0.069 across draws) at C198 — carries concept: **no**, 0/8 top residues on it
    - top residues: C198 A202 D201 A199 G200 G204 T63 N187
    - window @183: `QSYYNHKPVITKDMICAGDARGQKDSCKGDS`
    - Granzyme K (EC 3.4.21.-)
  - **P49864** max 5.271 (±0.065 across draws) at C193 — carries concept: **no**, 0/8 top residues on it
    - top residues: C193 R197 D196 A194 G195 C204 T63 G147
    - window @178: `QSYYNHKPVITKDMICAGDRRGEKDSCKGDS`
    - Granzyme K (EC 3.4.21.-) (NK-tryptase-2) (NK-Tryp-2)
  - **Q5TZ07** max 5.220 (±0.216 across draws) at K151 — carries concept: **no**, 0/8 top residues on it
    - top residues: K151 Y150 S152 L149 D153 C148 G157 S154
    - window @136: `GHGIPWLAGAAYCLYKSDSPAGQEVMLNLLM`
    - Polyisoprenoid diphosphate/phosphate phosphohydrolase PLPP6 (EC 3.1.3.-) (EC 3.6.1.-) (EC 3.6.1.68) (Phosphatidic acid phosphatase type 2 domain-containing protein 2) (Phospholipid phosphatase 6)

## Domain_HTH myb-type 2

- probe test AUC **0.954** (val 0.938), u=0.9
- unit 76643 = block 14, neuron 4963; corpus tails -0.96 / -0.01 / +5.39 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: A2Q5W1 carries=no, Q9M374 carries=no, Q9M0L0 carries=no)

  - **Q9NX63** max 2.448 (±0.024 across draws) at C193 — carries concept: **no**, 0/8 top residues on it
    - top residues: C193 C214 C183 C204 I190 Y211 N197 A208
    - window @178: `ESHPVCADLQAKILQCYRENTHQTLKCSALA`
    - MICOS complex subunit MIC19 (Coiled-coil-helix-coiled-coil-helix domain-containing protein 3)
  - **Q5T4F7** max 2.257 (±0.019 across draws) at C109 — carries concept: **no**, 0/8 top residues on it
    - top residues: C109 C128 C100 C135 C124 R132 C116 V106
    - window @94: `PLLAKRCHSDTQVFLCSLFAPVCLDRPIYPC`
    - Secreted frizzled-related protein 5 (sFRP-5) (Frizzled-related protein 1b) (FRP-1b) (Secreted apoptosis-related protein 3) (SARP-3)
  - **P43594** max 2.044 (±0.025 across draws) at C146 — carries concept: **no**, 0/8 top residues on it
    - top residues: C146 C157 N150 E145 F164 I139 L143 L148
    - window @131: `KTDNGSISIKAKLTECLLANKGKPLNCYEEM`
    - MICOS complex subunit MIC19 (Altered inheritance of mitochondria protein 13, mitochondrial) (Mitochondrial contact site complex 19 kDa subunit)

## Domain_HTH myb-type 1

- probe test AUC **0.951** (val 0.957), u=0.5
- unit 69088 = block 13, neuron 2528; corpus tails -3.96 / -0.23 / +6.01 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q9Z1N4** max 8.872 (±0.626 across draws) at K40 — carries concept: **no**, 0/8 top residues on it
    - top residues: K40 Q47 M56 G33 S42 A31 C28 R64
    - window @25: `IVRCVIAEGDLGIVQKTSATDLQTKADRMVQ`
    - 3'(2'),5'-bisphosphate nucleotidase 1 (EC 3.1.3.7) (3'-phosphoadenosine 5'-phosphate phosphatase) (PAP phosphatase) (Bisphosphate 3'-nucleotidase 1) (BPntase 1) (Inositol-polyphosphate 1-phosphatase) (EC 3.1.3.57) (RnPIP) (scHAL2 analogous 3)
  - **Q9M2W3** max 8.724 (±0.091 across draws) at A54 — carries concept: **no**, 0/8 top residues on it
    - top residues: A54 L47 P56 L49 G50 V55 R51 A79
    - window @39: `KVITLPTVLTLGRVAAVPILVATFYVDCWWG`
    - CDP-diacylglycerol--glycerol-3-phosphate 3-phosphatidyltransferase 2 (EC 2.7.8.5) (Phosphatidylglycerophosphate synthase 2) (PGP synthase 2)
  - **Q2KJ53** max 8.636 (±1.400 across draws) at E95 — carries concept: **no**, 0/8 top residues on it
    - top residues: E95 D106 S90 S97 K100 G99 G104 L123
    - window @80: `GGEEVRRVRESNVLHEKSKGKTREGADDKMT`
    - Golgi-resident adenosine 3',5'-bisphosphate 3'-phosphatase (Golgi-resident PAP phosphatase) (gPAPP) (EC 3.1.3.7) (3'(2'), 5'-bisphosphate nucleotidase 2) (Inositol monophosphatase domain-containing protein 1) (Myo-inositol monophosphatase A3) (Phosphoadenosine phosphate 3'-nucleotidase)

## Domain_GOLD

- probe test AUC **0.950** (val 0.960), u=0.5
- unit 96866 = block 18, neuron 4706; corpus tails -1.65 / -0.00 / +4.47 (p0.1 / median / p99.9)
- orientation +1; 0.0% of proteins carry the concept

  - **P51749** max 13.609 (±0.578 across draws) at S149 — carries concept: **no**, 0/8 top residues on it
    - top residues: S149 L148 T147 N150 Y146 N151 L152 V153
    - window @134: `TTSVLQWAPKGYYTLSNNLVTLENGKQLAVK`
    - CD40 ligand (CD40-L) (Tumor necrosis factor ligand superfamily member 5) (CD antigen CD154) [Cleaved into: CD40 ligand, membrane form; CD40 ligand, soluble form (sCD40L)]
  - **P09225** max 13.465 (±0.798 across draws) at L85 — carries concept: **no**, 0/8 top residues on it
    - top residues: L85 H87 A83 G88 F84 R86 R82 S90
    - window @70: `KQNSLLWRASTDRAFLRHGFSLSNNSLLIPT`
    - Lymphotoxin-alpha (LT-alpha) (TNF-beta) (Tumor necrosis factor ligand superfamily member 1)
  - **Q7Z7H5** max 13.320 (±0.454 across draws) at R92 — carries concept: **yes**, 8/8 top residues on it
    - top residues: R92* S91* L90* Q93* V89* Y94* F102* G86*
    - window @77: `MHVEVKDPDGKVVLSRQYGSEGRFTFTSHTP`
    - Transmembrane emp24 domain-containing protein 4 (Endoplasmic reticulum stress-response protein 25) (ERS25) (GMP25iso) (Putative NF-kappa-B-activating protein 156) (p24 family protein alpha-3) (p24alpha3)

## Domain_Ig-like V-type

- probe test AUC **0.948** (val 0.944), u=0.5
- unit 62885 = block 12, neuron 1445; corpus tails -3.47 / -0.04 / +1.80 (p0.1 / median / p99.9)
- orientation -1; 0.7% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q99732 carries=no, A6NNB3 carries=no, P26376 carries=no)

  - **Q1LW01** max 7.884 (±0.645 across draws) at F117 — carries concept: **no**, 0/8 top residues on it
    - top residues: F117 I115 T113 P119 S107 R116 C114 V118
    - window @102: `IANAISIFHAQTCIRFVPRSIQADYLSIENK`
    - Hatching enzyme 1.2 (EC 3.4.24.67) (Choriolysin H homolog 1) (High choriolytic enzyme 1 homolog) (zHCE-1)
  - **P30922** max 6.257 (±0.594 across draws) at F132 — carries concept: **no**, 0/8 top residues on it
    - top residues: F132 Y141 W212 P88 A45 R246 L90 R128
    - window @117: `RTFIKSVPPFLRTHGFDGLDLAWLYPGWRDK`
    - Chitinase-3-like protein 1 (39 kDa whey protein) (Cartilage glycoprotein 39) (CGP-39) (GP-39) (Chitinase-like protein 1) (CLP-1) (SPC-40) (Signal-processing protein)
  - **P00794** max 6.228 (±0.469 across draws) at E86 — carries concept: **no**, 0/8 top residues on it
    - top residues: E86 K111 S121 K106 C110 F87 Q114 A109
    - window @71: `DSQYFGKIYLGTPPQEFTVLFDTGSSDFWVP`
    - Chymosin (EC 3.4.23.4) (Preprorennin)

## Compositional bias_Pro residues

- probe test AUC **0.939** (val 0.937), u=0.9
- unit 82437 = block 16, neuron 517; corpus tails -2.56 / -0.00 / +0.76 (p0.1 / median / p99.9)
- orientation -1; 3.1% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O95866 carries=no, Q6GTX8 carries=no, P43628 carries=no)

  - **Q0JAI1** max 9.137 (±0.160 across draws) at P29 — carries concept: **yes**, 8/8 top residues on it
    - top residues: P29* P27* P31* P30* P32* P33* P28* P34*
    - window @14: `RWDLGPPAPAPVPPPPPPPPPPPPANVPREL`
    - Probable transcription factor FL (RFL) (Protein ABERRANT PANICLE ORGANIZATION 2)
  - **P17678** max 7.669 (±0.102 across draws) at P252 — carries concept: **yes**, 7/8 top residues on it
    - top residues: P252* P251* P250* P253* P254* P249* M248* S86
    - window @237: `GAPMGGGGDPSMPPPPPPPAAAPPQSDALYA`
    - Erythroid transcription factor (Eryf1) (GATA-binding factor 1) (GATA-1) (NF-E1 DNA-binding protein) (NF-E1a)
  - **P50616** max 7.587 (±0.086 across draws) at P253 — carries concept: **yes**, 8/8 top residues on it
    - top residues: P253* P252* P250* P251* P254* P255* P249* Q248*
    - window @238: `QQPQQQQQPAQPPPPPPPPQQQQQQKTSALS`
    - Protein Tob1 (Transducer of erbB-2 1)

## Domain_UBC core

- probe test AUC **0.938** (val 0.986), u=0.9
- unit 117343 = block 22, neuron 4703; corpus tails -2.57 / +0.02 / +2.98 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q9CY34** max 5.447 (±0.062 across draws) at H106 — carries concept: **yes**, 8/8 top residues on it
    - top residues: H106* W105* N108* T102* C100* S70* K103* I109*
    - window @91: `YNMVPPKVKCLTKIWHPNITETGEICLSLLR`
    - NEDD8-conjugating enzyme UBE2F (EC 2.3.2.34) (NEDD8 carrier protein UBE2F) (NEDD8 protein ligase UBE2F) (NEDD8-conjugating enzyme 2) (RING-type E3 NEDD8 transferase UBE2F) (Ubiquitin-conjugating enzyme E2 F)
  - **P15732** max 5.332 (±0.061 across draws) at H76 — carries concept: **yes**, 8/8 top residues on it
    - top residues: H76* Y75* N78* T72* T71* F70* K73* P77*
    - window @61: `YPFKPPKVNFTTKIYHPNINSSGNICLDILK`
    - Ubiquitin-conjugating enzyme E2-16 kDa (EC 2.3.2.23) (E2 ubiquitin-conjugating enzyme 5) (Ubiquitin carrier protein) (Ubiquitin-protein ligase)
  - **Q14CS0** max 5.276 (±0.058 across draws) at V282 — carries concept: **no**, 0/8 top residues on it
    - top residues: V282 R283 S174 F171 L172 V175 Q185 R290
    - window @267: `SRLIQRFNSTHRILDVRNFIVQSRPEFAALD`
    - UBX domain-containing protein 2B (NSFL1 cofactor p37) (p97 cofactor p37)

## Compositional bias_Gly residues

- probe test AUC **0.937** (val 0.953), u=0.9
- unit 4917 = block 0, neuron 4917; corpus tails -0.02 / +0.01 / +1.59 (p0.1 / median / p99.9)
- orientation +1; 2.5% of proteins carry the concept

  - **Q38896** max 3.078 (±0.004 across draws) at G173 — carries concept: **yes**, 0/8 top residues on it
    - top residues: G173 G175 G172 G174 G171 G176 G162 G163
    - window @158: `YSGGGGGGRYGSGGGGGGGGGGLSCYSCGES`
    - Cold shock domain-containing protein 4 (AtCSP4) (Glycine-rich protein 2b) (AtGRP2b)
  - **Q03250** max 2.998 (±0.010 across draws) at G121 — carries concept: **yes**, 1/8 top residues on it
    - top residues: G121 G164 G135 G108 G100* G162 G144 G145
    - window @106: `GGGGGYSGGGGSYGGGGGRREGGGGYSGGGG`
    - Glycine-rich RNA-binding protein 7 (AtGR-RBP7) (AtRBG7) (Glycine-rich protein 7) (AtGRP7) (Protein COLD, CIRCADIAN RHYTHM, AND RNA BINDING 2) (Protein CCR2) (Small RNA binding protein 1) (AtSRBP1)
  - **Q8L3X8** max 2.759 (±0.023 across draws) at G36 — carries concept: **yes**, 7/8 top residues on it
    - top residues: G36* G35* G37* G38* G34* G33* G39* G17
    - window @21: `RSPPPPPPRRGYGGGGGGGGRRGSSHGSLLV`
    - Serine/arginine-rich SC35-like splicing factor SCL30 (At-SCL30) (AtSCL30) (SC35-like splicing factor 30) (Serine/arginine-rich splicing factor 30)

## Compositional bias_Basic residues

- probe test AUC **0.933** (val 0.925), u=0.5
- unit 3831 = block 0, neuron 3831; corpus tails -1.36 / -0.01 / +0.05 (p0.1 / median / p99.9)
- orientation -1; 4.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O43529 carries=no, O95278 carries=no, P25044 carries=no)

  - **P45978** max 3.527 (±0.325 across draws) at G293 — carries concept: **no**, 0/8 top residues on it
    - top residues: G293 G311 G305 G291 G299 G295 G302 G307
    - window @278: `QASARPRFHSRGLGRGRGNYRGNRGNRGRGG`
    - Protein SCD6 (Suppressor of clathrin deficiency protein 6)
  - **P10080** max 3.474 (±0.065 across draws) at G130 — carries concept: **no**, 0/8 top residues on it
    - top residues: G130 G154 G160 G156 G132 G136 G162 G138
    - window @115: `KRARTPGQMQRGGFRGRGGFRGRGGFRGGFR`
    - Single-stranded nucleic acid-binding protein
  - **P62634** max 3.230 (±0.095 across draws) at G33 — carries concept: **no**, 0/8 top residues on it
    - top residues: G33 G35 G28 S31 G26 M29 G36 G24
    - window @18: `ECPTGGGRGRGMRSRGRGGFTSDRGFQFVSS`
    - CCHC-type zinc finger nucleic acid binding protein (Cellular nucleic acid-binding protein) (CNBP) (Zinc finger protein 9)

## Domain_RRM 1

- probe test AUC **0.932** (val 0.917), u=0.5
- unit 69088 = block 13, neuron 2528; corpus tails -3.96 / -0.23 / +6.01 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q9Z1N4** max 8.872 (±0.626 across draws) at K40 — carries concept: **no**, 0/8 top residues on it
    - top residues: K40 Q47 M56 G33 S42 A31 C28 R64
    - window @25: `IVRCVIAEGDLGIVQKTSATDLQTKADRMVQ`
    - 3'(2'),5'-bisphosphate nucleotidase 1 (EC 3.1.3.7) (3'-phosphoadenosine 5'-phosphate phosphatase) (PAP phosphatase) (Bisphosphate 3'-nucleotidase 1) (BPntase 1) (Inositol-polyphosphate 1-phosphatase) (EC 3.1.3.57) (RnPIP) (scHAL2 analogous 3)
  - **Q9M2W3** max 8.724 (±0.091 across draws) at A54 — carries concept: **no**, 0/8 top residues on it
    - top residues: A54 L47 P56 L49 G50 V55 R51 A79
    - window @39: `KVITLPTVLTLGRVAAVPILVATFYVDCWWG`
    - CDP-diacylglycerol--glycerol-3-phosphate 3-phosphatidyltransferase 2 (EC 2.7.8.5) (Phosphatidylglycerophosphate synthase 2) (PGP synthase 2)
  - **Q2KJ53** max 8.636 (±1.400 across draws) at E95 — carries concept: **no**, 0/8 top residues on it
    - top residues: E95 D106 S90 S97 K100 G99 G104 L123
    - window @80: `GGEEVRRVRESNVLHEKSKGKTREGADDKMT`
    - Golgi-resident adenosine 3',5'-bisphosphate 3'-phosphatase (Golgi-resident PAP phosphatase) (gPAPP) (EC 3.1.3.7) (3'(2'), 5'-bisphosphate nucleotidase 2) (Inositol monophosphatase domain-containing protein 1) (Myo-inositol monophosphatase A3) (Phosphoadenosine phosphate 3'-nucleotidase)

## Domain_UPAR/Ly6

- probe test AUC **0.931** (val 0.940), u=0.5
- unit 50489 = block 9, neuron 4409; corpus tails -0.43 / -0.05 / +6.62 (p0.1 / median / p99.9)
- orientation +1; 0.2% of proteins carry the concept

  - **Q9FKT1** max 12.765 (±0.175 across draws) at L93 — carries concept: **no**, 0/8 top residues on it
    - top residues: L93 L90 D81 A83 D92 N91 F82 D88
    - window @78: `AFKDFACPYTDQLNDLSSDCATTMFSYINLY`
    - GPI-anchored protein LLG1 (LORELEI-like-GPI-anchored protein 1)
  - **Q8VYI9** max 12.054 (±1.015 across draws) at A80 — carries concept: **no**, 0/8 top residues on it
    - top residues: A80 L78 L74 D81 T76 V77 K90 S92
    - window @65: `KPEGTCCSGLKTVLKADSQCLCEAFKSSASL`
    - Non-specific lipid transfer protein GPI-anchored 31 (AtLTPG-31) (Protein LTP-GPI-ANCHORED 31) (Xylogen protein 1) (AtXYP1)
  - **O60895** max 10.808 (±1.135 across draws) at T95 — carries concept: **no**, 0/8 top residues on it
    - top residues: T95 S90 R91 I89 Y93 P92 E80 F103
    - window @80: `EKDWCDWAMISRPYSTLRDCLEHFAELFDLG`
    - Receptor activity-modifying protein 2 (Calcitonin-receptor-like receptor activity-modifying protein 2) (CRLR activity-modifying protein 2)

## Domain_N-acetyltransferase

- probe test AUC **0.930** (val 0.926), u=0.5
- unit 62183 = block 12, neuron 743; corpus tails -2.54 / +0.05 / +0.48 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O43852 carries=no, Q91ZP9 carries=no, Q6PCU2 carries=no)

  - **Q6IB77** max 19.234 (±0.230 across draws) at A231 — carries concept: **no**, 0/8 top residues on it
    - top residues: A231 M230 R229 S263 M228 G232 Y262 T233
    - window @216: `PVCWDLMDQTGEMRMAGTLPEYRLHGLVTYV`
    - Glycine N-acyltransferase (EC 2.3.1.13) (Acyl-CoA:glycine N-acyltransferase) (AAc) (Aralkyl acyl-CoA N-acyltransferase) (Aralkyl acyl-CoA:amino acid N-acyltransferase) (Benzoyl-coenzyme A:glycine N-acyltransferase) (Glycine N-benzoyltransferase) (EC 2.3.1.71) (HRP-1(CLP))
  - **Q9QY36** max 18.186 (±0.606 across draws) at S74 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S74* T73* L109* L75* I72* A76* V56* L57*
    - window @59: `KMEEDPDDVPHGHITSLAVKRSHRRLGLAQK`
    - N-alpha-acetyltransferase 10 (EC 2.3.1.255) (N-terminal acetyltransferase complex ARD1 subunit homolog A) (NatA catalytic subunit Naa10)
  - **Q17QK9** max 17.937 (±0.271 across draws) at S100 — carries concept: **yes**, 8/8 top residues on it
    - top residues: S100* L99* L137* L101* I98* G102* I135* Y136*
    - window @85: `LASSFSVDTQVAYILSLGVVKEFRKHGIGSL`
    - N-alpha-acetyltransferase 60 (EC 2.3.1.259) (Histone acetyltransferase type B protein 4) (HAT4) (EC 2.3.1.48) (N-acetyltransferase 15) (N-alpha-acetyltransferase F) (NatF)

## Lipidation

- probe test AUC **0.917** (val 0.935), u=0.9
- unit 47765 = block 9, neuron 1685; corpus tails -1.27 / +0.09 / +1.09 (p0.1 / median / p99.9)
- orientation -1; 6.5% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9Y619 carries=no, Q9WVB0 carries=no, Q922G0 carries=no)

  - **Q9CQD1** max 2.674 (±0.038 across draws) at C213 — carries concept: **yes**, 2/8 top residues on it
    - top residues: C213* C212* S214 N215 Q211 D75 S210 M1
    - window @198: `GVDLTEPAQPARSQCCSN`
    - Ras-related protein Rab-5A (EC 3.6.5.2)
  - **Q0IIG7** max 2.602 (±0.056 across draws) at C213 — carries concept: **yes**, 2/8 top residues on it
    - top residues: C213* C212* S214 N215 Q211 D75 S210 F159
    - window @198: `GVDLTEPTQPTRSQCCSN`
    - Ras-related protein Rab-5A (EC 3.6.5.2)
  - **P34142** max 2.591 (±0.024 across draws) at C210 — carries concept: **yes**, 2/8 top residues on it
    - top residues: C210* C209* N212 S211 G208 D62 T2 P207
    - window @195: `PIVPDSDSGNKQPGCCSN`
    - Ras-related protein Rab-21 (Ras-related protein RabB)

## Zinc finger_any

- probe test AUC **0.916** (val 0.920), u=0.5
- unit 22536 = block 4, neuron 2056; corpus tails -1.82 / -0.19 / +0.07 (p0.1 / median / p99.9)
- orientation -1; 1.9% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P59895 carries=no, Q8IZV5 carries=no, P09467 carries=no)

  - **P15473** max 2.706 (±0.342 across draws) at N240 — carries concept: **no**, 0/8 top residues on it
    - top residues: N240 Q251 C241 I238 C252 K248 P239 S255
    - window @225: `LKFLNVLSPRGVHIPNCDKKGFYKKKQCRPS`
    - Insulin-like growth factor-binding protein 3 (IBP-3) (IGF-binding protein 3) (IGFBP-3)
  - **Q66HS7** max 2.484 (±0.289 across draws) at V303 — carries concept: **no**, 0/8 top residues on it
    - top residues: V303 C318 L325 R311 A302 Q327 K305 C321
    - window @288: `RMPLCDKCGSGIVGAVVKARDKYRHPECFVC`
    - PDZ and LIM domain protein 3 (Actinin-associated LIM protein) (Alpha-actinin-2-associated LIM protein) (SK-2)
  - **Q96C55** max 2.473 (±0.107 across draws) at H164 — carries concept: **yes**, 7/8 top residues on it
    - top residues: H164* L139 H136* R159* H192* I163* R171* H142*
    - window @149: `KTFKRSSHLRRHCNIHAGLRPFRCPLCPRRF`
    - Zinc finger protein 524

## Zinc finger_C4-type

- probe test AUC **0.914** (val 0.921), u=0.5
- unit 107402 = block 20, neuron 5002; corpus tails -1.24 / +0.01 / +3.90 (p0.1 / median / p99.9)
- orientation +1; 0.3% of proteins carry the concept

  - **Q96DX7** max 13.611 (±0.909 across draws) at R34 — carries concept: **no**, 0/8 top residues on it
    - top residues: R34 Q191 G37 E35 R194 V32 C33 V199
    - window @19: `DECEPDEAPGAEEVCRECGFCYCRRHAEAHR`
    - Tripartite motif-containing protein 44 (Protein DIPB)
  - **Q06651** max 12.209 (±0.403 across draws) at R40 — carries concept: **no**, 0/8 top residues on it
    - top residues: R40 G43 C41 H38 C39 L241 H37 P155
    - window @25: `QCKTNFSFLVRRHHCRCCGRIFCSSCTENFV`
    - E3 ubiquitin-protein ligase PIB1 (EC 2.3.2.27) (Phosphatidylinositol 3-phosphate-binding protein 1) (RING-type E3 ubiquitin transferase PIB1)
  - **Q91YL2** max 10.786 (±1.522 across draws) at P30 — carries concept: **yes**, 6/8 top residues on it
    - top residues: P30* H14* E33 R31* I28* Y27* P269 S17*
    - window @15: `CCSVEIVPRLPDYICPRCESGFIEELPEETR`
    - E3 ubiquitin-protein ligase RNF126 (EC 2.3.2.27) (RING finger protein 126)

## Domain_IGFBP N-terminal

- probe test AUC **0.911** (val 0.919), u=0.9
- unit 99971 = block 19, neuron 2691; corpus tails -1.27 / +0.02 / +2.40 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **P20933** max 5.253 (±0.051 across draws) at T95 — carries concept: **no**, 0/8 top residues on it
    - top residues: T95 D98 D104 A101 T322 T324 I112 N332
    - window @80: `DELGETTLDAMIMDGTTMDVGAVGDLRRIKN`
    - N(4)-(beta-N-acetylglucosaminyl)-L-asparaginase (EC 3.5.1.26) (Aspartylglucosaminidase) (Glycosylasparaginase) (N4-(N-acetyl-beta-glucosaminyl)-L-asparagine amidase) [Cleaved into: Glycosylasparaginase alpha chain; Glycosylasparaginase beta chain]
  - **P69783** max 4.537 (±0.084 across draws) at G50 — carries concept: **no**, 0/8 top residues on it
    - top residues: G50 K54 A52 P55 I53 G48 V47 I51
    - window @35: `EDVPDVVFAEKIVGDGIAIKPTGNKMVAPVD`
    - PTS system glucose-specific EIIA component (EIIA-Glc) (EIII-Glc) (Glucose-specific phosphotransferase enzyme IIA component)
  - **P75820** max 4.264 (±0.050 across draws) at L180 — carries concept: **no**, 0/8 top residues on it
    - top residues: L180 G178 G190 Q188 F181 P182 A193 A187
    - window @165: `AHADIAPQRKDDPGPLFPWQQLAQQGIGAWP`
    - N-acetylmuramoyl-L-alanine amidase AmiD (EC 3.5.1.28)

## Region_Leucine-zipper

- probe test AUC **0.904** (val 0.932), u=0.5
- unit 14962 = block 2, neuron 4722; corpus tails -6.91 / -0.05 / +0.12 (p0.1 / median / p99.9)
- orientation -1; 1.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P0AE18 carries=no, Q8LDU1 carries=no, Q96327 carries=no)

  - **F4IDI6** max 14.786 (±1.284 across draws) at V218 — carries concept: **no**, 0/8 top residues on it
    - top residues: V218 N211 R204 A239 L197 L246 R243 L250
    - window @203: `ERERIGKVNHALEERVKSLSIENQIWRDLAQ`
    - Probable BOI-related E3 ubiquitin-protein ligase 2 (EC 2.3.2.27) (RING-type E3 ubiquitin transferase BRG2)
  - **Q3UZ45** max 14.518 (±0.677 across draws) at N217 — carries concept: **no**, 0/8 top residues on it
    - top residues: N217 I210 A224 L203 Q207 N196 K221 A231
    - window @202: `TLTQKQEEIASLRERNVQLKELASRTRHLAS`
    - Multicilin (Multiciliate differentiation and DNA synthesis-associated cell cycle protein) (McIdas protein) (Protein Idas)
  - **O14318** max 14.135 (±1.432 across draws) at L97 — carries concept: **no**, 0/8 top residues on it
    - top residues: L97 L104 L100 I83 Q101 N90 E76 Q87
    - window @82: `TIGKLQKENNELLEQLEMLQAQLKNSTLDSP`
    - CCAAT-binding factor complex subunit php4

## Domain_Tyrosine-protein phosphatase

- probe test AUC **0.904** (val 0.914), u=0.5
- unit 83950 = block 16, neuron 2030; corpus tails -1.05 / +0.00 / +1.33 (p0.1 / median / p99.9)
- orientation +1; 0.6% of proteins carry the concept

  - **Q3TBV4** max 2.787 (±0.068 across draws) at D219 — carries concept: **no**, 0/8 top residues on it
    - top residues: D219 L212 V221 Y111 T214 V104 A204 Y220
    - window @204: `AFYFCFISLSTIGLGDYVPGEAPGQPYRALY`
    - Potassium channel subfamily K member 6
  - **A0A0H3LM39** max 2.529 (±0.212 across draws) at V272 — carries concept: **no**, 0/8 top residues on it
    - top residues: V272 G267 A268 S261 L264 G263 A265 L217
    - window @257: `AYPISMGLAAGAMIFVVSHEVIPETHRNGHE`
    - Zinc transporter ZIPB (BbZIP)
  - **Q9Y257** max 2.515 (±0.089 across draws) at D219 — carries concept: **no**, 0/8 top residues on it
    - top residues: D219 V221 L212 Y111 T214 F209 I104 L217
    - window @204: `AFYFCFISLSTIGLGDYVPGEAPGQPYRALY`
    - Potassium channel subfamily K member 6 (Inward rectifying potassium channel protein TWIK-2) (TWIK-originated similarity sequence)

## Region_Alpha-2

- probe test AUC **0.902** (val 0.925), u=0.5
- unit 76590 = block 14, neuron 4910; corpus tails -9.32 / -0.47 / +5.20 (p0.1 / median / p99.9)
- orientation -1; 0.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9LV09 carries=no, Q62193 carries=no, O14645 carries=no)

  - **Q5KTC7** max 13.014 (±0.895 across draws) at L330 — carries concept: **no**, 0/8 top residues on it
    - top residues: L330 V329 L321 L326 F327 F333 I341 L313
    - window @315: `ATGQAHLSLETLFQVLSVFPVYNNYTIYTTV`
    - N-acylethanolamine-hydrolyzing acid amidase (EC 3.5.1.60) (Acylsphingosine deacylase NAAA) (EC 3.5.1.23) (N-acylsphingosine amidohydrolase-like) (ASAH-like protein) [Cleaved into: N-acylethanolamine-hydrolyzing acid amidase subunit alpha; N-acylethanolamine-hydrolyzing acid amidase subunit beta]
  - **Q08686** max 12.791 (±0.350 across draws) at Y165 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y165 K160 Q170 E193 F169 V163 D164 E167
    - window @150: `HYESSESFQDKEIVDYEEMFQLVKSGELAKK`
    - Sulfurtransferase TUM1 (EC 2.8.1.2) (Thiouridine modification protein 1) (tRNA-thiouridine modification protein 1)
  - **P97532** max 12.677 (±0.564 across draws) at S161 — carries concept: **no**, 0/8 top residues on it
    - top residues: S161 E167 K164 D168 Q157 H166 L170 N172
    - window @146: `KSPSEPAEFCAQLDPSFIKTHEDILENLDAR`
    - 3-mercaptopyruvate sulfurtransferase (MST) (EC 2.8.1.2)

## Domain_Thioredoxin

- probe test AUC **0.901** (val 0.945), u=0.5
- unit 118080 = block 23, neuron 320; corpus tails -2.81 / +0.04 / +0.72 (p0.1 / median / p99.9)
- orientation -1; 0.6% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q8HWB0 carries=no, P01901 carries=no, P11610 carries=no)

  - **Q6VAK4** max 7.169 (±0.252 across draws) at V79 — carries concept: **no**, 0/8 top residues on it
    - top residues: V79 Q81 D76 K83 H80 A77 G84 K74
    - window @64: `LLEQPVVNFDKVDAYVHQLKGSSASVGAQKV`
    - Histidine-containing phosphotransfer protein 2 (OsAHP2) (OsHP1) (OsHpt3)
  - **P10599** max 6.275 (±0.110 across draws) at F89 — carries concept: **yes**, 8/8 top residues on it
    - top residues: F89* E88* V86* G87* S90* G91* N93* K81*
    - window @74: `MPTFQFFKKGQKVGEFSGANKEKLEATINEL`
    - Thioredoxin (Trx) (ATL-derived factor) (ADF) (Surface-associated sulphydryl protein) (SASP) (allergen Hom s Trx)
  - **Q42403** max 5.154 (±0.126 across draws) at V96 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V96* T95* K93* E94* I92* V97* A99* G98*
    - window @81: `MPTFIFMKEGEIKETVVGAAKEEIIANLEKH`
    - Thioredoxin H3 (AtTrxh3) (Thioredoxin 3) (AtTRX3)

## Zinc finger_C2H2-type 1

- probe test AUC **0.898** (val 0.899), u=0.5
- unit 91241 = block 17, neuron 4201; corpus tails -1.48 / +0.00 / +1.43 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **Q99612** max 4.625 (±0.285 across draws) at S215 — carries concept: **yes**, 4/8 top residues on it
    - top residues: S215* S214* H216* D245 S244 K213* E246 D273
    - window @200: `HRCHFNGCRKVYTKSSHLKAHQRTHTGEKPY`
    - Krueppel-like factor 6 (B-cell-derived protein 1) (Core promoter element-binding protein) (GC-rich sites-binding factor GBF) (Proto-oncogene BCD1) (Suppressor of tumorigenicity 12 protein) (Transcription factor Zf9)
  - **O65517** max 4.312 (±0.198 across draws) at C105 — carries concept: **no**, 0/8 top residues on it
    - top residues: C105 D104 K103 T106 H107 M108 A101 S122
    - window @90: `ITISCRDCGNQAKKDCTHMRCRTCCKSRGFD`
    - Protein SHI RELATED SEQUENCE 2 (Protein STYLISH 2)
  - **Q96C55** max 4.227 (±0.205 across draws) at S127 — carries concept: **yes**, 4/8 top residues on it
    - top residues: S127* S155 S154 L126* D128* P173 G183 E130*
    - window @112: `APHFCPVCLRAFPYLSDLERHSISHSELKPH`
    - Zinc finger protein 524

## Domain_EGF-like

- probe test AUC **0.894** (val 0.945), u=0.9
- unit 118759 = block 23, neuron 999; corpus tails -2.53 / -0.03 / +1.98 (p0.1 / median / p99.9)
- orientation -1; 0.1% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q03250 carries=no, O35698 carries=no, P50117 carries=no)

  - **P0AET8** max 5.853 (±0.080 across draws) at S237 — carries concept: **no**, 0/8 top residues on it
    - top residues: S237 I215 L218 W238 A236 V239 R217 P214
    - window @222: `QDIANAALFLCSPAASWVSGQILTVSGGGVQ`
    - 7alpha-hydroxysteroid dehydrogenase (7alpha-HSDH) (EC 1.1.1.159) (NAD-dependent 7alpha-hydroxysteroid dehydrogenase)
  - **P19337** max 5.645 (±0.136 across draws) at S234 — carries concept: **no**, 0/8 top residues on it
    - top residues: S234 M215 M212 I236 A233 L216 L232 G235
    - window @219: `EEIANVYLFLASDLASGITATTVSVDGAYRP`
    - 3alpha-hydroxy bile acid-CoA-ester 3-dehydrogenase 2 (EC 1.1.1.395) (3alpha-hydroxysteroid dehydrogenase 2) (3alpha-HSDH 2) (Bile acid-inducible protein BaiA2)
  - **P50171** max 5.479 (±0.024 across draws) at M225 — carries concept: **no**, 0/8 top residues on it
    - top residues: M225 L222 G244 S243 Y245 S240 P221 I246
    - window @210: `EKVKDKVTAMIPLGHMGDPEDVADVVAFLAS`
    - (3R)-3-hydroxyacyl-CoA dehydrogenase (EC 1.1.1.n12) (17-beta-hydroxysteroid dehydrogenase 8) (17-beta-HSD 8) (3-ketoacyl-[acyl-carrier-protein] reductase alpha subunit) (KAR alpha subunit) (3-oxoacyl-[acyl-carrier-protein] reductase) (Estradiol 17-beta-dehydrogenase 8) (EC 1.1.1.62) (Protein Ke6) (Ke-6) (Testosterone 17-beta-dehydrogenase 8) (EC 1.1.1.239)

## Domain_Nudix hydrolase

- probe test AUC **0.890** (val 0.941), u=0.5
- unit 105791 = block 20, neuron 3391; corpus tails -0.68 / +0.01 / +6.27 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **P32664** max 30.913 (±0.833 across draws) at M201 — carries concept: **yes**, 8/8 top residues on it
    - top residues: M201* A203* T202* L200* F204* A206* M205* S199*
    - window @186: `LRYVTSQPWPFPQSLMTAFMAEYDSGDIVID`
    - NAD-capped RNA hydrolase NudC (DeNADding enzyme NudC) (EC 3.6.1.-) (NADH pyrophosphatase) (EC 3.6.1.22)
  - **P53370** max 28.687 (±0.429 across draws) at I225 — carries concept: **yes**, 8/8 top residues on it
    - top residues: I225* Y224* G219* D222* I226* P215* R228* K220*
    - window @210: `QQHTNPGAFGKSDMYIICRLKPYSFTINFCQ`
    - Nudix hydrolase 6 (Antisense basic fibroblast growth factor) (FAD diphosphatase NUDT6) (EC 3.6.1.18) (NADH pyrophosphatase NUDT6) (EC 3.6.1.22) (Nucleoside diphosphate-linked moiety X motif 6) (Nudix motif 6) (Protein GFG)
  - **Q96G61** max 28.638 (±0.455 across draws) at Y96 — carries concept: **yes**, 8/8 top residues on it
    - top residues: Y96* V97* R92* V95* L98* Y94* T99* R89*
    - window @81: `GVFEQNQDRKHRTYVYVLTVTELLEDWEDSV`
    - Diphosphoinositol polyphosphate phosphohydrolase 3-beta (DIPP-3-beta) (DIPP3-beta) (hDIPP3beta) (EC 3.6.1.52) (Diadenosine 5',5'''-P1,P6-hexaphosphate hydrolase 3-beta) (Diadenosine hexaphosphate hydrolase (AMP-forming)) (EC 3.6.1.60) (Nucleoside diphosphate-linked moiety X motif 11) (Nudix motif 11) (hAps1)

## Zinc finger_C2H2-type 3

- probe test AUC **0.878** (val 0.899), u=0.5
- unit 81711 = block 15, neuron 4911; corpus tails -1.99 / -0.01 / +2.30 (p0.1 / median / p99.9)
- orientation -1; 0.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q39208 carries=no, P13011 carries=no, P07308 carries=no)

  - **Q15102** max 4.498 (±0.183 across draws) at C205 — carries concept: **no**, 0/8 top residues on it
    - top residues: C205 V204 P203 H195 T202 D192 G200 A207
    - window @190: `MYDYLHLSRLGYTPVCRALHSLLLRLLAQDQ`
    - Platelet-activating factor acetylhydrolase IB subunit alpha1 (EC 3.1.1.47) (PAF acetylhydrolase 29 kDa subunit) (PAF-AH 29 kDa subunit) (PAF-AH subunit gamma) (PAFAH subunit gamma)
  - **O35263** max 4.244 (±0.348 across draws) at C206 — carries concept: **no**, 0/8 top residues on it
    - top residues: C206 P204 V205 T203 H196 L209 G201 A208
    - window @191: `MYDYLHLSRLGYTPVCRALHSLLLRLLAQDQ`
    - Platelet-activating factor acetylhydrolase IB subunit alpha1 (EC 3.1.1.47) (PAF acetylhydrolase 29 kDa subunit) (PAF-AH 29 kDa subunit) (PAF-AH subunit gamma) (PAFAH subunit gamma) (Platelet-activating factor acetylhydrolase alpha 1 subunit) (PAF-AH alpha 1)
  - **Q29460** max 4.178 (±0.521 across draws) at C205 — carries concept: **no**, 0/8 top residues on it
    - top residues: C205 V204 P203 H195 L208 A207 Y191 G200
    - window @190: `MYDYLHLSRLGYTPVCRALHSLLLRLLTQDQ`
    - Platelet-activating factor acetylhydrolase IB subunit alpha1 (EC 3.1.1.47) (PAF acetylhydrolase 29 kDa subunit) (PAF-AH 29 kDa subunit) (PAF-AH subunit gamma) (PAFAH subunit gamma)

## Domain_EF-hand 4

- probe test AUC **0.877** (val 0.844), u=0.5
- unit 67723 = block 13, neuron 1163; corpus tails -1.97 / -0.09 / +1.04 (p0.1 / median / p99.9)
- orientation -1; 0.5% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O70249 carries=no, P43639 carries=no, P32664 carries=no)

  - **P07026** max 3.737 (±0.319 across draws) at L44 — carries concept: **no**, 0/8 top residues on it
    - top residues: L44 V46 P49 H48 C45 Y42 S43 Y41
    - window @29: `EIELQAQQLEYDYYSLCVRHPVPFTRPKVAF`
    - Regulatory protein SdiA (Quorum-sensing transcriptional activator)
  - **Q96H20** max 3.420 (±0.188 across draws) at T45 — carries concept: **no**, 0/8 top residues on it
    - top residues: T45 D41 K44 R65 K60 F43 N61 F64
    - window @30: `EDQLAQMSKQLDMFKTNLEEFASKHKQEIRK`
    - Vacuolar-sorting protein SNF8 (ELL-associated protein of 30 kDa) (ESCRT-II complex subunit VPS22) (hVps22)
  - **Q12483** max 3.189 (±0.546 across draws) at V44 — carries concept: **no**, 0/8 top residues on it
    - top residues: V44 R61 S57 A56 A47 Q55 S52 H50
    - window @29: `SVELRDQLMVFQERLVEFAKKHNSELQASPE`
    - Vacuolar-sorting protein SNF8 (ESCRT-II complex subunit VPS22) (Vacuolar protein-sorting-associated protein 22)

## Domain_RRM 2

- probe test AUC **0.861** (val 0.860), u=0.5
- unit 78451 = block 15, neuron 1651; corpus tails -1.23 / -0.01 / +0.76 (p0.1 / median / p99.9)
- orientation -1; 0.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P39019 carries=no, P13804 carries=no, Q8VEA4 carries=no)

  - **Q6IN33** max 2.610 (±0.295 across draws) at A15 — carries concept: **no**, 0/8 top residues on it
    - top residues: A15 V17 I14 A18 F45 C16 S94 T44
    - window @1: `MHFRDFNYNFSSLIACVANGDVFSESETRA`
    - Calcipressin-1 (Down syndrome critical region protein 1 homolog) (Myocyte-enriched calcineurin-interacting protein 1) (MCIP1) (Regulator of calcineurin 1)
  - **Q7Z7H5** max 2.209 (±0.416 across draws) at S190 — carries concept: **no**, 0/8 top residues on it
    - top residues: S190 L196 V195 R185 T187 L186 S188 T191
    - window @175: `DYQRYREERFRLTSESTNQRVLWWSIAQTVI`
    - Transmembrane emp24 domain-containing protein 4 (Endoplasmic reticulum stress-response protein 25) (ERS25) (GMP25iso) (Putative NF-kappa-B-activating protein 156) (p24 family protein alpha-3) (p24alpha3)
  - **O14908** max 2.087 (±0.363 across draws) at T146 — carries concept: **no**, 0/8 top residues on it
    - top residues: T146 I147 R196 D149 G144 R190 L198 L197
    - window @131: `RKEVEVFKSEDALGLTITDNGAGYAFIKRIK`
    - PDZ domain-containing protein GIPC1 (GAIP C-terminus-interacting protein) (RGS-GAIP-interacting protein) (RGS19-interacting protein 1) (Synectin) (Tax interaction protein 2) (TIP-2)

## Domain_EF-hand 1

- probe test AUC **0.857** (val 0.873), u=0.5
- unit 98935 = block 19, neuron 1655; corpus tails -0.90 / +0.02 / +4.53 (p0.1 / median / p99.9)
- orientation +1; 1.2% of proteins carry the concept

  - **Q91ZF2** max 7.322 (±0.274 across draws) at W58 — carries concept: **no**, 0/8 top residues on it
    - top residues: W58 N55 F80 V51 W52 R48 Q47 H62
    - window @43: `EEEKQRRAVWEGNVKWIKQHIMENGLWMNNF`
    - Cathepsin 7 (EC 3.4.22.-) (Cathepsin 1)
  - **P48756** max 7.059 (±0.273 across draws) at F65 — carries concept: **no**, 0/8 top residues on it
    - top residues: F65 I60 R73 Q62 L69 R86 K75 K76
    - window @50: `ISDYSIAMDKIRQQDFVNWLLAQRGKKSDWK`
    - Gastric inhibitory polypeptide (GIP) (Glucose-dependent insulinotropic polypeptide)
  - **Q9LM66** max 6.972 (±0.494 across draws) at N78 — carries concept: **no**, 0/8 top residues on it
    - top residues: N78 F99 F75 V74 T64 R71 F69 N57
    - window @63: `ETVEEKFLRFEVFKDNLKHIDETNKKGKSYW`
    - Cysteine protease XCP2 (EC 3.4.22.-) (Xylem cysteine peptidase 2) (AtXCP2)

## Region_Disordered

- probe test AUC **0.856** (val 0.854), u=0.9
- unit 74158 = block 14, neuron 2478; corpus tails -1.34 / -0.09 / +0.19 (p0.1 / median / p99.9)
- orientation -1; 38.9% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O81902 carries=no, P38123 carries=no, P53829 carries=yes)

  - **O35698** max 1.657 (±0.006 across draws) at S264 — carries concept: **yes**, 7/8 top residues on it
    - top residues: S264 S225* S295* S323* S216* S310* S200* S297*
    - window @249: `AGYLGGRDRDFSEYLSGNSYRDTYRSYGRFH`
    - RNA-binding motif protein, Y chromosome (RNA-binding motif protein 1) (RNA-binding motif protein, Y chromosome, family 1 member A1) (Y chromosome RNA recognition motif 1)
  - **P45978** max 1.562 (±0.008 across draws) at T117 — carries concept: **yes**, 7/8 top residues on it
    - top residues: T117* A325* S332* S149* S126* Q102* A130 S105*
    - window @102: `QAQSPPQAQAQAHVQTNPQVPKPESNVPAAV`
    - Protein SCD6 (Suppressor of clathrin deficiency protein 6)
  - **P40073** max 1.542 (±0.008 across draws) at T275 — carries concept: **yes**, 4/8 top residues on it
    - top residues: T275* T284 S278 T272* Q264* Q210 T282 T267*
    - window @260: `NSNNQTNTNIGNTFDTDFSNGNTETTMGDTL`
    - High osmolarity signaling protein SHO1 (Osmosensor SHO1) (Suppressor of SUA8-1 mutation) (Synthetic high osmolarity-sensitive protein 1)

## Zinc finger_C2H2-type 2

- probe test AUC **0.855** (val 0.865), u=0.5
- unit 122521 = block 23, neuron 4761; corpus tails -0.66 / +0.01 / +3.49 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **Q91ZP9** max 6.428 (±0.127 across draws) at E340 — carries concept: **no**, 0/8 top residues on it
    - top residues: E340 Y339 I338 Q293 G81 N115 V337 A326
    - window @325: `VAAVRMADGLTFVIYEFWETEEEWKRHLQSP`
    - N-terminal EF-hand calcium-binding protein 2 (EF-hand calcium-binding protein 2) (Neuronal calcium-binding protein 2)
  - **B2RYG6** max 6.225 (±0.158 across draws) at C91 — carries concept: **no**, 0/8 top residues on it
    - top residues: C91 S118 K120 T131 A119 E123 H265 N90
    - window @76: `HKKYSYIRKTRPDGNCFYRAFGFSHLEALLD`
    - Ubiquitin thioesterase OTUB1 (EC 3.4.19.12) (Deubiquitinating enzyme OTUB1) (OTU domain-containing ubiquitin aldehyde-binding protein 1) (Otubain-1) (Ubiquitin-specific-processing protease OTUB1)
  - **P97694** max 6.166 (±0.734 across draws) at I193 — carries concept: **no**, 0/8 top residues on it
    - top residues: I193 I194 N140 F136 G220 F168 M217 R153
    - window @178: `GVFQSTDTCYVLSFAIIMLNTSLHNPNVKDK`
    - Cytohesin-1 (PH, SEC7 and coiled-coil domain-containing protein 1) (SEC7 homolog A) (rSec7-1)

## Zinc finger_C2H2-type 4

- probe test AUC **0.844** (val 0.855), u=0.5
- unit 81711 = block 15, neuron 4911; corpus tails -1.99 / -0.01 / +2.30 (p0.1 / median / p99.9)
- orientation -1; 0.3% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q39208 carries=no, P13011 carries=no, P07308 carries=no)

  - **Q15102** max 4.498 (±0.183 across draws) at C205 — carries concept: **no**, 0/8 top residues on it
    - top residues: C205 V204 P203 H195 T202 D192 G200 A207
    - window @190: `MYDYLHLSRLGYTPVCRALHSLLLRLLAQDQ`
    - Platelet-activating factor acetylhydrolase IB subunit alpha1 (EC 3.1.1.47) (PAF acetylhydrolase 29 kDa subunit) (PAF-AH 29 kDa subunit) (PAF-AH subunit gamma) (PAFAH subunit gamma)
  - **O35263** max 4.244 (±0.348 across draws) at C206 — carries concept: **no**, 0/8 top residues on it
    - top residues: C206 P204 V205 T203 H196 L209 G201 A208
    - window @191: `MYDYLHLSRLGYTPVCRALHSLLLRLLAQDQ`
    - Platelet-activating factor acetylhydrolase IB subunit alpha1 (EC 3.1.1.47) (PAF acetylhydrolase 29 kDa subunit) (PAF-AH 29 kDa subunit) (PAF-AH subunit gamma) (PAFAH subunit gamma) (Platelet-activating factor acetylhydrolase alpha 1 subunit) (PAF-AH alpha 1)
  - **Q29460** max 4.178 (±0.521 across draws) at C205 — carries concept: **no**, 0/8 top residues on it
    - top residues: C205 V204 P203 H195 L208 A207 Y191 G200
    - window @190: `MYDYLHLSRLGYTPVCRALHSLLLRLLTQDQ`
    - Platelet-activating factor acetylhydrolase IB subunit alpha1 (EC 3.1.1.47) (PAF acetylhydrolase 29 kDa subunit) (PAF-AH 29 kDa subunit) (PAF-AH subunit gamma) (PAFAH subunit gamma)

## Coiled coil

- probe test AUC **0.843** (val 0.845), u=0.9
- unit 87296 = block 17, neuron 256; corpus tails -0.95 / -0.01 / +0.58 (p0.1 / median / p99.9)
- orientation -1; 5.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P70124 carries=no, P31211 carries=no, P48594 carries=no)

  - **P00739** max 1.413 (±0.024 across draws) at L317 — carries concept: **no**, 0/8 top residues on it
    - top residues: L317 S318 G315 L306 Y312 D305 E307 S286
    - window @302: `AVHDLEEDTWYAAGILSFDKSCAVAEYGVYV`
    - Haptoglobin-related protein
  - **Q9VB68** max 1.383 (±0.049 across draws) at V342 — carries concept: **no**, 0/8 top residues on it
    - top residues: V342 Y332 S343 G340 K335 E338 L329 G266
    - window @327: `QYLGEYAPKMVEFGIVSQGVVTCGQISLPGL`
    - Serine protease grass (EC 3.4.21.-) (Gram-positive specific serine protease)
  - **P38342** max 1.329 (±0.036 across draws) at S166 — carries concept: **no**, 0/8 top residues on it
    - top residues: S166 K158 V147 P173 S167 Y172 A170 T157
    - window @151: `IALAEQTKEHHLIIFSSATALYPFVGYSQYA`
    - 3-ketodihydrosphingosine reductase TSC10 (EC 1.1.1.102) (3-dehydrosphinganine reductase) (KDS reductase) (Temperature-sensitive CSG2 suppressor protein 10)

## Domain_LIM zinc-binding 1

- probe test AUC **0.832** (val 0.877), u=0.9
- unit 71893 = block 14, neuron 213; corpus tails -2.00 / +0.02 / +2.01 (p0.1 / median / p99.9)
- orientation -1; 0.4% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O96795 carries=no, Q9R0E0 carries=no, Q16739 carries=no)

  - **Q02793** max 3.600 (±0.221 across draws) at I200 — carries concept: **no**, 0/8 top residues on it
    - top residues: I200 C32 A309 G198 G34 S90 Y37 D35
    - window @185: `PSQFATSVDISERGLIATGFNNGTVQISELS`
    - Antiviral protein SKI8 (Superkiller protein 8)
  - **D3ZX63** max 3.576 (±0.120 across draws) at I133 — carries concept: **no**, 0/8 top residues on it
    - top residues: I133 V225 H91 G93 R92 S139 S41 S90
    - window @118: `VQAMFARGIAASVHFICVGTWSGRILVFDIP`
    - WD repeat domain 54
  - **Q06588** max 3.571 (±0.020 across draws) at H211 — carries concept: **no**, 0/8 top residues on it
    - top residues: H211 H177 L186 L185 S193 G194 D179 L195
    - window @196: `QLLKDGEWVDVPPVKHSIVVNLGDQLEVITN`
    - 1-aminocyclopropane-1-carboxylate oxidase 4 (ACC oxidase) (EC 1.14.17.4) (Ethylene-forming enzyme) (EFE)

## Domain_Ig-like C2-type

- probe test AUC **0.830** (val 0.869), u=0.5
- unit 89314 = block 17, neuron 2274; corpus tails -2.31 / +0.03 / +1.77 (p0.1 / median / p99.9)
- orientation -1; 0.5% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: P78346 carries=no, Q8LPL7 carries=no, Q8N2A8 carries=no)

  - **P97792** max 4.774 (±0.315 across draws) at V199 — carries concept: **no**, 0/8 top residues on it
    - top residues: V199 I197 S198 V196 K200 S204 S194 P195
    - window @184: `MPTPWLAEMTSPVISVKNASSEYSGTYSCTV`
    - Coxsackievirus and adenovirus receptor homolog (CAR) (mCAR)
  - **Q8N126** max 4.693 (±0.480 across draws) at F286 — carries concept: **no**, 0/8 top residues on it
    - top residues: F286 L284 I285 E181 A283 F196 Q180 N259
    - window @271: `GSVPPLKMTQESALIFPFLNKSDSGTYGCTA`
    - Cell adhesion molecule 3 (Brain immunoglobulin receptor) (Immunoglobulin superfamily member 4B) (IgSF4B) (Nectin-like protein 1) (NECL-1) (Synaptic cell adhesion molecule 3) (SynCAM3) (TSLC1-like protein 1) (TSLL1)
  - **P17790** max 4.662 (±0.075 across draws) at I292 — carries concept: **yes**, 1/8 top residues on it
    - top residues: I292 N280 I278 Y279 G277 L290 I198* R291
    - window @277: `GIYNISRTGNKTELRILKLNIEQDMGDYSCN`
    - Basigin (5A11 antigen) (Blood-brain barrier HT7 antigen) (Neurothelin)

## Domain_Ig-like C2-type 2

- probe test AUC **0.828** (val 0.806), u=0.9
- unit 61565 = block 12, neuron 125; corpus tails -0.77 / +0.01 / +4.19 (p0.1 / median / p99.9)
- orientation +1; 0.7% of proteins carry the concept

  - **P38212** max 11.078 (±0.136 across draws) at S5 — carries concept: **no**, 0/8 top residues on it
    - top residues: S5 E9 E13 N8 I11 M1 N12 I4
    - window @1: `MGLISYENEAINEVKKADNH`
    - Protein RCR1 (Resistance to Congo red protein 1)
  - **F8W4H9** max 10.114 (±0.318 across draws) at Q5 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q5 R3 L6 F4 S7 V12 S11 S9
    - window @1: `MPRFQLSNSTSVPNHNYEWS`
    - Melanocortin-2 receptor accessory protein 2A (zMRAP2a)
  - **Q3TZW0** max 8.755 (±0.228 across draws) at E94 — carries concept: **no**, 0/8 top residues on it
    - top residues: E94 A95 D98 S96 K53 L58 G72 F64
    - window @79: `ERSSSSSSSSSSRRGEASLDATPSPETTSLQ`
    - Endothelial cell-specific chemotaxis regulator (Apoptosis regulator through modulating IAP expression) (ARIA) (Endothelial cell-specific molecule 2)

## Active site_Proton acceptor

- probe test AUC **0.827** (val 0.839), u=0.9
- unit 122683 = block 23, neuron 4923; corpus tails -1.03 / +0.02 / +3.11 (p0.1 / median / p99.9)
- orientation +1; 6.4% of proteins carry the concept

  - **Q5T4F7** max 7.351 (±0.040 across draws) at C109 — carries concept: **no**, 0/8 top residues on it
    - top residues: C109 C128 T104 H101 M206 S110 L108 P57
    - window @94: `PLLAKRCHSDTQVFLCSLFAPVCLDRPIYPC`
    - Secreted frizzled-related protein 5 (sFRP-5) (Frizzled-related protein 1b) (FRP-1b) (Secreted apoptosis-related protein 3) (SARP-3)
  - **Q86SQ9** max 7.242 (±0.042 across draws) at D34 — carries concept: **no**, 0/8 top residues on it
    - top residues: D34 M33 G35 V73 N36 I32 F31 T74
    - window @19: `IIKAGPMPKHIAFIMDGNRRYAKKCQVERQE`
    - Dehydrodolichyl diphosphate synthase complex subunit DHDDS (EC 2.5.1.87) (Cis-isoprenyltransferase) (CIT) (Cis-IPTase) (Cis-prenyltransferase subunit hCIT) (Epididymis tissue protein Li 189m)
  - **Q7Z2E3** max 7.127 (±0.017 across draws) at L275 — carries concept: **no**, 0/8 top residues on it
    - top residues: L275 H274 H276 L101 H272 M270 L262 Y264
    - window @260: `FRLGYHAIPSMSHVHLHVISQDFDSPCLKNK`
    - Aprataxin (EC 3.6.1.71) (EC 3.6.1.72) (Forkhead-associated domain histidine triad-like protein) (FHA-HIT)

## Domain_EF-hand 3

- probe test AUC **0.822** (val 0.835), u=0.5
- unit 76590 = block 14, neuron 4910; corpus tails -9.32 / -0.47 / +5.20 (p0.1 / median / p99.9)
- orientation -1; 0.7% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9LV09 carries=no, Q62193 carries=no, O14645 carries=no)

  - **Q5KTC7** max 13.014 (±0.895 across draws) at L330 — carries concept: **no**, 0/8 top residues on it
    - top residues: L330 V329 L321 L326 F327 F333 I341 L313
    - window @315: `ATGQAHLSLETLFQVLSVFPVYNNYTIYTTV`
    - N-acylethanolamine-hydrolyzing acid amidase (EC 3.5.1.60) (Acylsphingosine deacylase NAAA) (EC 3.5.1.23) (N-acylsphingosine amidohydrolase-like) (ASAH-like protein) [Cleaved into: N-acylethanolamine-hydrolyzing acid amidase subunit alpha; N-acylethanolamine-hydrolyzing acid amidase subunit beta]
  - **Q08686** max 12.791 (±0.350 across draws) at Y165 — carries concept: **no**, 0/8 top residues on it
    - top residues: Y165 K160 Q170 E193 F169 V163 D164 E167
    - window @150: `HYESSESFQDKEIVDYEEMFQLVKSGELAKK`
    - Sulfurtransferase TUM1 (EC 2.8.1.2) (Thiouridine modification protein 1) (tRNA-thiouridine modification protein 1)
  - **P97532** max 12.677 (±0.564 across draws) at S161 — carries concept: **no**, 0/8 top residues on it
    - top residues: S161 E167 K164 D168 Q157 H166 L170 N172
    - window @146: `KSPSEPAEFCAQLDPSFIKTHEDILENLDAR`
    - 3-mercaptopyruvate sulfurtransferase (MST) (EC 2.8.1.2)

## Compositional bias_Low complexity

- probe test AUC **0.820** (val 0.833), u=0.9
- unit 78983 = block 15, neuron 2183; corpus tails -0.84 / -0.02 / +0.44 (p0.1 / median / p99.9)
- orientation -1; 10.6% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q6IPU0 carries=no, Q3SXB8 carries=no, Q6PHH3 carries=no)

  - **P28791** max 1.188 (±0.008 across draws) at T348 — carries concept: **no**, 0/8 top residues on it
    - top residues: T348 T346 T345 T352 T347 S350 S349 A351
    - window @333: `APSLVLNAPILATTTTSSATSVEPFASVSAV`
    - Protein transport protein SEC20
  - **P38956** max 1.173 (±0.000 across draws) at G24 — carries concept: **yes**, 0/8 top residues on it
    - top residues: G24 N32 N36 N40 N44 G22 N30 N34
    - window @9: `NTNTNTENENRNTGAGVDVNTNANANANATA`
    - Transcription regulatory protein SNF11 (SWI/SNF complex component SNF11)
  - **Q9BZM3** max 1.134 (±0.003 across draws) at G86 — carries concept: **yes**, 0/8 top residues on it
    - top residues: G86 G91 G81 G84 G82 G94 G79 G89
    - window @71: `SSRGSVGAGSGGAGAGVTGAGGSGVAGAAGA`
    - GS homeobox 2 (Genetic-screened homeobox 2) (Homeobox protein GSH-2)

## Domain_Ig-like C2-type 1

- probe test AUC **0.813** (val 0.811), u=0.5
- unit 69088 = block 13, neuron 2528; corpus tails -3.96 / -0.23 / +6.01 (p0.1 / median / p99.9)
- orientation +1; 0.7% of proteins carry the concept

  - **Q9Z1N4** max 8.872 (±0.626 across draws) at K40 — carries concept: **no**, 0/8 top residues on it
    - top residues: K40 Q47 M56 G33 S42 A31 C28 R64
    - window @25: `IVRCVIAEGDLGIVQKTSATDLQTKADRMVQ`
    - 3'(2'),5'-bisphosphate nucleotidase 1 (EC 3.1.3.7) (3'-phosphoadenosine 5'-phosphate phosphatase) (PAP phosphatase) (Bisphosphate 3'-nucleotidase 1) (BPntase 1) (Inositol-polyphosphate 1-phosphatase) (EC 3.1.3.57) (RnPIP) (scHAL2 analogous 3)
  - **Q9M2W3** max 8.724 (±0.091 across draws) at A54 — carries concept: **no**, 0/8 top residues on it
    - top residues: A54 L47 P56 L49 G50 V55 R51 A79
    - window @39: `KVITLPTVLTLGRVAAVPILVATFYVDCWWG`
    - CDP-diacylglycerol--glycerol-3-phosphate 3-phosphatidyltransferase 2 (EC 2.7.8.5) (Phosphatidylglycerophosphate synthase 2) (PGP synthase 2)
  - **Q2KJ53** max 8.636 (±1.400 across draws) at E95 — carries concept: **no**, 0/8 top residues on it
    - top residues: E95 D106 S90 S97 K100 G99 G104 L123
    - window @80: `GGEEVRRVRESNVLHEKSKGKTREGADDKMT`
    - Golgi-resident adenosine 3',5'-bisphosphate 3'-phosphatase (Golgi-resident PAP phosphatase) (gPAPP) (EC 3.1.3.7) (3'(2'), 5'-bisphosphate nucleotidase 2) (Inositol monophosphatase domain-containing protein 1) (Myo-inositol monophosphatase A3) (Phosphoadenosine phosphate 3'-nucleotidase)

## Compositional bias_Polar residues

- probe test AUC **0.806** (val 0.804), u=0.9
- unit 74158 = block 14, neuron 2478; corpus tails -1.34 / -0.09 / +0.19 (p0.1 / median / p99.9)
- orientation -1; 10.1% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O81902 carries=no, P38123 carries=no, P53829 carries=no)

  - **O35698** max 1.657 (±0.006 across draws) at S264 — carries concept: **yes**, 0/8 top residues on it
    - top residues: S264 S225 S295 S323 S216 S310 S200 S297
    - window @249: `AGYLGGRDRDFSEYLSGNSYRDTYRSYGRFH`
    - RNA-binding motif protein, Y chromosome (RNA-binding motif protein 1) (RNA-binding motif protein, Y chromosome, family 1 member A1) (Y chromosome RNA recognition motif 1)
  - **P45978** max 1.562 (±0.008 across draws) at T117 — carries concept: **yes**, 3/8 top residues on it
    - top residues: T117 A325* S332* S149* S126 Q102 A130 S105
    - window @102: `QAQSPPQAQAQAHVQTNPQVPKPESNVPAAV`
    - Protein SCD6 (Suppressor of clathrin deficiency protein 6)
  - **P40073** max 1.542 (±0.008 across draws) at T275 — carries concept: **no**, 0/8 top residues on it
    - top residues: T275 T284 S278 T272 Q264 Q210 T282 T267
    - window @260: `NSNNQTNTNIGNTFDTDFSNGNTETTMGDTL`
    - High osmolarity signaling protein SHO1 (Osmosensor SHO1) (Suppressor of SUA8-1 mutation) (Synthetic high osmolarity-sensitive protein 1)

## Domain_LIM zinc-binding 2

- probe test AUC **0.788** (val 0.857), u=0.9
- unit 98194 = block 19, neuron 914; corpus tails -0.66 / -0.00 / +1.36 (p0.1 / median / p99.9)
- orientation +1; 0.4% of proteins carry the concept

  - **P0AEM6** max 3.392 (±0.042 across draws) at G48 — carries concept: **no**, 0/8 top residues on it
    - top residues: G48 G51 N54 A47 I50 A37 S222 E40
    - window @33: `VRLPASVELDDLLQAGGIGLLNAVERYDALQ`
    - RNA polymerase sigma factor FliA (RNA polymerase sigma factor for flagellar operon) (Sigma F) (Sigma-27) (Sigma-28)
  - **Q66H21** max 3.240 (±0.045 across draws) at D114 — carries concept: **no**, 0/8 top residues on it
    - top residues: D114 D111 D132 Y107 Q108 L110 A112 S109
    - window @99: `LCALGLFIYQSLDAIDGKQARRTNSCSPLGE`
    - Cholinephosphotransferase 1 (EC 2.7.8.2) (Diacylglycerol cholinephosphotransferase 1)
  - **Q9DCZ9** max 3.022 (±0.013 across draws) at E84 — carries concept: **no**, 0/8 top residues on it
    - top residues: E84 A89 Y90 R87 Y91 K92 C81 V80
    - window @69: `NYLLIFGALLSVCIQELFRLAYYKLLKKASE`
    - Putative gamma-secretase subunit APH-1C

## Motif_Nuclear localization signal

- probe test AUC **0.777** (val 0.781), u=0.9
- unit 67532 = block 13, neuron 972; corpus tails -0.39 / +0.10 / +4.99 (p0.1 / median / p99.9)
- orientation +1; 1.9% of proteins carry the concept

  - **O14318** max 14.253 (±0.412 across draws) at K171 — carries concept: **no**, 0/8 top residues on it
    - top residues: K171 K237 R218 R238 R172 R216 G40 P39
    - window @156: `IPIELDPHAFLGDSAKRIRVDSDSKDAKSVP`
    - CCAAT-binding factor complex subunit php4
  - **P86479** max 13.814 (±0.101 across draws) at K8 — carries concept: **no**, 0/8 top residues on it
    - top residues: K8 G87 G89 G75 G85 L10 R11 R9
    - window @1: `MEEPRPSKRLRSMAPNQASGGPP`
    - Proline-rich protein 20C
  - **Q9BSD3** max 13.315 (±0.264 across draws) at K5 — carries concept: **no**, 0/8 top residues on it
    - top residues: K5 K6 R7 P3 N77 R4 R214 R216
    - window @1: `MPPRKKRRQPSQKAPLLFHQ`
    - RAD9, HUS1, RAD1-interacting nuclear orphan protein 1 (RAD9, RAD1, HUS1-interacting nuclear orphan protein)

## Active site_any

- probe test AUC **0.775** (val 0.790), u=0.9
- unit 28927 = block 5, neuron 3327; corpus tails -0.37 / +0.03 / +2.18 (p0.1 / median / p99.9)
- orientation +1; 14.9% of proteins carry the concept

  - **P25044** max 4.428 (±0.053 across draws) at G257 — carries concept: **yes**, 1/8 top residues on it
    - top residues: G257 G255 G260 T261 A254 C252* R258 V256
    - window @242: `NSRGNPIIVHCSAGVGRTGTFIALDHLMHDT`
    - Tyrosine-protein phosphatase 1 (EC 3.1.3.48) (Protein-tyrosine phosphatase 1) (PTPase 1)
  - **P50225** max 4.105 (±0.030 across draws) at G50 — carries concept: **yes**, 0/8 top residues on it
    - top residues: G50 V126 W53 T52 S55 L42 Y46 Q56
    - window @35: `QARPDDLLISTYPKSGTTWVSQILDMIYQGG`
    - Sulfotransferase 1A1 (ST1A1) (EC 2.8.2.1) (Aryl sulfotransferase 1) (HAST1/HAST2) (Phenol sulfotransferase 1) (Phenol-sulfating phenol sulfotransferase 1) (P-PST 1) (ST1A3) (Thermostable phenol sulfotransferase) (Ts-PST)
  - **Q29YR5** max 4.063 (±0.010 across draws) at G69 — carries concept: **yes**, 0/8 top residues on it
    - top residues: G69 W72 I140 N71 E75 Y65 I74 K67
    - window @54: `NVRDDDIFIVTYPKSGTNWMIEIICLILKDG`
    - Sulfotransferase 2B1 (EC 2.8.2.2) (Alcohol sulfotransferase) (Hydroxysteroid sulfotransferase 2) (Sulfotransferase family cytosolic 2B member 1) (ST2B1)

## Domain_EF-hand 2

- probe test AUC **0.771** (val 0.785), u=0.5
- unit 78022 = block 15, neuron 1222; corpus tails -1.27 / +0.01 / +4.35 (p0.1 / median / p99.9)
- orientation -1; 1.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O14862 carries=no, O14908 carries=no, Q9V3B4 carries=no)

  - **P0AB58** max 3.645 (±0.158 across draws) at Q112 — carries concept: **no**, 0/8 top residues on it
    - top residues: Q112 L113 R115 Y117 A109 N77 I110 F79
    - window @97: `ESASLTYEQRLLAIQQLGRDYMAAGLYDRAE`
    - Lipopolysaccharide assembly protein B (Lipopolysaccharide regulatory protein) (LpxC degradation adapter protein B)
  - **O35658** max 3.147 (±0.373 across draws) at C182 — carries concept: **no**, 0/8 top residues on it
    - top residues: C182 L180 F165 V167 V169 L178 V166 E168
    - window @167: `VEVTKTDGKKTLVLDCHYPEDEIGHEDEAES`
    - Complement component 1 Q subcomponent-binding protein, mitochondrial (GC1q-R protein) (Glycoprotein gC1qBP) (C1qBP)
  - **Q80X86** max 2.873 (±0.562 across draws) at N132 — carries concept: **no**, 0/8 top residues on it
    - top residues: N132 A133 A130 E121 D117 R172 M118 L114
    - window @117: `DMLDEKDNSVKIQALNALKAFSGIRKFRLKI`
    - Armadillo repeat-containing protein 12

## Compositional bias_Basic and acidic residues

- probe test AUC **0.748** (val 0.762), u=0.9
- unit 74158 = block 14, neuron 2478; corpus tails -1.34 / -0.09 / +0.19 (p0.1 / median / p99.9)
- orientation -1; 13.0% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: O81902 carries=no, P38123 carries=no, P53829 carries=no)

  - **O35698** max 1.657 (±0.006 across draws) at S264 — carries concept: **yes**, 0/8 top residues on it
    - top residues: S264 S225 S295 S323 S216 S310 S200 S297
    - window @249: `AGYLGGRDRDFSEYLSGNSYRDTYRSYGRFH`
    - RNA-binding motif protein, Y chromosome (RNA-binding motif protein 1) (RNA-binding motif protein, Y chromosome, family 1 member A1) (Y chromosome RNA recognition motif 1)
  - **P45978** max 1.562 (±0.008 across draws) at T117 — carries concept: **yes**, 0/8 top residues on it
    - top residues: T117 A325 S332 S149 S126 Q102 A130 S105
    - window @102: `QAQSPPQAQAQAHVQTNPQVPKPESNVPAAV`
    - Protein SCD6 (Suppressor of clathrin deficiency protein 6)
  - **P40073** max 1.542 (±0.008 across draws) at T275 — carries concept: **no**, 0/8 top residues on it
    - top residues: T275 T284 S278 T272 Q264 Q210 T282 T267
    - window @260: `NSNNQTNTNIGNTFDTDFSNGNTETTMGDTL`
    - High osmolarity signaling protein SHO1 (Osmosensor SHO1) (Suppressor of SUA8-1 mutation) (Synthetic high osmolarity-sensitive protein 1)

## Beta strand

- probe test AUC **0.714** (val 0.716), u=0.9
- unit 80849 = block 15, neuron 4049; corpus tails -5.90 / +0.28 / +0.98 (p0.1 / median / p99.9)
- orientation -1; 31.0% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q58G47 carries=no, A3KQH2 carries=no, Q9LV09 carries=no)

  - **Q05016** max 26.635 (±0.388 across draws) at V71 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V71* V193* T251* L195* V69* H70* L252* I150*
    - window @56: `LKKTIDQEFPNAKVHVAQLDITQAEKIKPFI`
    - NADP-dependent 3-hydroxy acid dehydrogenase (L-allo-threonine dehydrogenase) (EC 1.1.1.-, EC 1.1.1.381)
  - **P39644** max 26.246 (±0.268 across draws) at V58 — carries concept: **yes**, 8/8 top residues on it
    - top residues: V58* I249* V179* V56* C181* L182* S250* I136*
    - window @43: `VKEDILAKHPEASVIVLAGDMSDQHTRAGIF`
    - NADPH-dependent reductase BacG (EC 1.3.1.-) (Bacilysin biosynthesis oxidoreductase YwfH) (H2HPP reductase)
  - **H9XP47** max 26.171 (±0.136 across draws) at A56 — carries concept: **yes**, 8/8 top residues on it
    - top residues: A56* I235* I176* V32* M55* A54* V179* S178*
    - window @41: `AVDKVAASLPKGRAMAVHIDVSDHVAVEKMM`
    - Meso-2,3-butanediol dehydrogenase (BDH) (meso-2,3-BDH) (EC 1.1.1.-) ((R,S)-butane-2,3-diol dehydrogenase) (NAD(H)-dependent meso-2,3-BDH) (SmBdh)

## Helix

- probe test AUC **0.644** (val 0.650), u=0.9
- unit 80357 = block 15, neuron 3557; corpus tails -0.71 / -0.05 / +1.95 (p0.1 / median / p99.9)
- orientation +1; 34.1% of proteins carry the concept

  - **Q8WU39** max 4.887 (±0.056 across draws) at C53 — carries concept: **yes**, 8/8 top residues on it
    - top residues: C53* W61* C143* L48* V56* Y58* H47* A57*
    - window @38: `EMYSAHMPAHLRCDACRAVAYQMWQNLAKAE`
    - Marginal zone B- and B1-cell-specific protein (Mesenteric estrogen-dependent adipose 7) (MEDA-7) (Plasma cell-induced resident endoplasmic reticulum protein) (Plasma cell-induced resident ER protein) (pERp1) (Proapoptotic caspase adapter protein)
  - **Q9DAU1** max 4.694 (±0.034 across draws) at C52 — carries concept: **no**, 0/8 top residues on it
    - top residues: C52 C166 K60 E58 D161 S47 C49 E174
    - window @37: `AEETDWVRLPSKCEVCKYVAVELKSAFEETG`
    - Protein canopy homolog 3 (Protein associated with Tlr4) (Trinucleotide repeat-containing gene 5 protein)
  - **Q9NZK7** max 4.602 (±0.056 across draws) at H65 — carries concept: **yes**, 7/8 top residues on it
    - top residues: H65* A64* H63* R71* C62* D66* C46 L72*
    - window @50: `GSHWPVDQTDWCCHAHDCCYGRLEKLGCEPK`
    - Group IIE secretory phospholipase A2 (GIIE sPLA2) (sPLA2-IIE) (EC 3.1.1.4) (Phosphatidylcholine 2-acylhydrolase 2E)

## Turn

- probe test AUC **0.597** (val 0.595), u=0.9
- unit 78815 = block 15, neuron 2015; corpus tails -0.45 / +0.04 / +1.85 (p0.1 / median / p99.9)
- orientation -1; 26.2% of proteins carry the concept

  (ranked on the NEGATED value; raw-ranked top: Q9SU05 carries=no, Q04836 carries=no, Q99551 carries=yes)

  - **P21514** max 1.228 (±0.030 across draws) at M172 — carries concept: **yes**, 0/8 top residues on it
    - top residues: M172 I183 L176 Q179 Q175 P128 D182 T180
    - window @157: `DQFIPLAESSGLIVIMTRQLMKQTADILMPV`
    - Cyclic di-GMP phosphodiesterase PdeL (EC 3.1.4.52)
  - **P09147** max 0.893 (±0.024 across draws) at G103 — carries concept: **yes**, 0/8 top residues on it
    - top residues: G103 N102 L105 V101 R106 S109 A110 L107
    - window @88: `ESVQKPLEYYDNNVNGTLRLISAMRAANVKN`
    - UDP-glucose 4-epimerase (EC 5.1.3.2) (Galactowaldenase) (UDP-galactose 4-epimerase)
  - **P0AET8** max 0.857 (±0.014 across draws) at S121 — carries concept: **yes**, 0/8 top residues on it
    - top residues: S121 F120 I23 F123 G98 N95 G99 V119
    - window @106: `MPMADFRRAYELNVFSFFHLSQLVAPEMEKN`
    - 7alpha-hydroxysteroid dehydrogenase (7alpha-HSDH) (EC 1.1.1.159) (NAD-dependent 7alpha-hydroxysteroid dehydrogenase)
