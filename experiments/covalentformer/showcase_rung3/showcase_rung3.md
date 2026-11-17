# Rung-3 showcase - 10 covalent-programme examples

Every arm received the IDENTICAL prompt: the covalent hit plus its own co-crystal pocket in
the reaction frame (attacked electrophile at the origin, attack axis +z, +x toward the
Murcko-core centroid) and a `scaffold=KEEP/FREE` constraint derived per row from Murcko
identity. Each returns `Intent` (the design goal) and `Analogue` (a SMILES).

| arm | note |
|---|---|
| **CovalentFormer v5** | epoch 1 only - step 2065/4130; training crashed entering epoch 2 |
| **gpt-4o-2024-08-06** | identical prompt + a two-line format instruction, one call |
| **gpt-5.4** | identical prompt + the same format instruction, one call |
| **GOLD** | the v4 label: 3 independent reviewers, then a chair who could adopt, rewrite or reject |

---

## EGFR &mdash; PDB 6TFY (P00533) &nbsp; `scaffold=FREE`

**Hit:** `C=CC(=O)Nc1cc(-c2c[nH]c3ncnc(Nc4ccc(OCc5ccccn5)c(Cl)c4)c23)ccc1OCCCO`

### GOLD (chair-adjudicated)

- **Intent:** Rebuilt the bicyclic core into a biaryl imidazole and dropped the pyridylmethoxy arm, cutting 5 heavy atoms, 2 rotatable bonds and 22 A2 TPSA off a cLogP>5 lead.
- **Analogue:** `COc1ccc(NC(=O)C=C)cc1Nc2cc(ccn2)-c3nc(CCCO)[nH]c3-c4ccc(F)cc4`
- label agreement: `resolved` &nbsp; category: `SCAFFOLD_SWAP`

### CovalentFormer v5 (epoch 1)

- **Intent:** Rebuild the cap at a low-burial, solvent-facing position, giving up a real H-bond to Met793 with no confirmed replacement.
- **Analogue:** `C=CC(=O)Nc1cc(-c2c[nH]c3ncnc(Nc4ccc(O[C@H](C)c5ccccc5)c(Cl)c4)c23)ccc1C`

### gpt-4o-2024-08-06

- **Intent:** Enhance binding affinity by introducing a hydrophobic group to interact with nearby MET residues.
- **Analogue:** `C=CC(=O)Nc1cc(-c2c[nH]c3ncnc(Nc4ccc(OCc5cccc(C)C)c(Cl)c4)c23)ccc1OCCCO`

### gpt-5.4

- **Intent:** Improve covalent capture geometry to Cys797 while retaining the hinge-binding azaindole/aniline pharmacophore by replacing the acrylamide with a less angle-sensitive propiolamide warhead.
- **Analogue:** `C#CC(=O)Nc1cc(-c2c[nH]c3ncnc(Nc4ccc(OCc5ccccn5)c(Cl)c4)c23)ccc1OCCCO`

<details><summary>full prompt as fed to every arm (2676 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (6TFY), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: C=CC(=O)Nc1cc(-c2c[nH]c3ncnc(Nc4ccc(OCc5ccccn5)c(Cl)c4)c23)ccc1OCCCO

COVALENT partner=CYS797.SG angle=93

LIGAND idx el x y z
  L0   C     8.1   -2.1    3.5
  L1   C     7.7   -2.1    2.2
  L2   C     8.5   -1.5    1.3
  L3   N     9.7   -1.0    1.7
  L4   N     9.2   -1.6    3.9
  L5   C    10.1   -0.9    3.0
  L6   C     6.2   -3.1    3.5
  L7   C     6.5   -2.8    2.2
  L8   C     5.6   -3.1    1.2
  L9   C     9.1   -0.9   -0.9
  L10  C     8.8    0.1   -1.8
  L11  C     9.7    0.7   -2.7
  L12  C    11.0    0.2   -2.8
  L13  C    11.4   -0.8   -1.9
  L14  C    10.5   -1.3   -1.0
  L15  C    11.5    2.0   -4.1
  L16  C     4.2   -2.8    1.2
  L17  C     3.4   -3.3    0.2
  L18  C     3.9   -4.0   -0.9
  L19  C     5.3   -4.3   -0.9
  L20  C     6.1   -3.9    0.1
  L21  C     3.6   -4.6   -3.2
  L22  C     2.5   -4.9   -4.2
  L23  C     1.7   -3.7   -4.5
  L24  C     1.7   -1.8   -0.4
  L25  C     0.2   -1.5   -0.5
  L26  C     0.0    0.0    0.0  ELEC
  L27  N     7.2   -2.7    4.3
  L28  N     8.2   -1.5    0.0
  L29  N     2.1   -3.0    0.1
  L30  O    11.9    0.7   -3.6
  L31  O     3.0   -4.4   -1.9
  L32  O     2.5   -1.0   -0.8
  L33  O     2.6   -2.7   -5.0
  L34  CL   13.0   -1.3   -1.9
  L35  C    11.3    2.2   -5.4
  L36  C    12.2    3.1   -3.6
  L37  C    11.8    3.3   -6.0
  L38  C    12.1    4.3   -4.2
  L39  C    11.6    3.6   -7.4
  L40  C    12.7    5.4   -3.8
  L41  C    10.8    2.7   -8.1
  L42  C    13.5    5.4   -2.7
  L43  C    10.2    1.6   -7.4
  L44  C    13.7    4.2   -2.0
  L45  N    10.4    1.4   -6.1
  L46  N    13.0    3.0   -2.5
POCKET res num dmin near_x near_y near_z   (20 of 43 nearest residues)
  CYS  797    1.8    0.0    0.0    1.8  NUC
  ASP  855    2.8    8.1    2.4   -4.8
  LYS  745    2.9    8.4   -0.6   -5.5
  MET  793    3.1    7.2   -1.5    7.1
  MET  790    3.2   11.2    1.6    0.6
  LEU  844    3.3    8.0    1.9    2.1
  THR  854    3.4    9.7    3.7   -1.2
  PHE  723    3.4    4.8   -4.4   -7.0
  ARG  841    3.6    2.2    2.6   -1.1
  LEU  718    3.6    6.9   -7.2    1.4
  SER  720    3.6    2.1   -7.8   -6.4
  ASP  800    3.7   -1.7   -3.1    2.2
  VAL  726    3.7    9.6   -5.0   -1.0
  GLY  719    3.7    4.2   -8.1   -2.1
  GLY  796    3.9    3.6   -1.3    5.7
  LEU  799    4.4   -3.1    2.9    1.1
  GLY  721    4.7    3.8   -7.5   -7.9
  ALA  840    5.1    0.0    5.0    1.0
  LEU  798    5.2    0.9    3.2    4.1
  PRO  794    5.4    5.9   -2.5    9.5

Constraints: scaffold=FREE
Task: propose an analogue.
```

</details>

---

## EGFR &mdash; PDB 6VH4 (P00533) &nbsp; `scaffold=KEEP`

**Hit:** `C=CC(=O)Nc1ccc(OC)c(Nc2cc(-c3[nH]c(CCCO)nc3-c3ccc(F)cc3)ccn2)c1`

### GOLD (chair-adjudicated)

- **Intent:** Replaced the hydroxypropyl with a methoxyethylthio ether on a fully open face, giving up its measured ASN842 H-bond for 0.8 logP units.
- **Analogue:** `C=CC(=O)Nc1ccc(OC)c(Nc2cc(-c3[nH]c(SCCOC)nc3-c3ccc(F)cc3)ccn2)c1`
- label agreement: `resolved` &nbsp; category: `OTHER`

### CovalentFormer v5 (epoch 1)

- **Intent:** Trimmed a hydrophobic tail that made no H-bond, cutting cLogP by 1.7.
- **Analogue:** `C=CC(=O)Nc1ccc(OC)c(Nc2cc(-c3[nH]c(C)c(C)c3)ccn2)c1`

### gpt-4o-2024-08-06

- **Intent:** Enhance electrophilicity for improved covalent bond formation with CYS797.
- **Analogue:** `C=CC(=O)Nc1ccc(OC)c(Nc2cc(-c3[nH]c(CCCOC)nc3-c3ccc(F)cc3)ccn2)c1`

### gpt-5.4

- **Intent:** Improve covalent capture and preserve the 6VH4 hinge-binding scaffold by replacing the acrylamide with a more reactive but still compact cyanoacrylamide warhead.
- **Analogue:** `N#CC(=CC(=O)Nc1ccc(OC)c(Nc2cc(-c3[nH]c(CCCO)nc3-c3ccc(F)cc3)ccn2)c1)`

<details><summary>full prompt as fed to every arm (2330 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (6VH4), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: C=CC(=O)Nc1ccc(OC)c(Nc2cc(-c3[nH]c(CCCO)nc3-c3ccc(F)cc3)ccn2)c1

COVALENT partner=CYS797.SG angle=98

LIGAND idx el x y z
  L0   C    10.2    2.2   -6.5
  L1   C     8.0    2.9   -5.2
  L2   C     8.5    4.3   -5.0
  L3   C     9.9    4.6   -5.5
  L4   C    10.7    3.6   -6.3
  L5   C     8.8    1.8   -6.0
  L6   C     6.5    2.5   -4.6
  L7   C     6.2    1.5   -3.7
  L8   C     4.4    2.5   -4.2
  L9   C     2.9    2.9   -4.3
  L10  C     2.6    4.0   -3.2
  L11  C     1.4    3.6   -2.3
  L12  C     7.5   -1.8   -1.8
  L13  C     6.6   -0.8   -2.5
  L14  C     7.2    0.5   -3.0
  L15  C     8.7    0.8   -2.8
  L16  C     9.5   -0.3   -2.1
  L17  C     2.6   -4.5   -1.6
  L18  C     3.8   -5.5   -1.8
  L19  C     5.2   -5.0   -1.7
  L20  C     5.5   -3.5   -1.4
  L21  C     2.9   -3.1   -1.4
  L22  C     6.0   -7.4   -1.4
  L23  C     4.4   -2.6   -1.2
  L24  C     1.8   -0.7   -1.6
  L25  C     0.5    0.2   -1.4
  L26  C     0.0    0.0    0.0  ELEC
  L27  F    12.0    3.9   -6.8
  L28  N     4.9    1.5   -3.5
  L29  N     5.4    3.1   -4.9
  L30  N     9.0   -1.5   -1.6
  L31  N     6.9   -3.1   -1.3
  L32  N     1.7   -2.1   -1.2
  L33  O     0.5    4.7   -2.2
  L34  O     6.3   -6.0   -1.8
  L35  O     2.8   -0.2   -2.0
POCKET res num dmin near_x near_y near_z   (20 of 43 nearest residues)
  CYS  797    1.9    0.0    0.0    1.9  NUC
  MET  793    2.8    7.8   -4.3    1.1
  ASN  842    3.3    1.7    7.2   -0.5
  PRO  794    3.3    6.4   -7.7    1.9
  ASP  800    3.3   -2.3   -2.3    0.5
  LEU  844    3.5    7.6    1.9    0.3
  GLY  796    3.5    3.9   -3.7    2.0
  ARG  841    3.5    1.4    3.9    1.2
  ALA  743    3.5   10.4   -1.9   -5.1
  LYS  745    3.6    6.7    5.3   -7.8
  LEU  718    3.6    6.5   -4.7   -5.2
  LEU  792    3.7    9.9   -5.2   -2.4
  VAL  726    3.9    6.3   -0.9   -7.3
  ASP  855    4.0    3.1    8.0   -3.5
  THR  854    4.2    8.3    5.4   -0.9
  PHE  795    5.1    7.0   -6.2    3.5
  LEU  798    5.6    2.0    0.4    5.2
  LEU  799    5.7   -2.7    1.9    4.6
  ALA  722    5.8   -1.8    5.5   -7.5
  CYS  775    5.9   11.0    3.7    2.1

Constraints: scaffold=KEEP
Task: propose an analogue.
```

</details>

---

## KRAS G12C &mdash; PDB 6N2J (P01116) &nbsp; `scaffold=FREE`

**Hit:** `C=CC(=O)N1CCN(CC1)c1ncnc2CN(CCc12)c1cccc2ccccc12`

### GOLD (chair-adjudicated)

- **Intent:** Grew a methylpyrrolidinylmethoxy arm off the pyrimidine to project eight modelled atoms toward the acidic ASP92/GLU62 face at near-constant lipophilicity.
- **Analogue:** `CN1CCC[C@H]1COc1nc2CN(CCc2c(n1)N1CCN(CC1)C(=O)C=C)c1cccc2ccccc12`
- label agreement: `resolved` &nbsp; category: `VECTOR_REACH`

### CovalentFormer v5 (epoch 1)

- **Intent:** Replaces a deeply buried, non-H-bonding cap with a larger, more polar one, modelled to reach Arg68 and Glu63.
- **Analogue:** `C=CC(=O)N1CCN(CC1)Cc2cccc(c23)cccc3`

### gpt-4o-2024-08-06

- **Intent:** Enhance binding affinity by introducing a hydrophobic group to interact with nearby residues.
- **Analogue:** `C=CC(=O)N1CCN(CC1)c1ncnc2CN(CCc12)c1cccc2c(C)c(C)c12`

### gpt-5.4

- **Intent:** Improve reversible pocket complementarity while retaining the acrylamide warhead by replacing the rigid dibenzannulated aminal cap with a slightly smaller quinoline-like hydrophobe to better fit the aromatic region near Tyr96/Lys16.
- **Analogue:** `C=CC(=O)N1CCN(CC1)c1ncnc2CN(CCc12)c1cccc2ncccc12`

<details><summary>full prompt as fed to every arm (2128 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (6N2J), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: C=CC(=O)N1CCN(CC1)c1ncnc2CN(CCc12)c1cccc2ccccc12

COVALENT partner=CYS12.SG angle=96

LIGAND idx el x y z
  L0   C    12.1   -1.7    4.8
  L1   N     5.1   -0.3    5.5
  L2   C     3.5   -1.3    1.6
  L3   C     3.8   -1.1    3.1
  L4   C    11.5   -0.5    4.7
  L5   C     5.6    0.3    2.0
  L6   C     4.5    1.0    1.2
  L7   N     7.2   -0.2    6.7
  L8   C     9.4   -0.4    5.8
  L9   C     9.4   -1.2    3.5
  L10  C    12.3    0.7    4.9
  L11  C     8.1   -0.7    3.1
  L12  C     5.8   -0.4    4.3
  L13  C     7.3   -0.5    4.3
  L14  C     5.8   -0.2    6.6
  L15  C    13.5   -1.9    4.9
  L16  C    14.3   -0.7    5.1
  L17  C    13.7    0.6    5.0
  L18  C     7.9   -0.4    5.6
  L19  N    10.1   -0.4    4.6
  L20  N     5.1   -0.5    3.1
  L21  N     3.5    0.0    0.9
  L22  C    14.5    1.7    5.2
  L23  C    13.8    3.0    5.2
  L24  C    12.4    3.2    5.0
  L25  C    11.6    2.0    4.9
  L26  C     2.6    0.4   -0.1
  L27  C     1.4   -0.6   -0.5
  L28  O     2.7    1.5   -0.6
  L29  C     0.0    0.0    0.0  ELEC
POCKET res num dmin near_x near_y near_z   (20 of 34 nearest residues)
  CYS  12     1.7    0.0    0.0    1.7  NUC
  LYS  16     2.8    3.1    4.2   -0.1
  TYR  96     3.0    5.3    2.7    5.4
  GLY  60     3.1    2.9   -3.8   -0.3
  PRO  34     3.3    1.6   -1.5   -3.7
  GLU  62     3.5    5.8   -3.2    8.4
  ARG  68     3.6    9.0   -2.3    0.0
  GLY  10     3.6    4.4    4.3    2.6
  ALA  59     3.6    5.3   -0.3   -2.5
  THR  58     3.8    5.9    2.4   -2.5
  GLN  61     4.1    5.5   -4.8    2.4
  VAL  9      4.3   10.5    5.3    1.9
  GLY  13     4.5   -1.5    4.2    0.4
  GLU  63     4.6    8.2   -5.6    4.6
  ALA  11     4.7    1.3    5.0    2.2
  THR  35     5.4    0.9   -2.7   -5.4
  GLU  37     5.8    9.2   -1.1   -2.6
  ASP  57     6.4    5.7    5.1   -5.0
  SER  17     6.5    2.7    4.3   -6.4
  ASP  92     6.5    1.5    4.1    8.8

Constraints: scaffold=FREE
Task: propose an analogue.
```

</details>

---

## KRAS G12C &mdash; PDB 5YXZ (P01116) &nbsp; `scaffold=FREE`

**Hit:** `Fc1ccccc1-c(c2F)c(Cl)cc(c23)c(ncn3)N4CCN(CC4)C(=O)C=C`

### GOLD (chair-adjudicated)

- **Intent:** Rebuild the aryl core and tie the warhead-bearing piperazine into a fused bicycle, raising polarity and giving up one weak TYR96 H-bond.
- **Analogue:** `c1[nH]nc(c12)ccc(C)c2-c(c(Cl)c3)cc(c34)ncc5c4N6[C@@H](CO5)CN(CC6)C(=O)C=C`
- label agreement: `resolved` &nbsp; category: `SCAFFOLD_SWAP`

### CovalentFormer v5 (epoch 1)

- **Intent:** Replaces a difluorophenyl group with a naphthylmethyl, modelled to reach Tyr96.
- **Analogue:** `c1ccccc1N2CCN(CC2)C(=O)C=C[C@@H](Nc3ncnc4ccccc34)c3c(Cl)c(F)cc(c34)c4ccccc4`

### gpt-4o-2024-08-06

- **Intent:** Improve binding affinity by introducing a hydrogen bond donor near GLU62.
- **Analogue:** `Fc1ccccc1-c(c2F)c(Cl)cc(c23)c(ncn3)N4CCN(CC4)C(=O)C=C[NH]`

### gpt-5.4

- **Intent:** Improve covalent efficiency and fit by retaining the heteroaryl-biaryl core while replacing the less activated terminal acrylamide with a more reactive chloroacetamide warhead on the same piperazine vector.
- **Analogue:** `Fc1ccccc1-c(c2F)c(Cl)cc(c23)c(ncn3)N4CCN(CC4)C(=O)CCl`

<details><summary>full prompt as fed to every arm (2103 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (5YXZ), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: Fc1ccccc1-c(c2F)c(Cl)cc(c23)c(ncn3)N4CCN(CC4)C(=O)C=C

COVALENT partner=CYS12.SG angle=102

LIGAND idx el x y z
  L0   C    12.3    0.4   -7.8
  L1   C    12.7    1.7   -7.9
  L2   C    11.4    0.0   -6.9
  L3   C    12.2    2.7   -7.0
  L4   C     7.7    0.1   -4.2
  L5   C     9.1   -1.7   -0.9
  L6   C     8.2   -0.5   -3.0
  L7   C    10.9    0.9   -6.0
  L8   C     9.9    0.5   -5.0
  L9   C     9.5   -0.7   -2.9
  L10  C    11.3    2.2   -6.1
  L11  C    10.4   -0.2   -3.8
  L12  C     8.6    0.6   -5.1
  L13  C     7.3   -1.0   -2.1
  L14  C     0.0    0.0    0.0  ELEC
  L15  C     1.0   -0.5   -1.0
  L16  C     2.0    0.5   -1.3
  L17  C     5.5    0.5   -2.4
  L18  C     5.2   -1.5   -1.1
  L19  C     4.4    1.0   -1.5
  L20  C     3.7   -1.4   -1.3
  L21  N    10.0   -1.3   -1.8
  L22  N     7.8   -1.6   -1.0
  L23  N     5.9   -0.9   -2.2
  L24  N     3.3    0.0   -1.4
  L25  O     1.7    1.7   -1.5
  L26  F    10.8    3.2   -5.2
  L27  F    11.7   -0.3   -3.7
  L28  CL    7.9    1.4   -6.5
POCKET res num dmin near_x near_y near_z   (20 of 35 nearest residues)
  CYS  12     1.6    0.0    0.0    1.6  NUC
  LYS  16     2.8    2.6    4.4   -1.4
  GLY  60     3.0    5.1   -2.0   -4.8
  ALA  59     3.2    1.9   -1.3   -4.0
  TYR  96     3.2   10.2    3.6   -2.1
  ARG  68     3.3    6.9   -1.2   -8.2
  GLY  10     3.3    5.5    4.0   -0.8
  THR  58     3.5    5.0    3.2   -7.1
  PRO  34     3.6   -1.9    0.0   -3.1
  VAL  9      3.7    8.6    6.0   -4.6
  GLU  62     3.8    9.6   -3.9   -5.0
  ALA  11     4.0    4.0    3.3    1.7
  GLY  13     4.2    0.3    3.5    2.2
  GLN  61     4.3    6.0   -4.6   -4.2
  GLU  37     5.0    3.6    0.0   -8.6
  THR  35     5.5   -3.7   -1.1   -3.9
  VAL  8      5.9    5.3    6.6   -6.4
  VAL  14     6.2    1.0    6.2    2.7
  TYR  64     6.8    5.8   -4.5   -9.2
  ASP  92     6.9    8.7    2.1    4.7

Constraints: scaffold=FREE
Task: propose an analogue.
```

</details>

---

## SARS-CoV-2 Mpro &mdash; PDB 5RGL (P0DTD1) &nbsp; `scaffold=FREE`

**Hit:** `Cc1ccc(cc1)C(=O)N2CCN(CC2)C(=O)CCl`

### GOLD (chair-adjudicated)

- **Intent:** Re-presented the same chloroacetamide from an aryl sulfonamide instead of an aryl amide at matched size and cLogP, trading two backbone H-bonds for 17 more TPSA.
- **Analogue:** `ClCC(=O)N1CCN(CC1)S(=O)(=O)c2ccc(Cl)cc2`
- label agreement: `resolved` &nbsp; category: `OTHER`

### CovalentFormer v5 (epoch 1)

- **Intent:** Swaps the naphthylmethyl cap for a furanyl at a low-burial, solvent-facing position.
- **Analogue:** `Cc1ccc(cc1)C(=O)N2CCN(CC2)C(=O)C=C`

### gpt-4o-2024-08-06

- **Intent:** Improve binding affinity by introducing a hydrogen bond donor to interact with HIS41.
- **Analogue:** `Cc1ccc(cc1)C(=O)N2CCN(CC2)C(=O)CClN`

### gpt-5.4

- **Intent:** Replace the reactive chloroacetamide with a less indiscriminate acrylamide while retaining the p-toluamide–piperazine vector to preserve binding in the 5RGL pocket.
- **Analogue:** `Cc1ccc(cc1)C(=O)N2CCN(CC2)C(=O)C=C`

<details><summary>full prompt as fed to every arm (1744 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (5RGL), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: Cc1ccc(cc1)C(=O)N2CCN(CC2)C(=O)CCl

COVALENT partner=CYS145.SG angle=102

LIGAND idx el x y z
  L0   N     1.3   -0.6   -2.0
  L1   C     3.2    0.2   -6.5
  L2   C     4.2    1.1   -6.2
  L3   C     5.4    1.0   -6.8
  L4   C     1.8    0.3   -5.9
  L5   C     0.5    0.8   -3.8
  L6   C     2.4   -1.1   -2.7
  L7   C     0.0    0.0    0.0  ELEC
  L8   N     1.7    0.4   -4.6
  L9   C     7.1   -0.1   -8.3
  L10  O     0.8    0.4   -6.6
  L11  C     5.7    0.0   -7.7
  L12  C     2.9    0.0   -3.7
  L13  C     1.3   -0.5   -0.6
  L14  C     4.7   -0.9   -8.0
  L15  C     3.4   -0.8   -7.5
  L16  C     0.1   -0.3   -2.8
  L17  O     2.3   -0.7    0.1
POCKET res num dmin near_x near_y near_z   (20 of 55 nearest residues)
  CYS  145    1.8    0.0    0.0    1.8  NUC
  HIS  164    3.0   -2.8    0.9    0.6
  HIS  41     3.3   -2.0   -2.3   -1.1
  GLY  143    3.3    5.5   -1.3   -0.2
  ASN  142    3.3    6.3    2.9   -4.2
  LEU  27     3.6    1.8   -4.3   -0.1
  SER  144    3.7    5.1   -1.3    2.4
  MET  49     3.8   -1.7   -2.4   -5.9
  LEU  141    4.3    5.6    1.6    1.6
  MET  165    4.4   -2.8    2.6    2.1
  SER  46     4.7    0.6   -1.0  -11.2
  GLN  189    4.8   -1.9    3.7   -8.7
  HIS  163    5.0    0.7    1.9    4.5
  THR  25     5.5    1.1   -6.2   -4.2
  THR  26     5.7    4.5   -6.2   -1.2
  GLU  166    5.8   -1.4    5.6    0.5
  GLY  146    6.0   -0.1   -3.5    5.0
  THR  45     6.2   -2.8   -3.3  -10.1
  PRO  39     6.2   -2.9   -4.5    3.2
  ASN  28     6.7    4.5   -4.7    5.0

Constraints: scaffold=FREE
Task: propose an analogue.
```

</details>

---

## SARS-CoV-2 Mpro &mdash; PDB 7JPZ (P0DTD1) &nbsp; `scaffold=FREE`

**Hit:** `O=CC(CC1CCNC1=O)NC(=O)C(Cc1ccccc1)NC(=O)OCc1ccccc1`

### GOLD (chair-adjudicated)

- **Intent:** Shrink a deeply buried aryl whose exit vectors are sealed by TYR54/ASP187, easing steric fit rather than chasing any measured new contact.
- **Analogue:** `O=C[C@@H](C[C@@H]1CCNC1=O)NC(=O)[C@H](CC1CC1)NC(=O)OCc1cccc(F)c1`
- label agreement: `resolved` &nbsp; category: `OTHER`

### CovalentFormer v5 (epoch 1)

- **Intent:** Replaces a deeply buried, non-H-bonding cap with a larger, more lipophilic one, modelled to reach Arg188/Tyr54.
- **Analogue:** `O=C[C@@H](C[C@@H]1CCNC1=O)NC(=O)[C@H](CC1CC1)NC(=O)OCc1ccccc1`

### gpt-4o-2024-08-06

- **Intent:** Improve binding affinity by introducing a polar interaction with HIS163.
- **Analogue:** `O=CC(CC1CCNC1=O)NC(=O)C(Cc1ccccc1)NC(=O)OCc1ccc(O)c(O)c1`

### gpt-5.4

- **Intent:** Improve reversible pocket interactions while preserving the aldehyde warhead and core peptidomimetic geometry by replacing the benzyloxycarbonyl cap with a tighter heteroaryl carbamate expected to better engage the S4 region.
- **Analogue:** `O=CC(CC1CCNC1=O)NC(=O)C(Cc1ccccc1)NC(=O)Oc1ncccn1`

<details><summary>full prompt as fed to every arm (2194 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (7JPZ), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: O=CC(CC1CCNC1=O)NC(=O)C(Cc1ccccc1)NC(=O)OCc1ccccc1

COVALENT partner=CYS145.SG angle=106

LIGAND idx el x y z
  L0   O     2.4   -4.6    1.2
  L1   C     2.4   -4.4    0.0
  L2   N     2.5   -5.4   -0.9
  L3   C     2.4   -4.8   -2.3
  L4   C     2.2   -3.3   -2.1
  L5   C     2.3   -3.1   -0.6
  L6   C     1.1   -2.3   -0.1
  L7   C     1.1   -0.9   -0.6
  L8   C     0.0    0.0    0.0  ELEC
  L9   O    -1.3   -0.5   -0.4
  L10  N     2.4   -0.3   -0.1
  L11  C     2.9    0.8   -0.6
  L12  O     2.7    1.2   -1.8
  L13  C     3.8    1.6    0.2
  L14  C     3.8    3.1   -0.2
  L15  C     4.6    4.1    0.6
  L16  C     4.5    5.4    0.3
  L17  C     5.2    6.4    1.0
  L18  C     6.1    6.0    2.0
  L19  C     6.3    4.6    2.2
  L20  C     5.5    3.7    1.5
  L21  N     5.2    1.1    0.2
  L22  C     5.5   -0.2   -0.1
  L23  O     4.9   -1.2    0.4
  L24  O     6.5   -0.4   -1.1
  L25  C     6.9   -1.7   -1.5
  L26  C     8.4   -1.7   -1.4
  L27  C     9.0   -0.5   -1.1
  L28  C    10.4   -0.4   -1.0
  L29  C    11.2   -1.6   -1.1
  L30  C    10.5   -2.8   -1.4
  L31  C     9.1   -2.9   -1.5
POCKET res num dmin near_x near_y near_z   (20 of 51 nearest residues)
  CYS  145    1.8    0.0    0.0    1.8  NUC
  PHE  140    2.7    0.7   -7.4   -0.8
  HIS  163    2.8    1.2   -4.1    3.6
  GLU  166    2.8    5.4   -3.1    2.3
  ASN  142    2.9    1.5   -2.9   -4.9
  GLY  143    3.0   -2.7   -1.6   -2.9
  ASP  187    3.1    7.6    7.0    4.5
  TYR  54     3.2    5.3    8.4    3.9
  MET  165    3.3    4.3   -1.4    3.6
  SER  144    3.3   -3.7   -2.7   -0.5
  MET  49     3.3    5.9    6.7   -2.4
  HIS  41     3.3    2.4    6.9    2.6
  ARG  188    3.5    9.0    5.2    4.4
  HIS  172    3.6    3.6   -7.4    3.2
  LEU  141    3.6   -1.2   -5.1   -2.7
  HIS  164    3.7    2.5    0.6    3.5
  LEU  167    3.7   10.4   -5.1    1.5
  GLN  189    3.7   10.1    3.0   -2.3
  CYS  44     4.1    4.0   10.3    0.9
  LEU  27     5.3   -4.9    3.2    0.9

Constraints: scaffold=FREE
Task: propose an analogue.
```

</details>

---

## Thrombin &mdash; PDB 1LHF (P00734) &nbsp; `scaffold=KEEP`

**Hit:** `CC(=O)N[C@H](Cc1ccccc1)C(=O)N1CCC[C@H]1C(=O)N[C@@H](CCCCCN)B(O)O`

### GOLD (chair-adjudicated)

- **Intent:** Traded the reversible boronate sitting 1.31 A from SER195 for an irreversible chloromethyl ketone, switching the electrophile class at the catalytic serine.
- **Analogue:** `NC(=[NH2+])NCCC[C@H](NC(=O)[C@@H]1CCCN1C(=O)[C@H](N)Cc1ccccc1)C(=O)CCl`
- label agreement: `resolved` &nbsp; category: `WARHEAD_TUNE`

### CovalentFormer v5 (epoch 1)

- **Intent:** Trims a bulky lipophilic tail that made no H-bond, cutting cLogP by 3.2.
- **Analogue:** `CC(=O)N[C@H](Cc1ccccc1)C(=O)N1CCC[C@H]1C(=O)N[C@@H](CCCNC)B(O)O`

### gpt-4o-2024-08-06

- **Intent:** Improve binding affinity by introducing a hydrophobic interaction with TRP215.
- **Analogue:** `CC(=O)N[C@H](Cc1ccccc1)C(=O)N1CCC[C@H]1C(=O)N[C@@H](CCCCCN)B(O)Oc2ccccc2`

### gpt-5.4

- **Intent:** Improve S1 engagement by converting the terminal aminobutyl side chain to an amidine while retaining the same peptidyl boronic acid scaffold and covalent geometry.
- **Analogue:** `CC(=O)N[C@H](Cc1ccccc1)C(=O)N1CCC[C@H]1C(=O)N[C@@H](CCCCNC(=NH)N)B(O)O`

<details><summary>full prompt as fed to every arm (2208 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (1LHF), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: CC(=O)N[C@H](Cc1ccccc1)C(=O)N1CCC[C@H]1C(=O)N[C@@H](CCCCCN)B(O)O

COVALENT partner=SER195.OG angle=133

LIGAND idx el x y z
  L0   B     0.0    0.0    0.0  ELEC
  L1   C     1.0   -0.9   -0.7
  L2   C     0.8   -2.4   -0.3
  L3   C     0.7   -3.4   -1.5
  L4   C     2.0   -4.2   -1.6
  L5   C     1.6   -5.6   -1.5
  L6   C     2.4   -6.7   -2.0
  L7   C     4.7    0.5   -1.1
  L8   C     3.2    0.2   -1.4
  L9   C     4.8    2.1   -0.9
  L10  C     5.5    2.7   -2.1
  L11  C     6.0    1.5   -3.0
  L12  C     6.0   -1.0   -2.6
  L13  C     8.3   -2.0   -3.3
  L14  C     7.0   -1.3   -3.8
  L15  C     6.4   -1.7   -6.1
  L16  C     5.7   -2.6   -7.1
  L17  C    10.3    0.8   -1.6
  L18  C    10.6    0.3   -0.4
  L19  C    10.2   -1.1   -0.1
  L20  C     9.5   -1.8   -1.0
  L21  C     9.1   -1.2   -2.2
  L22  C     9.5    0.1   -2.5
  L23  N     2.5   -0.5   -0.5
  L24  N     2.7   -7.8   -1.2
  L25  N     5.6    0.3   -2.3
  L26  N     6.3   -2.0   -4.8
  L27  O    -1.3   -0.3   -0.5
  L28  O     0.1    1.4   -0.2
  L29  O     2.7    0.6   -2.5
  L30  O     5.5   -2.0   -2.0
  L31  O     6.9   -0.6   -6.5
POCKET res num dmin near_x near_y near_z   (20 of 57 nearest residues)
  SER  195    1.3    0.0    0.0    1.3  NUC
  HIS  57     2.6    2.0    2.4    1.4
  GLY  216    2.7    5.5   -4.5   -0.9
  SER  214    2.9    3.7   -0.9    2.1
  ASP  189    2.9    1.5  -10.0   -2.7
  TRP  215    3.0    6.3   -2.3    0.8
  GLY  193    3.0   -3.5   -0.6   -2.6
  ALA  190    3.3   -0.7   -8.0   -2.2
  CYS  191    3.3   -2.2   -4.1   -2.9
  ASP  194    3.4   -4.4   -1.6   -0.3
  LEU  99     3.4    6.9    1.6    1.8
  GLY  226    3.4    4.1   -9.4    1.4
  TRP  60     3.6    4.2    4.1   -5.2
  GLU  192    3.6   -1.9   -3.4   -3.9
  VAL  213    3.7   -0.7   -3.8    2.7
  TYR  225    3.8    5.9   -9.8   -0.7
  GLY  219    3.8    3.6   -8.5   -5.2
  TYR  60     4.0    7.4    6.1   -2.8
  GLU  217    4.1    7.0   -6.1   -5.2
  ASN  98     4.3   11.3   -0.3    4.0

Constraints: scaffold=KEEP
Task: propose an analogue.
```

</details>

---

## Cathepsin K &mdash; PDB 1AU3 (P43235) &nbsp; `scaffold=FREE`

**Hit:** `c1ccccc1COC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H]2CN(CC2=O)C(=O)[C@H](CC(C)C)NC(=O)OCc3ccccc3`

### GOLD (chair-adjudicated)

- **Intent:** Delete the buried amide carbonyl that H-bonded GLY66 and switch one benzyl carbamate to pyridylmethyl - an H-bond-necessity probe at constant size.
- **Analogue:** `c1ccccc1COC(=O)N[C@@H](CC(C)C)CN2C[C@H](C(=O)C2)NC(=O)[C@H](CC(C)C)NC(=O)OCc3ccncc3`
- label agreement: `resolved` &nbsp; category: `OTHER`

### CovalentFormer v5 (epoch 1)

- **Intent:** Rebuild the core, giving up a real hinge H-bond to GLY66 and a modelled TRP26 contact, with no confirmed new contact.
- **Analogue:** `c1ccccc1COC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H]2CN(CC2=O)C(=O)[C@H](CC(C)C)NC(=O)c3ccc(F)cc3`

### gpt-4o-2024-08-06

- **Intent:** Enhance binding affinity by introducing a hydrogen bond donor near GLN19.
- **Analogue:** `c1ccccc1COC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H]2CN(CC2=O)C(=O)[C@H](CC(C)C)NC(=O)OCc3cc(O)ccc3`

### gpt-5.4

- **Intent:** Improve covalent capture by replacing the weak carbamate warhead with a more thiol-reactive acrylamide while preserving the peptidic binding vector and lipophilic side chains.
- **Analogue:** `C=CC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H]1CN(CC1=O)C(=O)[C@H](CC(C)C)NC(=O)OCc2ccccc2`

<details><summary>full prompt as fed to every arm (2570 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (1AU3), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: c1ccccc1COC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H]2CN(CC2=O)C(=O)[C@H](CC(C)C)NC(=O)OCc3ccccc3

COVALENT partner=CYS25.SG angle=112

LIGAND idx el x y z
  L0   C    -5.8   -8.3   -1.9
  L1   C    -5.6   -7.1   -2.6
  L2   C    -4.2   -6.6   -2.7
  L3   C    -3.2   -7.4   -2.3
  L4   C    -3.5   -8.6   -1.6
  L5   C    -4.8   -9.1   -1.5
  L6   C    -1.7   -7.0   -2.4
  L7   O    -1.4   -5.6   -2.2
  L8   C    -0.5   -5.0   -1.3
  L9   O    -0.8   -4.5   -0.2
  L10  C     1.8   -4.3   -0.9
  L11  C     3.2   -5.0   -1.2
  L12  C     3.3   -6.4   -0.7
  L13  C     2.5   -7.4   -1.5
  L14  C     4.7   -6.7   -0.7
  L15  C     1.9   -2.8   -1.4
  L16  O     2.5   -2.5   -2.3
  L17  N     1.2   -2.0   -0.6
  L18  C     1.2   -0.6   -0.8
  L19  N     0.8   -4.9   -1.7
  L20  C     2.4    0.2   -0.4
  L21  C     0.0    0.0    0.0  ELEC
  L22  O    -1.1   -0.5   -0.4
  L23  C     4.9   10.1   -2.1
  L24  C     4.4    9.3   -3.2
  L25  C     4.4    8.0   -3.1
  L26  C     4.8    7.3   -2.0
  L27  C     5.3    8.1   -0.9
  L28  C     5.3    9.5   -1.0
  L29  C     4.8    5.8   -1.9
  L30  O     5.8    5.1   -1.2
  L31  C     5.5    4.1   -0.1
  L32  O     6.3    3.8    0.7
  L33  C     3.8    2.7    0.8
  L34  C     4.0    3.2    2.3
  L35  C     5.2    2.7    3.1
  L36  C     4.9    1.4    3.7
  L37  C     5.5    3.7    4.1
  L38  C     2.3    2.5    0.6
  L39  O     1.5    3.5    0.9
  L40  N     1.8    1.4    0.0
  L41  C     0.4    1.4   -0.2
  L42  N     4.3    3.6   -0.2
POCKET res num dmin near_x near_y near_z   (20 of 49 nearest residues)
  CYS  25     1.8    0.0    0.0    1.8  NUC
  TRP  184    2.7   -2.5   -6.2    1.0
  GLY  66     2.8    1.7    6.0   -0.3
  HIS  162    2.9    0.2   -3.7    2.4
  TRP  26     2.9   -1.1    4.7    0.7
  GLN  19     3.0   -3.7   -1.9   -0.6
  ASN  161    3.0    5.9   -4.8    1.3
  TYR  67     3.1    7.0    8.9    1.6
  SER  138    3.2    6.5   -9.2    0.3
  GLY  65     3.2    1.3    4.5   -2.1
  GLY  23     3.3   -1.7    2.8   -2.4
  SER  24     3.3   -3.4    1.6   -1.5
  ASP  61     3.3    1.8    8.3   -5.2
  LEU  209    3.4    7.8    4.4    6.5
  GLN  143    3.5    2.7  -10.8   -1.5
  ALA  137    3.5    5.1   -8.7    2.2
  ALA  134    3.6    5.5    1.2    7.2
  GLY  20     3.7   -6.2   -3.7   -3.9
  GLY  64     3.7    2.7    4.3   -4.5
  ALA  163    3.9    1.7   -0.6    4.5

Constraints: scaffold=FREE
Task: propose an analogue.
```

</details>

---

## Cruzipain &mdash; PDB 1F2C (P25779) &nbsp; `scaffold=FREE`

**Hit:** `CN1CCN(CC1)C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCc1ccccc1)\C=C\S(=O)(=O)NOCc1ccccc1`

### GOLD (chair-adjudicated)

- **Intent:** Traded a basic N-methylpiperazine that made no H-bond for lipophilic carbamate and nitroaryl groups that the model packs into the same subsite.
- **Analogue:** `[O-][N+](=O)c1ccc(cc1)OS(=O)(=O)/C=C/[C@H](CCc2ccccc2)NC(=O)[C@H](Cc3ccccc3)NC(=O)OCc4ccccc4`
- label agreement: `ambiguous` &nbsp; category: `HYDROPHOBIC_CONTACT`

### CovalentFormer v5 (epoch 1)

- **Intent:** Replaces a solvent-exposed, non-H-bonding cap with a more lipophilic one, raising cLogP 2.24->3.02.
- **Analogue:** `O=S(=O)(Cc1ccccc1)Oc1ccccc1C(=O)N[C@@H](Cc2ccccc2)C(=O)N[C@@H](CCc3ccccc3)\C=C\S(=O)(=O)Nc4ccccc4`

### gpt-4o-2024-08-06

- **Intent:** Improve binding affinity by introducing a polar interaction with GLN19.
- **Analogue:** `CN1CCN(CC1)C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCc1ccccc1)\C=C\S(=O)(=O)NOCc1ccncc1`

### gpt-5.4

- **Intent:** Reduce O-benzyl leaving-group lipophilicity while preserving the vinyl sulfonamide warhead geometry and the two hydrophobic side chains that fit the S pockets.
- **Analogue:** `CN1CCN(CC1)C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCc1ccccc1)\C=C\S(=O)(=O)NOC`

<details><summary>full prompt as fed to every arm (2598 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (1F2C), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: CN1CCN(CC1)C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCc1ccccc1)\C=C\S(=O)(=O)NOCc1ccccc1

COVALENT partner=CYS25.SG angle=101

LIGAND idx el x y z
  L0   C     6.0    2.0    0.8
  L1   N     6.9    3.0    0.9
  L2   C     7.4    3.5    2.2
  L3   C     8.8    4.0    2.2
  L4   N     9.0    5.0    1.1
  L5   C    10.4    5.4    1.1
  L6   C     8.6    4.5   -0.2
  L7   C     7.2    4.0   -0.2
  L8   O     5.5    1.7   -0.4
  L9   N     5.6    1.4    1.9
  L10  C     4.4    0.4    1.9
  L11  C     4.0   -0.2    3.3
  L12  C     5.2   -0.6    4.1
  L13  C     5.1   -0.4    5.5
  L14  C     6.2   -0.7    6.3
  L15  C     7.4   -1.2    5.7
  L16  C     7.4   -1.5    4.3
  L17  C     6.3   -1.2    3.5
  L18  C     3.2    1.0    1.3
  L19  O     2.8    2.1    1.6
  L20  N     2.4    0.3    0.5
  L21  C     1.2    0.9   -0.1
  L22  C     1.5    1.2   -1.6
  L23  C     2.6    2.2   -1.8
  L24  C     2.8    2.5   -3.3
  L25  C     1.7    2.6   -4.2
  L26  C     2.0    2.9   -5.6
  L27  C     3.4    3.0   -6.0
  L28  C     4.4    2.8   -5.1
  L29  C     4.1    2.6   -3.8
  L30  C     0.0   -0.8   -1.0
  L31  S    -1.2   -1.7   -1.8
  L32  N    -0.7   -3.1   -2.3
  L33  O     0.5   -3.3   -3.1
  L34  C     0.7   -4.7   -3.1
  L35  C     1.8   -4.9   -4.1
  L36  C     1.6   -5.6   -5.3
  L37  C     2.6   -5.8   -6.3
  L38  C     3.9   -5.2   -6.0
  L39  C     4.1   -4.5   -4.8
  L40  C     3.1   -4.4   -3.9
  L41  O    -1.4   -0.8   -3.0
  L42  O    -2.4   -1.7   -1.0
  L43  C     0.0    0.0    0.0  ELEC
POCKET res num dmin near_x near_y near_z   (20 of 46 nearest residues)
  CYS  25     1.8    0.0    0.0    1.8  NUC
  GLN  19     2.9   -4.2    0.6   -0.9
  ASP  158    2.9    3.1   -2.5   -0.1
  GLY  65     3.0    3.4    4.8    0.2
  GLY  66     3.0    4.2    4.7    2.5
  TRP  177    3.2   -5.1   -3.4   -0.5
  SER  64     3.3    4.6    5.3   -2.1
  TRP  26     3.3    0.8    4.5    3.0
  HIS  159    3.4   -1.1   -3.3    1.7
  GLY  23     3.4   -0.2    3.9   -0.2
  ALA  133    3.5    5.3   -4.0    6.9
  LEU  67     3.5    8.2    2.2    5.7
  LEU  157    3.6    8.3   -4.9    3.7
  CYS  63     3.6    0.1    5.8   -3.5
  MET  68     3.8    2.4    0.3    8.0
  GLY  160    4.1    0.8   -2.6    4.1
  ALA  136    4.2    0.2   -7.6   -0.2
  SER  139    4.2    4.7   -9.0   -4.3
  MET  142    4.4   -2.8   -5.8   -5.7
  SER  24     4.7   -2.5    4.0   -0.1

Constraints: scaffold=FREE
Task: propose an analogue.
```

</details>

---

## Proteasome beta-2 &mdash; PDB 4NO8 (P30656) &nbsp; `scaffold=FREE`

**Hit:** `CC(C)C[C@H](NC(=O)OCc1ccccc1)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CC(C)C)C(=O)C(=O)Nc1ccccc1`

### GOLD (chair-adjudicated)

- **Intent:** Rebuilt the peptide onto an azido-Phe/aminomethyl-benzyl series with a vinyl sulfone, loading 80 units of TPSA and two basic amines to pull cLogP down 1.2.
- **Analogue:** `CC(C)C[C@H](NC(=O)[C@@H](Cc1ccc(CN)cc1)NC(=O)[C@H](Cc1ccccc1)N=[N+]=[N-])C(=O)N[C@H](C=CS(C)(=O)=O)Cc1ccc(CN)cc1`
- label agreement: `resolved` &nbsp; category: `SCAFFOLD_SWAP`

### CovalentFormer v5 (epoch 1)

- **Intent:** Replaces a deeply buried, non-H-bonding lipophilic cap with a more polar one, cutting cLogP by 2.2.
- **Analogue:** `CC(C)C[C@H](NC(=O)OCc1ccccc1)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](C[C@@H]1CCNC1)C(=O)C(=O)Nc1ccccc1`

### gpt-4o-2024-08-06

- **Intent:** Improve binding affinity by introducing a polar group to interact with nearby residues.
- **Analogue:** `CC(C)C[C@H](NC(=O)OCc1ccccc1)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CC(C)C)C(=O)C(=O)Nc1cc(O)ccc1`

### gpt-5.4

- **Intent:** Increase electrophile reactivity toward Thr1 while preserving the peptidic binding pose by replacing the α-ketoamide warhead with a more activated α-keto carbamate and retaining the hydrophobic side chains.
- **Analogue:** `CC(C)C[C@H](NC(=O)OCc1ccccc1)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CC(C)C)C(=O)C(=O)OCc1ccccc1`

<details><summary>full prompt as fed to every arm (2572 chars)</summary>

```
Covalent hit-to-lead. The pocket below is from this hit's own co-crystal (4NO8), in the reaction frame: the electrophilic carbon is the origin and the attack axis is +z.

Hit: CC(C)C[C@H](NC(=O)OCc1ccccc1)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](CC(C)C)C(=O)C(=O)Nc1ccccc1

COVALENT partner=THR1.OG1 angle=124

LIGAND idx el x y z
  L0   C     4.6   -1.6   -8.5
  L1   O     3.4   -1.9   -8.6
  L2   O     5.3   -1.2   -9.6
  L3   C     4.7   -0.3  -10.5
  L4   C     5.1   -0.6  -11.8
  L5   C     4.6   -1.8  -12.3
  L6   C     4.9   -2.1  -13.7
  L7   C     5.8   -1.3  -14.4
  L8   C     6.2   -0.1  -13.9
  L9   C     5.9    0.2  -12.5
  L10  N     5.2   -1.6   -7.3
  L11  C     4.5   -2.0   -6.0
  L12  C     3.6   -0.9   -5.5
  L13  O     3.9    0.3   -5.6
  L14  C     5.4   -2.4   -4.9
  L15  C     6.3   -3.5   -5.3
  L16  C     7.2   -3.9   -4.1
  L17  C     5.5   -4.8   -5.8
  L18  N     2.5   -1.3   -4.9
  L19  C     1.5   -0.4   -4.3
  L20  C     1.5   -0.7   -2.8
  L21  O     1.5   -1.9   -2.4
  L22  C     0.1   -0.6   -4.9
  L23  C    -0.4    0.6   -5.7
  L24  C     0.4    0.7   -7.0
  L25  C    -1.9    0.4   -6.0
  L26  C     0.0    0.0    0.0  ELEC
  L27  O    -0.5   -1.3   -0.4
  L28  C     1.5    0.2   -0.5
  L29  C     2.2    1.3    0.2
  L30  C     3.6    1.4   -0.3
  L31  C     4.3    2.4    0.6
  L32  C     4.4    0.1   -0.2
  L33  N     1.5    0.4   -2.0
  L34  C    -0.9    1.1   -0.6
  L35  O    -0.6    2.3   -0.7
  L36  C    -3.1    1.4   -1.5
  L37  C    -3.4    2.7   -1.0
  L38  C    -4.4    3.5   -1.6
  L39  C    -5.0    3.0   -2.8
  L40  C    -4.7    1.8   -3.3
  L41  C    -3.7    1.0   -2.7
  L42  N    -2.1    0.6   -1.0
POCKET res num dmin near_x near_y near_z   (20 of 60 nearest residues)
  THR  1      1.4    0.0    0.0    1.4  NUC
  GLY  47     2.6    0.5    4.6   -1.0
  THR  21     2.9    1.5   -4.0   -5.0
  ASP  126    3.0    8.0   -0.3   -7.2
  ALA  49     3.2    4.9    2.7   -3.8
  ALA  27     3.4    5.0   -7.4   -3.7
  SER  131    3.4   -5.5    2.2    1.7
  ALA  20     3.5    3.0   -4.4   -0.5
  ALA  46     3.7    0.9    5.5   -0.1
  MET  45     3.7    5.4    5.1    2.9
  TYR  170    3.8   -2.4   -3.9    1.5
  GLY  48     4.0    3.3    4.2   -4.8
  LYS  33     4.0    2.9   -0.7    3.6
  ARG  19     4.0    2.2   -3.2    1.9
  GLY  130    4.1   -4.3    4.1    2.7
  ALA  22     4.1    2.2   -6.0   -7.9
  VAL  31     4.3    7.3   -1.3    2.6
  CYS  52     4.6    6.0    6.6   -0.4
  ALA  50     4.9    7.7    3.3   -4.6
  SER  130    5.1    9.6    0.4   -2.9

Constraints: scaffold=FREE
Task: propose an analogue.
```

</details>
