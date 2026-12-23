# LOGOS v1.5: Integrating Scientific and Natural Languages in a Unified Foundation Model

<p align="center">
  <img src="pics/logos.png" alt="LOGOS" width="180">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.37338"><img src="pics/technical-report.png" alt="Technical Report" width="120" height="21"></a>&nbsp;
  <a href="https://huggingface.co/LOGOS-Hub/LOGOSv1.5"><img src="pics/huggingface.png" alt="Hugging Face · LOGOS-Hub" width="184" height="21"></a>&nbsp;
  <a href="https://github.com/LOGOS-Hub/LOGOS"><img src="pics/github.png" alt="GitHub · LOGOS" width="120" height="21"></a>
</p>

<p align="center">
  <a href="#task-templates"><img src="pics/task-templates.png" alt="Task Templates" width="114" height="21"></a>&nbsp;
  <a href="#evaluation"><img src="pics/evaluation.png" alt="Evaluation" width="88" height="21"></a>&nbsp;
  <a href="#citation"><img src="pics/citation.png" alt="Citation" width="73" height="21"></a>&nbsp;
  <a href="#contact"><img src="pics/contact.png" alt="Contact" width="72" height="21"></a>
</p>

## Overview

In [LOGOS v1](https://huggingface.co/LOGOS-Hub/LOGOS-8B) (*Language Of Generative Objects in Science*), we used a unified scientific grammar to represent proteins, small molecules, chemical reactions, and materials as sequences the model could learn from directly.

With LOGOS v1.5, we asked a broader question. **Can a large language model learn the skills of specialist models directly from scientific sequences while retaining its general language abilities?**

We tested this idea in two ways. First, we evaluated whether a single model could match specialists across a range of scientific sequence modeling tasks while retaining its ability to understand and generate natural language. Second, we tested whether patterns learned from those sequences helped the model answer scientific questions posed in natural language.

We built LOGOS v1.5 on **Qwen3.5-35B-A3B**, with a shared vocabulary and a single set of model parameters for scientific and natural language. Alongside separate streams of native scientific sequences and general text, we trained the model on paired examples that represent the same scientific object in both languages. We also extended the unified scientific grammar to cover **DNA and RNA**.

### Pre-training data construction and composition

<p align="center">
  <img src="pics/overview.png" alt="LOGOS v1.5 draws on two source corpora, shares a vocabulary across scientific sequences and text, and trains on four data streams before joint fine-tuning." width="100%">
</p>

*Figure 2 from the technical report.*

We drew on two corpora totaling **394.38 billion tokens**. The percentages in Figure 2a describe the composition of each corpus before sampling.

- **General corpus (250B tokens)** — mathematics (35.1%), general text (30.8%), code (22.3%), STEM (8.4%), and other sources (3.4%).
- **Scientific corpus (144.38B tokens)** — scientific question–answer pairs (35.2%), scientific entities (33.7%), object descriptions (25.6%), and scientific papers (5.5%).

Of the **four pre-training streams** in Figure 2c, one contains general text and another contains native scientific sequences. The other two connect scientific and natural language through the shared vocabulary shown in Figure 2b.

- **Q&A stream.** We turned scientific records into three-part examples. Each starts with a natural-language prompt, followed by one or more statements in LOGOS grammar and a plain-text or structured answer.
- **Free-text stream.** We started with scientific prose and marked embedded entities such as proteins and molecules with the same boundary tokens used for standalone sequences.

## Task Templates

These six **scientific-language tasks** correspond to Section 3.1 of the [technical report](https://arxiv.org/abs/2612.37338). Expand a task to see the instruction template and a complete training example.

Replace fields such as `{protein_sequence}` with your own data. Keep the tags in angle brackets as written. The **reference outputs** are training targets. Generated responses may differ.

<details>
<summary><strong>01 · Pocket-conditioned ligand design</strong></summary>

In this example, each pocket residue appears as a SMILES string between `<PocketS>` and `<PocketE>`. The reference pairs the annotated protein with a ligand, then gives the ligand alone on the `Answer:` line.

**Instruction template**

```text
Propose a small-molecule ligand for the binding pocket of the protein below.
The pocket residues are marked inline and given in SMILES form. Output a single molecule.

Protein (chain {chain_id}) with binding-site residues annotated:
<ProteinS>{annotated_protein}<ProteinE>

Give the ligand as a single SMILES string.
```

**Example instruction**

```text
Propose a small-molecule ligand for the binding pocket of the protein below.
The pocket residues are marked inline and given in SMILES form. Output a single molecule.

Protein (chain R) with binding-site residues annotated:
<ProteinS>ATVQQLEGR<PocketS>C1=CC=C2C(=C1)C(=CN2)C[C@@H](C(=O)O)N<PocketE>R<PocketS>CC(C)C[C@@H](C(=O)O)N<PocketE>VD<PocketS>C([C@@H](C(=O)O)N)O<PocketE>KG<PocketS>C1=CC=C(C=C1)C[C@@H](C(=O)O)N<PocketE>DE<PocketS>C1=CC(=CC=C1C[C@@H](C(=O)O)N)O<PocketE><PocketS>CSCC[C@@H](C(=O)O)N<PocketE>KE<PocketS>CC(C)C[C@@H](C(=O)O)N<PocketE>G<PocketS>CC(C)[C@@H](C(=O)O)N<PocketE><PocketS>C(C(=O)O)N<PocketE>I<PocketS>C[C@@H](C(=O)O)N<PocketE><PocketS>CC(C)C[C@@H](C(=O)O)N<PocketE><PocketS>C(C[C@@H](C(=O)O)N)CN=C(N)N<PocketE><PocketS>C(CCN)C[C@@H](C(=O)O)N<PocketE><PocketS>CSCC[C@@H](C(=O)O)N<PocketE><PocketS>C(C(=O)O)N<PocketE><PocketS>C[C@@H](C(=O)O)N<PocketE><PocketS>CSCC[C@@H](C(=O)O)N<PocketE><PocketS>C[C@@H](C(=O)O)N<PocketE><PocketS>C(CCN)C[C@@H](C(=O)O)N<PocketE><PocketS>C1C[C@H](NC1)C(=O)O<PocketE><PocketS>C([C@@H](C(=O)O)N)C(=O)O<PocketE><PocketS>C([C@@H](C(=O)O)N)S<PocketE><PocketS>CC[C@H](C)[C@@H](C(=O)O)N<PocketE>ITCDGKNLT<PocketS>CC[C@H](C)[C@@H](C(=O)O)N<PocketE><PocketS>C(CCN)C[C@@H](C(=O)O)N<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C(CC(=O)O)[C@@H](C(=O)O)N<PocketE><PocketS>C([C@@H](C(=O)O)N)O<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>CC(C)C[C@@H](C(=O)O)N<PocketE><PocketS>C(CCN)C[C@@H](C(=O)O)N<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE>Q<PocketS>C1=CC=C(C=C1)C[C@@H](C(=O)O)N<PocketE>SCTLGEKFE<PocketS>C(CC(=O)O)[C@@H](C(=O)O)N<PocketE>T<PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C[C@@H](C(=O)O)N<PocketE><PocketS>C([C@@H](C(=O)O)N)C(=O)O<PocketE><PocketS>C(C(=O)O)N<PocketE><PocketS>C(C[C@@H](C(=O)O)N)CN=C(N)N<PocketE>KTQTVCNFTDGALV<PocketS>C(CC(=O)N)[C@@H](C(=O)O)N<PocketE>H<PocketS>C(CC(=O)N)[C@@H](C(=O)O)N<PocketE>EWDGKE<PocketS>C([C@@H](C(=O)O)N)O<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>CC[C@H](C)[C@@H](C(=O)O)N<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C(C[C@@H](C(=O)O)N)CN=C(N)N<PocketE>KLKDGKLV<PocketS>CC(C)[C@@H](C(=O)O)N<PocketE><PocketS>C(CC(=O)O)[C@@H](C(=O)O)N<PocketE><PocketS>C([C@@H](C(=O)O)N)S<PocketE><PocketS>CC(C)[C@@H](C(=O)O)N<PocketE>MNNVT<PocketS>C([C@@H](C(=O)O)N)S<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C(C[C@@H](C(=O)O)N)CN=C(N)N<PocketE>I<PocketS>C1=CC(=CC=C1C[C@@H](C(=O)O)N)O<PocketE>EKVE<ProteinE>

Give the ligand as a single SMILES string.
```

**Reference output**

```text
<LOGOS><ProteinS>ATVQQLEGR<PocketS>C1=CC=C2C(=C1)C(=CN2)C[C@@H](C(=O)O)N<PocketE>R<PocketS>CC(C)C[C@@H](C(=O)O)N<PocketE>VD<PocketS>C([C@@H](C(=O)O)N)O<PocketE>KG<PocketS>C1=CC=C(C=C1)C[C@@H](C(=O)O)N<PocketE>DE<PocketS>C1=CC(=CC=C1C[C@@H](C(=O)O)N)O<PocketE><PocketS>CSCC[C@@H](C(=O)O)N<PocketE>KE<PocketS>CC(C)C[C@@H](C(=O)O)N<PocketE>G<PocketS>CC(C)[C@@H](C(=O)O)N<PocketE><PocketS>C(C(=O)O)N<PocketE>I<PocketS>C[C@@H](C(=O)O)N<PocketE><PocketS>CC(C)C[C@@H](C(=O)O)N<PocketE><PocketS>C(C[C@@H](C(=O)O)N)CN=C(N)N<PocketE><PocketS>C(CCN)C[C@@H](C(=O)O)N<PocketE><PocketS>CSCC[C@@H](C(=O)O)N<PocketE><PocketS>C(C(=O)O)N<PocketE><PocketS>C[C@@H](C(=O)O)N<PocketE><PocketS>CSCC[C@@H](C(=O)O)N<PocketE><PocketS>C[C@@H](C(=O)O)N<PocketE><PocketS>C(CCN)C[C@@H](C(=O)O)N<PocketE><PocketS>C1C[C@H](NC1)C(=O)O<PocketE><PocketS>C([C@@H](C(=O)O)N)C(=O)O<PocketE><PocketS>C([C@@H](C(=O)O)N)S<PocketE><PocketS>CC[C@H](C)[C@@H](C(=O)O)N<PocketE>ITCDGKNLT<PocketS>CC[C@H](C)[C@@H](C(=O)O)N<PocketE><PocketS>C(CCN)C[C@@H](C(=O)O)N<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C(CC(=O)O)[C@@H](C(=O)O)N<PocketE><PocketS>C([C@@H](C(=O)O)N)O<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>CC(C)C[C@@H](C(=O)O)N<PocketE><PocketS>C(CCN)C[C@@H](C(=O)O)N<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE>Q<PocketS>C1=CC=C(C=C1)C[C@@H](C(=O)O)N<PocketE>SCTLGEKFE<PocketS>C(CC(=O)O)[C@@H](C(=O)O)N<PocketE>T<PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C[C@@H](C(=O)O)N<PocketE><PocketS>C([C@@H](C(=O)O)N)C(=O)O<PocketE><PocketS>C(C(=O)O)N<PocketE><PocketS>C(C[C@@H](C(=O)O)N)CN=C(N)N<PocketE>KTQTVCNFTDGALV<PocketS>C(CC(=O)N)[C@@H](C(=O)O)N<PocketE>H<PocketS>C(CC(=O)N)[C@@H](C(=O)O)N<PocketE>EWDGKE<PocketS>C([C@@H](C(=O)O)N)O<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>CC[C@H](C)[C@@H](C(=O)O)N<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C(C[C@@H](C(=O)O)N)CN=C(N)N<PocketE>KLKDGKLV<PocketS>CC(C)[C@@H](C(=O)O)N<PocketE><PocketS>C(CC(=O)O)[C@@H](C(=O)O)N<PocketE><PocketS>C([C@@H](C(=O)O)N)S<PocketE><PocketS>CC(C)[C@@H](C(=O)O)N<PocketE>MNNVT<PocketS>C([C@@H](C(=O)O)N)S<PocketE><PocketS>C[C@H]([C@@H](C(=O)O)N)O<PocketE><PocketS>C(C[C@@H](C(=O)O)N)CN=C(N)N<PocketE>I<PocketS>C1=CC(=CC=C1C[C@@H](C(=O)O)N)O<PocketE>EKVE<ProteinE><MoleculeS>Clc1ccc2nc(N3CCCCC3)c(-c3nnn[nH]3)c(-c3ccccc3)c2c1<MoleculeE></LOGOS>
Answer: <MoleculeS>Clc1ccc2nc(N3CCCCC3)c(-c3nnn[nH]3)c(-c3ccccc3)c2c1<MoleculeE>
```

</details>

<details>
<summary><strong>02 · Protein ligand-binding site identification</strong></summary>

This example uses the same protein as task 01, with the pocket annotations removed. The reference uses `<Search>` to mark the pocket and lists 55 residues by chain, amino acid, and 1-based position.

**Instruction template**

```text
From the sequence alone, predict the residues that line a binding pocket.
The pocket consists of residues that are spatially adjacent in the folded structure but need not be contiguous in sequence. Positions are 1-indexed.

Protein (chain {chain_id}): <ProteinS>{protein_sequence}<ProteinE>

List each binding-site residue by chain, amino acid, and 1-indexed position (e.g., {chain_id}:L15), ordered by position.
```

**Example instruction**

```text
From the sequence alone, predict the residues that line a binding pocket.
The pocket consists of residues that are spatially adjacent in the folded structure but need not be contiguous in sequence. Positions are 1-indexed.

Protein (chain R): <ProteinS>ATVQQLEGRWRLVDSKGFDEYMKELGVGIALRKMGAMAKPDCIITCDGKNLTIKTESTLKTTQFSCTLGEKFEETTADGRKTQTVCNFTDGALVQHQEWDGKESTITRKLKDGKLVVECVMNNVTCTRIYEKVE<ProteinE>

List each binding-site residue by chain, amino acid, and 1-indexed position (e.g., R:L15), ordered by position.
```

**Reference output**

```text
<LOGOS><ProteinS>ATVQQLEGRWRLVDSKGFDEYMKELGVGIALRKMGAMAKPDCIITCDGKNLTIKTESTLKTTQFSCTLGEKFEETTADGRKTQTVCNFTDGALVQHQEWDGKESTITRKLKDGKLVVECVMNNVTCTRIYEKVE<ProteinE><Search><ProteinS>ATVQQLEGR<PocketS>W<PocketE>R<PocketS>L<PocketE>VD<PocketS>S<PocketE>KG<PocketS>F<PocketE>DE<PocketS>Y<PocketE><PocketS>M<PocketE>KE<PocketS>L<PocketE>G<PocketS>V<PocketE><PocketS>G<PocketE>I<PocketS>A<PocketE><PocketS>L<PocketE><PocketS>R<PocketE><PocketS>K<PocketE><PocketS>M<PocketE><PocketS>G<PocketE><PocketS>A<PocketE><PocketS>M<PocketE><PocketS>A<PocketE><PocketS>K<PocketE><PocketS>P<PocketE><PocketS>D<PocketE><PocketS>C<PocketE><PocketS>I<PocketE>ITCDGKNLT<PocketS>I<PocketE><PocketS>K<PocketE><PocketS>T<PocketE><PocketS>E<PocketE><PocketS>S<PocketE><PocketS>T<PocketE><PocketS>L<PocketE><PocketS>K<PocketE><PocketS>T<PocketE><PocketS>T<PocketE>Q<PocketS>F<PocketE>SCTLGEKFE<PocketS>E<PocketE>T<PocketS>T<PocketE><PocketS>A<PocketE><PocketS>D<PocketE><PocketS>G<PocketE><PocketS>R<PocketE>KTQTVCNFTDGALV<PocketS>Q<PocketE>H<PocketS>Q<PocketE>EWDGKE<PocketS>S<PocketE><PocketS>T<PocketE><PocketS>I<PocketE><PocketS>T<PocketE><PocketS>R<PocketE>KLKDGKLV<PocketS>V<PocketE><PocketS>E<PocketE><PocketS>C<PocketE><PocketS>V<PocketE>MNNVT<PocketS>C<PocketE><PocketS>T<PocketE><PocketS>R<PocketE>I<PocketS>Y<PocketE>EKVE<ProteinE></LOGOS>
Answer: R:W10, R:L12, R:S15, R:F18, R:Y21, R:M22, R:L25, R:V27, R:G28, R:A30, R:L31, R:R32, R:K33, R:M34, R:G35, R:A36, R:M37, R:A38, R:K39, R:P40, R:D41, R:C42, R:I43, R:I53, R:K54, R:T55, R:E56, R:S57, R:T58, R:L59, R:K60, R:T61, R:T62, R:F64, R:E74, R:T76, R:A77, R:D78, R:G79, R:R80, R:Q95, R:Q97, R:S104, R:T105, R:I106, R:T107, R:R108, R:V117, R:E118, R:C119, R:V120, R:C126, R:T127, R:R128, R:Y130
```

</details>

<details>
<summary><strong>03 · Retrosynthesis prediction</strong></summary>

The example shows one disconnection. The `<ReverseReact>` tag separates the product from two reactants, each in its own `<MoleculeS>` and `<MoleculeE>` pair.

**Instruction template**

```text
Suggest reactants that would yield the following product.
Give only one disconnection, not a full route.

Product: <MoleculeS>{product_smiles}<MoleculeE>

List the reactant SMILES strings.
```

**Example instruction**

```text
Suggest reactants that would yield the following product.
Give only one disconnection, not a full route.

Product: <MoleculeS>CC(C)OC(=O)c1ccccc1S<MoleculeE>

List the reactant SMILES strings.
```

**Reference output**

```text
<LOGOS><MoleculeS>CC(C)OC(=O)c1ccccc1S<MoleculeE><ReverseReact><MoleculeS>CC(C)O<MoleculeE><MoleculeS>O=C(O)c1ccccc1S<MoleculeE></LOGOS>
Answer: <MoleculeS>CC(C)O<MoleculeE><MoleculeS>O=C(O)c1ccccc1S<MoleculeE>
```

</details>

<details>
<summary><strong>04 · Unconditional material generation</strong></summary>

The instruction specifies the format and leaves the choice of components open. Here `Answer:` comes first. The tagged material contains one metal cluster and three organic linkers.

**Instruction template** · No fields to replace

```text
Design a metal–organic framework from scratch.
The framework uses a single type of metal cluster, which may be repeated, together with one or more organic linkers.

Report only the tagged material sequence, ending with <MaterialE>.
```

**Reference output**

```text
Answer: <LOGOS><MaterialS><MetalS>[Cu+][Cu+]<MetalE><MoleculeS>Nc1cncc(N)c1-c1ccc(-c2c(N)cncc2N)cc1<MoleculeE><MoleculeS>Nc1cc(C(=O)[O-])cc(N)c1C#Cc1c(N)cc(C(=O)[O-])cc1N<MoleculeE><MoleculeS>Nc1cc(C(=O)[O-])cc(N)c1-c1ccc(-c2c(N)cc(C(=O)[O-])cc2N)cc1<MoleculeE><MaterialE></LOGOS>
```

</details>

<details>
<summary><strong>05 · De novo antibody design from an antigen</strong></summary>

The antigen is the only sequence in the instruction. The reference gives the full antibody heavy chain as a continuous sequence without internal region tags.

**Instruction template**

```text
Generate the antibody heavy chain sequence of an antibody that interacts with the antigen shown below.
Provide the antibody sequence as a continuous amino acid string without internal region annotations.

Antigen protein: <ProteinS>{antigen_sequence}<ProteinE>

In the Answer: line, enclose the antibody heavy chain sequence between <AntibodyS> and <AntibodyE>.
```

**Example instruction**

```text
Generate the antibody heavy chain sequence of an antibody that interacts with the antigen shown below.
Provide the antibody sequence as a continuous amino acid string without internal region annotations.

Antigen protein: <ProteinS>KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL<ProteinE>

In the Answer: line, enclose the antibody heavy chain sequence between <AntibodyS> and <AntibodyE>.
```

**Reference output**

```text
<LOGOS><ProteinS>KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL<ProteinE><AntibodyS>DVQLQESGPSLVKPSQTLSLTCSVTGDSITSDYWSWIRKFPGNRLEYMGYVSYSGSTYYNPSLKSRISITRDTSKNQYYLDLNSVTTEDTATYYCANWDGDYWGQGTLVTVSAA<AntibodyE></LOGOS>
Answer: <AntibodyS>DVQLQESGPSLVKPSQTLSLTCSVTGDSITSDYWSWIRKFPGNRLEYMGYVSYSGSTYYNPSLKSRISITRDTSKNQYYLDLNSVTTEDTATYYCANWDGDYWGQGTLVTVSAA<AntibodyE>
```

</details>

<details>
<summary><strong>06 · Antigen-conditioned CDR design</strong></summary>

This example uses the same antigen and reference heavy chain as task 05. The framework contains three `<CDR>` markers. The reference includes two `<LOGOS>` statements and marks H1, H2, and H3 separately in the final answer.

**Instruction template**

```text
Given the antigen and the antibody heavy-chain framework below, generate the three complementarity-determining regions.
The <CDR> placeholders occur in CDR1-to-CDR3 order; retain all unmasked framework residues.

Antigen protein: <ProteinS>{antigen_sequence}<ProteinE>
Antibody framework: <AntibodyS>{framework_1}<CDR>{framework_2}<CDR>{framework_3}<CDR>{framework_4}<AntibodyE>

Output only one tagged heavy chain; delimit CDR1, CDR2, and CDR3 with <H1S>/<H1E>, <H2S>/<H2E>, and <H3S>/<H3E>.
```

**Example instruction**

```text
Given the antigen and the antibody heavy-chain framework below, generate the three complementarity-determining regions.
The <CDR> placeholders occur in CDR1-to-CDR3 order; retain all unmasked framework residues.

Antigen protein: <ProteinS>KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL<ProteinE>
Antibody framework: <AntibodyS>DVQLQESGPSLVKPSQTLSLTCSVT<CDR>WSWIRKFPGNRLEYMGY<CDR>YYNPSLKSRISITRDTSKNQYYLDLNSVTTEDTATYYC<CDR>WGQGTLVTVSAA<AntibodyE>

Output only one tagged heavy chain; delimit CDR1, CDR2, and CDR3 with <H1S>/<H1E>, <H2S>/<H2E>, and <H3S>/<H3E>.
```

**Reference output**

```text
<LOGOS><ProteinS>KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL<ProteinE><AntibodyS>DVQLQESGPSLVKPSQTLSLTCSVT<CDR>WSWIRKFPGNRLEYMGY<CDR>YYNPSLKSRISITRDTSKNQYYLDLNSVTTEDTATYYC<CDR>WGQGTLVTVSAA<AntibodyE></LOGOS>
<LOGOS><AntibodyS>DVQLQESGPSLVKPSQTLSLTCSVT<CDR>WSWIRKFPGNRLEYMGY<CDR>YYNPSLKSRISITRDTSKNQYYLDLNSVTTEDTATYYC<CDR>WGQGTLVTVSAA<AntibodyE><Recover><AntibodyS>DVQLQESGPSLVKPSQTLSLTCSVT<H1S>GDSITSDY<H1E>WSWIRKFPGNRLEYMGY<H2S>VSYSGST<H2E>YYNPSLKSRISITRDTSKNQYYLDLNSVTTEDTATYYC<H3S>ANWDGDY<H3E>WGQGTLVTVSAA<AntibodyE></LOGOS>
Answer: <AntibodyS>DVQLQESGPSLVKPSQTLSLTCSVT<H1S>GDSITSDY<H1E>WSWIRKFPGNRLEYMGY<H2S>VSYSGST<H2E>YYNPSLKSRISITRDTSKNQYYLDLNSVTTEDTATYYC<H3S>ANWDGDY<H3E>WGQGTLVTVSAA<AntibodyE>
```

</details>

## Evaluation

We evaluated the same post-trained checkpoint on **6 scientific-language tasks, 9 natural-language scientific tasks, and 8 general-language benchmarks**. The results below give one metric per task from Tables 3–5 of the technical report. Appendix B describes the evaluation protocols.

<p align="center">
  <img src="pics/benchmarks.png" alt="Benchmark comparison across the three evaluation groups. Dark purple denotes LOGOS v1.5. The tables below give scores in their original units." width="100%">
</p>

*Figure 1 from the technical report.*

### Scientific-language tasks

| Task | Metric | LOGOS v1-8B | LOGOS v1.5 |
| --- | --- | ---: | ---: |
| Pocket-conditioned ligand design | PDBBind Vina score (kcal/mol) ↓ | −7.76 | **−7.91** |
| Protein binding-site identification | COACH420 Top-n hit rate | 66.5% | **70.8%** |
| Retrosynthesis prediction | USPTO-50K Top-1 accuracy | 74.8% | **76.5%** |
| Metal–organic framework generation | Valid, novel, and unique (VNU) rate | 39.02% | **53.39%** |
| De novo antibody design from an antigen | CDR3 sequence identity | — | **25.14%** |
| Antigen-conditioned CDR design | CDR-H3 amino acid recovery | — | **57.52%** |

Lower Vina scores are better. Dashes mark settings outside the v1 grammar. For binding-site identification, LOGOS receives only the amino acid sequence. The evaluator uses structural coordinates to score the predicted sites.

### Natural-language scientific tasks

Each task in **TheBioCollection** has 100 test items. EM means exact match. For DNA and RNA annotation, full JSON EM requires the coordinates, labels, and sequence fields to match the reference.

| Task | Metric | Qwen3.5-35B-A3B | LOGOS v1.5 |
| --- | --- | ---: | ---: |
| Molecule description to SMILES | Morgan Tanimoto similarity | 0.2545 | **0.2829** |
| Molecule recognition | Both fields EM | 28% | **50%** |
| Forward synthesis | Canonical product EM | 2% | **64%** |
| Protein binder design | Mean ipTM | 0.2040 | **0.4056** |
| Candidate cis-regulatory element annotation | Full JSON EM | 1% | **26%** |
| Open chromatin annotation | Full JSON EM | 0% | **37%** |
| Splice-site annotation | Full JSON EM | 10% | **100%** |
| Rfam family annotation | Full JSON EM | 5% | **92%** |
| tRNA anticodon annotation | Full JSON EM | 2% | **87%** |

Morgan Tanimoto measures fingerprint similarity over valid molecule pairs. The mean ipTM measures confidence in the predicted interface for complexes with a structure prediction.

**How much does pairing scientific sequences with questions help?** In a separate ablation (Table 2), adding these records raised full JSON EM from **45% to 87%** on tRNA anticodon annotation and from **65% to 92%** on Rfam annotation.

### General-language benchmarks

| Benchmark | Qwen3.5-35B-A3B | LOGOS v1.5 |
| --- | ---: | ---: |
| GSM8K | 95.45 | 95.68 |
| MATH-500 | 96.80 | 97.60 |
| HumanEval | 94.51 | 80.49 |
| IFEval | 86.14 | 73.75 |
| MMLU-Pro | 83.87 | 79.56 |
| GPQA-Diamond | 82.83 | 71.21 |
| PubMedQA | 81.10 | 73.80 |
| SciFact | 82.60 | 79.94 |
| **Unweighted mean** | **87.91** | **81.50** |

LOGOS v1.5 scored slightly above the base model on both math benchmarks. Its eight-benchmark mean was **6.41 points lower**, with the largest gaps on code generation and instruction following.

## Model Architecture and Training

We developed LOGOS v1.5 at Token Foundry, Alibaba Token Hub, using [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) as the backbone. This mixture-of-experts model has approximately **35 billion total parameters** and **3 billion active per token**. We retained the base vocabulary and pretrained embeddings, initializing only the new scientific token embeddings from scratch.

- **Continued pre-training.** The model predicts the next token across four data streams covering native scientific sequences, general text, scientific question–answer pairs, and prose with tagged scientific objects. A learning-rate annealing phase completes this stage.
- **Joint post-training.** One epoch of supervised fine-tuning combines scientific sequence generation and transformation, scientific tasks expressed in natural language, and general instruction following and reasoning. Scientific self-distillation adds candidates generated by LOGOS v1-8B and filtered using task-specific metrics.

The source corpora contain **144.38 billion scientific tokens** and **250 billion general-domain tokens** before sampling. Scientific sources include NCBI RefSeq, UniRef90, Observed Antibody Space, PubChemQC, the Open Reaction Database, the Protein Data Bank, and the MOF Database. The general corpus includes mathematics, code, STEM, and general text. See Appendix A for data sources and Appendix E for training settings.

Both stages used BF16 precision, AdamW, a global batch size of 256, and a maximum **training** sequence length of 32,768 tokens.

## Intended Use and Limitations

LOGOS v1.5 is intended for scientific research, hypothesis generation, and evaluation of models that work with scientific sequences and text.

- **Validate predictions independently.** Performance can vary for underrepresented sequences and structures. Docking scores and structural confidence metrics such as ipTM cannot establish binding affinity, biological activity, or safety. Do not rely on model outputs alone for clinical or other high-stakes decisions.
- **Use responsibly.** Assess risks, obtain appropriate expert review, and follow applicable laws and institutional biosafety and biosecurity requirements. Do not use the model or its outputs to develop biological or chemical weapons, increase pathogen hazards, bypass safeguards, or endanger people or the environment.

## Citation

If you use LOGOS v1.5 in your research, please cite the [technical report](https://arxiv.org/abs/2612.37338).

```bibtex
@techreport{liu2026logosv15,
  title       = {{LOGOS v1.5}: Integrating Scientific and Natural Languages
                 in a Unified Foundation Model},
  author      = {Yurou Liu and Mingyang Li and Kun Fu and Yunzhi Yao and
                 Yong He and Haiyang Bian and Yiming Dong and Bing Su and
                 Ji-Rong Wen and Jieping Ye and Zheng Wang},
  institution = {Alibaba Token Hub, Alibaba Group and
                 Gaoling School of Artificial Intelligence,
                 Renmin University of China},
  year        = {2026},
  month       = dec,
  url         = {https://arxiv.org/abs/2612.37338}
}
```

## License

The LOGOS v1.5 model weights are released under the [Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Contact

If you’d like to learn more about LOGOS or discuss how it could support your research, please get in touch. We warmly welcome wet-lab collaborations to further validate and advance this work together!

- **Mingyang Li** · [sangheng.lmy@alibaba-inc.com](mailto:sangheng.lmy@alibaba-inc.com)
- **Yurou Liu** · [yurouliu99@gmail.com](mailto:yurouliu99@gmail.com)
