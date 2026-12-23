# LOGOS v1.5: Integrating Scientific and Natural Languages in a Unified Foundation Model

<p align="center">
  <img src="pics/logos.png" alt="LOGOS" width="180">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.37338"><img src="pics/technical-report.png" alt="Technical Report" width="120" height="21"></a>&nbsp;
  <a href="https://huggingface.co/LOGOS-Hub/models"><img src="pics/huggingface.png" alt="Hugging Face · LOGOS-Hub" width="184" height="21"></a>&nbsp;
  <a href="https://github.com/LOGOS-Hub/LOGOS-v1.5"><img src="pics/github.png" alt="GitHub · LOGOS" width="120" height="21"></a>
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

These six **scientific-language tasks** correspond to Section 3.1 of the [technical report](https://arxiv.org/abs/2612.37338). Expand a task to view its instruction template.

Replace fields such as `{protein_sequence}` with your own data. Keep the tags in angle brackets as written.

<details>
<summary><strong>01 · Pocket-conditioned ligand design</strong></summary>

**Instruction template**

```text
Propose a small-molecule ligand for the binding pocket of the protein below.
The pocket residues are marked inline and given in SMILES form. Output a single molecule.

Protein (chain {chain_id}) with binding-site residues annotated:
<ProteinS>{annotated_protein}<ProteinE>

Give the ligand as a single SMILES string.
```

</details>

<details>
<summary><strong>02 · Protein ligand-binding site identification</strong></summary>

**Instruction template**

```text
From the sequence alone, predict the residues that line a binding pocket.
The pocket consists of residues that are spatially adjacent in the folded structure but need not be contiguous in sequence. Positions are 1-indexed.

Protein (chain {chain_id}): <ProteinS>{protein_sequence}<ProteinE>

List each binding-site residue by chain, amino acid, and 1-indexed position (e.g., {chain_id}:L15), ordered by position.
```

</details>

<details>
<summary><strong>03 · Retrosynthesis prediction</strong></summary>

**Instruction template**

```text
Suggest reactants that would yield the following product.
Give only one disconnection, not a full route.

Product: <MoleculeS>{product_smiles}<MoleculeE>

List the reactant SMILES strings.
```

</details>

<details>
<summary><strong>04 · Unconditional material generation</strong></summary>

**Instruction template** · No fields to replace

```text
Design a metal–organic framework from scratch.
The framework uses a single type of metal cluster, which may be repeated, together with one or more organic linkers.

Report only the tagged material sequence, ending with <MaterialE>.
```

</details>

<details>
<summary><strong>05 · De novo antibody design from an antigen</strong></summary>

**Instruction template**

```text
Generate the antibody heavy chain sequence of an antibody that interacts with the antigen shown below.
Provide the antibody sequence as a continuous amino acid string without internal region annotations.

Antigen protein: <ProteinS>{antigen_sequence}<ProteinE>

In the Answer: line, enclose the antibody heavy chain sequence between <AntibodyS> and <AntibodyE>.
```

</details>

<details>
<summary><strong>06 · Antigen-conditioned CDR design</strong></summary>

**Instruction template**

```text
Given the antigen and the antibody heavy-chain framework below, generate the three complementarity-determining regions.
The <CDR> placeholders occur in CDR1-to-CDR3 order; retain all unmasked framework residues.

Antigen protein: <ProteinS>{antigen_sequence}<ProteinE>
Antibody framework: <AntibodyS>{framework_1}<CDR>{framework_2}<CDR>{framework_3}<CDR>{framework_4}<AntibodyE>

Output only one tagged heavy chain; delimit CDR1, CDR2, and CDR3 with <H1S>/<H1E>, <H2S>/<H2E>, and <H3S>/<H3E>.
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

EM means exact match. For DNA and RNA annotation, full JSON EM requires the coordinates, labels, and sequence fields to match the reference.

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

Given that the foundation models results from extensive optimization with proprietary data and compute, fully recovering their general capabilities remains a substantial challenge. Nevertheless, under limited resources, our approach recovers target general capabilities within a competitive range, incurring an average reduction of approximately 6 percentage points while endowing the model with strong specialized scientific capabilities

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
