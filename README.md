<div align="center">

# The Inside of Reasoning
### Uncovering Algebraic Structure in Bilinear MLPs

**Kaustubh Sharma** and **Aditya Chauhan** · IIT Roorkee

NeusymBridge Workshop @ AAAI 2026

[**Paper (PDF)**](https://cerussite0.github.io/Uncovering-Algebraic-Structure-in-Bilinear-MLPs/paper.pdf) · [**Project page**](https://cerussite0.github.io/Uncovering-Algebraic-Structure-in-Bilinear-MLPs/) · [**Follow-up paper**](https://arxiv.org/abs/2602.05635) · [**Citation**](#citation)

</div>

Two networks can solve the same task and still compute it in very different ways. We train **bilinear** and **ReLU** MLPs on small tasks whose exact solution is a known algebraic operator, extract the operator each network actually learned, and compare it to the ground truth.

<p align="center">
  <img src="assets/relational_multistep.png" width="46%" alt="Multi-step accuracy: the bilinear operator stays exact for 31 steps, the ReLU operator collapses by step 5">
</p>
<p align="center"><em>Both models are trained only on "next entity" and reach 100% accuracy. Compose the learned operator with itself, and the bilinear one stays exact for 31 steps while the ReLU one collapses within 5.</em></p>

## The idea

A bilinear layer replaces the ReLU with an elementwise product of two linear projections:

$$
h = (xW_1) \odot (yW_2), \qquad \ell = hW_{\text{out}}
$$

There is no pointwise nonlinearity, so the network's computation for each output class $k$ can be read directly from the weights as an interaction matrix over input pairs, where $e_a, e_b$ are the token embeddings:

$$
M_k[a,b] = \sum_r (e_a W_1)_r (e_b W_2)_r (W_{\text{out}})_{rk}
$$

For the ReLU baseline, we build the same object by evaluating the logits on every input pair. Both models then go through the same analysis.

## Results

| Task | Metric | Ground truth | Bilinear | ReLU |
|---|---|:---:|:---:|:---:|
| Addition mod 97 | Fourier entropy of $M_k$ | 4.57 | **4.33** | 0.37 |
| Multiplication mod 97 | Effective rank of $M_k$ (99% energy) | – | **16.4 ± 1.0** | 18.0 ± 3.6 |
| Successor on a 400-cycle | Column entropy of $T$ | 0 | **0.74 ± 0.57** | 4.89 ± 0.51 |
| Successor on a 400-cycle | Longest exact composition $T^k$ | all $k$ | **31 steps** | 1 step |

Modular results come from the released models in `weights/`; the relational results come from running notebook 02.

### Modular addition: the Fourier structure is visible

True modular addition is a diagonal band in the Fourier basis. The bilinear model recovers that band, while the ReLU model puts most of its energy into a few isolated frequencies.

<p align="center">
  <img src="assets/addition_fourier_heatmap.png" width="62%" alt="Fourier magnitude of an interaction matrix for the bilinear and ReLU models">
  <img src="assets/addition_fourier_entropy.png" width="34%" alt="Histogram of Fourier entropy per class">
</p>

### Modular multiplication and relational composition

Left: singular values of a multiplication interaction matrix fall off much faster for the bilinear model. Right: on the cycle, the bilinear transition operator has nearly one-hot columns, while the ReLU operator is diffuse.

<p align="center">
  <img src="assets/multiplication_sv_decay.png" width="38%" alt="Singular value decay for class k=40">
  <img src="assets/relational_column_entropy.png" width="52%" alt="Histogram of transition operator column entropies">
</p>

## Getting started

```bash
git clone https://github.com/cerussite0/inside-of-reasoning.git
cd inside-of-reasoning
pip install -r requirements.txt
jupyter notebook notebooks/
```

| Notebook | What it does |
|---|---|
| [`01_modular_arithmetic`](notebooks/01_modular_arithmetic.ipynb) | Trains on addition and multiplication mod 97, extracts $M_k$, and runs the Fourier and SVD analyses |
| [`02_relational_composition`](notebooks/02_relational_composition.ipynb) | Trains on the successor relation, extracts $T$, and measures column entropy and multi-step accuracy |

**To skip training**, set `LOAD_PRETRAINED = True` in the first code cell of notebook 01. It loads the released models and reproduces the modular numbers above. Notebook 02 trains in seconds, so it has no checkpoints. Both run on CPU, though training notebook 01 from scratch is faster on a GPU.

<details>
<summary><b>Training configuration</b></summary>

| | Modular arithmetic | Relational composition |
|---|---|---|
| Embedding / hidden size | 32 / 64 | 32 / 64 |
| Optimizer | Adam, lr 1e-3 | Adam, lr 1e-3 |
| Batch size | 256 | 32 |
| Data | all 97² pairs, 80/20 train/val split | all 400 triples |
| Stopping | val. accuracy > 99.9%, max 2000 epochs | 100% train accuracy, max 400 epochs |
| Seed | 9 | 0 |

These are the notebook defaults. Retraining notebook 01 gives somewhat different numbers from the released models.

</details>

## Repository layout

```
notebooks/   the two experiments
weights/     released modular-arithmetic models (bilinear and ReLU, add and mul)
assets/      figures used in this README
outputs/     figures and models written by the notebooks (git-ignored)
scratch/     early exploratory work, kept for reference
```

## Follow-up work

**[Structural Disentanglement in Bilinear MLPs via Architectural Inductive Bias](https://arxiv.org/abs/2602.05635)**
Ojasva Nema, Kaustubh Sharma, Aditya Chauhan, Parikshit Pareek · arXiv:2602.05635

Takes these observations further: it shows analytically that bilinear parameterizations have a "non-mixing" property under gradient flow, and tests it on modular arithmetic, cyclic reasoning, Lie group dynamics and targeted unlearning.

## Citation

```bibtex
@inproceedings{sharma2026bilinear,
  title        = {The Inside of Reasoning: Uncovering Algebraic Structure in Bilinear MLPs},
  author       = {Sharma, Kaustubh and Chauhan, Aditya},
  booktitle    = {NeusymBridge Workshop (AAAI 2026)},
  year         = {2026},
  organization = {IIT Roorkee}
}

@article{nema2026structural,
  title   = {Structural Disentanglement in Bilinear MLPs via Architectural Inductive Bias},
  author  = {Nema, Ojasva and Sharma, Kaustubh and Chauhan, Aditya and Pareek, Parikshit},
  journal = {arXiv preprint arXiv:2602.05635},
  year    = {2026}
}
```
