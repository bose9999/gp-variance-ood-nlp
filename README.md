# When a GP's total variance points the wrong way

Out-of-scope detection in intent classification, with a sparse variational Gaussian process (GP) head on a
fine-tuned text encoder (CLINC150 and BANKING77, 30% of intents hidden).

**Question.** A GP's predictive variance should be higher for inputs it has not seen. Here it is often *lower*.
When does this happen, and why?

## What was found

Out-of-scope here means the hidden intents. AUROC 0.5 is guessing; below 0.5 means unfamiliar queries look
*more* certain than familiar ones.

| | CLINC150 | BANKING77 |
|---|---|---|
| Total variance, fine-tuned encoder (MiniLM and BERT) | 0.20 | 0.27 |
| Total variance, MiniLM without fine-tuning | 0.52 | 0.51 |
| Conditional part only, fine-tuned | 0.94 | 0.86 to 0.88 |
| 5-nearest-neighbour baseline | 0.95 | 0.90 |

- The inversion comes with fine-tuning. An added residual block and more epochs make it stronger; neither is needed.
- It develops during GP training, within the first 5 epochs. It comes from the learned (posterior) part of the
  variance outweighing the conditional part.
- Removing each query's distance from the training centre takes away most of it (AUROC 0.46 to 0.47), not all.
- A full-covariance variational posterior does not remove it.
- **No GP variant here beats the nearest-neighbour or Mahalanobis baselines on average.**

The full cause is **not** established. Scoring with the conditional part alone is not new: Popescu et al.
([2206.13346](https://arxiv.org/abs/2206.13346), [2010.14877](https://arxiv.org/abs/2010.14877)) call it
distributional uncertainty.

## Derivation

[`followup/derivation_and_survey.md`](followup/derivation_and_survey.md) shows that, for a Matern-5/2 kernel, a
Gaussian likelihood and very long lengthscales, the variance becomes squared distance from the training centre.
It explains the mechanism in a limiting case. It applies a known limit (Barthelmé et al.,
[2201.01074](https://arxiv.org/abs/2201.01074)) with a short expansion, and it does not prove anything about the
trained softmax GP, which is not in that limit. `followup/proof_check.py` checks the formula numerically.

## Layout

The two parts are kept separate:

- **`course_project/`**: the original course project (CSCI 6509).
- **`followup/`**: further work done **after** the course was submitted, which was not part of it. The findings and
  derivation above come from this follow-up.

Result tables are saved as `results_*.csv` next to the code, so nothing needs rerunning to read them.

### Course project (`course_project/`)

| File | Contents |
|---|---|
| `A_two_moons.ipynb` | Toy demo of the uncertainty plots |
| `B_intent_heldout.ipynb` | Softmax and ensemble baselines with held-out intents |
| `D_gp_heads.ipynb` | GP and deep GP heads on frozen embeddings |
| `E_finetune_encoders.ipynb` | Fine-tuned encoders, with and without spectral normalisation |
| `F_control_and_ensemble.ipynb` | Control for the extra block; deep ensemble |
| `G_gp_score_checks.ipynb` | GP scores and variance decomposition |
| `H_figures.ipynb`, `H_lean.ipynb` | Figures (`figs/`) |
| `utils.py`, `gp_heads.py`, `finetune.py`, `figures.py` | Shared code |

### Follow-up: main results (`followup/`)

| Script | Question |
|---|---|
| `mahalanobis.py`, `banking.py`, `banking_long.py` | Baselines and a second dataset |
| `encoder_bert.py` | Second encoder |
| `exp1_untuned.py` | Does it appear without fine-tuning? |
| `exp2_finetune.py` | Which part of fine-tuning matters? |
| `exp3b_epochs.py` | When during GP training does it appear? |
| `test_ratio.py` | Conditional part and ratio as scores |

### Follow-up: explanations tested

| Script | Idea | Outcome |
|---|---|---|
| `explain.py` | Softmax curvature weighting | Not supported |
| `spread.py` | Similarity to many intents | Not supported |
| `strength.py` | How strongly the data constrain the posterior | Exploratory |
| `lengthscale.py` | Learned lengthscales | Exploratory |
| `linear_check.py`, `centre.py`, `norm_check.py` | Distance from the training centre | Associated with the inversion |
| `intervention.py` | Remove that distance and retrain | Removes most of it; both predictions narrowly failed |
| `test_a.py` | Per-dimension lengthscales bring it back | Rejected |
| `test_b1.py`, `test_b3.py` | Class directions | Premise holds; explanation not supported |
| `test_blend.py` | Convexity argument | Its assumption does not hold |
| `exp3_freeze.py` | Freeze parts of the GP | Inducing points account for part of it (one split) |

### Follow-up: checks

| Script | Checks |
|---|---|
| `gpytorch_check.py` | The GP code against GPyTorch |
| `fullcov.py`, `fullcov_long.py` | Full-covariance posterior |
| `sweep.py`, `sweep_long.py`, `splits.py`, `summarize_splits.py` | Inducing points, training length, splits |
| `proof_check.py`, `time_it.py` | Derivation and timing |

Success criteria written before running are in
[`followup/PLAN_experiments.md`](followup/PLAN_experiments.md) and in the script headers. Failed tests are kept.

## Running it

Developed on Windows with Python 3.10 and a 4 GB GPU. Two environments were used:
`requirements.txt` (notebooks E to H and `followup/`) and `requirements-dgp.txt` (notebooks A to D).
Datasets and encoders download from Hugging Face.

Cached features and model checkpoints are not included (several GB). To rebuild them:

1. In `course_project/`, run notebooks B, D, E, then G (writes `features/` and `checkpoints/` there).
2. In `followup/`, run `python banking.py 0 1 2 3 4` (writes `features_banking/`).
3. For the BERT results, have `bert-base-uncased` downloaded, then run `python encoder_bert.py gp`.
4. Run the other follow-up scripts from `followup/`.

Some scripts resume from an existing results file; move the CSV aside to rerun from scratch.

## Note on assistance

The follow-up code, analysis and derivation were developed with help from an AI assistant (Claude).
