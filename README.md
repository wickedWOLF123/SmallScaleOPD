# On-Policy vs. Off-Policy Distillation at Small Scale

Course project for CS 395T (Foundations of Modern Generative AI), UT Austin, Fall 2026.

**Question.** On-policy distillation (the student is trained on its own samples, with token-level targets from the teacher) often beats training on teacher-written text. When does that advantage appear, and which part of on-policy training causes it?

**Setup.** Teacher `Qwen/Qwen2.5-3B-Instruct` (frozen). Students `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` with LoRA. Full-vocabulary token-level KL (Generalized Knowledge Distillation, Agarwal et al., 2024). Main task GSM8K; also GSM-Symbolic (evaluation only) and a synthetic chained-arithmetic task with controlled length. Every comparison uses 3 seeds, the full GSM8K test set (N = 1,319), and paired two-level bootstrap 95% confidence intervals (seeds x problems).

## Main results

GSM8K test accuracy, 0.5B student, mean of 3 seeds. Untrained student: 48.82%. Teacher: 87.11%.

| Training text | Accuracy | vs. off-policy (95% CI) |
| :--- | :---: | :---: |
| Off-policy: one teacher solution, reused | 52.31% | reference |
| Fresh teacher sample each epoch (correct only) | 51.50% | -0.81 [-2.58, +1.01] |
| Fresh teacher sample each epoch (unfiltered) | 51.20% | -1.11 [-2.83, +0.66] |
| Fixed samples from the untrained student | 54.92% | +2.60 [+0.73, +4.50] |
| On-policy: live student samples | 54.84% | +2.53 [+0.48, +4.55] |

- **On-policy helps the small student.** +2.5 points with forward KL and +3.1 with reverse KL on GSM8K; about +4.5 points on GSM-Symbolic `main` and `p1`.
- **The gain comes from student-written text.** Samples drawn once from the untrained student recover the whole on-policy gain. Extra teacher samples, filtered or not, do not. Caveat: student samples contain far more wrong solutions (about 39%) than teacher samples (about 4%), and these two factors are not separated here.
- **No gain for the larger student.** 1.5B: on-policy minus off-policy = +0.30 [-1.42, +1.97], inside a pre-set +/-2 point equivalence margin. The difference between the two students' gains (2.2 points) has an interval that includes zero.
- **No growth with solution length.** Flat on chained arithmetic (4 to 16 steps), where the trained student already matches the teacher; on GSM8K the gain peaks at 3 to 4 step problems.
- **The teacher rarely corrects errors.** Continuing from a prefix with a planted arithmetic slip, the teacher reaches the right answer 13.7% (+1) and 4.5% (+10) of the time, against 99.7% on clean prefixes; on real student mistakes, 19.8%.

Numbers are in [`results/`](results): `gsm8k_main_comparison.json` (off-policy vs. on-policy), `gsm8k_decomposition.json` (teacher-sample and student-sample conditions), `error_modes.json`, and `final_numbers.json` (larger student, GSM-Symbolic, chained arithmetic, teacher-correction probes, unfiltered control). Figures are in [`results/figures/`](results/figures).

## Repository layout

```text
src/distill/     library: data, prompts and answer extraction, models, KL losses, trainer, statistics,
                 slip planting (slips.py), chained-arithmetic task (chained_arith.py)
scripts/         command-line entry points (one per experiment stage)
configs/         base.yaml plus one YAML per experiment
tests/           CPU-only unit tests
data/splits/     problem IDs for the train, dev and pilot-eval splits
data/            teacher solutions for the 2k training problems
results/         final numbers and figures
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest -q
```

Training and evaluation need a GPU (runs here used 48 GB cards). Copy `.env.example` to `.env` to set an optional Hugging Face token and storage paths. Every script takes `--config <yaml>`, `--set key.subkey=value` overrides and `--smoke` for a 20-example check, and refuses to overwrite an existing run folder.

## Reproducing the experiments

```bash
# Splits and teacher solutions
python scripts/make_splits.py --config configs/base.yaml
python scripts/generate_teacher_data.py --config configs/base.yaml

# Off-policy and on-policy training (0.5B), then evaluation on the full test set
python scripts/train_gkd.py --config configs/step3/fkl_off_0.5b.yaml --run-name <run>
python scripts/train_gkd.py --config configs/step3/fkl_on_0.5b.yaml  --run-name <run>
python scripts/eval_gsm8k.py --config outputs/<run>/config.yaml \
  --model Qwen/Qwen2.5-0.5B-Instruct --adapter <checkpoints>/<run>/final --full --run-name <run>_full_eval

# Decomposition: build a per-epoch text cache, then train on it
python scripts/build_step4_caches.py --config configs/step4/arm3_teacher_sampled.yaml --mode arm3_teacher_sampled --run-name <cache_run>
python scripts/build_step4_caches.py --config configs/step4/arm3_teacher_sampled.yaml --mode arm3_teacher_sampled --no-filter-correct --run-name <cache_run>
python scripts/build_step4_caches.py --config configs/step4/arm5_student_early.yaml  --mode arm5_student_early --run-name <cache_run>
python scripts/train_gkd.py --config configs/step4/arm5_student_early.yaml \
  --set paths.epoch_response_cache_file=outputs/<cache_run>/cache.jsonl --run-name <run>

# Larger student
python scripts/train_gkd.py --config configs/step5/gsm8k_1.5b_fkl_off.yaml --run-name <run>
python scripts/train_gkd.py --config configs/step5/gsm8k_1.5b_fkl_on.yaml  --run-name <run>

# Chained arithmetic (calibration, then training and evaluation by chain length)
python scripts/calibrate_chained_arith.py --config configs/step5/chained_calib.yaml --run-name <run>
python scripts/run_chained_arith.py --config configs/step5/chained_distill.yaml --mode train_distill --run-name <run>

# Teacher behaviour after an error (evaluation only)
python scripts/run_step6_teacher_slips.py  --config configs/base.yaml --run-name <run>
python scripts/run_step6_student_errors.py --config configs/base.yaml --run-name <run>

# GSM-Symbolic (evaluation only; no dataset text is written to disk)
python scripts/eval_gsm_symbolic.py --config configs/base.yaml \
  --model Qwen/Qwen2.5-0.5B-Instruct --adapter <checkpoints>/<run>/final --run-name <run>

# Paired statistics
python scripts/analyze_step4_partb.py --fkl-off <eval dirs> --fkl-on <eval dirs> --arm3 <eval dirs> --arm5 <eval dirs>
```

Run each script with `--help` for its full options.

## Names used in the code

| Name | Meaning |
| :--- | :--- |
| `fkl_off`, `rkl_off` | off-policy training with forward / reverse KL |
| `fkl_on`, `rkl_on` | on-policy training with forward / reverse KL |
| `ce_off` | cross-entropy on teacher text (no teacher distribution) |
| `arm3` | fresh teacher sample per epoch |
| `arm4` | teacher continuation after a planted slip (not trained; the teacher recovered too rarely) |
| `arm5` | fixed samples from the untrained student |
| `D3` | "realizable" control: a trained 0.5B model as teacher for a fresh 0.5B student (not run) |
| `v2_boxed` | the prompt format used for all reported runs |

Comments refer to decisions by ID. The ones that matter for reading the code:

| ID | Decision |
| :--- | :--- |
| D5 | off-policy and on-policy runs use the same questions and the same number of optimizer steps |
| D6 | full-vocabulary KL is computed in sequence chunks to fit in memory |
| D9 | prompt `v2_boxed`, `max_new_tokens=768`, and the `dev_500` split used for tuning |
| D11 | frozen training recipe: lr 2e-4, 3 epochs, effective batch 32, 1,860 teacher-correct training problems |
| D12 | definitions of the decomposition arms and the pre-set rule for skipping `arm4` |
| D13-D16 | chained-arithmetic protocol, calibration gates, and the pre-registered primary measure |
| D17 | unfiltered teacher-sample control and `arm5` on GSM-Symbolic |

## Data and licences

GSM8K is MIT-licensed; `data/teacher_train_2k_v2_boxed.jsonl` holds the teacher's solutions to 2,000 GSM8K training problems. GSM-Symbolic is used for evaluation only and none of its text is stored in this repository. Model checkpoints are not included.

## Use of AI tools

AI coding assistants were used to write and review code and to schedule and monitor runs, as permitted by the course policy. The research question, the experimental design and the interpretation of results are the author's.

## References

- Agarwal et al. (2024). On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. ICLR.
- Cobbe et al. (2021). Training Verifiers to Solve Math Word Problems (GSM8K).
- Mirzadeh et al. (2024). GSM-Symbolic.
- Ross, Gordon and Bagnell (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger). AISTATS.
