# ChronoGuard

**ChronoGuard: Delay-Aware Calibration and Reliability-Weighted Review Budget Allocation for Just-In-Time Software Defect Prediction**

### Three Core Contributions
1. **Delay-Aware Calibration Signal (`calibration/delay_aware.py`):** Updates base Platt calibration strictly on matured labels + applies a causal Horvitz–Thompson censoring-bias prior shift via an empirical bug-discovery delay CDF $\hat{F}_k(\Delta t)$ (cuts calibration bias by 49.5% vs. naive recent calibration, $p = 2.2\times 10^{-4}$).
2. **Reliability-Weighted Adaptive Budget Allocation (`models/allocation.py`):** Scores commits by `Score_k = [max(risk * r_k - λ·σ, ε) + (1 - r_k)·β_cons] / (effort + c_0)^α`, shifting conservatively when online reliability $r_k$ drops under concept drift (+1.77 pp Recall@20% in low-reliability drift windows at 5.7×–6.2× lower IFA).
3. ***ChronoReplay* Evaluation Protocol (`evaluation/protocol.py`):** Strict leakage-free chronological replay (48 quarterly windows, 2006–2017) with verification-latency simulation, cumulative defects caught within LOC review budgets over 12 years (1,897 real bugs), worst-decile tail risk, and drift-era stratification.

## Project Structure

```text
ChronoGuard/
├── configs/
│   └── experiment_config.yaml        # Central experimental configuration
├── src/chronoguard/
│   ├── config.py                     # Config loader & local/Colab path resolver
│   ├── data/
│   │   ├── download.py               # Dataset downloaders (JIT-Defects4J, Cabral ICSE'19, ApacheJIT)
│   │   └── inspection.py             # Schema inspection, chronological validation, & EDA summaries
│   ├── features/
│   │   └── semantic.py               # CodeBERT/UniXcoder extraction & leakage-free chronological PCA
│   ├── evaluation/
│   │   ├── metrics.py                # Effort-aware (Recall@B%, P_opt, IFA), AUC, Brier & ECE metrics
│   │   ├── statistics.py             # Paired Wilcoxon, Holm-Bonferroni, Cliff's delta & LaTeX exporters
│   │   └── ablations.py              # Step 5 pillar ablations, Pareto sweep & longitudinal drift plots
│   ├── calibration/
│   │   └── rolling.py                # Online rolling-window Platt/Temperature/Isotonic calibration
│   ├── simulation/
│   │   └── delayed_stream.py         # Strict chronological stream & verification-latency simulator
│   ├── models/
│   │   ├── baselines.py              # Step 3 delayed-feedback baseline suite & diagnostic plots
│   │   └── chronoguard.py            # Step 4 ChronoGuard ensemble, uncertainty, & overhead-aware ranking
│   └── inference/
│       ├── git_extractor.py          # Automatic 14-metric Kamei + diff extraction from real Git repos
│       └── predictor.py              # Deployable ChronoGuard bundle, commit scoring & accuracy reports
├── notebooks/
│   ├── 01_setup_and_data_eda.ipynb              # Step 1: download, inspect, & unify dataset
│   ├── 02_codebert_semantic_extraction.ipynb    # Step 2: CodeBERT GPU embedding extraction
│   ├── 03_delayed_feedback_baselines.ipynb      # Step 3: chronological delayed-feedback baselines
│   ├── 04_chronoguard_framework.ipynb           # Step 4: full ChronoGuard evaluation (checkpointed)
│   ├── 05_ablations_and_significance.ipynb      # Step 5: Wilcoxon stats, Pareto, ablations & LaTeX tables
│   └── 06_live_commit_verification.ipynb        # Live verification on real 2017, GitHub & custom commits
├── tests/
│   ├── test_step1_setup.py
│   ├── test_step2_semantic.py
│   ├── test_step3_simulation_baselines.py
│   ├── test_step4_chronoguard.py
│   ├── test_step5_ablations_stats.py
│   └── test_step6_live_inference.py
├── data/
│   ├── raw/                          # Downloaded raw archives (gitignored)
│   ├── processed/                    # Unified chronological parquet datasets (gitignored)
│   └── embeddings/                   # Cached CodeBERT/UniXcoder embeddings (gitignored)
├── results/
│   ├── metrics/                      # JSON/CSV experiment metrics
│   ├── figures/                      # Publication-quality plots
│   └── tables/                       # Auto-generated LaTeX tables
└── paper/                            # Research paper LaTeX sources
```

## Quick Start with Google Colab + Google Drive (Recommended)

1. Upload this entire `ChronoGuard` folder to your Google Drive at:
   `MyDrive/ChronoGuard`
2. Open `notebooks/01_setup_and_data_eda.ipynb` in **Google Colab**.
3. Run cells top-to-bottom:
   - Mounts your Google Drive (`MyDrive/ChronoGuard`)
   - Installs lightweight dependencies
   - Downloads and verifies **JIT-Defects4J** (and optionally **Cabral et al. ICSE '19**)
   - Inspects schema, chronological ordering, defect rate over time, and effort (`la + ld`) distribution
   - Saves a clean unified dataset to `data/processed/` and an EDA report to `results/metrics/step1_eda_summary.json`

## Interactive Web UI & Automated GitHub PR Action

- **Launch the Streamlit Web Dashboard locally:**
  ```bash
  streamlit run app.py
  ```
  Supports: (1) Live GitHub Open PR Triage via GitHub API, (2) Live Git Repo Commit Scanning (14 Kamei metrics), (3) Custom Commit/Diff Sandbox, and (4) Evaluator Research Dashboard.
- **Automated GitHub PR Triage (CI/CD):** `.github/workflows/chronoguard.yml` runs `scripts/ci_analyze_pr.py` automatically on every opened/updated Pull Request, posts a plain-English risk comment, and applies `chronoguard:{high,medium,low}-risk` labels.

## Local Testing (Optional)

```bash
pip install -r requirements.txt
pytest -q
```
