# Multi-Objective Neuroevolution for Multilingual Audio Classification

**Authored by Ananda Francis · Supervised by John Rachlin, Northeastern University**

[Research Page](https://ananda.nyc/moenaho/)
[Colab](https://colab.research.google.com/drive/1ts57FdGbXWA4C9Tp9dCpjoEg8m0EGOvd#scrollTo=vZlKgERCGbDc)

---

## Abstract

Majority of AI systems for NLP remain severely imbalanced as they are built predominantly on high-resource languages at the expense of the languages spoken by the global majority. This investigation addresses that disparity through a novel **Multi-Objective Evolutionary Neural Architecture and Hyperparameter Optimization algorithm (MOE-NAHO)**, which jointly optimizes deep neural network architecture and training configuration for multilingual audio classification across six languages: Jamaican Patois, Ghanaian Pidgin, American English, European Spanish, Chinese Mandarin, and Indian Hindi.

Rather than optimizing for accuracy alone, MOE-NAHO evolves candidate architectures against four competing objectives using Pareto-based selection to identify non-dominated solutions: predictive performance, model complexity, algorithmic fairness, and resource utilization. A held-out validation set, excluded from the evolutionary process, is used to further refine the approximated Pareto front, yielding a 6.98% improvement in hypervolume over the post-evolution set.

Results show that neural architecture type and topology significantly influence performance across all four objectives. Linear models and shallow hybrid architectures outperformed recurrent networks, which suffered from high rates of exploding gradients. Models demonstrated stronger discrimination for Mandarin and Spanish, while Patois, the most linguistically distinct and under-resourced class, exhibited the lowest overall performance, most frequently rendered invisible by dominant predictions for English and Pidgin. These findings carry both technical and sociopolitical implications for the design of equitable multilingual AI systems.

---

## Repository Structure

```
moe-nahs/
├── README.md                        ← you are here
├── neuroevolution/
│   ├── main.py                      ← entry point; initializes and runs the MOE-NAHO algorithm
│   ├── evo.py                       ← Environment class; Pareto selection, constraint filtering, evolution loop
│   ├── solution.py                  ← Solution class; model construction, training, and evaluation
│   ├── objectives.py                ← four primary objective functions used to score candidate solutions
│   ├── mutators.py                  ← ten mutation operators for architecture and hyperparameter search
│   └── parallel.py                  ← GPU-parallel training workflow using ThreadPoolExecutor
├── preprocessing/
│   ├── README.md                    ← preprocessing pipeline documentation
│   └── scraping.py                  ← audio scraping, vocal separation, mel-spectrogram feature extraction
├── analysis/
│   ├── analysis.ipynb               ← full results analysis: Pareto front evaluation, language performance, figures
│   └── figures/                     ← generated plots (ridge plots, Sankey diagrams, confusion matrices, etc.)
└── dataset/
    ├── english/
    ├── hindi/
    ├── mandarin/
    ├── patois/
    ├── pidgin/
    └── spanish/
```

---

## Methodology

### Problem Framing

The hybrid Neural Architecture Search and Hyperparameter Optimization problem is framed as a **constrained multi-objective optimization (CMOO)** task. MOE-NAHO applies a Pareto-based multi-objective evolutionary algorithm to jointly search architecture topology and training hyperparameters within a single unified framework.

### Dataset

Audio data was curated from six Spotify playlists (one per target language) comprising approximately 100 songs each. Vocal tracks were isolated from instrumentals using the `audio-separator` library. Each track was clipped to its center 120-second segment and split into 10-second clips, producing 5,826 class-balanced samples across six languages (971 per class).

Features are extracted as **log-scaled mel-spectrograms** (96 mel bins, 12 kHz, hop length 256, FFT window 512), transposed to `(timesteps, features)` format for compatibility with recurrent architectures.

| Language | Type | Resource Level |
|---|---|---|
| American English | High-resource | High |
| Chinese Mandarin | High-resource | High |
| European Spanish | High-resource | High |
| Indian Hindi | Low-resource | Low |
| Jamaican Patois | Creole (oral) | Low |
| Ghanaian Pidgin | Creole (oral) | Low |

### Four Fitness Objectives

All objectives are minimized. Scores are normalized to [0, 1] via min-max scaling.

| Objective | Description |
|---|---|
| **Misclassification** | Weighted combination of (1 − macro F1), (1 − macro accuracy), and normalized loss |
| **Complexity** | Normalized weighted sum of trainable parameters, layer count, average layer width, and unique layer types |
| **Resource Utilization** | Weighted sum of development time, complement of throughput, and latency |
| **Unfairness** | Average of max−min recall gap and max−min FPR gap across all six language classes |

### Evolutionary Workflow

1. An initial population of 20 hand-designed pure RNN architectures is trained in parallel on GPU
2. Each generation, mutation operators produce new candidate architectures; candidates are trained and scored across all four objectives
3. Pareto-dominated solutions are removed periodically; constraint-violating solutions (objective score > 1.0) are filtered each generation
4. After the evolution time limit, the post-evolution Pareto front is re-evaluated on a held-out validation set to produce the final validated Pareto front

### Mutation Operators

Ten operators modify the gene encoding of candidate solutions. Architectural operators (add/remove/swap layer) are registered at 3× frequency; grow/shrink/change activation/crossover at 2×; training hyperparameter operators at 1×.

---

## Results Summary

- **463 solutions** generated over 4 hours → **44 unique post-evolution Pareto solutions** → **31 post-validation Pareto solutions**
- **13.35%** of the historical population was infeasible due to exploding gradients; all were RNN variants
- LSTM and GRU layers caused gradient explosions in ~90% of their instances; SimpleRNN in only 7.45%
- Hypervolume increased by **6.98%** from post-evolution to post-validation Pareto front
- Surviving optimizers: FTRL, Adadelta, Adam, LAMB... all others eliminated by Pareto selection
- **Patois** exhibited the weakest overall performance and the slowest recall improvement, most frequently confused with English and Pidgin

---

## Workflows

### CPU (local)

```bash
git clone https://github.com/ananda-analytics/moe-nahs.git
cd moe-nahs
pip install -r requirements.txt
python neuroevolution/main.py
```

### GPU (Google Colab)

Open the Colab notebook linked above. The GPU workflow uses `ThreadPoolExecutor` to train multiple candidate architectures in parallel, with automatic GPU detection and memory management between batches.

---

## Dependencies

```
tensorflow
keras
librosa
numpy
scikit-learn
pandas
audio-separator
spotdl
scipy
pymoo
matplotlib
```

---

## Acknowledgements

This research was conducted under the supervision of **Dr. John Rachlin** at Northeastern University, with the support of **Ben Hescott**, Senior Associate Dean of the Khoury College of Computer Sciences.

The dataset curated for this investigation represents a contribution toward machine-readable linguistic resources for under-resourced languages. The Spotify playlists used for data collection are linked in `preprocessing/README.md`. A hugging face data repository will be available in the coming weeks.

---

## Citation

```bibtex
@thesis{francis2025moenaho,
  title     = {Multi-Objective Evolutionary Neural Architecture and Hyperparameter Search for Multilingual Audio Classification},
  author    = {Francis, Ananda},
  year      = {2025},
  school    = {Northeastern University},
  advisor   = {Rachlin, John}
}
```