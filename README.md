# NLU Assignment 2 - Word Embeddings & Character-Level RNNs

**Student:** Zenith (M25CSA032)  
**Course:** CSL 7640 - Natural Language Understanding

## Dependencies

```bash
pip install torch numpy gensim scikit-learn matplotlib wordcloud requests beautifulsoup4
```

A CUDA-capable GPU is recommended but not required. The scripts auto-detect GPU availability.

## Directory Structure

```
nlu_ass2/
├── PA-2.pdf                     # Assignment specification
├── Final_Report.tex             # Combined LaTeX report (Q1 + Q2)
├── assignment_answers.txt       # Answers to specific submission questions
├── README.md                    # This file
│
├── q1/                          # Problem 1: Word Embeddings
│   ├── q1_task1.py              # Corpus scraping and preprocessing
│   ├── q1_task2_gensim.py       # CBOW + SkipGram training (Gensim)
│   ├── q1_task2_scratch.py      # CBOW + SkipGram training (PyTorch from scratch)
│   ├── q1_task2_experiments.py  # Hyperparameter grid search (dim, window, neg samples)
│   ├── q1_task3_gensim.py       # Semantic analysis using Gensim models
│   ├── q1_task3_compare.py      # Gensim vs Scratch model comparison
│   ├── q1_task4_visualization.py# PCA/t-SNE plots and analogy testing
│   ├── cleaned_iitj_corpus.txt  # Preprocessed corpus
│   ├── models/                  # Saved Gensim models
│   ├── models_scratch/          # Saved PyTorch model embeddings (JSON)
│   └── outputs/                 # Word cloud, PCA/tSNE plots, eval reports
│
└── q2/                          # Problem 2: Character-Level Name Generation
    ├── Training_Names.txt       # 1000 Indian names dataset
    ├── q2_task1_models.py       # VanillaRNN, BLSTM, RNNWithAttention architectures
    ├── q2_task2_task3_train_eval.py  # Training, generation, and evaluation
    └── outputs/                 # Generated samples, loss plots, radar chart, eval table
```

## How to Run

### Problem 1: Word Embeddings

Run the scripts in order:

```bash
cd q1/

# Step 1: Scrape and preprocess the IITJ corpus
python q1_task1.py

# Step 2a: Train Gensim models
python q1_task2_gensim.py

# Step 2b: Train PyTorch scratch models (uses GPU if available)
python q1_task2_scratch.py

# Step 2c: Run hyperparameter experiments (for the report tables)
python q1_task2_experiments.py

# Step 3: Semantic analysis (nearest neighbors + analogies)
python q1_task3_gensim.py
python q1_task3_compare.py

# Step 4: Generate PCA/t-SNE visualizations and analogy report
python q1_task4_visualization.py
```

### Problem 2: Character-Level Name Generation

```bash
cd q2/

# Training_Names.txt is already provided (1000 Indian names)

# Train all 3 models, generate names, compute metrics, and save plots
python q2_task2_task3_train_eval.py
```

This single script trains VanillaRNN, BLSTM, and RNNWithAttention sequentially, generates 250 names from each, computes Novelty/Diversity/Realism/LexVar metrics, and saves everything to `outputs/`.

### Compiling the Report

```bash
cd ..  # back to nlu_ass2/
pdflatex Final_Report.tex
```

## Notes

- The corpus is scraped from live IITJ web pages. If URLs change, update them in `q1_task1.py`.
- All PyTorch scripts auto-detect CUDA and use GPU when available.
- The hyperparameter experiment results are saved in `q1/outputs/hyperparam_results.txt`.
- Generated name samples are in `q2/outputs/VanillaRNN_samples.txt`, `BLSTM_samples.txt`, and `RNNWithAttention_samples.txt`.
