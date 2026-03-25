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
ass2/
├── README.md                    # This file
│
├── q1/                          # Problem 1: Word Embeddings
│   ├── q1_task1.py              # Corpus scraping and preprocessing
│   ├── q1_task2_gensim.py       # CBOW + SkipGram training (Gensim)
│   ├── q1_task2_scratch.py      # CBOW + SkipGram training (PyTorch from scratch)
│   ├── q1_task2_experiments.py  # Hyperparameter grid search (dim, window, neg samples)
│   ├── q1_task3_compare.py      # Gensim vs Scratch model comparison
│   ├── q1_task3_gensim.py       # Semantic analysis using Gensim models
│   ├── q1_task4_visualization.py# PCA/t-SNE plots and analogy testing
│   ├── raw_iitj_corpus.txt     # Raw corpus dump
│   ├── cleaned_iitj_corpus.txt  # Preprocessed corpus
│   ├── hyperparam_results.txt  # Results used for the report tables
│   ├── out.log                   # Script log output
│   └── outputs/                 # Word cloud, PCA/tSNE plots, eval reports
│       ├── iitj_wordcloud.png
│       ├── pca_bow.png
│       ├── pca_sg.png
│       ├── tsne_bow.png
│       ├── tsne_sg.png
│       ├── semantic_eval_report.txt
│       └── (other generated plots/text)
│
└── q2/                          # Problem 2: Character-Level Name Generation
    ├── Training_Names.txt       # 1000 Indian names dataset
    ├── q2_task2_task3_train_eval.py  # Training, generation, and evaluation
    └── outputs/                 # Generated samples, loss plots, radar chart, eval table
        ├── VanillaRNN_samples.txt
        ├── BLSTM_samples.txt
        ├── RNNWithAttention_samples.txt
        ├── loss_comparison.png
        ├── evaluation_radar.png
        └── q2_evaluation_table.txt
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

## Notes

- The corpus is scraped from live IITJ web pages. If URLs change, update them in `q1_task1.py`.
- All PyTorch scripts auto-detect CUDA and use GPU when available.
- The hyperparameter experiment results are saved in `q1/hyperparam_results.txt`.
- Generated name samples are in `q2/outputs/VanillaRNN_samples.txt`, `BLSTM_samples.txt`, and `RNNWithAttention_samples.txt`.
