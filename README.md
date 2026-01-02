## Project Overview

This project addresses author profiling on Twitter using the PAN 2017 and PAN 2018 datasets.
The task is gender classification based on users’ tweet histories.

We focus on building a solid baseline, improving it with hyperparameter optimization, and analyzing where the model succeeds and fails.

## Dataset
	•	PAN 2017 & PAN 2018
	•	Languages: English, Spanish, Portuguese, Arabic
	•	XML-formatted tweets, author-level labels
	•	11,400 authors, balanced classes

Tweets were parsed from XML, cleaned, and aggregated per author.
Hashtags were separated from text because we believed they would be crucial —
they weren’t (the ablation study proved it). 😄


## Modeling
	•	Text → TF-IDF
	•	Hashtags → TF-IDF (optional)
	•	Logistic Regression
	•	5-fold Stratified Cross-Validation
	•	Macro F1-score as the main metric

## Experiments & Results
	•	Baseline model: Macro F1 ≈ 0.77
	•	HPO-optimized model: Macro F1 ≈ 0.80
	•	Ablation study:
Text-only slightly outperformed text + hashtags


## Error Analysis (Summary)
	•	Errors are balanced across genders
	•	Performance varies by language (English best, Spanish hardest)
	•	Misclassifications often involve short or highly informal tweets


## ▶ How to Run

### 1. Setup environment
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Preprocess data
```bash
python -m src.preprocess_pan \
  --pan2017_dir data/raw/pan17 \
  --pan2018_dir data/raw/pan18 \
  --processed_dir data/processed
```

### 3. Train baseline model
```bash
python -m src.train_baseline
```

### 4. Run HPO
```bash
python -m src.train_hpo
```

### 5. EDA (Expolatory Data Analysis)
```bash
python -m src.eda --csv data/processed/pan17_18_combined_train.csv --out_dir reports
```

### 6. Ablation (hashtaghs vs no hashtags)
```bash
python -m src.ablation
```

### 7. Error analysis
```bash
python -m src.error_analysis
```

