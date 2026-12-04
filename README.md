# Temporal Generalization of News Political-Bias Classifiers

**CSCI-UA 0469-002: Natural Language Processing (NYU), Group 22**
[Denise Koswara](https://github.com/denisekos), [Shivaika Kumar](https://github.com/Shivaikak), [Rushil Johal](https://github.com)

## Overview

Political events and vocabulary shift over time, so a classifier that performs well on randomly split news articles may not hold up on later reporting. Baly et al. (2020) studied how political-ideology classifiers generalize to unseen publishers. This project asks the temporal version of that question:

> How well do news-bias classifiers trained on older articles identify left, center, and right political leaning in later articles, compared with unseen articles from the original period, when publisher and topic distributions are kept comparable?

We train on articles from an earlier period (2013–2016) and evaluate on held-out articles from both that period and a later one (2017–2020), then measure the gap.

## Dataset

We use the [Article-Bias-Prediction](https://github.com/ramybaly/Article-Bias-Prediction) dataset (Baly et al., 2020) and its existing article-level labels (left, center, right). No new annotations were created. Only an article's title and opening body text are used as model inputs; date, publisher, and topic are used for partitioning, matching, and analysis.

Download the article JSON files from the repository above before running the notebooks.

## Repository Structure

```
.
├── Data_Preparation/
│   ├── Article_Bias_Data_Cleaning.ipynb
│   └── Data_Partition.ipynb
├── Results/
│   ├── Train_Test_Evaluation.ipynb
│   ├── Temporal_Bias.ipynb
│   └── Remaining_Analyses.ipynb
└── README.md
```

| Notebook | Purpose |
|---|---|
| `Article_Bias_Data_Cleaning.ipynb` | Loads the raw JSON records, verifies the `bias` / `bias_text` label mapping, drops articles without usable text, dates, or labels, removes duplicate URLs and near-duplicate text, and strips boilerplate and publisher, author, and URL identifiers. |
| `Data_Partition.ipynb` | Splits earlier-period articles into train (70%), validation (15%), and earlier test (15%), and later-period articles into an adaptation pool (20%), later development (10%), and later test (70%). Splits are stratified by label and publisher where counts allow. |
| `Train_Test_Evaluation.ipynb` | Trains the majority-class baseline and TF-IDF (unigram + bigram) logistic regression, selects `C` from {0.1, 1, 10} on validation macro-F1, and evaluates on the earlier and later test sets. |
| `Temporal_Bias.ipynb` | Computes the temporal performance gap between earlier and later test sets, including matched comparisons that control for publisher, topic, and label composition. |
| `Remaining_Analyses.ipynb` | Supplementary results: per-class metrics, confusion matrices, bootstrap confidence intervals, per-year results, and error analysis. |

## How to Run

Run the notebooks in this order:

1. `Data_Preparation/Article_Bias_Data_Cleaning.ipynb`
2. `Data_Preparation/Data_Partition.ipynb`
3. `Results/Train_Test_Evaluation.ipynb`
4. `Results/Temporal_Bias.ipynb`
5. `Results/Remaining_Analyses.ipynb`

Partition assignments are fixed before any modeling, so later notebooks depend on the outputs of the data preparation step.

### Requirements

- Python 3.9+
- pandas, numpy
- scikit-learn
- matplotlib / seaborn
- Jupyter

## Evaluation

- **Primary metric:** macro-F1 across left, center, and right, so each class counts equally.
- **Also reported:** accuracy, per-class precision, recall, and F1, and confusion matrices.
- **Temporal gap:** `macro-F1 (earlier test) − macro-F1 (later test)`. A positive gap means weaker performance on later articles. The gap is always read alongside absolute scores, since a small gap alone does not mean a better classifier.
- **Confidence intervals:** 95% CIs from 1,000 bootstrap resamples. Model comparisons on the same test set share resampled indices; temporal gaps resample the earlier and later sets separately.
- **Matched vs. unmatched:** results are reported on both the full test sets and subsets matched on publisher, topic, and label.

## Validity Safeguards

- Test articles are never used for training, model selection, or error analysis.
- The TF-IDF vocabulary and IDF weights are fitted on training data only.
- Article IDs are checked for leakage across partitions, and publication dates are checked against period boundaries.
- Every classifier is compared against the majority baseline, including cases where it does not improve.

## References

- Baly, R., Da San Martino, G., Glass, J., & Nakov, P. (2020). We Can Detect Your Bias: Predicting the Political Ideology of News Articles. *EMNLP 2020*, 4982–4991. 
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT 2019*, 4171–4186.
- Gururangan, S., et al. (2020). Don't Stop Pretraining: Adapt Language Models to Domains and Tasks. *ACL 2020*, 8342–8360.
- Röttger, P., & Pierrehumbert, J. B. (2021). Temporal Adaptation of BERT and Performance on Downstream Document Classification: Insights from Social Media. *Findings of EMNLP 2021*, 2400–2412.
- Luu, K., et al. (2022). Time Waits for No One! Analysis and Challenges of Temporal Misalignment. *NAACL-HLT 2022*, 5944–5958.