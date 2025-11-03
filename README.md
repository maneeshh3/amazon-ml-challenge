# 🧠 Comprehensive Text Regression Pipeline (exp1–exp5)

This repository presents a **progressive series of experiments (`exp1.py` → `exp5.py`)**
exploring advanced machine learning pipelines for **text-to-value regression** using
Sentence Transformers, dimensionality reduction, and ensemble regressors.

Each experiment builds upon the previous one, introducing new architectural or optimization elements.

---

## 📚 Experiments Overview

### **🧩 exp1.py – SentenceTransformer + Classical ML Regression**
- Uses `SentenceTransformer` to convert textual input into embeddings.
- Embeddings are cached for efficiency.
- Regressors: **RandomForest**, **MLP**, and optionally **XGBoost**.
- Evaluation metrics: MSE, MAE, R².
- Utilizes Apple Silicon (MPS) for accelerated embedding computation.

**Highlights:**
- Full embedding + model training pipeline.
- Deterministic behavior (fixed random seeds).
- Artifact saving via `joblib`.

---

### **🧩 exp2.py – Feature Expansion and Multi-Model Stacking**
- Builds upon `exp1`, introducing **feature expansion and stacking**.
- Generates sentence embeddings and concatenates them with auxiliary numerical/categorical features.
- Includes model-level ensembling using predictions from multiple regressors.
- Enhances generalization through hybrid feature spaces.

**Workflow:**
1. Generate embeddings with `SentenceTransformer`.
2. Integrate handcrafted and statistical features.
3. Train multiple base models and blend outputs using meta-regression.

---

### **🧩 exp3.py – Fine-Tuned Embeddings and Hyperparameter Optimization**
- Implements fine-tuning of transformer layers for task-specific embedding refinement.
- Adds **Optuna/GridSearchCV** for model hyperparameter search.
- Compares frozen vs fine-tuned embedding effectiveness.
- Saves tuned parameters and evaluation metrics.

**New Capabilities:**
- Adaptive learning rate scheduling.
- Dynamic model selection based on validation R².
- Advanced visualization of performance curves.

---

### **🧩 exp4.py – Multi-Layer Feature Fusion (Deep Supervised Encoder)**
- Introduces a **dense feature fusion layer** combining original embeddings with learned latent projections.
- Integrates **dropout + L2 regularization** for improved generalization.
- Acts as a bridge between deep representation learning and structured regression.

**Pipeline:**
1. Feed embeddings into supervised dense encoder.
2. Concatenate original and encoded features.
3. Apply PCA for compression before regression.
4. Train LightGBM/XGBoost on fused latent space.

---

### **🧩 exp5.py – Dimensionality Reduction + Ensemble Regressors**
- Final stage: operates purely on **pre-computed embeddings (.npz)**.
- Uses **TruncatedSVD (PCA)** for latent dimensionality reduction.
- Trains **MLP**, **LightGBM**, and **XGBoost** regressors on reduced features.
- Outputs stored in `regressor_outputs/`.

**Advantages:**
- Fast experimentation with cached data.
- Compact latent feature representation.
- Ensemble predictions combining deep + tree-based learners.

---

## ⚙️ Setup

Install dependencies with:
```bash
pip install pandas numpy scikit-learn sentence-transformers torch tqdm joblib lightgbm xgboost optuna
```

---

## 🧩 Directory Layout

```
.
├── exp1.py          # Embedding + RandomForest/MLP regression
├── exp2.py          # Embedding + feature stacking
├── exp3.py          # Fine-tuned embeddings + hyperparameter search
├── exp4.py          # Deep supervised encoder + PCA fusion
├── exp5.py          # PCA + ensemble regressors
├── dataset/
│   ├── train.csv
│   └── test.csv
├── embedding_cache/
├── st_price_pipe/
├── regressor_outputs/
└── README.md
```

---

## 📊 Evaluation Metrics

| Metric | Description |
|:-------|:-------------|
| **MSE** | Penalizes large errors more heavily |
| **MAE** | Mean absolute error magnitude |
| **R² Score** | Proportion of explained variance |

---

## 🧠 Experimental Progression

| Stage | Theme | Key Improvement |
|:------|:------|:----------------|
| exp1 | Baseline | Sentence embeddings + classical regressors |
| exp2 | Hybrid features | Stacking with numerical augmentation |
| exp3 | Fine-tuning | Learned embeddings and hyperparameter tuning |
| exp4 | Feature fusion | Deep supervised latent representation |
| exp5 | Ensembles | PCA compression + boosted tree regression |

---

## 💡 Key Insights

- Semantic embeddings generalize well for numeric regression tasks.
- Stacked and ensemble models improve robustness.
- PCA/TruncatedSVD enables compact feature learning.
- Incremental modular design facilitates benchmarking of ML and DL hybrids.

---

## 🧩 Author

Developed by **Maneesh Shegunshi, Aryan Sharma, Nischay Verma**  

---
