# ======================================================
# Sentence-Transformers Embeddings -> XGBoost / RF / MLP Regression Pipeline
# With Embedding Caching and MPS
# ======================================================

import os
import csv
import time
import math
import warnings
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import joblib
import random
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ------------------------
# Paths & Hyperparameters
TRAIN_CSV = "/Users/nischayverma/Desktop/student_resource/dataset/train.csv"
TEST_CSV  = "/Users/nischayverma/Desktop/student_resource/dataset/test.csv"
OUTPUT_DIR = "./st_price_pipeline_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EMBED_BATCH_SIZE = 10  # Fixed batch size
SAVE_PREFIX = "st_price"
CACHE_DIR = os.path.join(OUTPUT_DIR, "embedding_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ------------------------
# Device
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ------------------------
# CSV loader
def read_csv_safely(path, has_price=True):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rows.append(row)
            except Exception:
                continue
    df = pd.DataFrame(rows)
    if 'catalog_content' not in df.columns:
        df['catalog_content'] = ''
    if has_price and 'price' not in df.columns:
        df['price'] = '0'
    if 'sample_id' not in df.columns:
        df = df.reset_index().rename(columns={'index': 'sample_id'})
    return df

train_df_raw = read_csv_safely(TRAIN_CSV, has_price=True)
test_df = read_csv_safely(TEST_CSV, has_price=False)

train_df_raw['price'] = pd.to_numeric(train_df_raw['price'], errors='coerce').fillna(0.0)
train_df_raw['input_text'] = "Predict price: " + train_df_raw['catalog_content'].astype(str)
test_df['input_text'] = "Predict price: " + test_df['catalog_content'].astype(str)

print(f"Train rows: {len(train_df_raw)}  Test rows: {len(test_df)}")

# ------------------------
# Train/Val split
train_df, val_df = train_test_split(train_df_raw, test_size=0.2, random_state=42)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

# ------------------------
# Load Sentence-Transformers model
MODEL_NAME = "sentence-transformers/distiluse-base-multilingual-cased-v2"
print("Loading model:", MODEL_NAME)
st_model = SentenceTransformer(MODEL_NAME, device=DEVICE)

def extract_embeddings_with_cache(texts, split_name="train", batch_size=16):
    cache_npy = os.path.join(CACHE_DIR, f"{split_name}_embeddings.npy")
    if os.path.exists(cache_npy):
        print(f"Loading cached embeddings for {split_name} from {cache_npy}")
        return np.load(cache_npy)

    embeddings_list = []
    total_batches = math.ceil(len(texts) / batch_size)
    start_time = time.perf_counter()

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]  # Last batch can be smaller
        batch_emb = st_model.encode(batch_texts, convert_to_numpy=True, show_progress_bar=False)
        embeddings_list.append(batch_emb)

        pct = min((i+batch_size) / len(texts), 1.0)
        elapsed = time.perf_counter() - start_time
        est_total = elapsed / pct if pct > 0 else float("inf")
        eta = max(0.0, est_total - elapsed)
        eta_str = time.strftime("%H:%M:%S", time.gmtime(eta)) if math.isfinite(eta) else "N/A"
        print(f"{split_name.capitalize()} Embedding: batch {i//batch_size + 1}/{total_batches} ({pct*100:.1f}%) ETA {eta_str}", end='\r')

    print()
    embeddings = np.vstack(embeddings_list)
    np.save(cache_npy, embeddings)
    print(f"{split_name.capitalize()} embeddings cached at {cache_npy}")
    return embeddings

train_embeddings = extract_embeddings_with_cache(train_df['input_text'].tolist(), "train", EMBED_BATCH_SIZE)
val_embeddings   = extract_embeddings_with_cache(val_df['input_text'].tolist(), "val", EMBED_BATCH_SIZE)
test_embeddings  = extract_embeddings_with_cache(test_df['input_text'].tolist(), "test", EMBED_BATCH_SIZE)

print("Embeddings shapes:", train_embeddings.shape, val_embeddings.shape, test_embeddings.shape)

# ------------------------
# Prepare targets
y_train = train_df['price'].astype(float).values
y_val   = val_df['price'].astype(float).values

# ------------------------
# Train & evaluate regressors
models = {}
metrics = {}

try:
    import xgboost as xgb
    xgb_model = xgb.XGBRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        objective='reg:squarederror', n_jobs=4
    )
    xgb_model.fit(train_embeddings, y_train, eval_set=[(val_embeddings, y_val)], early_stopping_rounds=20, verbose=False)
    models['xgboost'] = xgb_model
except Exception:
    models['xgboost'] = None

rf = RandomForestRegressor(n_estimators=200, max_depth=None, n_jobs=-1, random_state=42)
rf.fit(train_embeddings, y_train)
models['random_forest'] = rf

mlp = MLPRegressor(hidden_layer_sizes=(512, 256), activation='relu',
                   batch_size=32, max_iter=300, random_state=42, early_stopping=True, n_iter_no_change=20)
mlp.fit(train_embeddings, y_train)
models['mlp'] = mlp

# ------------------------
# Evaluation & save
def evaluate_and_save(model_obj, name, X_val, y_val, X_test, test_df, output_dir):
    if model_obj is None: return None
    preds_val = model_obj.predict(X_val)
    rmse = mean_squared_error(y_val, preds_val) ** 0.5
    mae = mean_absolute_error(y_val, preds_val)
    r2 = r2_score(y_val, preds_val)
    preds_test = model_obj.predict(X_test)
    sample_ids = test_df['sample_id'].tolist() if 'sample_id' in test_df.columns else list(range(len(preds_test)))
    out_df = pd.DataFrame({'sample_id': sample_ids, 'predicted_price': preds_test})
    out_csv = os.path.join(output_dir, f"test_predictions_{SAVE_PREFIX}_{name}.csv")
    out_df.to_csv(out_csv, index=False)
    joblib.dump(model_obj, os.path.join(output_dir, f"regressor_{SAVE_PREFIX}_{name}.joblib"))
    print(f"{name} done: RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'csv': out_csv}

for name, m in models.items():
    metrics[name] = evaluate_and_save(m, name, val_embeddings, y_val, test_embeddings, test_df, OUTPUT_DIR)

print("\n=== Validation Metrics Summary ===")
for name, met in metrics.items():
    if met is None:
        print(f"{name}: not available")
    else:
        print(f"{name}: RMSE={met['rmse']:.4f} | MAE={met['mae']:.4f} | R2={met['r2']:.4f}")

print(f"\nAll outputs saved under: {os.path.abspath(OUTPUT_DIR)}")
