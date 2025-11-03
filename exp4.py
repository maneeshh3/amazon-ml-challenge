# ======================================================
# Regression Pipeline:
# Dense Supervised MLP Feature Generator (1024→512→256→128→128)
# → Selected Latent Features (256,128,128) → Scaled → XGBoost Regression
# ======================================================

import os
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
import joblib
import xgboost as xgb

# ------------------------
# Paths
TRAIN_CACHE = "/Users/nischayverma/Downloads/train_embeddings.npz"
VAL_CACHE   = "/Users/nischayverma/Downloads/val_embeddings.npz"
TEST_CACHE  = "/Users/nischayverma/Downloads/test_embeddings.npz"

OUTPUT_DIR = "./regressor_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------
# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ------------------------
# Load cached embeddings
def load_cache(path):
    data = np.load(path, allow_pickle=True)
    embeddings = data['embeddings']
    sample_id = data['sample_id']
    price = data['price'] if 'price' in data else None
    return embeddings, sample_id, price

X_train_emb, train_ids, y_train = load_cache(TRAIN_CACHE)
X_val_emb, val_ids, y_val = load_cache(VAL_CACHE)
X_test_emb, test_ids, _ = load_cache(TEST_CACHE)

y_train = np.array(y_train)
y_val = np.array(y_val)

print("✅ Loaded shapes:")
print("Train:", X_train_emb.shape, y_train.shape)
print("Val:", X_val_emb.shape, y_val.shape)
print("Test:", X_test_emb.shape)

# ======================================================
# 1️⃣ Dense Supervised MLP Feature Generator
#    (we will KEEP only activations from layers 3,4,5 => 256,128,128)
# ======================================================
print("\n=== [Stage 1] Training Dense Supervised MLP Feature Generator ===")

class DenseSupervisedMLPFeatureGenerator:
    def __init__(self, hidden_layers=(1024, 512, 256, 128, 128),
                 max_iter=6000, alpha=1e-4, random_state=42,
                 capture_layer_start=3):
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state
        # capture_layer_start indicates from which layer index (1-based) to keep activations
        self.capture_layer_start = capture_layer_start

    def fit(self, X, y):
        print("🔹 Scaling input embeddings...")
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        print("🔹 Training MLPRegressor with layers:", self.hidden_layers)
        self.mlp = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers,
            activation='relu',
            solver='adam',
            alpha=self.alpha,
            max_iter=self.max_iter,
            random_state=self.random_state,
            verbose=True
        )
        self.mlp.fit(X_scaled, y)
        print("✅ MLP training completed.")
        return self

    def transform(self, X):
        """
        Transform X into latent features by running through the trained MLP
        and concatenating activations from only layers >= capture_layer_start.
        (Does NOT include the original scaled input when using Option A)
        """
        X_scaled = self.scaler.transform(X)
        out = X_scaled
        selected_features = []

        print("🔹 Extracting ONLY layers 3, 4, and 5 (256 + 128 + 128 dims)...")
        for idx, (W, b) in enumerate(zip(self.mlp.coefs_, self.mlp.intercepts_), 1):
            out = np.maximum(0, np.dot(out, W) + b)  # ReLU activation
            if idx >= self.capture_layer_start:
                selected_features.append(out)
                print(f"   ✅ Captured Layer {idx} -> shape {out.shape}")
            else:
                print(f"   ❌ Skipped Layer {idx} -> shape {out.shape}")

        # concatenate selected layers only (Layer 3+4+5)
        latent_features = np.concatenate(selected_features, axis=1)
        print("✅ Final reduced latent feature shape (256+128+128 = 512):", latent_features.shape)
        return latent_features

# Train feature generator
feature_gen = DenseSupervisedMLPFeatureGenerator(
    hidden_layers=(1024, 512, 256, 128, 128),
    max_iter=6000,
    alpha=1e-4,
    random_state=SEED,
    capture_layer_start=3  # capture layers 3,4,5
)
feature_gen.fit(X_train_emb, y_train)

# Generate latent features (only selected layers)
X_train_feat = feature_gen.transform(X_train_emb)
X_val_feat   = feature_gen.transform(X_val_emb)
X_test_feat  = feature_gen.transform(X_test_emb)

# Save feature generator
joblib.dump(feature_gen, os.path.join(OUTPUT_DIR, "dense_supervised_feature_generator_selected_layers.joblib"))

# ======================================================
# 2️⃣ Scale latent features
# ======================================================
print("\n=== [Stage 2] Scaling Latent Features ===")
scaler_feat = StandardScaler()
X_train_scaled = scaler_feat.fit_transform(X_train_feat)
X_val_scaled   = scaler_feat.transform(X_val_feat)
X_test_scaled  = scaler_feat.transform(X_test_feat)
joblib.dump(scaler_feat, os.path.join(OUTPUT_DIR, "latent_feature_scaler_selected_layers.joblib"))
print("✅ Latent features scaled.")

# ======================================================
# 3️⃣ Train XGBoost Regressor
# ======================================================
print("\n=== [Stage 3] Training XGBoost on selected latent features (512D) ===")

xgb_model = xgb.XGBRegressor(
    n_estimators=600,
    max_depth=12,               # slightly reduced for speed/generalization
    learning_rate=0.05,
    colsample_bytree=0.9,
    subsample=0.9,
    objective='reg:squarederror',
    random_state=SEED,
    n_jobs=-1,
    verbosity=2
)
xgb_model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_val_scaled, y_val)],
    verbose=True
)

joblib.dump(xgb_model, os.path.join(OUTPUT_DIR, "regressor_xgb_selected_layers.joblib"))
print("✅ XGBoost model saved.")

# ======================================================
# 4️⃣ Evaluation
# ======================================================
print("\n=== [Stage 4] Evaluating Model ===")

def evaluate_and_save(model, name, X_val, y_val, X_test, test_ids, output_dir):
    preds_val = model.predict(X_val)
    mse = mean_squared_error(y_val, preds_val)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_val, preds_val)
    r2 = r2_score(y_val, preds_val)

    preds_test = model.predict(X_test)
    df_out = pd.DataFrame({'sample_id': test_ids, 'predicted_price': preds_test})
    out_csv = os.path.join(output_dir, f"test_predictions_{name}.csv")
    df_out.to_csv(out_csv, index=False)

    print(f"\n📊 {name} Evaluation Metrics:")
    print(f"RMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f}\n")
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'csv': out_csv}

metrics = evaluate_and_save(
    xgb_model, "xgb_on_selected_layers",
    X_val_scaled, y_val, X_test_scaled, test_ids, OUTPUT_DIR
)

print("\n✅ Pipeline complete. Outputs saved in:", os.path.abspath(OUTPUT_DIR))
