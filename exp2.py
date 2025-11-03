# ======================================================
# Regression Pipeline:
# Cached embeddings -> Supervised MLP (128D) -> XGBoost
# ======================================================

import os
import random
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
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

print("Loaded shapes:")
print("Train:", X_train_emb.shape, y_train.shape)
print("Val:", X_val_emb.shape, y_val.shape)
print("Test:", X_test_emb.shape)

# ------------------------
# 1️⃣ Supervised Feature Generator (MLP 128D)
print("\n=== Training Supervised MLP Feature Generator (128D) ===")

class SupervisedMLPFeatureGenerator:
    def __init__(self, hidden_dim=128, max_iter=5000, random_state=42):
        self.hidden_dim = hidden_dim
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.mlp = MLPRegressor(
            hidden_layer_sizes=(self.hidden_dim,),
            activation='relu',
            solver='adam',
            max_iter=self.max_iter,
            random_state=self.random_state,
            verbose=True
        )

        # Supervised: predict target y
        self.mlp.fit(X_scaled, y)
        return self

    def transform(self, X):
        X_scaled = self.scaler.transform(X)
        W = self.mlp.coefs_[0]        # input -> hidden weights
        b = self.mlp.intercepts_[0]   # hidden layer bias
        hidden = np.maximum(0, np.dot(X_scaled, W) + b)  # ReLU activations
        return hidden

# Train feature generator
feature_gen = SupervisedMLPFeatureGenerator(hidden_dim=128, max_iter=5000, random_state=SEED)
feature_gen.fit(X_train_emb, y_train)

# Generate latent features
X_train_feat = feature_gen.transform(X_train_emb)
X_val_feat   = feature_gen.transform(X_val_emb)
X_test_feat  = feature_gen.transform(X_test_emb)

print("Latent feature shapes:", X_train_feat.shape, X_val_feat.shape, X_test_feat.shape)

# Save feature generator
joblib.dump(feature_gen, os.path.join(OUTPUT_DIR, "supervised_feature_generator_128d.joblib"))

# Save latent features
np.savez(os.path.join(OUTPUT_DIR, "latent_features_128d_supervised.npz"),
         X_train=X_train_feat, y_train=y_train,
         X_val=X_val_feat, y_val=y_val,
         X_test=X_test_feat, test_ids=test_ids)
print("Saved latent features to latent_features_128d_supervised.npz")

# ------------------------
# 2️⃣ XGBoost on 128D supervised features
print("\n=== Training XGBoost on supervised 128D features ===")
xgb_model = xgb.XGBRegressor(
    n_estimators=400,
    max_depth=10,
    learning_rate=0.05,
    objective='reg:squarederror',
    n_jobs=4,
    verbosity=1,
    random_state=SEED
)
xgb_model.fit(X_train_feat, y_train)
joblib.dump(xgb_model, os.path.join(OUTPUT_DIR, "regressor_xgboost_supervised_128d.joblib"))
print("XGBoost training completed and model saved.")

# ------------------------
# Evaluation & saving predictions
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

    print(f"{name}: RMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f}\n")
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'csv': out_csv}

metrics = {}
metrics['xgboost_on_supervised_128d'] = evaluate_and_save(
    xgb_model, "xgboost_on_supervised_128d", X_val_feat, y_val, X_test_feat, test_ids, OUTPUT_DIR
)

# ------------------------
# Summary
print("\n=== Validation Metrics Summary ===")
for name, met in metrics.items():
    print(f"{name}: RMSE={met['rmse']:.4f} | MAE={met['mae']:.4f} | R2={met['r2']:.4f}")

print(f"\nAll outputs saved under: {os.path.abspath(OUTPUT_DIR)}")
