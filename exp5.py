# ======================================================
# Regression Pipeline:
# Dense Supervised MLP Feature Generator (Deep + L2 + Concatenate Input) 
# -> PCA -> LightGBM & XGBoost on scaled latent features
# ======================================================

import os
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb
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
# 1️⃣ Dense Supervised MLP Feature Generator
print("\n=== Training Dense Supervised MLP Feature Generator ===")

class DenseSupervisedMLPFeatureGenerator:
    def __init__(self, hidden_layers=(1024, 512, 256, 128, 64), max_iter=5000, alpha=1e-4, random_state=42):
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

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
        return self

    def transform(self, X):
        X_scaled = self.scaler.transform(X)
        out = X_scaled
        stacked_features = []

        for W, b in zip(self.mlp.coefs_, self.mlp.intercepts_):
            out = np.maximum(0, np.dot(out, W) + b)  
            stacked_features.append(out)

        latent_features = np.concatenate([X_scaled] + stacked_features, axis=1)
        return latent_features

# Train feature generator
feature_gen = DenseSupervisedMLPFeatureGenerator(
    hidden_layers=(1024, 512, 256, 128, 64),
    max_iter=5000,
    alpha=1e-4,
    random_state=SEED
)
feature_gen.fit(X_train_emb, y_train)

# Generate latent features
X_train_feat = feature_gen.transform(X_train_emb)
X_val_feat   = feature_gen.transform(X_val_emb)
X_test_feat  = feature_gen.transform(X_test_emb)

print("Latent feature shapes (stacked + original):", 
      X_train_feat.shape, X_val_feat.shape, X_test_feat.shape)

# Save feature generator & latent features
joblib.dump(feature_gen, os.path.join(OUTPUT_DIR, "dense_supervised_feature_generator_dense_alpha_concat.joblib"))
np.savez(os.path.join(OUTPUT_DIR, "latent_features_dense_supervised_dense_alpha_concat.npz"),
         X_train=X_train_feat, y_train=y_train,
         X_val=X_val_feat, y_val=y_val,
         X_test=X_test_feat, test_ids=test_ids)
print("Saved latent features and feature generator.")

# ------------------------
# Optional scaling of latent features for GBMs
scaler_feat = StandardScaler()
X_train_feat_scaled = scaler_feat.fit_transform(X_train_feat)
X_val_feat_scaled   = scaler_feat.transform(X_val_feat)
X_test_feat_scaled  = scaler_feat.transform(X_test_feat)

# Save scaler
joblib.dump(scaler_feat, os.path.join(OUTPUT_DIR, "latent_feature_scaler.joblib"))

# ------------------------
# Apply PCA to reduce dimensionality
pca = TruncatedSVD(n_components=512, random_state=SEED)
X_train_pca = pca.fit_transform(X_train_feat_scaled)
X_val_pca   = pca.transform(X_val_feat_scaled)
X_test_pca  = pca.transform(X_test_feat_scaled)
joblib.dump(pca, os.path.join(OUTPUT_DIR, "latent_feature_pca_512.joblib"))

print("PCA applied. Reduced feature shapes:", X_train_pca.shape, X_val_pca.shape, X_test_pca.shape)

# ------------------------
# 2️⃣ Regression: LightGBM & XGBoost on PCA features
print("\n=== Training LightGBM and XGBoost on PCA features ===")

# LightGBM
lgbm_model = lgb.LGBMRegressor(
    n_estimators=600,
    max_depth=15,
    learning_rate=0.05,
    random_state=SEED,
    n_jobs=-1
)
lgbm_model.fit(X_train_pca, y_train)
joblib.dump(lgbm_model, os.path.join(OUTPUT_DIR, "regressor_lgbm_dense_supervised_pca.joblib"))

# XGBoost
xgb_model = xgb.XGBRegressor(
    n_estimators=600,
    max_depth=15,
    learning_rate=0.05,
    objective='reg:squarederror',
    random_state=SEED,
    n_jobs=-1
)
xgb_model.fit(X_train_pca, y_train)
joblib.dump(xgb_model, os.path.join(OUTPUT_DIR, "regressor_xgb_dense_supervised_pca.joblib"))

print("LightGBM and XGBoost training completed and models saved.")

# ------------------------
# 3️⃣ Evaluation & saving predictions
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
metrics['lgbm_on_dense_supervised_pca'] = evaluate_and_save(
    lgbm_model, "lgbm_on_dense_supervised_pca", X_val_pca, y_val, X_test_pca, test_ids, OUTPUT_DIR
)
metrics['xgb_on_dense_supervised_pca'] = evaluate_and_save(
    xgb_model, "xgb_on_dense_supervised_pca", X_val_pca, y_val, X_test_pca, test_ids, OUTPUT_DIR
)

# ------------------------
# Summary
print("\n=== Validation Metrics Summary ===")
for name, met in metrics.items():
    print(f"{name}: RMSE={met['rmse']:.4f} | MAE={met['mae']:.4f} | R2={met['r2']:.4f}")

print(f"\nAll outputs saved under: {os.path.abspath(OUTPUT_DIR)}")
