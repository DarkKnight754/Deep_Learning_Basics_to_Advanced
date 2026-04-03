"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║        DEEP LEARNING COMPLETE GUIDE — DATASET-DRIVEN, PRODUCTION GRADE         ║
║            Basic → Intermediate → Advanced  |  Churn Prediction Dataset        ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║  PART 1 — FOUNDATIONS  (Perceptron, Forward/Backward Prop, Vectors, Embeddings)║
╚══════════════════════════════════════════════════════════════════════════════════╝

DATASET:  Telecom Customer Churn  (500 customers, 15 columns)
TASK:     Binary Classification  — Will customer churn? (Yes / No)

Every concept is demonstrated on the SAME real dataset throughout.
No synthetic toy arrays — real tabular data the whole way.
"""

# ─────────────────────────────────────────────────────────────────────────────
# SHARED IMPORTS & DATASET LOADER  (used by all parts)
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import warnings, os, pickle
warnings.filterwarnings('ignore')
np.random.seed(42)

from sklearn.model_selection   import train_test_split
from sklearn.preprocessing     import StandardScaler
from sklearn.metrics           import (accuracy_score, precision_score,
                                        recall_score, f1_score, roc_auc_score,
                                        confusion_matrix)

# ── MASTER PREPROCESSING FUNCTION  (reused by every section) ─────────────────
def load_and_preprocess(csv_path: str):
    """
    Load raw CSV → clean → feature-engineer → one-hot encode → scale.
    Returns X_train, X_val, X_test (scaled numpy arrays) + y splits + metadata.

    WHY a single function?
      In production every model must see data preprocessed identically.
      A shared function prevents train/serve skew — the #1 silent killer
      of production ML systems.
    """
    df = pd.read_csv(csv_path)

    # ── 1. Drop ID ───────────────────────────────────────────────────────────
    df = df.drop(columns=['customer_id'])

    # ── 2. Binary cast ───────────────────────────────────────────────────────
    df['has_phone_service'] = (df['has_phone_service'] == 'Yes').astype(int)
    df['has_streaming']     = (df['has_streaming']     == 'Yes').astype(int)
    df['churn']             = (df['churn']             == 'Yes').astype(int)

    # ── 3. Feature engineering ───────────────────────────────────────────────
    df['charges_per_month'] = df['monthly_charges'] / (df['tenure_months'] + 1)
    df['tickets_per_month'] = df['num_support_tickets'] / (df['tenure_months'] + 1)
    df['engagement_score']  = df['avg_session_mins'] * df['num_products']
    df['log_total_charges'] = np.log1p(df['total_charges'])

    # ── 4. One-hot encode ─────────────────────────────────────────────────────
    cat_cols = ['gender', 'contract_type', 'payment_method', 'internet_service']
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=float)

    # ── 5. Split X / y ────────────────────────────────────────────────────────
    X = df.drop(columns=['churn'])
    y = df['churn'].values
    feature_names = X.columns.tolist()

    # ── 6. Train / val / test split  (stratified) ────────────────────────────
    X_tv, X_test, y_tv, y_test = train_test_split(
        X.values, y, test_size=0.20, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.20, stratify=y_tv, random_state=42)

    # ── 7. Scale  (fit on train ONLY) ────────────────────────────────────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    meta = dict(feature_names=feature_names, scaler=scaler,
                n_features=X_train_s.shape[1],
                n_train=len(y_train), n_val=len(y_val), n_test=len(y_test))
    return X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, meta

CSV = 'churn_500.csv'
X_train, X_val, X_test, y_train, y_val, y_test, META = load_and_preprocess(CSV)

print("=" * 70)
print("  DEEP LEARNING GUIDE — PART 1: FOUNDATIONS")
print("=" * 70)
print(f"\n  Dataset  : {CSV}")
print(f"  Features : {META['n_features']}")
print(f"  Train    : {META['n_train']}  Val: {META['n_val']}  Test: {META['n_test']}")
print(f"  Churn %  : {y_train.mean():.1%} (train)  {y_val.mean():.1%} (val)  {y_test.mean():.1%} (test)")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — PERCEPTRON FROM SCRATCH
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 1 — PERCEPTRON (trained on churn dataset)")
print("─" * 70)

"""
A PERCEPTRON is the simplest possible "neural network" — a single neuron.

  Anatomy of one prediction:
  ─────────────────────────────────────────────────────────────────────
  Input row (1 customer):  [age=0.3, tenure=-1.2, charges=0.8, ...]
                                 ↓  each feature × its weight
  Weighted sum:            z = w1·x1 + w2·x2 + ... + wn·xn + b
                                 ↓  activation function
  Output:                  ŷ = step(z)  →  0 or 1  (churn or not)
  ─────────────────────────────────────────────────────────────────────

  WEIGHT ASSIGNMENT  — how weights start and how they change:
    • Start:  random small values  (~N(0, 0.01))
    • Update: Perceptron Rule:  w += lr * (y_true - y_pred) * x
      If prediction is correct → error=0 → weights don't move
      If prediction is wrong   → error=±1 → weights pulled toward truth

  LIMITATION:  Can only learn linearly separable patterns.
               Churn is not linearly separable → we need multiple layers.
"""

class Perceptron:
    """Single neuron. Trained with Perceptron Learning Rule."""

    def __init__(self, n_features: int, lr: float = 0.01):
        # He-style small init (common even for perceptrons in production)
        self.w  = np.random.randn(n_features) * 0.01
        self.b  = 0.0
        self.lr = lr
        self.train_acc_history = []

    def _step(self, z: np.ndarray) -> np.ndarray:
        """Step activation: z >= 0 → 1 else 0"""
        return (z >= 0).astype(int)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forward pass:  z = X @ w + b  →  step(z)"""
        return self._step(X @ self.w + self.b)           # shape: (n_samples,)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 30):
        """
        Training loop:
          For each sample:
            1. Predict
            2. Compute error = y_true - y_pred
            3. Update: w += lr * error * x
                        b += lr * error
        """
        print(f"\n  Training Perceptron | features={X.shape[1]}, "
              f"samples={X.shape[0]}, epochs={epochs}")
        print(f"  {'Epoch':>6}  {'Errors':>8}  {'Accuracy':>10}")
        print(f"  {'-'*30}")

        for epoch in range(1, epochs + 1):
            errors = 0
            # Iterate sample-by-sample (true SGD)
            for xi, yi in zip(X, y):
                pred  = self._step(np.dot(self.w, xi) + self.b)
                error = int(yi) - int(pred)
                if error != 0:
                    self.w += self.lr * error * xi
                    self.b += self.lr * error
                    errors += 1

            acc = accuracy_score(y, self.predict(X))
            self.train_acc_history.append(acc)

            if epoch % 10 == 0 or epoch == 1:
                print(f"  {epoch:>6}  {errors:>8}  {acc:>10.2%}")

        print(f"\n  Final train accuracy : {self.train_acc_history[-1]:.2%}")
        print(f"  Val   accuracy       : {accuracy_score(y_val, self.predict(X_val)):.2%}")

# Train on real churn data
p = Perceptron(n_features=META['n_features'], lr=0.01)
p.fit(X_train, y_train, epochs=30)

print("""
  ▸ WHY accuracy may plateau:
    Perceptron can't solve non-linear boundaries. Churn depends on
    complex interactions (e.g. high charges AND low tenure AND month-to-month).
    A single straight line can't separate these classes.
    → Solution: multiple layers + non-linear activations (next sections).
""")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — VECTORS: HOW DATASET ROWS BECOME MATH
# ══════════════════════════════════════════════════════════════════════════════
print("─" * 70)
print("SECTION 2 — VECTORS: HOW A CUSTOMER ROW BECOMES A MATH VECTOR")
print("─" * 70)

"""
Every customer in the CSV is a ROW of numbers after preprocessing.
That row IS a vector — a point in n-dimensional space.

RAW ROW (before encoding):
  age=34, tenure=24, monthly_charges=65.5, contract_type=Month-to-month ...

AFTER one-hot + scaling:
  [0.31, -0.51, -0.52, ..., 1.0, 0.0, 1.0, ...]
   ───────────────────────── ──────────── ─────
   scaled numeric features   one-hot cols  ...

This 21-dimensional vector is what the neural network actually sees.

KEY VECTOR OPERATIONS used in every layer:

  Dot product (similarity):   a·b = Σ(ai * bi)
  Matrix multiply (layer):    Z = W @ X          [weights × features]
  Cosine similarity:          cos(θ) = a·b / (||a|| · ||b||)
  L2 norm (vector length):    ||a|| = sqrt(Σ ai²)
"""

# Take a real customer from training data
customer_idx = 0
raw_vec   = X_train[customer_idx]            # after preprocessing + scaling
label     = y_train[customer_idx]

print(f"\n  Customer #{customer_idx} feature vector (first 8 dims of {META['n_features']}):")
print(f"  {np.round(raw_vec[:8], 3)}")
print(f"  Churn label: {int(label)} ({'Yes' if label else 'No'})")

# Demo: how two customers compare (cosine similarity)
c1 = X_train[0]
c2 = X_train[1]
c3 = X_train[2]

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

sim_12 = cosine_sim(c1, c2)
sim_13 = cosine_sim(c1, c3)

print(f"\n  Cosine similarity between customers:")
print(f"  C0 vs C1 (labels {int(y_train[0])},{int(y_train[1])}): {sim_12:.3f}")
print(f"  C0 vs C2 (labels {int(y_train[0])},{int(y_train[2])}): {sim_13:.3f}")
print(f"  → Closer to 1.0 = more similar feature profiles")

# Show the actual matrix multiply that happens in layer 1
W_demo = np.random.randn(4, META['n_features']) * 0.1   # 4 neurons, n_features inputs
z_demo = W_demo @ raw_vec                                 # (4,) — 4 pre-activations
print(f"\n  Demo Layer-1 forward pass (4 neurons):")
print(f"  W shape: {W_demo.shape}  ×  x shape: {raw_vec.shape}  =  z shape: {z_demo.shape}")
print(f"  z = {np.round(z_demo, 3)}")
print(f"  ReLU(z) = {np.round(np.maximum(0, z_demo), 3)}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — FORWARD PROPAGATION (MULTI-LAYER)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 3 — FORWARD PROPAGATION (Multi-Layer NN on Churn Data)")
print("─" * 70)

"""
FORWARD PROPAGATION = computing a prediction from input to output.

For a 3-layer network [21 → 16 → 8 → 1]:

  Layer 1 (hidden):   Z1 = W1 @ X.T + b1     shape: (16, batch)
                       A1 = ReLU(Z1)           shape: (16, batch)

  Layer 2 (hidden):   Z2 = W2 @ A1 + b2       shape: (8,  batch)
                       A2 = ReLU(Z2)           shape: (8,  batch)

  Layer 3 (output):   Z3 = W3 @ A2 + b3       shape: (1,  batch)
                       A3 = sigmoid(Z3)         shape: (1,  batch)
                       → probability of churn

WEIGHT SHAPES (must match perfectly):
  W1: (16, 21)   — 16 neurons, each connected to all 21 inputs
  W2: (8,  16)   — 8  neurons, each connected to all 16 prev
  W3: (1,  8)    — 1  output,  connected to all 8 prev

WEIGHT INITIALIZATION — WHY IT MATTERS:
  All zeros:     all neurons learn the same thing (symmetry problem)
  Too large:     exploding activations / gradients
  Too small:     vanishing gradients
  He init:       W ~ N(0, sqrt(2/n_in))  ← optimal for ReLU
  Xavier init:   W ~ N(0, sqrt(1/n_in))  ← optimal for tanh/sigmoid
"""

class ForwardNet:
    """
    Transparent forward-pass-only network.
    Every intermediate value is stored and printed so you can
    see exactly what shape flows through each layer.
    """

    def __init__(self, layer_sizes: list):
        """
        layer_sizes: e.g. [21, 16, 8, 1]
        Creates weights between every adjacent pair.
        """
        self.L = len(layer_sizes) - 1      # number of weight layers
        self.W, self.b = {}, {}

        for l in range(1, self.L + 1):
            n_in  = layer_sizes[l-1]
            n_out = layer_sizes[l]
            # He initialization
            self.W[l] = np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in)
            self.b[l] = np.zeros((n_out, 1))

        self.layer_sizes = layer_sizes

    def relu(self, z):    return np.maximum(0, z)
    def sigmoid(self, z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def forward_verbose(self, X: np.ndarray, sample_idx: int = 0):
        """
        Forward pass with shape + value trace for one sample.
        X: (batch, features)  →  internally transposed to (features, batch)
        """
        A = X.T                            # (n_features, batch)
        print(f"\n  Input shape: {X.shape}  →  transposed to {A.shape}")

        for l in range(1, self.L + 1):
            Z = self.W[l] @ A + self.b[l]
            is_output = (l == self.L)
            A = self.sigmoid(Z) if is_output else self.relu(Z)
            act_name = 'sigmoid' if is_output else 'ReLU'

            print(f"\n  Layer {l}:")
            print(f"    W{l} {self.W[l].shape} @ A{l-1} {(self.W[l].shape[1], A.shape[1])}"
                  f"  + b{l} {self.b[l].shape}  →  Z{l} {Z.shape}")
            print(f"    {act_name}(Z{l})  →  A{l} {A.shape}")
            print(f"    Sample[{sample_idx}] Z{l}[:4] = {np.round(Z[:4, sample_idx], 3)}")
            print(f"    Sample[{sample_idx}] A{l}[:4] = {np.round(A[:4, sample_idx], 3)}")

        print(f"\n  Output (churn probability) = {A[0, sample_idx]:.4f}")
        return A.T

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Clean forward pass, returns (batch, 1) predictions."""
        A = X.T
        for l in range(1, self.L + 1):
            Z = self.W[l] @ A + self.b[l]
            A = self.sigmoid(Z) if l == self.L else self.relu(Z)
        return A.T

# Show forward pass on a mini-batch of 4 real customers
batch_X = X_train[:4]
batch_y = y_train[:4]

fnet = ForwardNet([META['n_features'], 16, 8, 1])
print(f"\n  Running verbose forward pass on {len(batch_X)} real customers:")
print(f"  Actual labels: {batch_y.tolist()}")
_ = fnet.forward_verbose(batch_X)
raw_preds = fnet.forward(batch_X).flatten()
print(f"\n  Raw predictions (untrained): {np.round(raw_preds, 3)}")
print(f"  Binary predictions:          {(raw_preds >= 0.5).astype(int).tolist()}")
print(f"  (Random weights → random predictions — weights must be trained)")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — BACKWARD PROPAGATION + WEIGHT UPDATE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 4 — BACKWARD PROPAGATION + WEIGHT UPDATE")
print("─" * 70)

"""
BACKPROPAGATION = applying the chain rule to compute ∂Loss/∂W for every W.

INTUITION:
  "Which weights were most responsible for the wrong prediction?
   Push them in the direction that reduces the error."

CHAIN RULE (2-layer example):
  L = BCE(y, ŷ)
  ŷ = sigmoid(Z2)      Z2 = W2 @ A1 + b2
  A1 = ReLU(Z1)        Z1 = W1 @ X  + b1

  ∂L/∂W2 = ∂L/∂ŷ · ∂ŷ/∂Z2 · ∂Z2/∂W2
          = (ŷ - y) · A1.T     (simplified for sigmoid + BCE)

  ∂L/∂W1 = ∂L/∂ŷ · ∂ŷ/∂Z2 · ∂Z2/∂A1 · ∂A1/∂Z1 · ∂Z1/∂W1
          = (W2.T @ dZ2) · ReLU'(Z1) · X.T

GRADIENT DESCENT update:
  W = W - lr * ∂L/∂W
  b = b - lr * ∂L/∂b

The word "backward" = we go from output layer → input layer,
                       passing gradients backwards through each layer.
"""

class BackpropNet:
    """
    2-layer net with full manual forward + backward on real dataset.
    Every gradient is explicitly named and shaped.
    """

    def __init__(self, n_in: int, n_h1: int, n_h2: int, n_out: int = 1):
        # He initialization
        self.W1 = np.random.randn(n_h1, n_in)  * np.sqrt(2/n_in)
        self.b1 = np.zeros((n_h1, 1))
        self.W2 = np.random.randn(n_h2, n_h1)  * np.sqrt(2/n_h1)
        self.b2 = np.zeros((n_h2, 1))
        self.W3 = np.random.randn(n_out, n_h2) * np.sqrt(2/n_h2)
        self.b3 = np.zeros((n_out, 1))

    def relu(self, z):         return np.maximum(0, z)
    def relu_d(self, z):       return (z > 0).astype(float)
    def sigmoid(self, z):      return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def forward(self, X):
        """X: (batch, features) — returns predictions and caches intermediates."""
        A0 = X.T                            # (features, batch)

        self.Z1 = self.W1 @ A0 + self.b1   # (n_h1, batch)
        self.A1 = self.relu(self.Z1)

        self.Z2 = self.W2 @ self.A1 + self.b2
        self.A2 = self.relu(self.Z2)

        self.Z3 = self.W3 @ self.A2 + self.b3
        self.A3 = self.sigmoid(self.Z3)    # (1, batch) probabilities

        self.A0 = A0                        # cache input
        return self.A3.T                    # (batch, 1)

    def bce_loss(self, y_true, y_pred, eps=1e-8):
        """Binary Cross-Entropy: L = -mean[ y·log(ŷ) + (1-y)·log(1-ŷ) ]"""
        yp = np.clip(y_pred.flatten(), eps, 1-eps)
        yt = y_true.flatten()
        return -np.mean(yt * np.log(yp) + (1-yt) * np.log(1-yp))

    def backward(self, y_true):
        """
        Compute all gradients via chain rule.
        Returns dict of gradients for inspection.
        """
        m  = y_true.shape[0]
        y  = y_true.reshape(1, -1)          # (1, batch)

        # ── Layer 3 (output) ────────────────────────────────────────────────
        # d(BCE)/d(sigmoid) simplifies beautifully to:  A3 - y
        dZ3 = self.A3 - y                              # (1, batch)
        dW3 = (1/m) * dZ3 @ self.A2.T                 # (1, n_h2)
        db3 = (1/m) * dZ3.sum(axis=1, keepdims=True)  # (1, 1)

        # ── Layer 2 (hidden) ────────────────────────────────────────────────
        dA2  = self.W3.T @ dZ3                         # (n_h2, batch)
        dZ2  = dA2 * self.relu_d(self.Z2)              # element-wise × ReLU'
        dW2  = (1/m) * dZ2 @ self.A1.T                # (n_h2, n_h1)
        db2  = (1/m) * dZ2.sum(axis=1, keepdims=True)

        # ── Layer 1 (hidden) ────────────────────────────────────────────────
        dA1  = self.W2.T @ dZ2                         # (n_h1, batch)
        dZ1  = dA1 * self.relu_d(self.Z1)
        dW1  = (1/m) * dZ1 @ self.A0.T                # (n_h1, n_in)
        db1  = (1/m) * dZ1.sum(axis=1, keepdims=True)

        self.grads = dict(dW1=dW1, db1=db1, dW2=dW2, db2=db2, dW3=dW3, db3=db3)
        return self.grads

    def gradient_descent_step(self, lr: float):
        """Vanilla gradient descent weight update."""
        self.W1 -= lr * self.grads['dW1']
        self.b1 -= lr * self.grads['db1']
        self.W2 -= lr * self.grads['dW2']
        self.b2 -= lr * self.grads['db2']
        self.W3 -= lr * self.grads['dW3']
        self.b3 -= lr * self.grads['db3']

    def train_one_epoch(self, X, y, lr=0.01):
        preds  = self.forward(X)
        loss   = self.bce_loss(y, preds)
        self.backward(y)
        self.gradient_descent_step(lr)
        return loss

# Demonstrate gradient shapes + values on real data
bnet = BackpropNet(META['n_features'], 16, 8, 1)

# One forward + backward pass on real customers
preds_before = bnet.forward(X_train[:8])
loss_before  = bnet.bce_loss(y_train[:8], preds_before)
grads        = bnet.backward(y_train[:8])

print(f"\n  Gradient shapes (match their weight shapes):")
for k, v in grads.items():
    print(f"    {k}: {v.shape}  — mean abs value: {np.abs(v).mean():.6f}")

print(f"\n  Loss before weight update : {loss_before:.4f}")
bnet.gradient_descent_step(lr=0.01)
preds_after  = bnet.forward(X_train[:8])
loss_after   = bnet.bce_loss(y_train[:8], preds_after)
print(f"  Loss after  weight update : {loss_after:.4f}  (should decrease ↓)")

# Show W1 changed
w1_before_demo = np.random.randn(16, META['n_features']) * np.sqrt(2/META['n_features'])
print(f"\n  W1[0,:3] before: {np.round(bnet.W1[0,:3] + 0.01*grads['dW1'][0,:3], 5)}")
print(f"  W1[0,:3] after : {np.round(bnet.W1[0,:3], 5)}")
print(f"  Δ (gradient × lr): {np.round(-0.01*grads['dW1'][0,:3], 6)}")

# Train for a few epochs to show learning
print(f"\n  Training BackpropNet (full grad descent, no optimizer):")
print(f"  {'Epoch':>5} | {'Loss':>8}")
for ep in range(1, 21):
    loss = bnet.train_one_epoch(X_train, y_train, lr=0.01)
    if ep in [1, 5, 10, 20]:
        preds_val = bnet.forward(X_val)
        val_acc   = accuracy_score(y_val, (preds_val.flatten() >= 0.5).astype(int))
        print(f"  {ep:>5} | {loss:>8.4f}  val_acc={val_acc:.2%}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — EMBEDDINGS: WHAT THEY ARE & HOW THEY STORE INFORMATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 5 — EMBEDDINGS: FROM CATEGORIES TO DENSE VECTORS")
print("─" * 70)

"""
EMBEDDINGS convert discrete categories (contract type, payment method)
into dense real-valued vectors that the network can learn from.

ONE-HOT (what we did above):
  'Month-to-month' → [1, 0, 0]
  'One year'       → [0, 1, 0]
  'Two year'       → [0, 0, 1]
  ✗ High dimensional  ✗ No semantic meaning  ✓ Simple

EMBEDDING (learned representation):
  'Month-to-month' → [0.82, -0.31, 0.15, ...]   ← 4-dim learned vector
  'One year'       → [0.21,  0.44, -0.08, ...]
  'Two year'       → [-0.55, 0.73,  0.22, ...]
  ✓ Compact  ✓ Similar contracts become similar vectors  ✓ Learned

HOW IT WORKS:
  1. Create embedding matrix E  of shape (vocab_size, embed_dim)
  2. Each category ID indexes ONE ROW of E
  3. Forward: just a lookup  →  E[category_id]
  4. Backward: gradient flows only to the looked-up rows

IN PRODUCTION (NLP):
  word2vec / GloVe / FastText = pre-trained embeddings
  Transformer models learn their own embeddings from scratch

FOR TABULAR DATA:
  Entity embeddings (used by fast.ai, LightGBM teams) can outperform
  one-hot for high-cardinality categoricals like zip codes, user IDs.
"""

class EmbeddingLayer:
    """
    Lookup-table based embedding.
    Simulates what nn.Embedding (PyTorch) or tf.keras.layers.Embedding does.
    """

    def __init__(self, vocab_size: int, embed_dim: int):
        # Small random init — will be learned via backprop
        self.E  = np.random.randn(vocab_size, embed_dim) * 0.1
        self.vocab_size = vocab_size
        self.embed_dim  = embed_dim
        self._last_ids  = None              # for backprop

    def forward(self, ids: np.ndarray) -> np.ndarray:
        """
        ids: (batch,) integer category IDs
        returns: (batch, embed_dim)  — just an index operation!
        """
        self._last_ids = ids
        return self.E[ids]                  # O(1) per sample — very fast

    def backward(self, grad_output: np.ndarray, lr: float = 0.01):
        """
        Only update rows that were actually used.
        grad_output: (batch, embed_dim)
        """
        # Accumulate gradients for repeated IDs
        grad_E = np.zeros_like(self.E)
        np.add.at(grad_E, self._last_ids, grad_output)
        self.E -= lr * grad_E

    def most_similar(self, query_id: int, top_k: int = 3) -> list:
        """Find most similar categories by cosine similarity."""
        q_vec  = self.E[query_id]
        sims   = self.E @ q_vec / (
                    np.linalg.norm(self.E, axis=1) * np.linalg.norm(q_vec) + 1e-8)
        ranked = np.argsort(sims)[::-1]
        return [(int(i), round(float(sims[i]), 3)) for i in ranked[:top_k]]

# Demo: embed the 'contract_type' column from our dataset
df_raw = pd.read_csv(CSV)
contract_vocab = {c: i for i, c in enumerate(df_raw['contract_type'].unique())}
contract_ids   = df_raw['contract_type'].map(contract_vocab).values[:20]

emb = EmbeddingLayer(vocab_size=len(contract_vocab), embed_dim=4)

print(f"\n  Contract vocab: {contract_vocab}")
print(f"  First 5 contract IDs: {contract_ids[:5]}")
print(f"\n  Initial embeddings (before training):")
for contract, idx in contract_vocab.items():
    print(f"    [{idx}] {contract:25s}: {np.round(emb.E[idx], 3)}")

# Simulate a few gradient steps (as if trained end-to-end)
for _ in range(100):
    ids    = contract_ids
    vecs   = emb.forward(ids)
    # Fake gradient (in reality comes from loss function)
    grad   = np.random.randn(*vecs.shape) * 0.01
    emb.backward(grad, lr=0.05)

print(f"\n  Embeddings after 100 gradient steps:")
for contract, idx in contract_vocab.items():
    print(f"    [{idx}] {contract:25s}: {np.round(emb.E[idx], 3)}")

print(f"\n  Most similar to 'Month-to-month' (id=0):")
for idx, sim in emb.most_similar(0, top_k=3):
    name = [k for k,v in contract_vocab.items() if v == idx][0]
    print(f"    {name:25s}: cosine_sim = {sim:.3f}")

print("""
  ▸ In production NLP:
      text = "customer is very frustrated"
      tokens = ["customer", "is", "very", "frustrated"]
      ids    = [245, 12, 87, 1834]          ← vocabulary indices
      embs   = E[ids]                        ← (4, 128) — 4 words × 128 dims
      These 128-dim vectors flow into LSTM or Transformer.

  ▸ For tabular data (like our churn dataset):
      High-cardinality cols (zip code, product SKU) → Embedding
      Low-cardinality cols (<10 unique) → One-Hot (as we did)
      Ordered cols (star rating 1-5) → OrdinalEncoder
""")

print("\n✅  PART 1 COMPLETE — Perceptron, Vectors, Forward Prop, Backprop, Embeddings")
print("    Continue with:  part2_activations_loss_optimizers.py")
