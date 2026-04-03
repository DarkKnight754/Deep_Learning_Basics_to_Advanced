"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║        DEEP LEARNING COMPLETE GUIDE — DATASET-DRIVEN, PRODUCTION GRADE         ║
║   PART 2 — INTERMEDIATE: Activation Functions, Loss, Metrics, Optimizers       ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (accuracy_score, precision_score,
                                      recall_score, f1_score, roc_auc_score,
                                      confusion_matrix)

# ── Shared preprocessing (identical to Part 1) ──────────────────────────────
def load_and_preprocess(csv_path):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=['customer_id'])
    df['has_phone_service'] = (df['has_phone_service'] == 'Yes').astype(int)
    df['has_streaming']     = (df['has_streaming']     == 'Yes').astype(int)
    df['churn']             = (df['churn']             == 'Yes').astype(int)
    df['charges_per_month'] = df['monthly_charges'] / (df['tenure_months'] + 1)
    df['tickets_per_month'] = df['num_support_tickets'] / (df['tenure_months'] + 1)
    df['engagement_score']  = df['avg_session_mins'] * df['num_products']
    df['log_total_charges'] = np.log1p(df['total_charges'])
    cat_cols = ['gender','contract_type','payment_method','internet_service']
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=float)
    X  = df.drop(columns=['churn'])
    y  = df['churn'].values
    feat = X.columns.tolist()
    X_tv, X_test, y_tv, y_test = train_test_split(X.values, y, test_size=0.20,
                                                    stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.20,
                                                        stratify=y_tv, random_state=42)
    sc = StandardScaler()
    X_train_s = sc.fit_transform(X_train)
    X_val_s   = sc.transform(X_val)
    X_test_s  = sc.transform(X_test)
    return X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, feat, sc

CSV = 'churn_500.csv'
X_train, X_val, X_test, y_train, y_val, y_test, FEAT, SCALER = load_and_preprocess(CSV)
N_FEAT = X_train.shape[1]

print("=" * 70)
print("  DEEP LEARNING GUIDE — PART 2: INTERMEDIATE")
print("=" * 70)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — ALL ACTIVATION FUNCTIONS (with churn data context)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 6 — ACTIVATION FUNCTIONS (why each exists)")
print("─" * 70)

"""
WITHOUT activations: every layer is just a linear transform.
  Stack 100 linear layers → still just 1 linear layer.
  You cannot learn "churn if (tenure < 12) AND (tickets > 3)"

WITH activations: each layer can learn non-linear decision regions.

WHEN TO USE WHICH:
  Hidden layers  → ReLU (default), Leaky ReLU (dying ReLU fix), ELU, GELU
  Output layer   → Sigmoid (binary), Softmax (multi-class), Linear (regression)
  RNN/LSTM gates → Sigmoid (gate open/close), Tanh (cell state range)
  Transformers   → GELU (smooth, works better empirically)
"""

class Activations:

    # ── SIGMOID ──────────────────────────────────────────────────────────────
    @staticmethod
    def sigmoid(z):
        """
        σ(z) = 1 / (1 + e^-z)    Range: (0, 1)

        USE: Output layer for binary classification → probability
        AVOID in hidden layers: gradient max = 0.25 → vanishing gradient
        """
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def sigmoid_grad(z):
        s = Activations.sigmoid(z)
        return s * (1 - s)          # max = 0.25  ← gradient bottleneck

    # ── TANH ─────────────────────────────────────────────────────────────────
    @staticmethod
    def tanh(z):
        """
        tanh(z) = (e^z - e^-z) / (e^z + e^-z)    Range: (-1, 1)

        USE: RNN/LSTM hidden states (zero-centered, unlike sigmoid)
        Better than sigmoid for hidden layers (zero mean → fewer symmetry issues)
        Still vanishes for |z| >> 0
        """
        return np.tanh(z)

    @staticmethod
    def tanh_grad(z):
        return 1 - np.tanh(z)**2    # max = 1 at z=0

    # ── RELU ─────────────────────────────────────────────────────────────────
    @staticmethod
    def relu(z):
        """
        ReLU(z) = max(0, z)    Range: [0, ∞)

        USE: Default for hidden layers in feedforward nets, CNNs
        WHY: Gradient = 1 for z>0 → no vanishing
             Sparse (many zeros) → computationally efficient
             Simple derivative → fast training

        PROBLEM: "Dying ReLU" — if z always negative, neuron outputs 0
                  and gradient = 0 forever. Fix: Leaky ReLU.
        """
        return np.maximum(0, z)

    @staticmethod
    def relu_grad(z):
        return (z > 0).astype(float)   # 1 or 0 — clean!

    # ── LEAKY RELU ────────────────────────────────────────────────────────────
    @staticmethod
    def leaky_relu(z, alpha=0.01):
        """
        LReLU(z) = z if z>0 else α·z    Range: (-∞, ∞)

        FIX for dying ReLU: small gradient (α) for negative inputs
        Keeps neurons "alive" even when z < 0
        α is a hyperparameter (typically 0.01 or 0.1)
        """
        return np.where(z > 0, z, alpha * z)

    @staticmethod
    def leaky_relu_grad(z, alpha=0.01):
        return np.where(z > 0, 1.0, alpha)

    # ── ELU ──────────────────────────────────────────────────────────────────
    @staticmethod
    def elu(z, alpha=1.0):
        """
        ELU(z) = z if z>0 else α(e^z - 1)    Range: (-α, ∞)

        SMOOTHER negative region than Leaky ReLU
        Mean activations closer to zero → faster convergence
        More expensive than ReLU (exp operation)
        """
        return np.where(z > 0, z, alpha * (np.exp(z) - 1))

    @staticmethod
    def elu_grad(z, alpha=1.0):
        return np.where(z > 0, 1.0, alpha * np.exp(z))

    # ── SOFTMAX ──────────────────────────────────────────────────────────────
    @staticmethod
    def softmax(z):
        """
        softmax(z_i) = e^z_i / Σ_j e^z_j    Range: (0,1), sum=1

        USE: Output layer for MULTI-CLASS classification
             Converts raw scores to probability distribution

        NUMERICAL STABILITY: subtract max(z) before exp
        e^500 overflows; e^(500-500) = e^0 = 1 ✓
        """
        z_stable = z - np.max(z, axis=0, keepdims=True)
        exp_z    = np.exp(z_stable)
        return exp_z / (exp_z.sum(axis=0, keepdims=True) + 1e-8)

    # ── GELU ─────────────────────────────────────────────────────────────────
    @staticmethod
    def gelu(z):
        """
        GELU(z) ≈ 0.5z(1 + tanh(√(2/π)(z + 0.044715z³)))

        USE: Transformers (BERT, GPT), modern architectures
        Smooth version of ReLU with stochastic interpretation
        Empirically outperforms ReLU on NLP tasks
        """
        return 0.5 * z * (1 + np.tanh(np.sqrt(2/np.pi) * (z + 0.044715 * z**3)))

    # ── SWISH ────────────────────────────────────────────────────────────────
    @staticmethod
    def swish(z):
        """
        Swish(z) = z · σ(z)    (Google Brain, 2017)

        Self-gated: multiply by its own sigmoid
        Smooth, non-monotonic, slightly outperforms ReLU on deep nets
        Used in EfficientNet, MobileNetV3
        """
        return z * Activations.sigmoid(z)

# ── Demonstrate on REAL churn data flow ──────────────────────────────────────
# Take the pre-activation values from Layer 1 of a real network
W1_demo = np.random.randn(16, N_FEAT) * np.sqrt(2/N_FEAT)
Z1_demo = X_train[:50] @ W1_demo.T          # (50, 16) — real pre-activations

print(f"\n  Pre-activation Z1 stats (real data, 50 customers, 16 neurons):")
print(f"  mean={Z1_demo.mean():.3f}  std={Z1_demo.std():.3f}  "
      f"min={Z1_demo.min():.3f}  max={Z1_demo.max():.3f}")

acts = {
    'ReLU':       Activations.relu(Z1_demo),
    'LeakyReLU':  Activations.leaky_relu(Z1_demo),
    'ELU':        Activations.elu(Z1_demo),
    'Tanh':       Activations.tanh(Z1_demo),
    'Sigmoid':    Activations.sigmoid(Z1_demo),
    'GELU':       Activations.gelu(Z1_demo),
    'Swish':      Activations.swish(Z1_demo),
}

print(f"\n  {'Activation':15s} {'Mean':>8} {'Std':>8} {'% zeros':>9} {'Range':>18}")
print(f"  {'-'*62}")
for name, A in acts.items():
    pct_zero = (A == 0).mean()
    print(f"  {name:15s} {A.mean():>8.3f} {A.std():>8.3f} "
          f"{pct_zero:>9.1%} [{A.min():6.2f}, {A.max():6.2f}]")

print("""
  ▸ Key takeaways from real data:
    ReLU: ~38% zeros (sparse)  → fast, but dying neurons possible
    ELU:  negative mean → better centered than ReLU
    Tanh: zero-mean naturally → good for RNN gates
    GELU: smooth like tanh but range > 0 possible → Transformer choice
    RULE: Start with ReLU. If dying neurons → Leaky ReLU. For NLP → GELU.
""")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — LOSS FUNCTIONS (computed on real predictions)
# ══════════════════════════════════════════════════════════════════════════════
print("─" * 70)
print("SECTION 7 — LOSS FUNCTIONS (computed on real churn predictions)")
print("─" * 70)

"""
LOSS = a single number measuring how wrong the model is.
Training minimizes this number via gradient descent.

CHOICE OF LOSS DEPENDS ON TASK:
  Binary classification      → Binary Cross-Entropy (BCE)
  Multi-class classification → Categorical Cross-Entropy
  Regression                 → MSE or MAE or Huber
  Ranking / Metric learning  → Triplet, Contrastive, NT-Xent

WHY BCE for churn (binary)?
  BCE  penalizes confident wrong predictions MUCH harder than MSE:
    y=1, ŷ=0.01 → BCE = -log(0.01) = 4.61   MSE = 0.98
    y=1, ŷ=0.99 → BCE = -log(0.99) = 0.01   MSE = 0.0001
  This strong penalty forces the model to be calibrated (not just right/wrong).
"""

class LossFunctions:

    @staticmethod
    def bce(y_true, y_pred, eps=1e-8):
        """
        Binary Cross-Entropy:
          L = -1/m · Σ [ y·log(ŷ) + (1-y)·log(1-ŷ) ]

        Gradient w.r.t. ŷ (used in backprop):
          ∂L/∂ŷ = -(y/ŷ - (1-y)/(1-ŷ)) = (ŷ-y) / (ŷ(1-ŷ))
          Combined with sigmoid derivative: simplifies to (ŷ - y)
        """
        yp = np.clip(y_pred.flatten(), eps, 1-eps)
        yt = y_true.flatten()
        return -np.mean(yt * np.log(yp) + (1-yt) * np.log(1-yp))

    @staticmethod
    def bce_grad(y_true, y_pred, eps=1e-8):
        yp = np.clip(y_pred.flatten(), eps, 1-eps)
        return -(y_true.flatten()/yp - (1-y_true.flatten())/(1-yp)) / len(y_true)

    @staticmethod
    def categorical_ce(y_true_oh, y_pred_softmax, eps=1e-8):
        """
        Categorical Cross-Entropy (multi-class):
          L = -1/m · Σ_samples Σ_classes [ y_c · log(ŷ_c) ]
          y_true_oh: one-hot encoded  (m, C)
          y_pred:    softmax output   (m, C)
        """
        return -np.mean(np.sum(y_true_oh * np.log(y_pred_softmax + eps), axis=1))

    @staticmethod
    def mse(y_true, y_pred):
        """
        Mean Squared Error (regression):
          L = 1/m · Σ (y - ŷ)²
        Penalizes large errors quadratically.
        Sensitive to outliers (large errors dominate).
        """
        return np.mean((y_true.flatten() - y_pred.flatten())**2)

    @staticmethod
    def mae(y_true, y_pred):
        """
        Mean Absolute Error (regression):
          L = 1/m · Σ |y - ŷ|
        Robust to outliers. Not differentiable at 0 (use subgradient).
        """
        return np.mean(np.abs(y_true.flatten() - y_pred.flatten()))

    @staticmethod
    def huber(y_true, y_pred, delta=1.0):
        """
        Huber Loss (robust regression):
          L = 0.5(y-ŷ)²        if |y-ŷ| ≤ δ    (MSE-like near zero)
              δ|y-ŷ| - 0.5δ²   if |y-ŷ| > δ    (MAE-like for outliers)
        Best of both: smooth near zero, robust to outliers.
        """
        err = y_true.flatten() - y_pred.flatten()
        return np.mean(np.where(np.abs(err) <= delta,
                                0.5 * err**2,
                                delta * np.abs(err) - 0.5 * delta**2))

    @staticmethod
    def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25, eps=1e-8):
        """
        Focal Loss (for heavily imbalanced datasets, e.g. fraud detection):
          FL = -α(1-ŷ)^γ · y·log(ŷ)   for positives
               -(1-α)ŷ^γ · (1-y)·log(1-ŷ)  for negatives

        γ (gamma): focuses learning on hard, misclassified examples
        α (alpha): balances positive vs negative class weight
        Used by: RetinaNet object detection, class-imbalanced classification
        """
        yp = np.clip(y_pred.flatten(), eps, 1-eps)
        yt = y_true.flatten()
        fl = -alpha * (1-yp)**gamma * yt * np.log(yp) \
             -(1-alpha) * yp**gamma * (1-yt) * np.log(1-yp)
        return np.mean(fl)

# ── Compute all losses on REAL churn predictions ─────────────────────────────
# Use a slightly trained model to get realistic predictions
np.random.seed(99)
W_l = np.random.randn(1, N_FEAT) * 0.1
raw_logits   = X_train @ W_l.T
y_pred_proba = Activations.sigmoid(raw_logits).flatten()

print(f"\n  Sample predictions (first 8 customers):")
print(f"  y_true : {y_train[:8].tolist()}")
print(f"  y_pred : {np.round(y_pred_proba[:8], 3).tolist()}")

print(f"\n  Loss values on training set:")
print(f"  {'Loss':25s} {'Value':>10}  {'Use case'}")
print(f"  {'-'*65}")
print(f"  {'BCE':25s} {LossFunctions.bce(y_train, y_pred_proba):>10.4f}  Binary classification (OUR LOSS)")
print(f"  {'MSE':25s} {LossFunctions.mse(y_train, y_pred_proba):>10.4f}  Regression tasks")
print(f"  {'MAE':25s} {LossFunctions.mae(y_train, y_pred_proba):>10.4f}  Regression, robust")
print(f"  {'Huber (δ=0.5)':25s} {LossFunctions.huber(y_train, y_pred_proba, 0.5):>10.4f}  Regression, outlier-robust")
print(f"  {'Focal (γ=2)':25s} {LossFunctions.focal_loss(y_train, y_pred_proba):>10.4f}  Imbalanced classification")

print(f"""
  ▸ How loss drives learning (real example from our data):
    Predicted churn prob = 0.05 for a customer who DID churn (y=1):
      BCE  = -log(0.05) = {-np.log(0.05):.2f}  ← LARGE penalty
    Predicted churn prob = 0.95 for same customer:
      BCE  = -log(0.95) = {-np.log(0.95):.2f}  ← small penalty
    This gradient signal forces the model to increase confidence.
""")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — EVALUATION METRICS: loss, acc, val_loss, val_acc & MORE
# ══════════════════════════════════════════════════════════════════════════════
print("─" * 70)
print("SECTION 8 — METRICS: train_loss, val_loss, accuracy, F1, AUC & more")
print("─" * 70)

"""
METRICS DICTIONARY:

  train_loss   → loss on training data. Should decrease each epoch.
  val_loss     → loss on validation data. Monitor for overfitting.
  accuracy     → % of correct predictions. Misleading if classes imbalanced.
  val_accuracy → accuracy on val set.
  precision    → TP / (TP+FP)  — of predicted churners, how many real?
  recall       → TP / (TP+FN)  — of actual churners, how many caught?
  f1_score     → harmonic mean(precision, recall) — balanced metric
  roc_auc      → area under ROC curve — threshold-independent ranking quality

  TRAINING CURVE PATTERNS:
  ───────────────────────────────────────────────────────────────────
  train↓ val↓ in sync  →  GOOD: model is learning and generalizing
  train↓ val↑ gap grows →  OVERFITTING: memorizing training data
  train≈val both high  →  UNDERFITTING: model too simple / lr too low
  train/val zig-zags   →  lr too high / batch size too small
  ───────────────────────────────────────────────────────────────────

  FOR CHURN SPECIFICALLY:
    Missing a churner costs more than a false alarm (retention campaign is cheap).
    Therefore RECALL is more important than precision for churn.
    Use F1 or Recall as the PRIMARY metric, not accuracy.
"""

class MetricsTracker:
    """
    Tracks and analyzes training metrics like Keras history object.
    Production monitoring systems (MLflow, W&B) do exactly this.
    """

    def __init__(self):
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [],  'val_acc': [],
            'train_f1': [],   'val_f1':  [],
            'val_auc': []
        }

    def update(self, train_loss, val_loss, y_train, y_train_pred,
               y_val, y_val_pred):
        t_acc = accuracy_score(y_train, (y_train_pred >= 0.5).astype(int))
        v_acc = accuracy_score(y_val,   (y_val_pred   >= 0.5).astype(int))
        t_f1  = f1_score(y_train, (y_train_pred >= 0.5).astype(int), zero_division=0)
        v_f1  = f1_score(y_val,   (y_val_pred   >= 0.5).astype(int), zero_division=0)
        try:    v_auc = roc_auc_score(y_val, y_val_pred)
        except: v_auc = float('nan')

        self.history['train_loss'].append(train_loss)
        self.history['val_loss'].append(val_loss)
        self.history['train_acc'].append(t_acc)
        self.history['val_acc'].append(v_acc)
        self.history['train_f1'].append(t_f1)
        self.history['val_f1'].append(v_f1)
        self.history['val_auc'].append(v_auc)

    def diagnose(self):
        """Automatically diagnose training health."""
        n = len(self.history['train_loss'])
        if n < 5: return
        tl = self.history['train_loss']
        vl = self.history['val_loss']
        gap = vl[-1] - tl[-1]
        trend_val = vl[-1] - vl[max(0, n-10)]

        print(f"\n  TRAINING DIAGNOSIS (epoch {n}):")
        print(f"  train_loss={tl[-1]:.4f}  val_loss={vl[-1]:.4f}  gap={gap:+.4f}")
        if gap > 0.15:
            print("  ⚠️  OVERFITTING: val_loss >> train_loss. Add dropout/L2/more data.")
        elif tl[-1] > 0.5:
            print("  ⚠️  UNDERFITTING: loss still high. Increase capacity or train longer.")
        elif trend_val > 0.02:
            print("  ⚠️  val_loss trending UP: early stopping recommended.")
        else:
            print("  ✅  HEALTHY: model learning and generalizing.")

    def full_report(self, y_true, y_pred_proba, threshold=0.5):
        """Full evaluation report — like sklearn classification_report + more."""
        y_pred = (y_pred_proba >= threshold).astype(int)
        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)
        try:  auc = roc_auc_score(y_true, y_pred_proba)
        except: auc = float('nan')
        cm   = confusion_matrix(y_true, y_pred)

        print(f"\n  {'Metric':<15} {'Value':>8}  {'Meaning'}")
        print(f"  {'-'*60}")
        print(f"  {'Accuracy':<15} {acc:>8.4f}  {acc:.1%} of all predictions correct")
        print(f"  {'Precision':<15} {prec:>8.4f}  {prec:.1%} of predicted churners are real")
        print(f"  {'Recall':<15} {rec:>8.4f}  {rec:.1%} of actual churners caught  ← KEY")
        print(f"  {'F1 Score':<15} {f1:>8.4f}  harmonic mean of P & R")
        print(f"  {'ROC-AUC':<15} {auc:>8.4f}  0.5=random, 1.0=perfect ranking")
        print(f"\n  Confusion Matrix (rows=Actual, cols=Predicted):")
        print(f"               Pred:No  Pred:Yes")
        print(f"  Actual: No  {cm[0][0]:8d}  {cm[0][1]:7d}   TN={cm[0][0]}, FP={cm[0][1]}")
        print(f"  Actual:Yes  {cm[1][0]:8d}  {cm[1][1]:7d}   FN={cm[1][0]}, TP={cm[1][1]}")
        return dict(acc=acc, prec=prec, rec=rec, f1=f1, auc=auc)

tracker = MetricsTracker()
print(f"\n  Metrics on current (random) model:")
tracker.full_report(y_val, Activations.sigmoid(X_val @ np.random.randn(N_FEAT, 1) * 0.1).flatten())


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — ALL OPTIMIZERS (with identical network, different optimizers)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 9 — OPTIMIZERS (SGD → Momentum → RMSProp → Adam → AdaGrad)")
print("─" * 70)

"""
ALL optimizers solve:  θ ← θ - update(∇L)
They differ in HOW they compute the update.

VANILLA SGD:
  θ ← θ - lr·g
  • Simplest, but sensitive to lr and slow on flat regions
  • Every parameter gets the SAME learning rate

SGD + MOMENTUM:
  v ← β·v + g
  θ ← θ - lr·v
  • Accumulate velocity in consistent directions → faster convergence
  • Overshoots if lr too high
  • β=0.9 standard (0.9 of old velocity + 0.1 of new gradient)

ADAGRAD:
  G ← G + g²   (accumulate ALL past gradient²)
  θ ← θ - lr/√(G+ε) · g
  • Adapts lr per parameter: frequently-updated params get smaller lr
  • Good for sparse features (one-hot cols in our dataset!)
  • Problem: lr shrinks to 0 over time → stops learning

RMSPROP:
  G ← β·G + (1-β)·g²   (exponential moving average of g²)
  θ ← θ - lr/√(G+ε) · g
  • Fixed AdaGrad's dying lr by using a decaying average, not full sum
  • Great for RNNs (Hinton's slide, 2012)
  • β=0.9 standard

ADAM (ADAPTIVE MOMENT ESTIMATION):
  m ← β1·m + (1-β1)·g         (1st moment: mean of gradients)
  v ← β2·v + (1-β2)·g²        (2nd moment: variance of gradients)
  m̂ ← m/(1-β1^t)               (bias correction — important early on!)
  v̂ ← v/(1-β2^t)
  θ ← θ - lr·m̂/(√v̂+ε)
  • Combines momentum + RMSProp
  • DEFAULT choice for most deep learning
  • β1=0.9, β2=0.999, ε=1e-8  (rarely tuned)

ADAMW:
  Like Adam but L2 regularization applied to θ DIRECTLY (weight decay)
  NOT to the gradient — this is mathematically cleaner
  Used in: GPT, BERT, modern transformers

CHOOSING:
  Adam/AdamW   → default, works everywhere
  SGD+Momentum → better generalization on large datasets (ImageNet, CIFAR)
  RMSProp      → RNNs, non-stationary objectives
  AdaGrad      → sparse data, NLP bag-of-words
"""

class OptimizerBase:
    """Base class for all optimizers."""
    def __init__(self, lr): self.lr = lr
    def step(self, params: dict, grads: dict) -> dict:
        raise NotImplementedError


class SGDOptimizer(OptimizerBase):
    def step(self, params, grads):
        return {k: params[k] - self.lr * grads[k] for k in params}


class MomentumOptimizer(OptimizerBase):
    def __init__(self, lr, beta=0.9):
        super().__init__(lr)
        self.beta = beta
        self.v = {}

    def step(self, params, grads):
        updated = {}
        for k in params:
            self.v[k] = self.beta * self.v.get(k, np.zeros_like(params[k])) + grads[k]
            updated[k] = params[k] - self.lr * self.v[k]
        return updated


class AdaGradOptimizer(OptimizerBase):
    def __init__(self, lr=0.01, eps=1e-8):
        super().__init__(lr)
        self.eps = eps
        self.G = {}   # accumulated squared gradients

    def step(self, params, grads):
        updated = {}
        for k in params:
            self.G[k] = self.G.get(k, np.zeros_like(params[k])) + grads[k]**2
            updated[k] = params[k] - self.lr / (np.sqrt(self.G[k]) + self.eps) * grads[k]
        return updated


class RMSPropOptimizer(OptimizerBase):
    def __init__(self, lr=0.001, beta=0.9, eps=1e-8):
        super().__init__(lr)
        self.beta = beta
        self.eps  = eps
        self.G    = {}

    def step(self, params, grads):
        updated = {}
        for k in params:
            self.G[k] = self.beta * self.G.get(k, np.zeros_like(params[k])) \
                        + (1-self.beta) * grads[k]**2
            updated[k] = params[k] - self.lr / (np.sqrt(self.G[k]) + self.eps) * grads[k]
        return updated


class AdamOptimizer(OptimizerBase):
    """
    Adam: combines first moment (momentum) with second moment (RMSProp).

    KEY INSIGHT — Bias Correction:
      At t=1: m = (1-β1)·g ≈ 0.1·g  (very small — biased toward zero!)
      Correction: m̂ = m/(1-β1^t) → at t=1: m̂ = 0.1g/0.1 = g ✓
      Without correction: first few updates would be tiny and wrong.
    """
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params, grads):
        self.t += 1
        updated = {}
        for k in params:
            self.m[k] = self.beta1 * self.m.get(k, np.zeros_like(params[k])) \
                        + (1-self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v.get(k, np.zeros_like(params[k])) \
                        + (1-self.beta2) * grads[k]**2

            m_hat = self.m[k] / (1 - self.beta1**self.t)   # bias correction
            v_hat = self.v[k] / (1 - self.beta2**self.t)

            updated[k] = params[k] - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return updated


class AdamWOptimizer(AdamOptimizer):
    """
    AdamW = Adam + decoupled weight decay.
    Weight decay is applied directly to weights, not gradient.
    This is the modern standard for transformers.
    """
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01):
        super().__init__(lr, beta1, beta2, eps)
        self.wd = wd   # weight decay coefficient

    def step(self, params, grads):
        updated = super().step(params, grads)
        for k in updated:
            updated[k] -= self.lr * self.wd * params[k]   # direct weight decay
        return updated


# ── Compare optimizers on identical 1-layer net, same dataset ────────────────
def train_with_optimizer(opt_name, optimizer, X_tr, y_tr, X_v, y_v,
                          n_feat, epochs=80):
    """Train a 1-layer logistic regression with a given optimizer."""
    np.random.seed(42)
    W = {'w': np.random.randn(n_feat, 1) * 0.01, 'b': np.zeros((1,1))}
    loss_fn = LossFunctions.bce
    losses = []

    for ep in range(epochs):
        # Forward
        z    = X_tr @ W['w'] + W['b']
        yhat = Activations.sigmoid(z).flatten()
        loss = loss_fn(y_tr, yhat)

        # Backward (single layer: dL/dW = X.T @ (yhat - y) / m)
        m  = len(y_tr)
        dz = (yhat - y_tr).reshape(-1,1) / m
        g  = {'w': X_tr.T @ dz, 'b': dz.sum(axis=0, keepdims=True)}

        W  = optimizer.step(W, g)
        losses.append(loss)

    final_pred = Activations.sigmoid(X_v @ W['w'] + W['b']).flatten()
    val_acc    = accuracy_score(y_v, (final_pred >= 0.5).astype(int))
    val_auc    = roc_auc_score(y_v, final_pred)
    return losses, val_acc, val_auc

optimizers_to_compare = {
    'SGD (lr=0.1)':       SGDOptimizer(lr=0.1),
    'Momentum (lr=0.05)': MomentumOptimizer(lr=0.05, beta=0.9),
    'AdaGrad (lr=0.1)':   AdaGradOptimizer(lr=0.1),
    'RMSProp (lr=0.01)':  RMSPropOptimizer(lr=0.01),
    'Adam (lr=0.01)':     AdamOptimizer(lr=0.01),
    'AdamW (lr=0.01)':    AdamWOptimizer(lr=0.01, wd=0.01),
}

print(f"\n  Comparing optimizers on identical 1-layer net (80 epochs):")
print(f"  {'Optimizer':<25} {'Final Loss':>12} {'Val Acc':>10} {'Val AUC':>10}")
print(f"  {'-'*60}")
for name, opt in optimizers_to_compare.items():
    losses, val_acc, val_auc = train_with_optimizer(
        name, opt, X_train, y_train, X_val, y_val, N_FEAT)
    l_start = losses[0]
    l_end   = losses[-1]
    print(f"  {name:<25} {l_end:>12.4f} {val_acc:>10.2%} {val_auc:>10.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — FULL PRODUCTION NEURAL NETWORK (all pieces together)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 10 — FULL PRODUCTION NN: Dropout + BatchNorm + Early Stopping")
print("─" * 70)

"""
This is the industry-standard neural network for tabular data.
Every component is intentional and explained.

ARCHITECTURE: [21 → 64 → 32 → 16 → 1]
  Wider (64) first layer captures complex feature interactions
  Pyramid narrowing reduces representations progressively
  Output: single sigmoid neuron → churn probability

COMPONENTS:
  BatchNorm  → normalizes layer activations → faster convergence
  Dropout    → randomly zeros neurons → prevents co-adaptation
  He init    → correct variance for ReLU
  Adam       → adaptive learning rate per parameter
  Early Stop → stops when val_loss stops improving

BATCH NORMALIZATION:
  For each mini-batch:
    μ_B = mean of activations in batch
    σ_B = std of activations in batch
    x̂   = (x - μ_B) / (σ_B + ε)           normalize
    y   = γ·x̂ + β                           scale & shift (learned)
  During inference: use running mean/std from training
"""

class BatchNorm:
    """
    Batch Normalization layer.
    Normalizes activations to mean=0, std=1, then applies learned γ,β.
    """
    def __init__(self, n_features: int, eps: float = 1e-5, momentum: float = 0.9):
        self.gamma    = np.ones(n_features)     # scale  (learned)
        self.beta     = np.zeros(n_features)    # shift  (learned)
        self.eps      = eps
        self.momentum = momentum
        # Running statistics for inference
        self.running_mean = np.zeros(n_features)
        self.running_var  = np.ones(n_features)
        self.training = True

    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: (batch, features)"""
        if self.training:
            mu      = X.mean(axis=0)
            var     = X.var(axis=0)
            self.X_norm = (X - mu) / np.sqrt(var + self.eps)
            # Update running stats (used at inference time)
            self.running_mean = self.momentum * self.running_mean + (1-self.momentum) * mu
            self.running_var  = self.momentum * self.running_var  + (1-self.momentum) * var
            self._cache = (X, mu, var, self.X_norm)
        else:
            # Inference: use stable running statistics
            self.X_norm = (X - self.running_mean) / np.sqrt(self.running_var + self.eps)

        return self.gamma * self.X_norm + self.beta  # scale & shift

    def backward(self, dout: np.ndarray) -> np.ndarray:
        X, mu, var, X_norm = self._cache
        m = X.shape[0]

        # Gradient through scale + shift
        self.dgamma = (dout * X_norm).sum(axis=0)
        self.dbeta  = dout.sum(axis=0)

        # Gradient through normalization
        dX_norm = dout * self.gamma
        dvar    = (dX_norm * (X - mu) * -0.5 * (var + self.eps)**(-1.5)).sum(axis=0)
        dmu     = (dX_norm * -1/np.sqrt(var + self.eps)).sum(axis=0) + dvar * (-2*(X-mu)).mean(axis=0)
        dX      = dX_norm/np.sqrt(var+self.eps) + 2*dvar*(X-mu)/m + dmu/m
        return dX


class ProductionNN:
    """
    Industry-grade neural network for tabular churn prediction.
    Architecture: input → [Dense+BN+ReLU+Dropout] × 3 → sigmoid output
    """

    def __init__(self, n_in: int,
                 hidden_sizes: list = [64, 32, 16],
                 dropout_rate: float = 0.3,
                 lr: float = 0.001,
                 l2_lambda: float = 1e-4):

        self.layer_sizes  = [n_in] + hidden_sizes + [1]
        self.dropout_rate = dropout_rate
        self.l2_lambda    = l2_lambda
        self.training     = True

        # Weights (He init)
        L = len(self.layer_sizes)
        self.W = {l: np.random.randn(self.layer_sizes[l], self.layer_sizes[l-1])
                     * np.sqrt(2.0 / self.layer_sizes[l-1])
                  for l in range(1, L)}
        self.b = {l: np.zeros((self.layer_sizes[l], 1)) for l in range(1, L)}

        # Batch norm for each hidden layer
        self.bn = {l: BatchNorm(self.layer_sizes[l])
                   for l in range(1, L-1)}     # no BN on output layer

        # Adam optimizer state
        self.opt = AdamOptimizer(lr=lr)
        self.L   = L - 1   # number of weight layers

        # History
        self.history = {k: [] for k in
                        ['train_loss','val_loss','train_acc','val_acc',
                         'val_f1','val_auc']}

        params_count = sum(self.W[l].size + self.b[l].size for l in self.W)
        print(f"\n  Architecture: {' → '.join(map(str, self.layer_sizes))}")
        print(f"  Parameters: {params_count:,}")
        print(f"  Dropout: {dropout_rate}  |  L2: {l2_lambda}  |  Optimizer: Adam")

    def _relu(self, z): return np.maximum(0, z)
    def _relu_d(self, z): return (z > 0).astype(float)
    def _sigmoid(self, z): return 1/(1+np.exp(-np.clip(z,-500,500)))

    def forward(self, X: np.ndarray):
        """
        X: (batch, n_features)
        Stores all intermediates in self.cache for backprop.
        """
        self.cache = {}
        A = X.T   # (n_features, batch)

        for l in range(1, self.L + 1):
            Z = self.W[l] @ A + self.b[l]          # pre-activation
            self.cache[f'Z{l}'] = Z

            if l < self.L:
                # Hidden layer: BN → ReLU → Dropout
                A = Z.T                              # BN expects (batch, features)
                self.bn[l].training = self.training
                A = self.bn[l].forward(A).T          # apply BN

                A = self._relu(A)                    # ReLU
                self.cache[f'preA{l}'] = A.copy()   # pre-dropout

                if self.training:
                    mask = (np.random.rand(*A.shape) > self.dropout_rate).astype(float)
                    mask /= (1 - self.dropout_rate)  # inverted dropout
                    A   *= mask
                    self.cache[f'mask{l}'] = mask
            else:
                # Output layer: sigmoid only
                A = self._sigmoid(Z)

            self.cache[f'A{l}'] = A

        self.cache['A0'] = X.T
        return A.T   # (batch, 1)

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """BCE + L2 regularization."""
        bce = LossFunctions.bce(y_true, y_pred)
        # L2 regularization: penalize large weights
        l2  = (self.l2_lambda / 2) * sum(np.sum(self.W[l]**2) for l in self.W)
        return bce + l2

    def backward(self, y_true: np.ndarray):
        m  = y_true.shape[0]
        y  = y_true.reshape(1, -1)

        # Output layer
        dZ = self.cache[f'A{self.L}'] - y   # (1, batch)

        grads = {}
        for l in range(self.L, 0, -1):
            A_prev = self.cache[f'A{l-1}']
            grads[f'W{l}'] = (1/m) * dZ @ A_prev.T + self.l2_lambda * self.W[l]
            grads[f'b{l}'] = (1/m) * dZ.sum(axis=1, keepdims=True)

            if l > 1:
                dA = self.W[l].T @ dZ

                # Reverse dropout
                if self.training and f'mask{l-1}' in self.cache:
                    dA *= self.cache[f'mask{l-1}']

                # Reverse ReLU
                dA = dA * self._relu_d(self.cache[f'preA{l-1}'])

                # Reverse BatchNorm
                dA = self.bn[l-1].backward(dA.T).T
                dZ = dA

        # Adam update
        param_dict = {f'W{l}': self.W[l] for l in self.W}
        param_dict.update({f'b{l}': self.b[l] for l in self.b})
        grad_dict  = grads
        updated    = self.opt.step(param_dict, grad_dict)
        for l in self.W:
            self.W[l] = updated[f'W{l}']
            self.b[l] = updated[f'b{l}']

    def fit(self, X_tr, y_tr, X_v, y_v,
            epochs=200, batch_size=32, patience=20, verbose=True):
        """
        Full training loop with:
          - Mini-batch gradient descent
          - Early stopping (restore best weights)
          - Full metric tracking
        """
        best_val_loss   = float('inf')
        best_weights    = None
        patience_cnt    = 0

        hdr = f"  {'Ep':>4} | {'TrLoss':>8} | {'VlLoss':>8} | {'TrAcc':>7} | {'VlAcc':>7} | {'VlF1':>7} | {'VlAUC':>7}"
        sep = f"  {'-'*65}"
        if verbose:
            print(hdr); print(sep)

        for ep in range(1, epochs+1):
            self.training = True

            # ── Shuffle ────────────────────────────────────────────────────
            idx   = np.random.permutation(len(X_tr))
            X_shf = X_tr[idx]; y_shf = y_tr[idx]

            # ── Mini-batch loop ────────────────────────────────────────────
            batch_losses = []
            for s in range(0, len(X_shf), batch_size):
                Xb = X_shf[s:s+batch_size]; yb = y_shf[s:s+batch_size]
                pb  = self.forward(Xb)
                bl  = self.compute_loss(yb, pb)
                self.backward(yb)
                batch_losses.append(bl)

            # ── Evaluate ───────────────────────────────────────────────────
            self.training = False
            tr_pred  = self.forward(X_tr).flatten()
            tr_loss  = self.compute_loss(y_tr, tr_pred)
            tr_acc   = accuracy_score(y_tr, (tr_pred >= 0.5).astype(int))

            vl_pred  = self.forward(X_v).flatten()
            vl_loss  = self.compute_loss(y_v, vl_pred)
            vl_acc   = accuracy_score(y_v,  (vl_pred >= 0.5).astype(int))
            vl_f1    = f1_score(y_v, (vl_pred >= 0.5).astype(int), zero_division=0)
            try:    vl_auc = roc_auc_score(y_v, vl_pred)
            except: vl_auc = float('nan')

            # ── Log ────────────────────────────────────────────────────────
            self.history['train_loss'].append(tr_loss)
            self.history['val_loss'].append(vl_loss)
            self.history['train_acc'].append(tr_acc)
            self.history['val_acc'].append(vl_acc)
            self.history['val_f1'].append(vl_f1)
            self.history['val_auc'].append(vl_auc)

            # ── Early stopping ─────────────────────────────────────────────
            if vl_loss < best_val_loss - 1e-4:
                best_val_loss = vl_loss
                best_weights  = {l: (self.W[l].copy(), self.b[l].copy())
                                 for l in self.W}
                patience_cnt  = 0
                mark = " ◀"
            else:
                patience_cnt += 1
                mark = ""

            if verbose and (ep % 25 == 0 or ep == 1):
                print(f"  {ep:>4} | {tr_loss:>8.4f} | {vl_loss:>8.4f} | "
                      f"{tr_acc:>7.2%} | {vl_acc:>7.2%} | "
                      f"{vl_f1:>7.3f} | {vl_auc:>7.3f}{mark}")

            if patience_cnt >= patience:
                if verbose:
                    print(f"\n  ⏸ Early stop at epoch {ep}  "
                          f"(no improvement for {patience} epochs)")
                    print(f"  ✅ Restoring best weights  (val_loss={best_val_loss:.4f})")
                if best_weights:
                    for l in self.W:
                        self.W[l], self.b[l] = best_weights[l]
                break

        return self.history

    def evaluate(self, X, y, label=""):
        self.training = False
        yp = self.forward(X).flatten()
        m = MetricsTracker()
        print(f"\n  {label} Final Evaluation:")
        return m.full_report(y, yp)

    def predict_proba(self, X):
        self.training = False
        return self.forward(X).flatten()


# ── Train the full production model ──────────────────────────────────────────
print(f"\n  Training Production NN on {CSV}:")
prod_model = ProductionNN(n_in=N_FEAT, hidden_sizes=[64,32,16],
                          dropout_rate=0.3, lr=0.001, l2_lambda=1e-4)

hist = prod_model.fit(X_train, y_train, X_val, y_val,
                      epochs=200, batch_size=32, patience=20, verbose=True)

# Final evaluation on held-out test set
prod_model.evaluate(X_train, y_train, "Train")
prod_model.evaluate(X_val,   y_val,   "Validation")
prod_model.evaluate(X_test,  y_test,  "Test (FINAL — never seen during training)")

# Overfitting diagnosis
tracker2 = MetricsTracker()
for tl, vl, ta, va in zip(hist['train_loss'], hist['val_loss'],
                           hist['train_acc'], hist['val_acc']):
    tracker2.history['train_loss'].append(tl)
    tracker2.history['val_loss'].append(vl)
tracker2.diagnose()

print("\n✅  PART 2 COMPLETE — Activations, Loss, Metrics, All Optimizers, Production NN")
print("    Continue with:  part3_cnn_rnn_lstm_gru.py")
