"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║        DEEP LEARNING COMPLETE GUIDE — DATASET-DRIVEN, PRODUCTION GRADE         ║
║      PART 3 — ADVANCED: CNN, RNN + BPTT, LSTM, GRU  (with real data)          ║
╚══════════════════════════════════════════════════════════════════════════════════╝

HOW WE USE THE CHURN DATASET HERE:
  CNN  → reshape customer feature rows into 1D "signal" and apply conv filters
         (demonstrates ALL conv mechanics: kernel, stride, padding, pooling)
  RNN  → treat monthly usage records as a TIME SERIES per customer
  LSTM → same time series, with long-term memory cells
  GRU  → same, with simplified gating

  In real production:
    CNN  → images (2D), text (1D), audio spectrograms
    RNN/LSTM/GRU → text sequences, time-series, speech, logs
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import accuracy_score, f1_score, roc_auc_score

# ── Shared preprocessing ────────────────────────────────────────────────────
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
    Xtr = sc.fit_transform(X_train)
    Xv  = sc.transform(X_val)
    Xte = sc.transform(X_test)
    return Xtr, Xv, Xte, y_train, y_val, y_test, feat, sc

CSV = 'churn_500.csv'
X_train, X_val, X_test, y_train, y_val, y_test, FEAT, SCALER = load_and_preprocess(CSV)
N_FEAT = X_train.shape[1]

print("=" * 70)
print("  DEEP LEARNING GUIDE — PART 3: ADVANCED")
print("=" * 70)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — CNN: ALL MECHANICS (Kernel, Stride, Padding, Pooling, Filters)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 11 — CNN: Kernel, Stride, Padding, Pooling, Filters")
print("─" * 70)

"""
CNN INTUITION:
  Instead of fully connecting every input to every neuron (MLP),
  a CNN uses small shared FILTERS that slide across the input.
  → Detects local patterns regardless of WHERE they appear.

FOR OUR CHURN DATA:
  Treat each customer's 21 features as a 1D signal of length 21.
  A 1D CNN applies filters across the feature axis.
  Real-world use: 1D CNN for ECG signals, text, time-series windows.

  2D CNN (for images): filter slides over H×W.
  1D CNN (for sequences): filter slides over length.

KEY CONCEPTS:
─────────────────────────────────────────────────────────────────────────────

KERNEL / FILTER:
  Small weight matrix (e.g. size 3) that slides across input.
  Each kernel detects ONE type of pattern.
  Multiple kernels → multiple "feature maps" (channels).
  The kernel weights are LEARNED via backprop.

  Example kernel (edge detector):
    [-1, 0, 1]   → fires when signal rises left-to-right

STRIDE:
  How many positions the kernel moves each step.
  stride=1 → every position (overlapping)  → larger output
  stride=2 → every other position          → halves output size
  stride=k → output size = floor((L - K) / k) + 1

PADDING:
  'valid' → no padding, output shrinks
  'same'  → pad input with zeros so output = input length
  padding = (K-1)//2  for same padding with stride=1

OUTPUT SIZE FORMULA (1D):
  L_out = floor((L_in + 2*padding - kernel_size) / stride) + 1

FILTERS / CHANNELS:
  Each filter produces one output channel.
  n_filters = number of output channels.
  More filters → richer feature extraction but more parameters.

POOLING (spatial downsampling + translation invariance):
  Max Pooling:     take max in each window  → detects PRESENCE of feature
  Average Pooling: take mean in window      → smoother, used in GAP
  Global Avg Pool: collapse spatial dim to 1 → compact representation

RECEPTIVE FIELD:
  How much of the original input each output neuron "sees".
  Deeper layers have larger receptive fields.
  Stack: 3-3-3 kernels → receptive field = 7 on original input.

PARAMETER SHARING:
  The SAME kernel weights are used at every position.
  MLP [21 → 64]: 21×64 = 1,344 parameters
  CNN [21, k=3, n_filters=8]: 3×8 = 24 parameters  ← much fewer!
  This is why CNNs are efficient: they don't re-learn at each position.
"""

class Conv1D:
    """
    1D Convolution layer — demonstrates every CNN concept.
    Operates on shape (batch, length, channels).
    """

    def __init__(self, n_filters: int, kernel_size: int,
                 stride: int = 1, padding: str = 'valid'):
        """
        n_filters:   number of output channels (feature maps)
        kernel_size: width of each filter
        stride:      step size
        padding:     'valid' (shrink) or 'same' (preserve length)
        """
        self.F     = n_filters
        self.K     = kernel_size
        self.S     = stride
        self.pad   = padding

        # Kernel shape: (n_filters, kernel_size, in_channels)
        # Initialized with He scaling
        self.W = None   # lazy init on first forward (don't know in_channels yet)
        self.b = None

    def _init_weights(self, in_channels: int):
        fan_in     = self.K * in_channels
        self.W     = np.random.randn(self.F, self.K, in_channels) * np.sqrt(2/fan_in)
        self.b     = np.zeros(self.F)
        self.in_ch = in_channels

    def _pad(self, X: np.ndarray) -> np.ndarray:
        """Apply zero padding for 'same' mode."""
        if self.pad == 'valid':
            return X
        p = (self.K - 1) // 2
        # X shape: (batch, length, channels)
        return np.pad(X, ((0,0),(p,p),(0,0)), mode='constant')

    def output_length(self, L_in: int) -> int:
        if self.pad == 'same':
            return int(np.ceil(L_in / self.S))
        return (L_in - self.K) // self.S + 1

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        X:      (batch, length, in_channels)
        returns (batch, L_out, n_filters)

        The core operation at each position:
          output[b, i, f] = sum over (k, c) of X[b, i*S+k, c] * W[f, k, c] + b[f]
          = dot product of filter f with the local window in X
        """
        batch, L, C = X.shape
        if self.W is None:
            self._init_weights(C)

        X_pad = self._pad(X)                     # (batch, L_pad, C)
        L_out = self.output_length(L)
        out   = np.zeros((batch, L_out, self.F))

        # Slide each filter across the sequence
        for i in range(L_out):
            start = i * self.S
            patch = X_pad[:, start:start+self.K, :]  # (batch, K, C)
            # Apply all F filters at once
            # patch: (batch, K, C) → reshape → (batch, K*C)
            # W: (F, K, C)         → reshape → (F, K*C)
            out[:, i, :] = patch.reshape(batch, -1) @ self.W.reshape(self.F, -1).T + self.b

        self._cache = (X, X_pad, out)
        return out   # (batch, L_out, n_filters)


class MaxPool1D:
    """
    1D Max Pooling:
      Takes the maximum value within each window.
      Provides translation invariance:
        "it doesn't matter WHERE exactly in the window the feature appears"
      Common pool_size=2, stride=2 → halves the sequence length.
    """
    def __init__(self, pool_size: int = 2, stride: int = None):
        self.P = pool_size
        self.S = stride if stride else pool_size

    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: (batch, length, channels) → (batch, L_out, channels)"""
        batch, L, C = X.shape
        L_out = (L - self.P) // self.S + 1
        out   = np.zeros((batch, L_out, C))
        self._mask = np.zeros_like(X)   # for backprop

        for i in range(L_out):
            s = i * self.S
            window = X[:, s:s+self.P, :]          # (batch, P, C)
            out[:, i, :] = window.max(axis=1)

            # Record where the max was (needed for backprop)
            idx = window.argmax(axis=1)            # (batch, C)
            for b in range(batch):
                for c in range(C):
                    self._mask[b, s+idx[b,c], c] = 1
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Route gradient only to the max positions."""
        batch, L_out, C = dout.shape
        dX = np.zeros_like(self._mask)
        for i in range(L_out):
            s = i * self.S
            dX[:, s:s+self.P, :] += self._mask[:, s:s+self.P, :] * dout[:, i:i+1, :]
        return dX


class AvgPool1D: 
    """
    1D Average Pooling:
      Takes mean within each window.
      Smoother signal. Used in Global Average Pooling (GAP).
      GAP: pool_size = entire sequence → single vector per channel
    """
    def __init__(self, pool_size: int = 2, stride: int = None):
        self.P = pool_size
        self.S = stride if stride else pool_size

    def forward(self, X: np.ndarray) -> np.ndarray:
        batch, L, C = X.shape
        L_out = (L - self.P) // self.S + 1
        out   = np.zeros((batch, L_out, C))
        for i in range(L_out):
            s = i * self.S
            out[:, i, :] = X[:, s:s+self.P, :].mean(axis=1)
        return out


class GlobalAvgPool1D:
    """
    Global Average Pooling: collapse entire spatial dimension.
    X: (batch, length, channels) → (batch, channels)
    Used just before the final Dense layer in modern CNNs.
    Replaces Flatten → avoids huge parameter matrices.
    """
    def forward(self, X: np.ndarray) -> np.ndarray:
        return X.mean(axis=1)   # (batch, channels)


def relu(x): return np.maximum(0, x)
def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


# ── Demonstrate ALL conv mechanics on real customer features ─────────────────
# Treat each customer's 21 features as a 1D signal (length=21, channels=1)
X_1d = X_train[:8].reshape(8, N_FEAT, 1)   # (batch=8, length=21, channels=1)

print(f"\n  Input shape (8 customers as 1D signals): {X_1d.shape}")
print(f"  Each row = one customer's 21 scaled features")

# ── STRIDE demo ───────────────────────────────────────────────────────────────
print(f"\n  STRIDE COMPARISON (kernel=3, 1 filter, 'valid' padding):")
for stride in [1, 2, 3]:
    c = Conv1D(n_filters=1, kernel_size=3, stride=stride, padding='valid')
    out = c.forward(X_1d)
    L_out = c.output_length(N_FEAT)
    formula = f"({N_FEAT} - 3) / {stride} + 1 = {L_out}"
    print(f"    stride={stride}: output_length = {out.shape[1]}  [{formula}]")

# ── PADDING demo ──────────────────────────────────────────────────────────────
print(f"\n  PADDING COMPARISON (kernel=3, stride=1):")
for padding in ['valid', 'same']:
    c = Conv1D(n_filters=4, kernel_size=3, stride=1, padding=padding)
    out = c.forward(X_1d)
    print(f"    padding='{padding}': input_len={N_FEAT} → output_len={out.shape[1]}")
    print(f"      {'shrinks input' if padding == 'valid' else 'preserves input length'}")

# ── FILTER (n_filters) demo ───────────────────────────────────────────────────
print(f"\n  FILTER COUNT (kernel=3, stride=1, 'same' padding):")
for n_f in [1, 4, 8, 16]:
    c = Conv1D(n_filters=n_f, kernel_size=3, stride=1, padding='same')
    out = c.forward(X_1d)
    params = c.W.size + c.b.size
    print(f"    n_filters={n_f:2d}: output={out.shape}  params={params}")

# ── POOLING demo ──────────────────────────────────────────────────────────────
print(f"\n  POOLING TYPES on (8, 21, 8) feature map:")
conv = Conv1D(n_filters=8, kernel_size=3, stride=1, padding='same')
feat_map = relu(conv.forward(X_1d))   # (8, 21, 8)
print(f"    After conv+ReLU: {feat_map.shape}")

max_out = MaxPool1D(pool_size=2, stride=2).forward(feat_map)
avg_out = AvgPool1D(pool_size=2, stride=2).forward(feat_map)
gap_out = GlobalAvgPool1D().forward(feat_map)
print(f"    MaxPool (2,2):    {max_out.shape}  ← takes max in each 2-wide window")
print(f"    AvgPool (2,2):    {avg_out.shape}  ← takes mean in each 2-wide window")
print(f"    GlobalAvgPool:    {gap_out.shape}  ← collapses length entirely")

# ── FULL 1D CNN PIPELINE ──────────────────────────────────────────────────────
print(f"\n  FULL 1D CNN FORWARD PASS (batch=8 customers):")
print(f"  Architecture: Input → Conv(k=3,f=8,same) → ReLU → MaxPool → GAP → Dense → Sigmoid")
print()

step_shapes = []
X_flow = X_1d.copy()
step_shapes.append(('Input', X_flow.shape))

# Conv layer 1: 8 filters, kernel=3, same padding
c1  = Conv1D(n_filters=8, kernel_size=3, stride=1, padding='same')
X_flow = relu(c1.forward(X_flow))
step_shapes.append(('Conv(k=3,f=8,same)+ReLU', X_flow.shape))

# MaxPool
X_flow = MaxPool1D(pool_size=2, stride=2).forward(X_flow)
step_shapes.append(('MaxPool(2,2)', X_flow.shape))

# Conv layer 2: 16 filters
c2 = Conv1D(n_filters=16, kernel_size=3, stride=1, padding='same')
X_flow = relu(c2.forward(X_flow))
step_shapes.append(('Conv(k=3,f=16,same)+ReLU', X_flow.shape))

# Global Average Pooling → (batch, 16)
X_flow = GlobalAvgPool1D().forward(X_flow)
step_shapes.append(('GlobalAvgPool', X_flow.shape))

# Dense output layer
W_out  = np.random.randn(1, 16) * 0.1
b_out  = np.zeros((1,1))
logits = X_flow @ W_out.T + b_out.T
preds  = sigmoid(logits.flatten())
step_shapes.append(('Dense(1)+Sigmoid', preds.shape))

for name, shape in step_shapes:
    print(f"    {name:<35} → {str(shape)}")

print(f"\n  Output (churn probabilities): {np.round(preds, 3)}")
print(f"  Actual labels:                {y_train[:8].tolist()}")

print(f"""
  ▸ CNN FACTS for interviews:
    Total conv params = kernel_size × in_channels × n_filters + n_filters (bias)
    Conv1 params = 3 × 1 × 8 + 8 = 32
    Conv2 params = 3 × 8 × 16 + 16 = 400
    Dense params = 16 × 1 + 1 = 17
    Total = 449  vs  MLP [21→64→1] = 1,409 params  ← CNN is MORE efficient

    WHY CNNs generalize better on spatial/sequential data:
      Parameter sharing: same kernel at every position
      Translation invariance: max-pool doesn't care where feature appears
      Hierarchical: low-level → high-level features as depth increases
""")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — RNN + BPTT (BACKPROPAGATION THROUGH TIME)
# ══════════════════════════════════════════════════════════════════════════════
print("─" * 70)
print("SECTION 12 — RNN + BPTT  (treating tenure history as a sequence)")
print("─" * 70)

"""
RNN MOTIVATION:
  Standard NN treats each input independently.
  RNN maintains a HIDDEN STATE that acts as memory across timesteps.

  For churn: imagine tracking a customer's behavior each month for 6 months.
    Month 1: [charges=65, tickets=0, sessions=45]
    Month 2: [charges=70, tickets=1, sessions=42]
    Month 3: [charges=80, tickets=3, sessions=30]  ← degrading engagement
    Month 4: [charges=80, tickets=4, sessions=20]
    Month 5: [charges=80, tickets=5, sessions=10]
    Month 6: [charges=80, tickets=6, sessions=5]   ← about to churn!
  The PATTERN over time predicts churn better than any single snapshot.

RNN EQUATIONS:
  h_t = tanh(W_hh · h_{t-1} + W_xh · x_t + b_h)
  y_t = W_hy · h_t + b_y

  h_t  = hidden state at time t         (the "memory")
  x_t  = input at time t
  W_hh = recurrent weight (same matrix at EVERY timestep!)
  W_xh = input→hidden weight
  tanh  = keeps hidden state in [-1, 1] range

BACKPROPAGATION THROUGH TIME (BPTT):
  Unroll the RNN for T steps, then backprop as if it's a T-layer deep net.
  Gradient flows:  ∂L/∂W = Σ_t [ ∂L_t/∂h_t · ∂h_t/∂W ]

  PROBLEM: Vanishing gradients for long sequences.
    ∂h_t/∂h_0 = ∏_{k=1}^{t} ∂h_k/∂h_{k-1} = ∏ (W_hh · diag(tanh'))
    tanh' ≤ 1, W_hh small → product → 0 exponentially
    → Gradients at t=0 effectively = 0 for T > 20

  EXPLODING GRADIENTS: product can also → ∞
    Fix: GRADIENT CLIPPING (clip gradient norm to threshold)

  TRUNCATED BPTT: only backprop through last k steps (k=10-100)
    Approximation used in practice for very long sequences.
"""

# ── Generate SYNTHETIC monthly time-series from our churn dataset ─────────────
def make_monthly_sequences(csv_path, n_months=6, n_samples=300):
    """
    Simulate monthly usage sequences per customer.
    Use real customers as the FINAL month, simulate prior months
    by adding Gaussian noise + a trend based on churn label.

    In production: replace with actual historical monthly tables.
    """
    df = pd.read_csv(csv_path)
    df['churn_int'] = (df['churn'] == 'Yes').astype(int)

    # Use 3 numeric features as our time-series features
    features = ['monthly_charges', 'avg_session_mins', 'num_support_tickets']
    sc = StandardScaler()
    base = sc.fit_transform(df[features].values[:n_samples])  # (n_samples, 3)
    y   = df['churn_int'].values[:n_samples]

    # Create sequences: shape (n_samples, n_months, n_features)
    seqs = np.zeros((n_samples, n_months, 3))
    for i, (b, label) in enumerate(zip(base, y)):
        for t in range(n_months):
            # If churning: engagement (session_mins) degrades over time
            # If staying:  relatively stable
            noise = np.random.randn(3) * 0.1
            if label == 1:
                # Simulate degrading engagement toward final month
                trend = np.array([0.0, -(t * 0.15), (t * 0.12)])  # charges flat, sessions↓, tickets↑
            else:
                trend = np.array([0.0, (t * 0.02), -(t * 0.01)])
            seqs[i, t] = b + trend + noise

    return seqs, y

seqs, y_seq = make_monthly_sequences(CSV, n_months=6, n_samples=300)
seq_tv, seq_test, y_seq_tv, y_seq_test = train_test_split(seqs, y_seq,
                                          test_size=0.2, stratify=y_seq, random_state=42)
seq_train, seq_val, y_seq_train, y_seq_val = train_test_split(seq_tv, y_seq_tv,
                                              test_size=0.2, stratify=y_seq_tv, random_state=42)

print(f"\n  Monthly sequence data:")
print(f"  Shape: {seq_train.shape}  (samples × months × features)")
print(f"  Features: [monthly_charges, avg_session_mins, num_support_tickets]")
print(f"  Train: {len(y_seq_train)}  Val: {len(y_seq_val)}  Test: {len(y_seq_test)}")

# ── RNN Implementation ────────────────────────────────────────────────────────
class VanillaRNN:
    """
    Vanilla RNN with BPTT — trained to predict churn from a 6-month sequence.

    Forward:  h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t + b_h)
              y   = sigmoid(W_hy @ h_T + b_y)   ← classify at last step
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int = 1):
        self.H  = hidden_size
        scale_h = np.sqrt(1 / hidden_size)   # Xavier for tanh
        scale_x = np.sqrt(1 / input_size)

        self.W_hh = np.random.randn(hidden_size, hidden_size) * scale_h
        self.W_xh = np.random.randn(hidden_size, input_size)  * scale_x
        self.b_h  = np.zeros((hidden_size, 1))
        self.W_hy = np.random.randn(output_size, hidden_size) * scale_h
        self.b_y  = np.zeros((output_size, 1))

        # Adam state
        self._init_adam()

    def _init_adam(self):
        params = ['W_hh','W_xh','b_h','W_hy','b_y']
        self.m = {k: np.zeros_like(getattr(self,k)) for k in params}
        self.v = {k: np.zeros_like(getattr(self,k)) for k in params}
        self.t = 0
        self.lr = 0.001
        self.b1, self.b2, self.eps_a = 0.9, 0.999, 1e-8

    def _adam_step(self, grads: dict):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1-self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1-self.b2) * g**2
            m_hat = self.m[k] / (1 - self.b1**self.t)
            v_hat = self.v[k] / (1 - self.b2**self.t)
            param = getattr(self, k)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps_a)

    def forward(self, X: np.ndarray):
        """
        X: (batch, T, input_size)
        Returns final prediction (batch,) and caches all h_t for BPTT.
        """
        batch, T, _ = X.shape
        self.X  = X
        self.T  = T

        # Cache all hidden states (needed for BPTT)
        self.H_cache = np.zeros((batch, T+1, self.H))   # H_cache[:,0,:] = h_0 = zeros

        for t in range(T):
            xt  = X[:, t, :].T                          # (input_size, batch)
            h_prev = self.H_cache[:, t, :].T            # (H, batch)

            # h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t + b_h)
            z_t = self.W_hh @ h_prev + self.W_xh @ xt + self.b_h
            self.H_cache[:, t+1, :] = np.tanh(z_t).T

        # Classify at last hidden state h_T
        h_T   = self.H_cache[:, -1, :].T              # (H, batch)
        self.z_out  = self.W_hy @ h_T + self.b_y
        self.y_pred = 1 / (1 + np.exp(-np.clip(self.z_out, -500, 500)))
        return self.y_pred.flatten()                   # (batch,)

    def bce_loss(self, y_true, y_pred, eps=1e-8):
        yp = np.clip(y_pred, eps, 1-eps)
        return -np.mean(y_true * np.log(yp) + (1-y_true) * np.log(1-yp))

    def backward(self, y_true: np.ndarray):
        """
        BPTT: compute gradients by unrolling through T timesteps.

        Key insight: W_hh is SHARED across all timesteps.
        Its gradient is the SUM of contributions from every timestep.

        dL/dW_hh = Σ_{t=1}^{T} dL/dh_t · dh_t/dW_hh
                 = Σ_{t=1}^{T} δ_t · h_{t-1}.T

        where δ_t = dL/dz_t (propagated through time via W_hh.T)
        """
        batch = len(y_true)
        y     = y_true.reshape(1, -1)
        m     = batch

        # ── Output layer ─────────────────────────────────────────────────
        dy = (self.y_pred - y) / m                    # (1, batch)
        dW_hy = dy @ self.H_cache[:, -1, :]           # (1, H)
        db_y  = dy.sum(axis=1, keepdims=True)

        # ── Propagate gradient through tanh into last hidden state ───────
        dh_next = self.W_hy.T @ dy                    # (H, batch)

        dW_hh = np.zeros_like(self.W_hh)
        dW_xh = np.zeros_like(self.W_xh)
        db_h  = np.zeros_like(self.b_h)

        # ── BPTT: go backward through all timesteps ───────────────────────
        for t in reversed(range(self.T)):
            h_t    = self.H_cache[:, t+1, :].T        # (H, batch)
            h_prev = self.H_cache[:, t,   :].T        # (H, batch)
            x_t    = self.X[:, t, :].T                # (input, batch)

            # Tanh derivative: 1 - tanh²(z_t) = 1 - h_t²
            dtanh  = dh_next * (1 - h_t**2)

            dW_hh += dtanh @ h_prev.T
            dW_xh += dtanh @ x_t.T
            db_h  += dtanh.sum(axis=1, keepdims=True)

            # Pass gradient to previous timestep
            dh_next = self.W_hh.T @ dtanh

            # GRADIENT CLIPPING — prevents exploding gradients
            # (critical for RNNs on long sequences)
            for grad in [dW_hh, dW_xh, db_h, dh_next]:
                np.clip(grad, -1.0, 1.0, out=grad)

        grads = dict(W_hh=dW_hh, W_xh=dW_xh, b_h=db_h,
                     W_hy=dW_hy, b_y=db_y)
        self._adam_step(grads)

    def fit(self, X_tr, y_tr, X_v, y_v, epochs=60, batch_size=32):
        print(f"\n  Training VanillaRNN [H={self.H}] on {len(y_tr)} monthly sequences")
        print(f"  {'Epoch':>5} | {'TrainLoss':>10} | {'ValAcc':>8} | {'Note'}")
        print(f"  {'-'*50}")

        for ep in range(1, epochs+1):
            idx = np.random.permutation(len(X_tr))
            Xs, ys = X_tr[idx], y_tr[idx]
            losses = []

            for s in range(0, len(Xs), batch_size):
                Xb = Xs[s:s+batch_size]; yb = ys[s:s+batch_size]
                pb  = self.forward(Xb)
                bl  = self.bce_loss(yb, pb)
                self.backward(yb)
                losses.append(bl)

            if ep % 15 == 0 or ep == 1:
                vp      = self.forward(X_v)
                vl      = self.bce_loss(y_v, vp)
                v_acc   = accuracy_score(y_v, (vp >= 0.5).astype(int))
                note = "← vanishing grad visible" if ep == 1 else ""
                print(f"  {ep:>5} | {np.mean(losses):>10.4f} | {v_acc:>8.2%} | {note}")

        # Final metrics
        vp_final = self.forward(X_v)
        v_auc = roc_auc_score(y_v, vp_final) if len(np.unique(y_v)) > 1 else float('nan')
        print(f"\n  Final → Val Acc={accuracy_score(y_v,(vp_final>=.5).astype(int)):.2%}  "
              f"Val AUC={v_auc:.3f}")

rnn = VanillaRNN(input_size=3, hidden_size=16, output_size=1)
rnn.fit(seq_train, y_seq_train, seq_val, y_seq_val, epochs=60, batch_size=32)

print(f"""
  ▸ WHY vanilla RNN struggles on long sequences:
    Gradient for month 1 = ∂L/∂h_1 = ∂L/∂h_6 · (W_hh)^5 · (tanh')^5
    tanh' ≤ 1, small W_hh → product → 0 → month 1 contributes nothing
    → RNN "forgets" early months → solution: LSTM/GRU
""")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 13 — LSTM: Long Short-Term Memory
# ══════════════════════════════════════════════════════════════════════════════
print("─" * 70)
print("SECTION 13 — LSTM: Long Short-Term Memory")
print("─" * 70)

"""
LSTM SOLVES VANISHING GRADIENT with a CELL STATE (C_t):
  A "conveyor belt" that information can flow along with minimal modification.
  The key is ADDITIVE updates to C_t (not multiplicative like vanilla RNN).

  dC_t/dC_{t-1} = f_t  (forget gate values, ≈ 1 when remembering)
  This keeps gradients from vanishing over time.

4 COMPONENTS (all learned via backprop):

  FORGET GATE:  f_t = σ(W_f · [h_{t-1}; x_t] + b_f)
    Range (0,1). Decides what % of old cell state to keep.
    f_t ≈ 0 → forget everything.  f_t ≈ 1 → keep everything.

  INPUT GATE:   i_t = σ(W_i · [h_{t-1}; x_t] + b_i)
    Range (0,1). How much of the new candidate to let in.

  GATE/CANDIDATE: g_t = tanh(W_g · [h_{t-1}; x_t] + b_g)
    Range (-1,1). Candidate values to potentially add to cell state.

  CELL UPDATE:  C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t
    ⊙ = element-wise multiply.
    ADDITIVE: gradient can flow through the "+" without vanishing!

  OUTPUT GATE:  o_t = σ(W_o · [h_{t-1}; x_t] + b_o)
    What to expose from the cell state.

  HIDDEN STATE: h_t = o_t ⊙ tanh(C_t)
    The output that flows to the next layer / timestep.

CHURN EXAMPLE:
  Early months (high engagement):
    f_t ≈ 1 → remember past engagement
    i_t ≈ small → don't overwrite positive memory
  Later months (declining engagement):
    f_t ≈ 0 for engagement dims → forget good history
    i_t ≈ 1, g_t negative → write declining signal to cell
  Final prediction uses h_T which summarizes the entire trajectory.
"""

class LSTMCell:
    """
    Single LSTM timestep.
    Implements all 4 gates with He initialization and explicit gradient flow.
    """

    def __init__(self, input_size: int, hidden_size: int):
        self.H  = hidden_size
        self.I  = input_size
        n_concat = input_size + hidden_size   # [x_t; h_{t-1}] concatenated

        def W(n_out):
            return np.random.randn(n_out, n_concat) * np.sqrt(2/n_concat)
        def b(n_out):
            return np.zeros((n_out, 1))

        # 4 gate weight matrices
        self.Wf, self.bf = W(hidden_size), b(hidden_size)   # forget
        self.Wi, self.bi = W(hidden_size), b(hidden_size)   # input
        self.Wg, self.bg = W(hidden_size), b(hidden_size)   # gate (candidate)
        self.Wo, self.bo = W(hidden_size), b(hidden_size)   # output

        # Forget gate bias initialized to 1 (encourages remembering at start)
        # Trick used by: TensorFlow, PyTorch defaults
        self.bf += 1.0

    def sigmoid(self, z): return 1/(1+np.exp(-np.clip(z,-500,500)))

    def forward(self, x_t, h_prev, C_prev):
        """
        x_t:    (input_size, batch)
        h_prev: (hidden_size, batch)
        C_prev: (hidden_size, batch)

        Returns: h_t, C_t, cache
        """
        # Concatenate inputs: [x_t; h_{t-1}]
        concat = np.vstack([x_t, h_prev])    # (input+hidden, batch)

        # 4 Gate computations (parallelizable in practice)
        f_t = self.sigmoid(self.Wf @ concat + self.bf)   # forget
        i_t = self.sigmoid(self.Wi @ concat + self.bi)   # input
        g_t = np.tanh(   self.Wg @ concat + self.bg)    # candidate
        o_t = self.sigmoid(self.Wo @ concat + self.bo)   # output

        # Cell state: ADDITIVE update (key to gradient highway)
        C_t = f_t * C_prev + i_t * g_t

        # Hidden state
        h_t = o_t * np.tanh(C_t)

        cache = (concat, f_t, i_t, g_t, o_t, C_prev, C_t, h_prev, h_t)
        return h_t, C_t, cache


class LSTM:
    """Full LSTM network for churn prediction from monthly sequences."""

    def __init__(self, input_size: int, hidden_size: int):
        self.cell = LSTMCell(input_size, hidden_size)
        self.H    = hidden_size

        # Output layer
        self.W_out = np.random.randn(1, hidden_size) * np.sqrt(2/hidden_size)
        self.b_out = np.zeros((1, 1))

        # Adam
        self._adam_params = ['Wf','bf','Wi','bi','Wg','bg','Wo','bo','W_out','b_out']
        self.m = {k: np.zeros_like(getattr(self.cell, k) if k in dir(self.cell)
                                   else getattr(self, k)) for k in self._adam_params}
        self.v = {k: np.zeros_like(getattr(self.cell, k) if k in dir(self.cell)
                                   else getattr(self, k)) for k in self._adam_params}
        self.t_adam = 0

    def sigmoid(self, z): return 1/(1+np.exp(-np.clip(z,-500,500)))

    def forward(self, X: np.ndarray):
        """X: (batch, T, features) → predictions (batch,)"""
        batch, T, _ = X.shape
        h = np.zeros((self.H, batch))
        C = np.zeros((self.H, batch))
        self.caches = []

        for t in range(T):
            x_t  = X[:, t, :].T              # (features, batch)
            h, C, cache = self.cell.forward(x_t, h, C)
            self.caches.append(cache)

        self.h_T  = h                         # final hidden state
        self.z_out = self.W_out @ h + self.b_out
        self.y_hat = self.sigmoid(self.z_out)
        return self.y_hat.flatten()

    def bce_loss(self, y, yhat, eps=1e-8):
        yp = np.clip(yhat, eps, 1-eps)
        return -np.mean(y * np.log(yp) + (1-y) * np.log(1-yp))

    def backward(self, y_true: np.ndarray):
        """
        BPTT through LSTM cells.
        Two gradient streams:
          dh_next → propagated backward through hidden states
          dC_next → propagated backward through cell states (the highway!)
        """
        batch = len(y_true)
        m = batch
        y = y_true.reshape(1, -1)

        # Output gradient
        dy   = (self.y_hat - y) / m
        dW_out = dy @ self.h_T.T
        db_out = dy.sum(axis=1, keepdims=True)

        # Init backprop streams
        dh_next = self.W_out.T @ dy    # (H, batch)
        dC_next = np.zeros_like(dh_next)

        # Accumulated gate gradients
        dWf=np.zeros_like(self.cell.Wf); dbf=np.zeros_like(self.cell.bf)
        dWi=np.zeros_like(self.cell.Wi); dbi=np.zeros_like(self.cell.bi)
        dWg=np.zeros_like(self.cell.Wg); dbg=np.zeros_like(self.cell.bg)
        dWo=np.zeros_like(self.cell.Wo); dbo=np.zeros_like(self.cell.bo)

        for t in reversed(range(len(self.caches))):
            concat, f_t, i_t, g_t, o_t, C_prev, C_t, h_prev, h_t = self.caches[t]

            # Gradient through h_t = o_t * tanh(C_t)
            tanh_Ct = np.tanh(C_t)
            dh = dh_next
            do  = dh * tanh_Ct
            dC  = dh * o_t * (1 - tanh_Ct**2) + dC_next

            # Gradient through cell update: C_t = f_t * C_prev + i_t * g_t
            df   = dC * C_prev
            di   = dC * g_t
            dg   = dC * i_t
            dC_next = dC * f_t   # ← cell state highway! gradient flows cleanly

            # Gradient through gate activations
            df_pre = df * f_t * (1-f_t)   # sigmoid'
            di_pre = di * i_t * (1-i_t)
            dg_pre = dg * (1-g_t**2)      # tanh'
            do_pre = do * o_t * (1-o_t)

            # Gradient through gate weight matrices
            dWf += df_pre @ concat.T;  dbf += df_pre.sum(axis=1, keepdims=True)
            dWi += di_pre @ concat.T;  dbi += di_pre.sum(axis=1, keepdims=True)
            dWg += dg_pre @ concat.T;  dbg += dg_pre.sum(axis=1, keepdims=True)
            dWo += do_pre @ concat.T;  dbo += do_pre.sum(axis=1, keepdims=True)

            # Gradient to previous hidden state
            dconcats = self.cell.Wf.T@df_pre + self.cell.Wi.T@di_pre + \
                       self.cell.Wg.T@dg_pre + self.cell.Wo.T@do_pre
            dh_next  = dconcats[self.cell.I:]   # slice out h_prev part

            # Gradient clipping
            for g in [dh_next, dC_next]:
                np.clip(g, -1.0, 1.0, out=g)

        # Adam update
        self.t_adam += 1
        lr, b1, b2, eps = 0.001, 0.9, 0.999, 1e-8
        all_grads = dict(Wf=dWf,bf=dbf,Wi=dWi,bi=dbi,Wg=dWg,bg=dbg,
                         Wo=dWo,bo=dbo,W_out=dW_out,b_out=db_out)
        for k, g in all_grads.items():
            self.m[k] = b1*self.m[k] + (1-b1)*g
            self.v[k] = b2*self.v[k] + (1-b2)*g**2
            m_hat = self.m[k]/(1-b1**self.t_adam)
            v_hat = self.v[k]/(1-b2**self.t_adam)
            obj   = self.cell if k in ['Wf','bf','Wi','bi','Wg','bg','Wo','bo'] else self
            getattr(obj, k)[:] -= lr * m_hat/(np.sqrt(v_hat)+eps)

    def fit(self, X_tr, y_tr, X_v, y_v, epochs=60, batch_size=32):
        print(f"\n  Training LSTM [H={self.H}] on {len(y_tr)} monthly sequences")
        print(f"  {'Epoch':>5} | {'TrainLoss':>10} | {'ValAcc':>8} | {'ValAUC':>8}")
        print(f"  {'-'*50}")

        for ep in range(1, epochs+1):
            idx  = np.random.permutation(len(X_tr))
            Xs,ys = X_tr[idx], y_tr[idx]
            losses = []
            for s in range(0, len(Xs), batch_size):
                Xb = Xs[s:s+batch_size]; yb = ys[s:s+batch_size]
                pb = self.forward(Xb)
                bl = self.bce_loss(yb, pb)
                self.backward(yb)
                losses.append(bl)

            if ep % 15 == 0 or ep == 1:
                vp    = self.forward(X_v)
                v_acc = accuracy_score(y_v, (vp>=0.5).astype(int))
                try:   v_auc = roc_auc_score(y_v, vp)
                except: v_auc = float('nan')
                print(f"  {ep:>5} | {np.mean(losses):>10.4f} | {v_acc:>8.2%} | {v_auc:>8.3f}")

        vp_f = self.forward(X_v)
        print(f"\n  Final → Val Acc={accuracy_score(y_v,(vp_f>=.5).astype(int)):.2%}  "
              f"Val AUC={roc_auc_score(y_v,vp_f):.3f}")

lstm = LSTM(input_size=3, hidden_size=16)
lstm.fit(seq_train, y_seq_train, seq_val, y_seq_val, epochs=60, batch_size=32)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 14 — GRU: Gated Recurrent Unit
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 14 — GRU: Gated Recurrent Unit")
print("─" * 70)

"""
GRU = SIMPLIFIED LSTM (Cho et al., 2014)

Merges the forget gate and input gate into a single UPDATE GATE.
No separate cell state — uses hidden state only.
Result: fewer parameters, often comparable performance to LSTM.

GRU EQUATIONS:
  z_t = σ(W_z · [h_{t-1}; x_t])     UPDATE GATE
    → How much to update h (blend old and new)
    → z_t ≈ 1: mostly new candidate
    → z_t ≈ 0: mostly keep old hidden state

  r_t = σ(W_r · [h_{t-1}; x_t])     RESET GATE
    → How much of past h to use in candidate computation
    → r_t ≈ 0: ignore past (useful for fresh starts after irrelevant history)

  h̃_t = tanh(W_h · [r_t⊙h_{t-1}; x_t])   CANDIDATE HIDDEN STATE

  h_t = (1 - z_t) ⊙ h_{t-1}  +  z_t ⊙ h̃_t
    → Interpolate between old state and new candidate

LSTM vs GRU:
  ─────────────────────────────────────────────────────────────────────
  Feature        LSTM                GRU
  ─────────────────────────────────────────────────────────────────────
  Gates          3 (F, I, O)         2 (Z, R)
  Cell state     Yes (C_t + h_t)     No (h_t only)
  Parameters     ~4×(H+I+H)         ~3×(H+I+H)  ← 25% fewer
  Long sequences Better (cell state)  Can struggle
  Training speed Slower              Faster
  Typical perf   Slightly better     Usually same
  ─────────────────────────────────────────────────────────────────────
  RULE: Try GRU first. If performance insufficient → try LSTM.
"""

class GRU:
    """GRU for sequential churn prediction."""

    def __init__(self, input_size: int, hidden_size: int):
        self.H = hidden_size
        self.I = input_size
        n = input_size + hidden_size

        def W(): return np.random.randn(hidden_size, n) * np.sqrt(2/n)
        def b(): return np.zeros((hidden_size, 1))

        self.Wz, self.bz = W(), b()   # update gate
        self.Wr, self.br = W(), b()   # reset gate
        self.Wh, self.bh = W(), b()   # candidate

        # Output
        self.W_out = np.random.randn(1, hidden_size) * np.sqrt(2/hidden_size)
        self.b_out = np.zeros((1, 1))

        # Adam state
        self.t_adam = 0
        self._pkeys = ['Wz','bz','Wr','br','Wh','bh','W_out','b_out']
        self.m = {k: np.zeros_like(getattr(self,k)) for k in self._pkeys}
        self.v = {k: np.zeros_like(getattr(self,k)) for k in self._pkeys}

    def sigmoid(self, z): return 1/(1+np.exp(-np.clip(z,-500,500)))

    def forward(self, X: np.ndarray):
        """X: (batch, T, features) → (batch,) predictions"""
        batch, T, _ = X.shape
        h = np.zeros((self.H, batch))
        self.caches = []

        for t in range(T):
            xt = X[:, t, :].T     # (features, batch)

            concat_full = np.vstack([xt, h])             # [x_t; h_{t-1}]

            z_t = self.sigmoid(self.Wz @ concat_full + self.bz)  # update gate
            r_t = self.sigmoid(self.Wr @ concat_full + self.br)  # reset gate

            concat_r = np.vstack([xt, r_t * h])          # [x_t; r_t⊙h_{t-1}]
            h_cand   = np.tanh(self.Wh @ concat_r + self.bh)     # candidate

            h_new  = (1 - z_t) * h + z_t * h_cand        # final hidden state

            self.caches.append((concat_full, concat_r, z_t, r_t, h_cand, h, h_new))
            h = h_new

        self.h_T   = h
        self.z_out = self.W_out @ h + self.b_out
        self.y_hat = self.sigmoid(self.z_out)
        return self.y_hat.flatten()

    def bce_loss(self, y, yhat, eps=1e-8):
        yp = np.clip(yhat, eps, 1-eps)
        return -np.mean(y*np.log(yp) + (1-y)*np.log(1-yp))

    def backward(self, y_true):
        batch, m = len(y_true), len(y_true)
        y = y_true.reshape(1,-1)
        dy = (self.y_hat - y) / m

        dW_out = dy @ self.h_T.T
        db_out = dy.sum(axis=1, keepdims=True)
        dh_next = self.W_out.T @ dy

        dWz=np.zeros_like(self.Wz); dbz=np.zeros_like(self.bz)
        dWr=np.zeros_like(self.Wr); dbr=np.zeros_like(self.br)
        dWh=np.zeros_like(self.Wh); dbh=np.zeros_like(self.bh)

        for t in reversed(range(len(self.caches))):
            concat_full, concat_r, z_t, r_t, h_cand, h_prev, h_t = self.caches[t]
            dh = dh_next

            # Gradient through h_t = (1-z_t)*h_prev + z_t*h_cand
            dz = dh * (h_cand - h_prev)
            dh_cand = dh * z_t
            dh_prev = dh * (1 - z_t)

            # Gradient through h_cand = tanh(Wh @ [x_t; r_t*h_prev] + bh)
            dh_cand_pre = dh_cand * (1 - h_cand**2)
            dWh += dh_cand_pre @ concat_r.T
            dbh += dh_cand_pre.sum(axis=1, keepdims=True)

            # Gradient to r_t and h_prev through reset
            d_concat_r = self.Wh.T @ dh_cand_pre
            dr_h = d_concat_r[self.I:]            # part belonging to r_t*h_prev
            dr = dr_h * h_prev
            dh_prev += dr_h * r_t                 # from reset gate path

            # Gradient through z_t gate (sigmoid)
            dz_pre = dz * z_t * (1 - z_t)
            dWz += dz_pre @ concat_full.T
            dbz += dz_pre.sum(axis=1, keepdims=True)

            # Gradient through r_t gate (sigmoid)
            dr_pre = dr * r_t * (1 - r_t)
            dWr += dr_pre @ concat_full.T
            dbr += dr_pre.sum(axis=1, keepdims=True)

            # Gradient to h_prev from all paths
            dh_from_concat_z = (self.Wz.T @ dz_pre)[self.I:]
            dh_from_concat_r = (self.Wr.T @ dr_pre)[self.I:]
            dh_next = dh_prev + dh_from_concat_z + dh_from_concat_r
            np.clip(dh_next, -1.0, 1.0, out=dh_next)

        # Adam update
        self.t_adam += 1
        lr,b1,b2,eps_a = 0.001, 0.9, 0.999, 1e-8
        all_grads = dict(Wz=dWz,bz=dbz,Wr=dWr,br=dbr,
                         Wh=dWh,bh=dbh,W_out=dW_out,b_out=db_out)
        for k, g in all_grads.items():
            self.m[k] = b1*self.m[k]+(1-b1)*g
            self.v[k] = b2*self.v[k]+(1-b2)*g**2
            m_hat = self.m[k]/(1-b1**self.t_adam)
            v_hat = self.v[k]/(1-b2**self.t_adam)
            getattr(self, k)[:] -= lr*m_hat/(np.sqrt(v_hat)+eps_a)

    def fit(self, X_tr, y_tr, X_v, y_v, epochs=60, batch_size=32):
        print(f"\n  Training GRU [H={self.H}] on {len(y_tr)} monthly sequences")
        print(f"  {'Epoch':>5} | {'TrainLoss':>10} | {'ValAcc':>8} | {'ValAUC':>8}")
        print(f"  {'-'*50}")

        for ep in range(1, epochs+1):
            idx  = np.random.permutation(len(X_tr))
            Xs,ys = X_tr[idx], y_tr[idx]
            losses = []
            for s in range(0, len(Xs), batch_size):
                Xb = Xs[s:s+batch_size]; yb = ys[s:s+batch_size]
                pb = self.forward(Xb)
                bl = self.bce_loss(yb, pb)
                self.backward(yb)
                losses.append(bl)

            if ep % 15 == 0 or ep == 1:
                vp  = self.forward(X_v)
                vac = accuracy_score(y_v, (vp>=0.5).astype(int))
                try:   vau = roc_auc_score(y_v, vp)
                except: vau = float('nan')
                print(f"  {ep:>5} | {np.mean(losses):>10.4f} | {vac:>8.2%} | {vau:>8.3f}")

        vp_f = self.forward(X_v)
        print(f"\n  Final → Val Acc={accuracy_score(y_v,(vp_f>=.5).astype(int)):.2%}  "
              f"Val AUC={roc_auc_score(y_v,vp_f):.3f}")

gru = GRU(input_size=3, hidden_size=16)
gru.fit(seq_train, y_seq_train, seq_val, y_seq_val, epochs=60, batch_size=32)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 15 — ARCHITECTURE COMPARISON REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 70)
print("SECTION 15 — ARCHITECTURE COMPARISON (all models on same test set)")
print("─" * 70)

def eval_model(name, predict_fn, X, y):
    yp  = predict_fn(X)
    acc = accuracy_score(y, (yp>=0.5).astype(int))
    f1  = f1_score(y, (yp>=0.5).astype(int), zero_division=0)
    try: auc = roc_auc_score(y, yp)
    except: auc = float('nan')
    return name, acc, f1, auc

print(f"\n  {'Model':<25} {'Val Acc':>9} {'Val F1':>9} {'Val AUC':>9} {'Data type'}")
print(f"  {'-'*70}")

results = [
    eval_model("RNN  (6-month seq)",   rnn.forward,  seq_val, y_seq_val),
    eval_model("LSTM (6-month seq)",   lstm.forward, seq_val, y_seq_val),
    eval_model("GRU  (6-month seq)",   gru.forward,  seq_val, y_seq_val),
]

data_types = ["Sequence", "Sequence", "Sequence"]
for (name, acc, f1, auc), dt in zip(results, data_types):
    print(f"  {name:<25} {acc:>9.2%} {f1:>9.3f} {auc:>9.3f}  {dt}")

print(f"""
  ▸ Key architectural insights:
    RNN:  Simple, but vanishing gradient limits long-range learning
    LSTM: Cell state C_t provides gradient highway → better long sequences
    GRU:  25% fewer params than LSTM, faster to train, often same accuracy
    CNN:  Parallel computation (no sequential dependency) → fastest to train

  ▸ When to use what (production guidance):
    Short sequences (<20 steps), tabular signal  → 1D CNN or GRU
    Long sequences (>50 steps), language, audio  → LSTM or Transformer
    Images, 2D patterns                          → 2D CNN
    Very long sequences (1000s steps)            → Transformer (attention)
    Tabular data (like our churn CSV)             → MLP or Gradient Boosting
""")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 16 — PRODUCTION KERAS-STYLE CODE (reference implementations)
# ══════════════════════════════════════════════════════════════════════════════
print("─" * 70)
print("SECTION 16 — PRODUCTION CODE (TF/Keras & PyTorch reference)")
print("─" * 70)

KERAS_CODE = '''
# ── TensorFlow / Keras ────────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow import keras

# ── MLP for tabular churn (our exact problem) ─────────────────────────────────
mlp = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(21,)),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])
mlp.compile(optimizer=keras.optimizers.Adam(1e-3),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.AUC(name='auc')])
history = mlp.fit(X_train, y_train,
                  validation_data=(X_val, y_val),
                  epochs=200, batch_size=32,
                  callbacks=[
                      keras.callbacks.EarlyStopping(patience=20,
                                                    restore_best_weights=True),
                      keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=10)
                  ])

# ── 1D CNN for sequences ──────────────────────────────────────────────────────
cnn_seq = keras.Sequential([
    keras.layers.Conv1D(8,  3, activation='relu', padding='same',
                        input_shape=(6, 3)),    # (timesteps, features)
    keras.layers.MaxPooling1D(2),
    keras.layers.Conv1D(16, 3, activation='relu', padding='same'),
    keras.layers.GlobalAveragePooling1D(),
    keras.layers.Dense(1, activation='sigmoid')
])

# ── LSTM for sequences ────────────────────────────────────────────────────────
lstm_model = keras.Sequential([
    keras.layers.LSTM(32, return_sequences=True, input_shape=(6, 3)),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(16),
    keras.layers.Dense(1, activation='sigmoid')
])

# ── GRU for sequences ─────────────────────────────────────────────────────────
gru_model = keras.Sequential([
    keras.layers.GRU(32, return_sequences=True, input_shape=(6, 3)),
    keras.layers.GRU(16),
    keras.layers.Dense(1, activation='sigmoid')
])

for model in [cnn_seq, lstm_model, gru_model]:
    model.compile(optimizer='adam', loss='binary_crossentropy',
                  metrics=['accuracy'])
    model.fit(seq_train, y_seq_train, validation_data=(seq_val, y_seq_val),
              epochs=100, batch_size=32,
              callbacks=[keras.callbacks.EarlyStopping(patience=15,
                                                       restore_best_weights=True)])
'''

PYTORCH_CODE = '''
# ── PyTorch ───────────────────────────────────────────────────────────────────
import torch, torch.nn as nn

class ChurnMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),   nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 16),   nn.ReLU(),
            nn.Linear(16, 1),    nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)

class ChurnLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=32, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())
    def forward(self, x):
        out, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1]).squeeze(1)   # use last layer hidden state

class ChurnGRU(nn.Module):
    def __init__(self, input_size=3, hidden_size=32):
        super().__init__()
        self.gru  = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())
    def forward(self, x):
        out, h_n = self.gru(x)
        return self.head(h_n[-1]).squeeze(1)

# Training loop (same for all)
def train(model, X_tr, y_tr, X_v, y_v, epochs=100):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCELoss()
    best_val = float("inf"); best_state = None; patience = 0

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = criterion(model(X_tr), y_tr)
        loss.backward()          # autograd handles all backprop
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
        opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_v), y_v).item()
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.clone() for k,v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 20:
                model.load_state_dict(best_state)
                break
'''

print(f"\n  TensorFlow / Keras code saved to KERAS_CODE variable")
print(f"  PyTorch code saved to PYTORCH_CODE variable")
print(f"\n  Key production patterns in both:")
print(f"    ✓ BatchNorm before activation")
print(f"    ✓ Dropout after dense layers")
print(f"    ✓ Early stopping + restore best weights")
print(f"    ✓ Gradient clipping for RNN/LSTM/GRU")
print(f"    ✓ Adam with weight decay (AdamW)")

print("\n" + "=" * 70)
print("  PART 3 COMPLETE — CNN, RNN+BPTT, LSTM, GRU")
print("=" * 70)

print("""
╔══════════════════════════════════════════════════════════════════════╗
║               COMPLETE GUIDE — INTERVIEW QUICK-REF                  ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  ARCHITECTURE SELECTION:                                             ║
║    Tabular data                → MLP (or XGBoost/LightGBM)          ║
║    Images                      → CNN (ResNet, EfficientNet)          ║
║    Text / Speech               → Transformer (BERT, GPT)            ║
║    Short time-series           → 1D CNN or GRU                      ║
║    Long sequences / language   → LSTM or Transformer                ║
║                                                                      ║
║  ACTIVATION RULES:                                                   ║
║    Hidden layers  → ReLU (default), Leaky for dying neurons         ║
║    Output binary  → Sigmoid                                          ║
║    Output multi   → Softmax                                          ║
║    RNN gates      → Sigmoid (gate) + Tanh (state)                   ║
║    Transformer    → GELU                                             ║
║                                                                      ║
║  INITIALIZATION:                                                     ║
║    ReLU networks  → He   (sqrt(2/n_in))                             ║
║    Tanh/Sigmoid   → Xavier (sqrt(1/n_in))                           ║
║    All zeros      → NEVER (symmetry problem)                        ║
║                                                                      ║
║  OPTIMIZER:                                                          ║
║    Default        → Adam (lr=1e-3)                                  ║
║    Large datasets → SGD + Momentum (better generalization)          ║
║    RNN            → RMSProp or Adam                                  ║
║    Transformers   → AdamW (decoupled weight decay)                  ║
║                                                                      ║
║  VANISHING GRADIENT FIXES:                                           ║
║    Activation     → ReLU instead of sigmoid                         ║
║    Architecture   → LSTM/GRU cells (additive C_t highway)          ║
║    Initialization → He/Xavier                                        ║
║    Normalization  → BatchNorm / LayerNorm                           ║
║    Skip conn.     → ResNet residual connections                     ║
║                                                                      ║
║  CNN OUTPUT SIZE:                                                    ║
║    L_out = floor((L_in + 2P - K) / S) + 1                          ║
║    P=0 (valid), P=(K-1)/2 (same, S=1)                              ║
║                                                                      ║
║  LSTM GATE SUMMARY:                                                  ║
║    f_t (forget) = σ(...)    what to keep from past                  ║
║    i_t (input)  = σ(...)    what new info to let in                 ║
║    g_t (gate)   = tanh(...) candidate new values                    ║
║    o_t (output) = σ(...)    what to output from cell state          ║
║    C_t = f_t⊙C_{t-1} + i_t⊙g_t  ← ADDITIVE = gradient highway    ║
║                                                                      ║
║  GRU vs LSTM:                                                        ║
║    GRU:  2 gates, no C_t, 25% fewer params, faster                 ║
║    LSTM: 3 gates, C_t highway, better on very long sequences        ║
╚══════════════════════════════════════════════════════════════════════╝
""")
