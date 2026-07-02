# NablaX

A PyTorch-like deep learning framework built from scratch using only Python and NumPy — no PyTorch, TensorFlow, or any ML dependency.

NablaX implements a dynamic computational graph with reverse-mode automatic differentiation, a full suite of neural network modules, and an Adam optimizer — everything needed to define, train, and test neural networks from first principles.

---

## Key Features

- **Dynamic autograd engine** — computational graph built implicitly during the forward pass; backward pass via topological sort
- **20+ differentiable tensor operations** — arithmetic, matmul (2D/3D/4D batched), softmax, layernorm, exp, log, reshape, transpose, fancy indexing
- **Numerically correct softmax backward** — full Jacobian-vector product `p·(g−Σgp)`, not the diagonal approximation that fails in attention
- **Correct embedding backward** — `np.add.at` scatter-add correctly accumulates gradients for repeated token IDs
- **Complete Transformer** — Multi-Head Attention, Masked MHA, Cross-Attention, Positional Encoding, LayerNorm, Encoder, Decoder, stacked Nx layers
- **Adam optimizer** — per-parameter moment tracking with bias correction; identical API to SGD
- **Fused CrossEntropyLoss** — analytically-derived gradient `(softmax−one_hot)/N` injected directly, no log-softmax chain
- **267/268 tests pass vs PyTorch** — forward error < 1e-6, gradient error < 1e-5

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Numerics | NumPy (float64 throughout) |
| Testing | Custom suite vs PyTorch as ground truth |
| Visualization | Matplotlib (used in downstream projects) |

---

## Project Structure

```
NABLAX/
├── src/
│   └── nablax/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   └── tensor.py          # Autograd engine — tensor class, all ops, backward()
│       ├── nn/
│       │   ├── __init__.py
│       │   ├── attention.py       # MHA, Masked MHA, Cross-Attention, Encoder, Decoder, Transformer
│       │   └── layers.py          # linear, LayerNorm, RNN, tanh, sequential
│       └── optim/
│           ├── __init__.py
│           └── optimizers.py      # Adam, MSE loss, CrossEntropyLoss, optimize loop
├── pytest tests/
│   └── test_nablax/
│       └── test_nablax_framework.py   # 268 automated tests vs PyTorch
├── test_nablax_2.py                   # Additional test runner
├── results_nablax.txt                 # Logged test results
└── NablaX.egg-info/                   # Package metadata (pip install -e .)
```

---

## Installation

```bash
git clone <repository-url>
cd NABLAX
pip install numpy matplotlib
pip install -e .        # installs nablax as a local package (uses NablaX.egg-info)
```

To run the test suite (requires PyTorch for ground-truth comparison only):

```bash
pip install torch
pytest "pytest tests/test_nablax/"
# or directly:
python test_nablax_2.py
```

---

## Usage

### Basic Autograd

```python
from nablax.core.tensor import tensor

a = tensor([[1.0, 2.0], [3.0, 4.0]])
b = tensor([[0.5, 1.0], [1.5, 2.0]])

c = (a @ b).tanh()
c.sum().backward()

print(a.grad)   # dL/da
print(b.grad)   # dL/db
```

### MLP with Adam

```python
from nablax.core.tensor import tensor
from nablax.nn.layers import linear, tanh, sequential
from nablax.optim.optimizers import update_params, loss_function
import numpy as np

model   = sequential([linear(4, 16), tanh(), linear(16, 1), tanh()])
opt     = update_params()          # Adam: β1=0.9, β2=0.999, ε=1e-8
loss_fn = loss_function()          # MSE

for epoch in range(100):
    pred = model(tensor(X_train))
    loss = loss_fn(tensor(y_train), pred)
    loss.backward()
    opt(lr=0.001, parameters=model.get_params())
    model.set_grad_zero()
```

### Transformer

```python
from nablax.nn.attention import transformer
from nablax.core.tensor import tensor
import numpy as np

# D_model=64, D_ff=128, heads=2, Nx=1, vocab_size=3000
tr = transformer(64, 128, 2, 1, 3000)

src = tensor(np.random.randn(8, 20, 64))   # (batch, seq_len, D_model)
tgt = tensor(np.random.randn(8, 20, 64))

logits = tr(src, tgt)                       # (8, 20, 3000)
```

### CrossEntropyLoss

```python
from nablax.optim.optimizers import CrossEntropyLoss
import numpy as np

ce      = CrossEntropyLoss()
logits  = tensor(np.random.randn(8, 20, 3000))   # (batch, seq_len, vocab)
targets = np.random.randint(0, 3000, (8, 20))    # (batch, seq_len)

loss = ce(logits, targets)
loss.backward()
```

---

## Modules Reference

### `nablax.core.tensor`

| Operation | Method |
|---|---|
| Arithmetic | `+`, `-`, `*`, `/`, `**`, unary `-` |
| Matrix multiply | `@` — supports 2D, 3D, 4D batched |
| Activations | `.tanh()`, `.softmax()` |
| Elementwise | `.exp()`, `.log()` |
| Reduction | `.sum()`, `.mean(axis, keepdims)`, `.std(axis, keepdims)` |
| Shape | `.reshape(*shape)`, `.transpose(*axes)` |
| Indexing | `tensor[idx]` — fancy indexing with correct repeat-index backward |
| Backprop | `.backward()` — topological sort, reverse accumulation |

### `nablax.nn.layers`

| Class | Description |
|---|---|
| `linear(D_in, D_out)` | Affine layer — He init on weights, zero bias |
| `Layer_Normalization(D)` | LayerNorm over last axis — γ/β learnable |
| `tanh()` | Activation module |
| `sequential(layers)` | Chains layers; `get_params()` / `set_grad_zero()` |
| `RNN(timesteps, D_in, D_out)` | Vanilla RNN with one-hot selector trick for in-graph timestep extraction |

### `nablax.nn.attention`

| Class | Description |
|---|---|
| `single_head_attention(D_in, D_out)` | Basic scaled dot-product attention |
| `masked_attention(D_in, D_out)` | Causal mask via −1e9 upper triangle |
| `multi_head_attention(D_in, heads)` | Full MHA — project, split heads, attend, concat |
| `masked_multi_head_attention(D_in, heads)` | MHA with causal mask |
| `cross_attention(D_model, heads)` | Q from decoder, K/V from encoder |
| `positional_encoding(seq_len, D_model)` | Sinusoidal, non-learnable |
| `encoder(D_in, D_ff, heads)` | MHA → Add&Norm → FFN → Add&Norm |
| `decoder(D_in, D_ff, heads)` | Masked MHA → Add&Norm → Cross-Attn → Add&Norm → FFN → Add&Norm |
| `transformer(D, D_ff, heads, Nx, vocab)` | Stacked Nx encoders + Nx decoders + output projection |

### `nablax.optim.optimizers`

| Class | Description |
|---|---|
| `update_params(β1, β2, ε)` | Adam — per-parameter m/v/t state, bias correction |
| `loss_function()` | MSE loss through the autograd graph |
| `CrossEntropyLoss()` | Fused softmax + CE — analytically-derived backward |
| `optimize(...)` | End-to-end training loop for regression tasks |

---

## Test Results

```
NABLAX FRAMEWORK VALIDATION — FINAL SUMMARY
========================================================================
  Named tests         :   83   (pass=82  fail=1)
  Parametric fwd      :  144   (pass=144  fail=0)
  Parametric grad     :   30   (pass=30  fail=0)
  MatMul shapes       :    6   (pass=6   fail=0)
  Softmax norm checks :    5   (pass=5   fail=0)
  ──────────────────────────────────────────────────────────────────────
  TOTAL               :  268   PASS RATE: 267/268  (99.6%)

  Tolerances → Forward: 1e-6  |  Gradient: 1e-5  |  Optimizer: 1e-6

  Failed: Std axis=-1 (max_err=1.05e-5 vs tolerance 1e-6 — ddof mismatch
          between NablaX biased std and PyTorch unbiased default)
```

Tests cover: tensor ops, activations, autograd chain rules, broadcasting backward, NN modules, attention shapes, loss functions, optimizer updates, and end-to-end training.

---

## Implementation Notes

**Softmax backward.**
The commonly used form `p·(1−p)` is only the diagonal of the softmax Jacobian. The off-diagonal terms cancel only when softmax directly precedes a scalar sum — the moment it precedes a matmul (as in every attention layer), the diagonal form silently returns wrong gradients. NablaX implements the correct Jacobian-vector product:
```
grad_in = p * (grad_out - sum(grad_out * p, axis=-1, keepdims=True))
```

**Embedding backward.**
`grad[idx] += g` is silently wrong in NumPy when `idx` contains repeated values — buffered indexing overwrites rather than accumulates. NablaX uses `np.add.at(grad, idx, g)` which is unbuffered and correctly sums contributions from repeated token IDs.

**N-dimensional matmul backward.**
Swaps only the last two axes for the transpose (`axes[-1], axes[-2] = axes[-2], axes[-1]`) making the gradient correct for 2D, 3D, and 4D tensors as required by multi-head attention.

---

## License

MIT
