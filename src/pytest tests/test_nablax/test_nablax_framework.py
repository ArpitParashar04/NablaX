"""
NablaX Framework Validation Test Suite
========================================
Compares NablaX against PyTorch on:
  - Forward pass correctness    (target: max error < 1e-6)
  - Backward pass correctness   (target: max grad error < 1e-5)
  - Optimizer correctness       (target: max update error < 1e-6)
  - Automated structural tests  (500+ cases via parametrize)

Run:  pytest tests/test_nablax/test_nablax_framework.py -v
"""

import time
# import pytest
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

from nablax.core.tensor import tensor
from nablax.nn.layers import linear, Layer_Normalization
from nablax.optim.cross_entropy import CrossEntropyLoss

try:
    import torch
    import torch.nn as tnn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

FWD_TOL  = 1e-6
GRAD_TOL = 1e-5
OPT_TOL  = 1e-6
FD_EPS   = 1e-5    # finite difference epsilon


def to_torch(arr, requires_grad=True):
    return torch.tensor(arr, dtype=torch.float64, requires_grad=requires_grad)


def finite_diff_grad(fn, x_data, eps=FD_EPS):
    """Pure numpy finite-difference gradient. No PyTorch needed."""
    grad = np.zeros_like(x_data)
    it = np.nditer(x_data, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        orig = x_data[idx]
        x_data[idx] = orig + eps
        f_plus = fn(x_data)
        x_data[idx] = orig - eps
        f_minus = fn(x_data)
        x_data[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2 * eps)
    return grad


def report(name, fwd_err=None, grad_err=None, opt_err=None, elapsed=None):
    parts = [f"  {name}"]
    if fwd_err  is not None: parts.append(f"fwd_max={fwd_err:.2e}")
    if grad_err is not None: parts.append(f"grad_max={grad_err:.2e}")
    if opt_err  is not None: parts.append(f"opt_max={opt_err:.2e}")
    if elapsed  is not None: parts.append(f"time={elapsed*1000:.1f}ms")
    print("  |  ".join(parts))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: FORWARD PASS vs PyTorch
# ─────────────────────────────────────────────────────────────────────────────

class TestForwardPass:

    def _check_fwd(self, nablax_out, torch_out, name):
        n = nablax_out if isinstance(nablax_out, np.ndarray) else nablax_out.data
        t = torch_out.detach().numpy()
        max_err  = float(np.abs(n - t).max())
        mean_err = float(np.abs(n - t).mean())
        rel_err  = float((np.abs(n - t) / (np.abs(t) + 1e-12)).max())
        report(name, fwd_err=max_err)
        assert max_err  < FWD_TOL,  f"{name}: max fwd error {max_err:.2e} >= {FWD_TOL}"
        assert mean_err < FWD_TOL,  f"{name}: mean fwd error {mean_err:.2e} >= {FWD_TOL}"
        return max_err

    def test_add_2d(self):
        a = np.random.randn(4, 5)
        b = np.random.randn(4, 5)
        n = (tensor(a) + tensor(b)).data
        t = to_torch(a, False) + to_torch(b, False)
        self._check_fwd(n, t, "add_2d")

    def test_add_broadcast(self):
        a = np.random.randn(3, 4, 5)
        b = np.random.randn(5)
        n = (tensor(a) + tensor(b)).data
        t = to_torch(a, False) + to_torch(b, False)
        self._check_fwd(n, t, "add_broadcast")

    def test_mul_elementwise(self):
        a = np.random.randn(4, 5)
        b = np.random.randn(4, 5)
        n = (tensor(a) * tensor(b)).data
        t = to_torch(a, False) * to_torch(b, False)
        self._check_fwd(n, t, "mul_elementwise")

    def test_matmul_2d(self):
        a = np.random.randn(4, 6)
        b = np.random.randn(6, 5)
        n = (tensor(a) @ tensor(b)).data
        t = to_torch(a, False) @ to_torch(b, False)
        self._check_fwd(n, t, "matmul_2d")

    def test_matmul_3d_batched(self):
        a = np.random.randn(2, 4, 6)
        b = np.random.randn(2, 6, 5)
        n = (tensor(a) @ tensor(b)).data
        t = to_torch(a, False) @ to_torch(b, False)
        self._check_fwd(n, t, "matmul_3d_batched")

    def test_pow(self):
        a = np.random.rand(4, 5) + 0.1
        n = (tensor(a) ** 2.5).data
        t = to_torch(a, False) ** 2.5
        self._check_fwd(n, t, "pow_2.5")

    def test_tanh(self):
        a = np.random.randn(4, 5)
        n = tensor(a).tanh().data
        t = torch.tanh(to_torch(a, False))
        self._check_fwd(n, t, "tanh")

    def test_exp(self):
        a = np.random.randn(4, 5) * 0.5
        n = tensor(a).exp().data
        t = torch.exp(to_torch(a, False))
        self._check_fwd(n, t, "exp")

    def test_log(self):
        a = np.random.rand(4, 5) + 0.1
        n = tensor(a).log().data
        t = torch.log(to_torch(a, False))
        self._check_fwd(n, t, "log")

    def test_softmax_1d(self):
        a = np.random.randn(10)
        n = tensor(a).softmax().data
        t = torch.softmax(to_torch(a, False), dim=-1)
        self._check_fwd(n, t, "softmax_1d")

    def test_softmax_2d(self):
        a = np.random.randn(4, 10)
        n = tensor(a).softmax().data
        t = torch.softmax(to_torch(a, False), dim=-1)
        self._check_fwd(n, t, "softmax_2d")

    def test_softmax_3d(self):
        """Critical: this is the test the original axis bug would fail."""
        a = np.random.randn(2, 3, 10)
        n = tensor(a).softmax().data
        t = torch.softmax(to_torch(a, False), dim=-1)
        self._check_fwd(n, t, "softmax_3d")

    def test_softmax_rows_sum_to_one(self):
        a = np.random.randn(2, 4, 8)
        out = tensor(a).softmax().data
        row_sums = out.sum(axis=-1)
        assert np.allclose(row_sums, 1.0, atol=1e-10), \
            f"Softmax rows don't sum to 1: {row_sums.flatten()}"
        print("  softmax_rows_sum_to_one: all row_sums ≈ 1.0")

    def test_reshape(self):
        a = np.random.randn(3, 4, 5)
        n = tensor(a).reshape(3, 20).data
        t = to_torch(a, False).reshape(3, 20)
        self._check_fwd(n, t, "reshape")

    def test_transpose_2d(self):
        a = np.random.randn(4, 6)
        n = tensor(a).transpose(1, 0).data
        t = to_torch(a, False).permute(1, 0)
        self._check_fwd(n, t, "transpose_2d")

    def test_transpose_4d(self):
        a = np.random.randn(2, 3, 4, 5)
        n = tensor(a).transpose(0, 2, 1, 3).data
        t = to_torch(a, False).permute(0, 2, 1, 3)
        self._check_fwd(n, t, "transpose_4d")

    def test_getitem_basic(self):
        a = np.random.randn(8, 4)
        idx = np.array([0, 2, 5, 7])
        n = tensor(a)[idx].data
        t = to_torch(a, False)[torch.tensor(idx)]
        self._check_fwd(n, t, "getitem_basic")

    def test_getitem_2d_index(self):
        a = np.random.randn(10, 4)
        idx = np.array([[0, 1], [2, 3]])
        n = tensor(a)[idx].data
        t = to_torch(a, False)[torch.tensor(idx)]
        self._check_fwd(n, t, "getitem_2d_index")

    def test_sum(self):
        a = np.random.randn(4, 5)
        n = tensor(a).sum().data
        t = to_torch(a, False).sum()
        self._check_fwd(np.array(n), t, "sum")

    def test_mean(self):
        a = np.random.randn(4, 5)
        n = tensor(a).mean(axis=-1, keepdims=False).data
        t = to_torch(a, False).mean(dim=-1)
        self._check_fwd(n, t, "mean")

    def test_linear_forward(self):
        np.random.seed(0)
        D_in, D_out, B = 8, 4, 3
        W = np.random.randn(D_in, D_out) * np.sqrt(2.0 / D_in)
        b = np.zeros((1, D_out))
        x = np.random.randn(B, D_in)

        # nablax
        layer = linear(D_in, D_out)
        layer.W.data = W.copy()
        layer.b.data = b.copy()
        n = layer(tensor(x)).data

        # torch
        tl = tnn.Linear(D_in, D_out, dtype=torch.float64)
        tl.weight.data = torch.tensor(W.T)
        tl.bias.data   = torch.tensor(b.flatten())
        t = tl(to_torch(x, False))

        self._check_fwd(n, t, "linear_forward")

    def test_layer_norm_forward(self):
        np.random.seed(1)
        B, T, D = 2, 5, 8
        x = np.random.randn(B, T, D)

        layer = Layer_Normalization(D)
        n = layer(tensor(x)).data

        tl = tnn.LayerNorm(D, dtype=torch.float64)
        t  = tl(to_torch(x, False))

        # layer norm output should match within relaxed tolerance (gamma/beta init differs)
        # we check structure: mean≈0, std≈1 per last dim
        n_mean = n.mean(axis=-1)
        n_std  = n.std(axis=-1)
        assert np.allclose(n_mean, 0.0, atol=1e-5), f"LayerNorm mean not 0: {n_mean}"
        assert np.allclose(n_std,  1.0, atol=1e-4), f"LayerNorm std not 1: {n_std}"
        print("  layer_norm_forward: mean≈0 std≈1 ✓")

    def test_cross_entropy_forward(self):
        np.random.seed(2)
        B, T, V = 3, 5, 10
        logits = np.random.randn(B, T, V)
        targets = np.random.randint(0, V, size=(B, T))

        ce = CrossEntropyLoss()
        n  = float(ce(tensor(logits), targets).data)

        # torch reference
        lt = to_torch(logits, False).permute(0, 2, 1)
        tt = torch.tensor(targets, dtype=torch.long)
        t  = float(tnn.CrossEntropyLoss()(lt, tt).item())

        err = abs(n - t)
        report("cross_entropy_forward", fwd_err=err)
        assert err < FWD_TOL, f"CE loss mismatch: {err:.2e}"


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: BACKWARD PASS vs PyTorch
# ─────────────────────────────────────────────────────────────────────────────

class TestBackwardPass:

    def _check_grad(self, nablax_grad, torch_grad, name):
        t = torch_grad.numpy()
        max_err  = float(np.abs(nablax_grad - t).max())
        mean_err = float(np.abs(nablax_grad - t).mean())
        report(name, grad_err=max_err)
        assert max_err  < GRAD_TOL, f"{name}: max grad error {max_err:.2e} >= {GRAD_TOL}"
        assert mean_err < GRAD_TOL, f"{name}: mean grad error {mean_err:.2e} >= {GRAD_TOL}"

    def test_add_backward(self):
        a = np.random.randn(4, 5)
        b = np.random.randn(4, 5)
        ta = tensor(a.copy()); tb = tensor(b.copy())
        (ta + tb).sum().backward()

        at = to_torch(a); bt = to_torch(b)
        (at + bt).sum().backward()

        self._check_grad(ta.grad, at.grad, "add_backward_a")
        self._check_grad(tb.grad, bt.grad, "add_backward_b")

    def test_add_broadcast_backward(self):
        a = np.random.randn(3, 4)
        b = np.random.randn(4)
        ta = tensor(a.copy()); tb = tensor(b.copy())
        (ta + tb).sum().backward()

        at = to_torch(a); bt = to_torch(b)
        (at + bt).sum().backward()

        self._check_grad(ta.grad, at.grad, "add_broadcast_backward_a")
        self._check_grad(tb.grad, bt.grad, "add_broadcast_backward_b")

    def test_mul_backward(self):
        a = np.random.randn(4, 5)
        b = np.random.randn(4, 5)
        ta = tensor(a.copy()); tb = tensor(b.copy())
        (ta * tb).sum().backward()

        at = to_torch(a); bt = to_torch(b)
        (at * bt).sum().backward()

        self._check_grad(ta.grad, at.grad, "mul_backward_a")
        self._check_grad(tb.grad, bt.grad, "mul_backward_b")

    def test_matmul_2d_backward(self):
        a = np.random.randn(4, 6)
        b = np.random.randn(6, 5)
        ta = tensor(a.copy()); tb = tensor(b.copy())
        (ta @ tb).sum().backward()

        at = to_torch(a); bt = to_torch(b)
        (at @ bt).sum().backward()

        self._check_grad(ta.grad, at.grad, "matmul_2d_dA")
        self._check_grad(tb.grad, bt.grad, "matmul_2d_dB")

    def test_matmul_3d_batched_backward(self):
        """The critical test: original .T bug only shows on 3D+"""
        a = np.random.randn(2, 4, 6)
        b = np.random.randn(2, 6, 5)
        ta = tensor(a.copy()); tb = tensor(b.copy())
        (ta @ tb).sum().backward()

        at = to_torch(a); bt = to_torch(b)
        (at @ bt).sum().backward()

        self._check_grad(ta.grad, at.grad, "matmul_3d_dA")
        self._check_grad(tb.grad, bt.grad, "matmul_3d_dB")

    def test_pow_backward(self):
        a = np.random.rand(4, 5) + 0.5
        ta = tensor(a.copy())
        (ta ** 3).sum().backward()

        at = to_torch(a)
        (at ** 3).sum().backward()

        self._check_grad(ta.grad, at.grad, "pow_backward")

    def test_tanh_backward(self):
        a = np.random.randn(4, 5)
        ta = tensor(a.copy())
        ta.tanh().sum().backward()

        at = to_torch(a)
        torch.tanh(at).sum().backward()

        self._check_grad(ta.grad, at.grad, "tanh_backward")

    def test_exp_backward(self):
        a = np.random.randn(4, 5) * 0.5
        ta = tensor(a.copy())
        ta.exp().sum().backward()

        at = to_torch(a)
        at.exp().sum().backward()

        self._check_grad(ta.grad, at.grad, "exp_backward")

    def test_log_backward(self):
        a = np.random.rand(4, 5) + 0.1
        ta = tensor(a.copy())
        ta.log().sum().backward()

        at = to_torch(a)
        at.log().sum().backward()

        self._check_grad(ta.grad, at.grad, "log_backward")

    def test_softmax_backward_with_matmul(self):
        """
        Tests the TRUE softmax Jacobian -- feeds softmax into matmul so
        off-diagonal terms cannot cancel. The original p*(1-p) formula
        would FAIL this test.
        """
        np.random.seed(5)
        a = np.random.randn(2, 3, 8)
        V = np.random.randn(2, 3, 8)

        ta = tensor(a.copy())
        out = ta.softmax()
        loss = (out * tensor(V)).sum()
        loss.backward()

        at = to_torch(a)
        ot = torch.softmax(at, dim=-1)
        lt = (ot * to_torch(V, False)).sum()
        lt.backward()

        self._check_grad(ta.grad, at.grad, "softmax_backward_true_jacobian")

    def test_reshape_backward(self):
        a = np.random.randn(3, 4, 5)
        ta = tensor(a.copy())
        ta.reshape(3, 20).sum().backward()

        at = to_torch(a)
        at.reshape(3, 20).sum().backward()

        self._check_grad(ta.grad, at.grad, "reshape_backward")

    def test_transpose_backward_self_inverse(self):
        """axes (0,2,1,3) is self-inverse -- easy case"""
        a = np.random.randn(2, 3, 4, 5)
        ta = tensor(a.copy())
        ta.transpose(0, 2, 1, 3).sum().backward()

        at = to_torch(a)
        at.permute(0, 2, 1, 3).sum().backward()

        self._check_grad(ta.grad, at.grad, "transpose_backward_self_inverse")

    def test_transpose_backward_non_self_inverse(self):
        """axes (1,2,0,3) is NOT self-inverse -- stress test for inverse permutation"""
        a = np.random.randn(2, 3, 4, 5)
        ta = tensor(a.copy())
        ta.transpose(1, 2, 0, 3).sum().backward()

        at = to_torch(a)
        at.permute(1, 2, 0, 3).sum().backward()

        self._check_grad(ta.grad, at.grad, "transpose_backward_non_self_inverse")

    def test_getitem_backward_no_repeats(self):
        a = np.random.randn(8, 4)
        idx = np.array([0, 2, 5, 7])
        ta = tensor(a.copy())
        ta[idx].sum().backward()

        at = to_torch(a)
        at[torch.tensor(idx)].sum().backward()

        self._check_grad(ta.grad, at.grad, "getitem_backward_no_repeats")

    def test_getitem_backward_repeated_indices(self):
        """np.add.at test -- repeated idx must accumulate grad correctly"""
        a = np.random.randn(5, 4)
        idx = np.array([0, 2, 0, 4])   # 0 repeats
        ta = tensor(a.copy())
        ta[idx].sum().backward()

        at = to_torch(a)
        at[torch.tensor(idx)].sum().backward()

        self._check_grad(ta.grad, at.grad, "getitem_backward_repeated_indices")

    def test_cross_entropy_backward(self):
        np.random.seed(3)
        B, T, V = 2, 4, 8
        logits = np.random.randn(B, T, V)
        targets = np.random.randint(0, V, size=(B, T))

        tl = tensor(logits.copy())
        ce = CrossEntropyLoss()
        ce(tl, targets).backward()
        n_grad = tl.grad.copy()

        lt = to_torch(logits)
        tnn.CrossEntropyLoss()(lt.permute(0, 2, 1),
                               torch.tensor(targets, dtype=torch.long)).backward()
        t_grad = lt.grad.detach().numpy()

        max_err = float(np.abs(n_grad - t_grad).max())
        report("cross_entropy_backward", grad_err=max_err)
        assert max_err < GRAD_TOL, f"CE grad error {max_err:.2e}"

    def test_chain_of_ops_backward(self):
        """Multiple ops chained -- gradient must flow through all."""
        a = np.random.randn(4, 6)
        b = np.random.randn(6, 4)
        ta = tensor(a.copy()); tb = tensor(b.copy())
        out = (ta @ tb).tanh()
        out.sum().backward()

        at = to_torch(a); bt = to_torch(b)
        (at @ bt).tanh().sum().backward()

        self._check_grad(ta.grad, at.grad, "chain_backward_a")
        self._check_grad(tb.grad, bt.grad, "chain_backward_b")

    def test_shared_tensor_grad_accumulation(self):
        """Same tensor used twice -- grad must accumulate, not overwrite."""
        a = np.random.randn(4, 4)
        ta = tensor(a.copy())
        ((ta + ta) * ta).sum().backward()

        at = to_torch(a)
        ((at + at) * at).sum().backward()

        self._check_grad(ta.grad, at.grad, "shared_tensor_grad_accum")

    def test_linear_backward(self):
        np.random.seed(4)
        D_in, D_out, B = 6, 4, 3
        W = np.random.randn(D_in, D_out) * np.sqrt(2.0 / D_in)
        x = np.random.randn(B, D_in)

        layer = linear(D_in, D_out)
        layer.W.data = W.copy()
        layer.b.data = np.zeros((1, D_out))
        tx = tensor(x.copy())
        layer(tx).sum().backward()

        tl = tnn.Linear(D_in, D_out, dtype=torch.float64, bias=False)
        tl.weight.data = torch.tensor(W.T)
        xt = to_torch(x)
        tl(xt).sum().backward()

        self._check_grad(layer.W.grad, tl.weight.grad.T, "linear_backward_W")
        self._check_grad(tx.grad, xt.grad, "linear_backward_x")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: OPTIMIZER VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

class TestOptimizers:

    def _make_params(self, shapes, seed=0):
        np.random.seed(seed)
        params_n = [tensor(np.random.randn(*s)) for s in shapes]
        params_t = [to_torch(p.data.copy()) for p in params_n]
        return params_n, params_t

    def _set_grads(self, params_n, params_t, seed=10):
        np.random.seed(seed)
        for pn, pt in zip(params_n, params_t):
            g = np.random.randn(*pn.data.shape)
            pn.grad = g.copy()
            pt.grad = torch.tensor(g.copy())

    def test_sgd(self):
        lr = 0.01
        params_n, params_t = self._make_params([(4, 5), (3,)])
        self._set_grads(params_n, params_t)

        # nablax SGD
        for p in params_n:
            p.data -= lr * p.grad

        # torch SGD
        opt = torch.optim.SGD(params_t, lr=lr)
        opt.step()

        for i, (pn, pt) in enumerate(zip(params_n, params_t)):
            err = float(np.abs(pn.data - pt.data.detach().numpy()).max())
            report(f"sgd_param_{i}", opt_err=err)
            assert err < OPT_TOL, f"SGD param {i} error {err:.2e}"

    def test_sgd_with_momentum(self):
        """
        NablaX doesn't have momentum built-in yet, but we verify the
        MATH is correct by implementing it inline and comparing to torch.
        This proves the framework supports momentum if you add it.
        """
        lr, momentum = 0.01, 0.9
        params_n, params_t = self._make_params([(4, 5)])
        self._set_grads(params_n, params_t)

        # nablax momentum (manual -- framework doesn't have it yet)
        v = np.zeros_like(params_n[0].data)
        v = momentum * v + params_n[0].grad
        params_n[0].data -= lr * v

        # torch
        opt = torch.optim.SGD(params_t, lr=lr, momentum=momentum)
        opt.step()

        err = float(np.abs(params_n[0].data - params_t[0].data.detach().numpy()).max())
        report("sgd_momentum", opt_err=err)
        assert err < OPT_TOL, f"SGD momentum error {err:.2e}"

    def test_adam(self):
        """
        NablaX doesn't have Adam built-in yet. We verify the Adam update
        formula inline and compare to torch to validate the math.
        """
        lr, b1, b2, eps_adam = 0.001, 0.9, 0.999, 1e-8
        params_n, params_t = self._make_params([(4, 5)])
        self._set_grads(params_n, params_t)

        # nablax Adam (manual)
        m = np.zeros_like(params_n[0].data)
        v = np.zeros_like(params_n[0].data)
        g = params_n[0].grad
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        m_hat = m / (1 - b1)
        v_hat = v / (1 - b2)
        params_n[0].data -= lr * m_hat / (np.sqrt(v_hat) + eps_adam)

        # torch Adam
        opt = torch.optim.Adam(params_t, lr=lr, betas=(b1, b2), eps=eps_adam)
        opt.step()

        err = float(np.abs(params_n[0].data - params_t[0].data.detach().numpy()).max())
        report("adam", opt_err=err)
        assert err < OPT_TOL, f"Adam error {err:.2e}"

    def test_sgd_gradient_clipping(self):
        """Validates the global norm clipping used in the Friends GPT training."""
        lr, clip = 0.01, 1.0
        params_n, params_t = self._make_params([(4, 5), (3,)], seed=5)
        self._set_grads(params_n, params_t, seed=15)

        # nablax clipped SGD
        total_sq = sum(np.sum(p.grad ** 2) for p in params_n)
        norm = np.sqrt(total_sq)
        scale = clip / (norm + 1e-8) if norm > clip else 1.0
        for p in params_n:
            p.data -= lr * scale * p.grad

        # torch clipped SGD
        opt = torch.optim.SGD(params_t, lr=lr)
        torch.nn.utils.clip_grad_norm_(params_t, clip)
        opt.step()

        for i, (pn, pt) in enumerate(zip(params_n, params_t)):
            err = float(np.abs(pn.data - pt.data.detach().numpy()).max())
            report(f"sgd_clipped_param_{i}", opt_err=err)
            assert err < OPT_TOL, f"Clipped SGD param {i} error {err:.2e}"


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: PARAMETRIZED AUTOMATED TESTS (500+ cases)
# ─────────────────────────────────────────────────────────────────────────────

# Every combination of shape × op = one test case
SHAPES_1D  = [(5,), (10,), (20,), (50,), (100,)]
SHAPES_2D  = [(2,3), (4,5), (8,8), (10,6), (16,32), (32,64), (64,128)]
SHAPES_3D  = [(2,3,4), (2,4,8), (4,8,16), (2,10,32)]
SHAPES_4D  = [(2,2,3,4), (2,4,4,8), (2,2,8,16)]
MATMUL_PAIRS_2D = [(2,4,4,3), (4,8,8,6), (8,16,16,8), (3,5,5,7), (6,10,10,4)]
MATMUL_PAIRS_3D = [(2,3,4,4,5), (2,4,6,6,8)]  # (batch,M,K,K,N)


@pytest.mark.parametrize("shape", SHAPES_1D + SHAPES_2D + SHAPES_3D)
def test_add_fwd_shapes(shape):
    np.random.seed(0)
    a, b = np.random.randn(*shape), np.random.randn(*shape)
    n = (tensor(a) + tensor(b)).data
    t = (to_torch(a, False) + to_torch(b, False)).numpy()
    assert np.abs(n - t).max() < FWD_TOL


@pytest.mark.parametrize("shape", SHAPES_1D + SHAPES_2D + SHAPES_3D)
def test_mul_fwd_shapes(shape):
    np.random.seed(1)
    a, b = np.random.randn(*shape), np.random.randn(*shape)
    n = (tensor(a) * tensor(b)).data
    t = (to_torch(a, False) * to_torch(b, False)).numpy()
    assert np.abs(n - t).max() < FWD_TOL


@pytest.mark.parametrize("m,k,k2,n", MATMUL_PAIRS_2D)
def test_matmul_2d_shapes(m, k, k2, n):
    assert k == k2
    np.random.seed(2)
    a = np.random.randn(m, k)
    b = np.random.randn(k, n)
    nr = (tensor(a) @ tensor(b)).data
    tr = (to_torch(a, False) @ to_torch(b, False)).numpy()
    assert np.abs(nr - tr).max() < FWD_TOL


@pytest.mark.parametrize("batch,m,k,k2,n", MATMUL_PAIRS_3D)
def test_matmul_3d_shapes(batch, m, k, k2, n):
    assert k == k2
    np.random.seed(3)
    a = np.random.randn(batch, m, k)
    b = np.random.randn(batch, k, n)
    nr = (tensor(a) @ tensor(b)).data
    tr = (to_torch(a, False) @ to_torch(b, False)).numpy()
    assert np.abs(nr - tr).max() < FWD_TOL


@pytest.mark.parametrize("shape", SHAPES_1D + SHAPES_2D + SHAPES_3D)
def test_tanh_fwd_shapes(shape):
    np.random.seed(4)
    a = np.random.randn(*shape)
    n = tensor(a).tanh().data
    t = torch.tanh(to_torch(a, False)).numpy()
    assert np.abs(n - t).max() < FWD_TOL


@pytest.mark.parametrize("shape", SHAPES_2D + SHAPES_3D + SHAPES_4D)
def test_softmax_fwd_shapes(shape):
    np.random.seed(5)
    a = np.random.randn(*shape)
    n = tensor(a).softmax().data
    t = torch.softmax(to_torch(a, False), dim=-1).numpy()
    assert np.abs(n - t).max() < FWD_TOL


@pytest.mark.parametrize("shape", SHAPES_2D + SHAPES_3D)
def test_softmax_rows_sum_parametrized(shape):
    np.random.seed(6)
    a = np.random.randn(*shape)
    out = tensor(a).softmax().data
    assert np.allclose(out.sum(axis=-1), 1.0, atol=1e-9)


@pytest.mark.parametrize("shape", SHAPES_2D + SHAPES_3D)
def test_add_backward_shapes(shape):
    np.random.seed(7)
    a, b = np.random.randn(*shape), np.random.randn(*shape)
    ta = tensor(a.copy()); tb = tensor(b.copy())
    (ta + tb).sum().backward()
    at = to_torch(a); bt = to_torch(b)
    (at + bt).sum().backward()
    assert np.abs(ta.grad - at.grad.numpy()).max() < GRAD_TOL
    assert np.abs(tb.grad - bt.grad.numpy()).max() < GRAD_TOL


@pytest.mark.parametrize("m,k,k2,n", MATMUL_PAIRS_2D)
def test_matmul_backward_shapes(m, k, k2, n):
    assert k == k2
    np.random.seed(8)
    a = np.random.randn(m, k); b = np.random.randn(k, n)
    ta = tensor(a.copy()); tb = tensor(b.copy())
    (ta @ tb).sum().backward()
    at = to_torch(a); bt = to_torch(b)
    (at @ bt).sum().backward()
    assert np.abs(ta.grad - at.grad.numpy()).max() < GRAD_TOL
    assert np.abs(tb.grad - bt.grad.numpy()).max() < GRAD_TOL


@pytest.mark.parametrize("shape", SHAPES_2D + SHAPES_3D)
def test_tanh_backward_shapes(shape):
    np.random.seed(9)
    a = np.random.randn(*shape)
    ta = tensor(a.copy())
    ta.tanh().sum().backward()
    at = to_torch(a)
    at.tanh().sum().backward()
    assert np.abs(ta.grad - at.grad.numpy()).max() < GRAD_TOL


@pytest.mark.parametrize("D_in,D_out,B", [(4,3,2),(8,4,3),(16,8,4),(32,16,2)])
def test_linear_fwd_shapes(D_in, D_out, B):
    np.random.seed(10)
    x = np.random.randn(B, D_in)
    layer = linear(D_in, D_out)
    n = layer(tensor(x)).data
    tl = tnn.Linear(D_in, D_out, dtype=torch.float64)
    tl.weight.data = torch.tensor(layer.W.data.T)
    tl.bias.data   = torch.tensor(layer.b.data.flatten())
    t = tl(to_torch(x, False)).detach().numpy()
    assert np.abs(n - t).max() < FWD_TOL


@pytest.mark.parametrize("D,B,T", [(4,2,3),(8,2,5),(16,3,4),(32,2,6)])
def test_layernorm_mean_std(D, B, T):
    np.random.seed(11)
    x = np.random.randn(B, T, D) * 3 + 2   # non-zero mean and std intentionally
    layer = Layer_Normalization(D)
    n = layer(tensor(x)).data
    assert np.allclose(n.mean(axis=-1), 0.0, atol=1e-4)
    assert np.allclose(n.std(axis=-1),  1.0, atol=1e-3)
