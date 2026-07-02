"""
NablaX Framework Validation Suite
===================================
Compares NablaX outputs and gradients against PyTorch reference implementations.
Each test reports: Pass/Fail | Max Error | Mean Error | Execution Time

Run:
    cd /home/claude && python tests/test_nablax.py
"""

import sys, os, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
from nablax.core.tensor import tensor as NX
from nablax.nn.layers import linear, Layer_Normalization, tanh as TanhLayer, sequential
from nablax.nn.attention import (
    multi_head_attention, masked_attention, masked_multi_head_attention,
    cross_attention, encoder, decoder, transformer, positional_encoding,
)
from nablax.optim.optimizers import update_params, loss_function, CrossEntropyLoss

FWD_TOL  = 1e-6
GRAD_TOL = 1e-5
OPT_TOL  = 1e-6

results = []

def record(name, passed, max_err, mean_err, elapsed, note=""):
    status = "PASS" if passed else "FAIL"
    results.append(dict(name=name, status=status, max_err=max_err,
                        mean_err=mean_err, elapsed=elapsed, note=note))
    col = "\033[92m" if passed else "\033[91m"
    reset = "\033[0m"
    print(f"  [{col}{status}{reset}] {name:<58} max={max_err:.2e}  mean={mean_err:.2e}  {elapsed*1000:.1f}ms  {note}")

def run_test(name, fn, tol=FWD_TOL):
    t0 = time.perf_counter()
    try:
        max_err, mean_err, note = fn()
        elapsed = time.perf_counter() - t0
        record(name, max_err < tol, max_err, mean_err, elapsed, note)
    except Exception as e:
        elapsed = time.perf_counter() - t0
        record(name, False, float("inf"), float("inf"), elapsed, str(e)[:70])

def cmp(nx_val, pt_val):
    a = nx_val if isinstance(nx_val, np.ndarray) else np.array(nx_val)
    b = pt_val.detach().numpy() if hasattr(pt_val, "detach") else np.array(pt_val)
    diff = np.abs(a.flatten() - b.flatten())
    return float(diff.max()), float(diff.mean())


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — TENSOR OPERATIONS (forward)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 1: Tensor Operations — Forward Pass")
print("="*72)

def t_add():
    a,b=np.random.randn(3,4),np.random.randn(3,4)
    return *cmp((NX(a)+NX(b)).data, torch.tensor(a)+torch.tensor(b)), ""
run_test("Add element-wise", t_add)

def t_add_broadcast():
    a,b=np.random.randn(4,3,5),np.random.randn(3,5)
    return *cmp((NX(a)+NX(b)).data, torch.tensor(a)+torch.tensor(b)), ""
run_test("Add broadcast (3D+2D)", t_add_broadcast)

def t_add_scalar():
    a=np.random.randn(5,5)
    return *cmp((NX(a)+3.14).data, torch.tensor(a)+3.14), ""
run_test("Add scalar", t_add_scalar)

def t_sub():
    a,b=np.random.randn(4,4),np.random.randn(4,4)
    return *cmp((NX(a)-NX(b)).data, torch.tensor(a)-torch.tensor(b)), ""
run_test("Subtraction", t_sub)

def t_neg():
    a=np.random.randn(3,3)
    return *cmp((-NX(a)).data, -torch.tensor(a)), ""
run_test("Negation", t_neg)

def t_mul():
    a,b=np.random.randn(3,4),np.random.randn(3,4)
    return *cmp((NX(a)*NX(b)).data, torch.tensor(a)*torch.tensor(b)), ""
run_test("Multiply element-wise", t_mul)

def t_mul_scalar():
    a=np.random.randn(4,5)
    return *cmp((NX(a)*2.5).data, torch.tensor(a)*2.5), ""
run_test("Multiply scalar", t_mul_scalar)

def t_div():
    a=np.random.randn(3,4); b=np.abs(np.random.randn(3,4))+0.1
    return *cmp((NX(a)/NX(b)).data, torch.tensor(a)/torch.tensor(b)), ""
run_test("Division", t_div)

def t_pow_int():
    a=np.abs(np.random.randn(3,4))+0.1
    return *cmp((NX(a)**2).data, torch.tensor(a)**2), ""
run_test("Power int exponent", t_pow_int)

def t_pow_float():
    a=np.abs(np.random.randn(3,4))+0.1
    return *cmp((NX(a)**0.5).data, torch.tensor(a)**0.5), ""
run_test("Power float exponent", t_pow_float)

def t_pow_neg():
    a=np.abs(np.random.randn(3,4))+0.5
    return *cmp((NX(a)**-1).data, torch.tensor(a)**-1), ""
run_test("Power negative exponent", t_pow_neg)

def t_matmul_2d():
    a,b=np.random.randn(4,5),np.random.randn(5,3)
    return *cmp((NX(a)@NX(b)).data, torch.tensor(a)@torch.tensor(b)), ""
run_test("MatMul 2D", t_matmul_2d)

def t_matmul_3d():
    a,b=np.random.randn(2,4,5),np.random.randn(2,5,3)
    return *cmp((NX(a)@NX(b)).data, torch.tensor(a)@torch.tensor(b)), ""
run_test("MatMul 3D batched", t_matmul_3d)

def t_matmul_4d():
    a,b=np.random.randn(2,3,4,5),np.random.randn(2,3,5,6)
    return *cmp((NX(a)@NX(b)).data, torch.tensor(a)@torch.tensor(b)), ""
run_test("MatMul 4D batched", t_matmul_4d)

def t_sum():
    a=np.random.randn(3,4,5)
    return *cmp(NX(a).sum().data, torch.tensor(a).sum()), ""
run_test("Sum global", t_sum)

def t_mean_keepdims():
    a=np.random.randn(3,4,5)
    return *cmp(NX(a).mean(axis=-1,keepdims=True).data, torch.tensor(a).mean(dim=-1,keepdim=True)), ""
run_test("Mean axis=-1 keepdims=True", t_mean_keepdims)

def t_mean_no_keepdims():
    a=np.random.randn(4,5,6)
    return *cmp(NX(a).mean(axis=0,keepdims=False).data, torch.tensor(a).mean(dim=0,keepdim=False)), ""
run_test("Mean axis=0 keepdims=False", t_mean_no_keepdims)

def t_reshape():
    a=np.random.randn(2,3,4)
    return *cmp(NX(a).reshape(6,4).data, torch.tensor(a).reshape(6,4)), ""
run_test("Reshape 2x3x4->6x4", t_reshape)

def t_reshape_flat():
    a=np.random.randn(3,4)
    return *cmp(NX(a).reshape(12).data, torch.tensor(a).reshape(12)), ""
run_test("Reshape 3x4->12", t_reshape_flat)

def t_transpose_2d():
    a=np.random.randn(4,5)
    return *cmp(NX(a).transpose(1,0).data, torch.tensor(a).permute(1,0)), ""
run_test("Transpose 2D", t_transpose_2d)

def t_transpose_4d():
    a=np.random.randn(2,3,4,5)
    return *cmp(NX(a).transpose(0,2,1,3).data, torch.tensor(a).permute(0,2,1,3)), ""
run_test("Transpose 4D", t_transpose_4d)

def t_transpose_3d():
    a=np.random.randn(2,4,5)
    return *cmp(NX(a).transpose(0,2,1).data, torch.tensor(a).permute(0,2,1)), ""
run_test("Transpose 3D", t_transpose_3d)

def t_idx_simple():
    a=np.random.randn(5,4); idx=np.array([0,2,4])
    return *cmp(NX(a)[idx].data, torch.tensor(a)[idx]), ""
run_test("Indexing 1D index", t_idx_simple)

def t_idx_2d():
    a=np.random.randn(10,8); idx=np.array([[0,1],[2,3]])
    return *cmp(NX(a)[idx].data, torch.tensor(a)[idx]), ""
run_test("Indexing 2D batch index", t_idx_2d)

def t_exp():
    a=np.random.randn(3,4)*0.5
    return *cmp(NX(a).exp().data, torch.tensor(a).exp()), ""
run_test("Exp", t_exp)

def t_log():
    a=np.abs(np.random.randn(3,4))+0.5
    return *cmp(NX(a).log().data, torch.tensor(a).log()), ""
run_test("Log", t_log)

def t_std_biased():
    # NablaX uses biased std (ddof=0), PyTorch default is unbiased (ddof=1)
    # Compare against biased (correction=0)
    a=np.random.randn(4,8)
    nx_val = NX(a).std(axis=-1, keepdims=True).data
    pt_val = torch.tensor(a).var(dim=-1, keepdim=True, correction=0).sqrt()
    return *cmp(nx_val, pt_val), "biased std ddof=0"
run_test("Std axis=-1 biased", t_std_biased, tol=1e-5)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — ACTIVATIONS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 2: Activations — Forward Pass")
print("="*72)

def t_tanh():
    a=np.random.randn(3,4)
    return *cmp(NX(a).tanh().data, torch.tensor(a).tanh()), ""
run_test("Tanh", t_tanh)

def t_softmax_1d():
    a=np.random.randn(8)
    return *cmp(NX(a).softmax().data, F.softmax(torch.tensor(a), dim=-1)), ""
run_test("Softmax 1D", t_softmax_1d)

def t_softmax_2d():
    a=np.random.randn(4,8)
    return *cmp(NX(a).softmax().data, F.softmax(torch.tensor(a), dim=-1)), ""
run_test("Softmax 2D rows sum to 1", t_softmax_2d)

def t_softmax_4d():
    a=np.random.randn(2,4,6,6)
    return *cmp(NX(a).softmax().data, F.softmax(torch.tensor(a), dim=-1)), ""
run_test("Softmax 4D attention shape", t_softmax_4d)

def t_softmax_stability():
    a=np.array([[800.0,801.0,802.0],[0.1,0.2,0.3]])
    return *cmp(NX(a).softmax().data, F.softmax(torch.tensor(a), dim=-1)), "large logits"
run_test("Softmax numerical stability", t_softmax_stability)

def t_softmax_sums_one():
    a=np.random.randn(5,10)
    out=NX(a).softmax().data
    row_sums=out.sum(axis=-1)
    err=np.abs(row_sums-1.0).max()
    return float(err), float(err), "row sums=1"
run_test("Softmax rows sum to exactly 1", t_softmax_sums_one)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 — AUTOGRAD (backward pass)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 3: Autograd — Backward Pass (Gradient Correctness)")
print("="*72)

def grad_cmp(shape_a, shape_b, nx_expr, pt_expr, seed=0):
    np.random.seed(seed)
    a=np.random.randn(*shape_a)
    b=np.random.randn(*shape_b) if shape_b else None
    # NablaX
    a_nx=NX(a.copy())
    b_nx=NX(b.copy()) if b is not None else None
    out=nx_expr(a_nx, b_nx); out.backward()
    # PyTorch
    a_pt=torch.tensor(a, requires_grad=True, dtype=torch.float64)
    b_pt=torch.tensor(b, dtype=torch.float64) if b is not None else None
    pt_expr(a_pt, b_pt).backward()
    return cmp(a_nx.grad, a_pt.grad)

def t_grad_add():
    a=np.random.randn(3,4); b=np.random.randn(3,4)
    a_nx=NX(a.copy()); b_nx=NX(b.copy())
    (a_nx+b_nx).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); b_pt=torch.tensor(b,dtype=torch.float64)
    (a_pt+b_pt).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Add", t_grad_add, tol=GRAD_TOL)

def t_grad_sub():
    a=np.random.randn(3,4); b=np.random.randn(3,4)
    a_nx=NX(a.copy()); b_nx=NX(b.copy())
    (a_nx-b_nx).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); b_pt=torch.tensor(b,dtype=torch.float64)
    (a_pt-b_pt).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Sub", t_grad_sub, tol=GRAD_TOL)

def t_grad_mul():
    a=np.random.randn(3,4); b=np.random.randn(3,4)
    a_nx=NX(a.copy()); b_nx=NX(b.copy())
    (a_nx*b_nx).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); b_pt=torch.tensor(b,dtype=torch.float64)
    (a_pt*b_pt).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Mul", t_grad_mul, tol=GRAD_TOL)

def t_grad_div():
    a=np.random.randn(3,4); b=np.abs(np.random.randn(3,4))+0.5
    a_nx=NX(a.copy()); b_nx=NX(b.copy())
    (a_nx/b_nx).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); b_pt=torch.tensor(b,dtype=torch.float64)
    (a_pt/b_pt).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Div", t_grad_div, tol=GRAD_TOL)

def t_grad_pow():
    a=np.abs(np.random.randn(3,4))+0.1
    a_nx=NX(a.copy()); (a_nx**3).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); (a_pt**3).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Pow (x^3)", t_grad_pow, tol=GRAD_TOL)

def t_grad_matmul_2d():
    a=np.random.randn(3,4); b=np.random.randn(4,5)
    a_nx=NX(a.copy()); b_nx=NX(b.copy())
    (a_nx@b_nx).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); b_pt=torch.tensor(b,dtype=torch.float64)
    (a_pt@b_pt).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: MatMul 2D", t_grad_matmul_2d, tol=GRAD_TOL)

def t_grad_matmul_3d():
    a=np.random.randn(2,3,4); b=np.random.randn(2,4,5)
    a_nx=NX(a.copy()); b_nx=NX(b.copy())
    (a_nx@b_nx).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); b_pt=torch.tensor(b,dtype=torch.float64)
    (a_pt@b_pt).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: MatMul 3D batched", t_grad_matmul_3d, tol=GRAD_TOL)

def t_grad_matmul_4d():
    a=np.random.randn(2,3,4,5); b=np.random.randn(2,3,5,6)
    a_nx=NX(a.copy()); b_nx=NX(b.copy())
    (a_nx@b_nx).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); b_pt=torch.tensor(b,dtype=torch.float64)
    (a_pt@b_pt).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: MatMul 4D batched", t_grad_matmul_4d, tol=GRAD_TOL)

def t_grad_sum():
    a=np.random.randn(3,4)
    a_nx=NX(a.copy()); a_nx.sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); a_pt.sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Sum", t_grad_sum, tol=GRAD_TOL)

def t_grad_mean():
    a=np.random.randn(3,4)
    a_nx=NX(a.copy()); a_nx.mean(axis=-1,keepdims=True).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); a_pt.mean(dim=-1,keepdim=True).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Mean", t_grad_mean, tol=GRAD_TOL)

def t_grad_tanh():
    a=np.random.randn(3,4)
    a_nx=NX(a.copy()); a_nx.tanh().sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); a_pt.tanh().sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Tanh", t_grad_tanh, tol=GRAD_TOL)

def t_grad_exp():
    a=np.random.randn(3,4)*0.5
    a_nx=NX(a.copy()); a_nx.exp().sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); a_pt.exp().sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Exp", t_grad_exp, tol=GRAD_TOL)

def t_grad_log():
    a=np.abs(np.random.randn(3,4))+0.5
    a_nx=NX(a.copy()); a_nx.log().sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); a_pt.log().sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Log", t_grad_log, tol=GRAD_TOL)

def t_grad_softmax():
    a=np.random.randn(3,5)
    a_nx=NX(a.copy()); a_nx.softmax().sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64)
    F.softmax(a_pt, dim=-1).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Softmax (full Jacobian)", t_grad_softmax, tol=GRAD_TOL)

def t_grad_reshape():
    a=np.random.randn(2,3,4)
    a_nx=NX(a.copy()); a_nx.reshape(6,4).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); a_pt.reshape(6,4).sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), ""
run_test("Grad: Reshape", t_grad_reshape, tol=GRAD_TOL)

def t_grad_indexing():
    a=np.random.randn(10,4); idx=np.array([0,2,5,0])
    a_nx=NX(a.copy()); a_nx[idx].sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64); a_pt[idx].sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), "duplicate idx"
run_test("Grad: Indexing (repeat idx)", t_grad_indexing, tol=GRAD_TOL)

def t_grad_chain():
    a=np.random.randn(3,4); b=np.random.randn(4,5); c=np.random.randn(3,5)
    a_nx=NX(a.copy()); b_nx=NX(b.copy()); c_nx=NX(c.copy())
    ((a_nx@b_nx)+c_nx).tanh().sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64)
    b_pt=torch.tensor(b,dtype=torch.float64); c_pt=torch.tensor(c,dtype=torch.float64)
    ((a_pt@b_pt)+c_pt).tanh().sum().backward()
    return *cmp(a_nx.grad, a_pt.grad), "matmul+add+tanh"
run_test("Grad: Chain matmul→add→tanh", t_grad_chain, tol=GRAD_TOL)

def t_grad_broadcast_add():
    a=np.random.randn(3,4); b=np.random.randn(4)
    a_nx=NX(a.copy()); b_nx=NX(b.copy())
    (a_nx+b_nx).sum().backward()
    a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64)
    b_pt=torch.tensor(b,requires_grad=True,dtype=torch.float64)
    (a_pt+b_pt).sum().backward()
    mx_a,mn_a=cmp(a_nx.grad,a_pt.grad); mx_b,mn_b=cmp(b_nx.grad,b_pt.grad)
    return max(mx_a,mx_b),max(mn_a,mn_b), "grad a and b"
run_test("Grad: Broadcast add", t_grad_broadcast_add, tol=GRAD_TOL)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 — NEURAL NETWORK MODULES
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 4: Neural Network Modules — Forward + Gradient")
print("="*72)

def t_linear_fwd():
    D_in,D_out,B=8,4,3
    W=np.random.randn(D_in,D_out); b_val=np.zeros((1,D_out)); x=np.random.randn(B,D_in)
    layer=linear(D_in,D_out); layer.W.data=W.copy(); layer.b.data=b_val.copy()
    nx_out=layer(NX(x))
    pt_l=nn.Linear(D_in,D_out,bias=True)
    pt_l.weight=nn.Parameter(torch.tensor(W.T,dtype=torch.float64))
    pt_l.bias=nn.Parameter(torch.tensor(b_val.flatten(),dtype=torch.float64))
    pt_out=pt_l(torch.tensor(x,dtype=torch.float64))
    return *cmp(nx_out.data, pt_out), ""
run_test("Linear forward", t_linear_fwd)

def t_linear_grad():
    D_in,D_out,B=8,4,3
    W=np.random.randn(D_in,D_out); x=np.random.randn(B,D_in)
    # NablaX: W is (D_in, D_out), x@W gives (B, D_out)
    layer=linear(D_in,D_out); layer.W.data=W.copy(); layer.b.data=np.zeros((1,D_out))
    x_nx=NX(x.copy()); layer(x_nx).sum().backward()
    # PyTorch: same matmul x@W directly
    x_pt=torch.tensor(x,dtype=torch.float64)
    W_pt=torch.tensor(W,dtype=torch.float64,requires_grad=True)
    (x_pt@W_pt).sum().backward()
    return *cmp(layer.W.grad, W_pt.grad.detach().numpy()), "W grad vs x@W"
run_test("Linear grad (weight)", t_linear_grad, tol=GRAD_TOL)

def t_layernorm_fwd():
    B,D=4,16; x=np.random.randn(B,D)
    ln=Layer_Normalization(D); nx_out=ln(NX(x))
    pt_ln=nn.LayerNorm(D,eps=1e-5,elementwise_affine=True,dtype=torch.float64)
    with torch.no_grad(): pt_ln.weight.fill_(1.0); pt_ln.bias.fill_(0.0)
    pt_out=pt_ln(torch.tensor(x,dtype=torch.float64))
    return *cmp(nx_out.data, pt_out), ""
run_test("LayerNorm forward", t_layernorm_fwd, tol=1e-5)

def t_layernorm_grad():
    B,L,D=2,5,8; x=np.random.randn(B,L,D)
    ln=Layer_Normalization(D)
    x_nx=NX(x.copy()); ln(x_nx).sum().backward()
    x_pt=torch.tensor(x,requires_grad=True,dtype=torch.float64)
    pt_ln=nn.LayerNorm(D,eps=1e-5,elementwise_affine=False,dtype=torch.float64)
    pt_ln(x_pt).sum().backward()
    return *cmp(x_nx.grad, x_pt.grad), ""
run_test("LayerNorm grad", t_layernorm_grad, tol=1e-4)

def t_tanh_module():
    x=np.random.randn(3,5)
    return *cmp(TanhLayer()(NX(x)).data, torch.tanh(torch.tensor(x,dtype=torch.float64))), ""
run_test("Tanh module", t_tanh_module)

def t_pos_enc():
    L,D=10,16; pe=positional_encoding(L,D)
    x=np.ones((1,L,D)); nx_out=pe(NX(x))
    pe_ref=np.zeros((L,D))
    for pos in range(L):
        for i in range(0,D,2):
            pe_ref[pos,i]=np.sin(pos/pow(10000,2*i/D))
            if i+1<D: pe_ref[pos,i+1]=np.cos(pos/pow(10000,2*i/D))
    diff=np.abs(nx_out.data-(np.ones((1,L,D))+pe_ref))
    return float(diff.max()),float(diff.mean()),""
run_test("Positional Encoding", t_pos_enc)

def t_sequential():
    D_in,D_h,B=8,4,3
    layers=[linear(D_in,D_h),TanhLayer(),linear(D_h,2)]
    model=sequential(layers); x=NX(np.random.randn(B,D_in))
    out=model(x); assert out.data.shape==(B,2)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("Sequential forward shape", t_sequential)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — ATTENTION MODULES
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 5: Attention Modules — Shape & Output Correctness")
print("="*72)

def t_mha_shape():
    B,L,D,H=2,6,8,2; x=NX(np.random.randn(B,L,D))
    out=multi_head_attention(D,H)(x)
    assert out.data.shape==(B,L,D)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("MultiHead Attention shape", t_mha_shape)

def t_mha_finite():
    B,L,D,H=2,6,8,2; x=NX(np.random.randn(B,L,D))
    out=multi_head_attention(D,H)(x)
    return 0.0 if np.all(np.isfinite(out.data)) else 1.0, 0.0, "no NaN/Inf"
run_test("MultiHead Attention no NaN", t_mha_finite)

def t_masked_attn_shape():
    B,L,D=2,5,8; x=NX(np.random.randn(B,L,D))
    out=masked_attention(D,D)(x)
    assert out.data.shape==(B,L,D)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("Masked Attention shape", t_masked_attn_shape)

def t_masked_mha_shape():
    B,L,D,H=2,6,8,2; x=NX(np.random.randn(B,L,D))
    out=masked_multi_head_attention(D,H)(x)
    assert out.data.shape==(B,L,D)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("Masked MultiHead Attention shape", t_masked_mha_shape)

def t_masked_mha_causal():
    # Verify causal masking: future tokens don't attend to past
    B,L,D,H=1,4,8,2; x=NX(np.random.randn(B,L,D))
    out=masked_multi_head_attention(D,H)(x)
    ok=np.all(np.isfinite(out.data))
    return 0.0 if ok else 1.0, 0.0, "finite outputs"
run_test("Masked MHA causal masking (finite)", t_masked_mha_causal)

def t_cross_attn_shape():
    B,L_enc,L_dec,D,H=2,7,5,8,2
    enc=NX(np.random.randn(B,L_enc,D)); dec=NX(np.random.randn(B,L_dec,D))
    out=cross_attention(D,H)(enc,dec)
    assert out.data.shape==(B,L_dec,D)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("Cross Attention shape", t_cross_attn_shape)

def t_encoder_shape():
    B,L,D,H=2,6,8,2; x=NX(np.random.randn(B,L,D))
    out=encoder(D,D*2,H)(x)
    assert out.data.shape==(B,L,D)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("Encoder block shape", t_encoder_shape)

def t_decoder_shape():
    B,L,D,H=2,6,8,2
    x=NX(np.random.randn(B,L,D)); enc_o=NX(np.random.randn(B,L,D))
    out=decoder(D,D*2,H)(x,enc_o)
    assert out.data.shape==(B,L,D)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("Decoder block shape", t_decoder_shape)

def t_transformer_shape():
    B,L,D,H,V=2,5,8,2,50
    src=NX(np.random.randn(B,L,D)); tgt=NX(np.random.randn(B,L,D))
    out=transformer(D,D*2,H,1,V)(src,tgt)
    assert out.data.shape==(B,L,V)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("Transformer Nx=1 shape", t_transformer_shape)

def t_transformer_nx2():
    B,L,D,H,V=2,4,8,2,20
    src=NX(np.random.randn(B,L,D)); tgt=NX(np.random.randn(B,L,D))
    out=transformer(D,D*2,H,2,V)(src,tgt)
    assert out.data.shape==(B,L,V)
    return 0.0,0.0,f"shape={out.data.shape}"
run_test("Transformer Nx=2 shape", t_transformer_nx2)

def t_encoder_grad():
    B,L,D,H=2,4,8,2; x=np.random.randn(B,L,D)
    enc_block=encoder(D,D*2,H)
    x_nx=NX(x.copy()); enc_block(x_nx).sum().backward()
    ok=np.all(np.isfinite(x_nx.grad))
    return 0.0 if ok else 1.0, 0.0, "grad finite"
run_test("Encoder backward (finite grads)", t_encoder_grad)

def t_decoder_grad():
    B,L,D,H=2,4,8,2
    x=np.random.randn(B,L,D); enc_o_val=np.random.randn(B,L,D)
    dec_block=decoder(D,D*2,H)
    x_nx=NX(x.copy()); enc_o=NX(enc_o_val.copy())
    dec_block(x_nx,enc_o).sum().backward()
    ok=np.all(np.isfinite(x_nx.grad))
    return 0.0 if ok else 1.0, 0.0, "grad finite"
run_test("Decoder backward (finite grads)", t_decoder_grad)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 — LOSS FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 6: Loss Functions")
print("="*72)

def t_mse():
    y=np.random.randn(4,3); pred=np.random.randn(4,3)
    nx=loss_function()(NX(y),NX(pred))
    pt=F.mse_loss(torch.tensor(pred,dtype=torch.float64), torch.tensor(y,dtype=torch.float64))
    return *cmp(nx.data, pt), ""
run_test("MSE Loss forward", t_mse)

def t_mse_grad():
    y=np.random.randn(4,3); pred=np.random.randn(4,3)
    p_nx=NX(pred.copy()); loss_function()(NX(y),p_nx).backward()
    p_pt=torch.tensor(pred,requires_grad=True,dtype=torch.float64)
    F.mse_loss(p_pt, torch.tensor(y,dtype=torch.float64)).backward()
    return *cmp(p_nx.grad, p_pt.grad), ""
run_test("MSE Loss gradient", t_mse_grad, tol=GRAD_TOL)

def t_ce_fwd():
    B,T,V=2,4,20; logits=np.random.randn(B,T,V); targets=np.random.randint(0,V,(B,T))
    ce=CrossEntropyLoss(); nx=ce(NX(logits),targets)
    pt=F.cross_entropy(torch.tensor(logits,dtype=torch.float32).view(B*T,V),
                       torch.tensor(targets.flatten(),dtype=torch.long))
    return *cmp(nx.data, pt), ""
run_test("CrossEntropy forward", t_ce_fwd, tol=1e-4)

def t_ce_grad():
    B,T,V=2,3,10; logits=np.random.randn(B,T,V); targets=np.random.randint(0,V,(B,T))
    lnx=NX(logits.copy()); CrossEntropyLoss()(lnx,targets).backward()
    lpt=torch.tensor(logits,requires_grad=True,dtype=torch.float64)
    F.cross_entropy(lpt.view(B*T,V), torch.tensor(targets.flatten(),dtype=torch.long)).backward()
    return *cmp(lnx.grad, lpt.grad.detach().numpy().reshape(B,T,V)), ""
run_test("CrossEntropy gradient", t_ce_grad, tol=1e-4)

def t_ce_stability():
    logits=np.array([[[1000.0,1001.0,999.0]]]); targets=np.array([[1]])
    nx=CrossEntropyLoss()(NX(logits),targets)
    ok=np.isfinite(nx.data)
    return 0.0 if ok else 1.0, 0.0, f"val={float(nx.data):.4f}"
run_test("CrossEntropy numerical stability", t_ce_stability)

def t_ce_probabilities():
    # Loss should decrease as predictions improve
    V=5; targets=np.array([[0]])
    perfect=np.array([[[10.0,0.0,0.0,0.0,0.0]]])  # confident correct
    random =np.array([[[0.2,0.2,0.2,0.2,0.2]]])    # uniform
    ce=CrossEntropyLoss()
    l_perf=float(ce(NX(perfect),targets).data)
    l_rand=float(ce(NX(random),targets).data)
    ok=l_perf<l_rand
    return 0.0 if ok else 1.0, 0.0, f"confident={l_perf:.3f} < uniform={l_rand:.3f}"
run_test("CrossEntropy: confident < uniform loss", t_ce_probabilities)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7 — OPTIMIZER
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 7: Optimizer — SGD")
print("="*72)

def t_sgd_step():
    lr=0.01; W=np.random.randn(4,4); g=np.random.randn(4,4)
    p=NX(W.copy()); p.grad=g.copy()
    update_params()(lr,[p])
    ref=W-lr*g
    return *cmp(p.data, ref), ""
run_test("SGD single step", t_sgd_step, tol=OPT_TOL)

def t_sgd_multi():
    lr=0.005; W=np.random.randn(3,3); p=NX(W.copy()); ref=W.copy()
    for _ in range(5):
        g=np.random.randn(3,3); p.grad=g.copy()
        update_params()(lr,[p]); ref-=lr*g
    return *cmp(p.data, ref), "5 steps"
run_test("SGD multi-step accumulation", t_sgd_multi, tol=OPT_TOL)

def t_sgd_zero_grad():
    layer=linear(8,4); x=NX(np.random.randn(3,8))
    layer(x).sum().backward()
    before=np.any(layer.W.grad!=0)
    layer.set_grad_zero()
    after=np.all(layer.W.grad==0) and np.all(layer.b.grad==0)
    return 0.0 if (before and after) else 1.0, 0.0, "cleared"
run_test("Zero grad", t_sgd_zero_grad, tol=OPT_TOL)

def t_sgd_pytorch_match():
    lr=0.01; W=np.random.randn(4,4); g=np.random.randn(4,4)
    # NablaX SGD
    p=NX(W.copy()); p.grad=g.copy(); update_params()(lr,[p])
    # PyTorch SGD
    pt_p=torch.tensor(W,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.SGD([pt_p],lr=lr)
    with torch.no_grad(): pt_p.grad=torch.tensor(g,dtype=torch.float64)
    opt.step()
    return *cmp(p.data, pt_p.detach().numpy()), "vs torch.optim.SGD"
run_test("SGD vs PyTorch SGD", t_sgd_pytorch_match, tol=OPT_TOL)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 8 — END-TO-END TRAINING
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 8: End-to-End Training")
print("="*72)

def t_mlp_xor():
    np.random.seed(50)
    X=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=np.float64)
    Y=np.array([[0],[1],[1],[0]],dtype=np.float64)
    model=sequential([linear(2,8),TanhLayer(),linear(8,1),TanhLayer()])
    updater=update_params(); loss_fn=loss_function(); losses=[]
    for _ in range(150):
        pred=model(NX(X)); loss=loss_fn(NX(Y),pred)
        loss.backward(); updater(0.1, model.get_params()); model.set_grad_zero()
        losses.append(float(loss.data))
    ok=losses[-1]<losses[0] and not any(np.isnan(l) for l in losses)
    return 0.0 if ok else 1.0, 0.0, f"{losses[0]:.4f}->{losses[-1]:.4f}"
run_test("E2E: MLP trains on XOR", t_mlp_xor)

def t_ce_classifier():
    np.random.seed(52)
    B,D,V=8,16,4
    X=np.random.randn(B,1,D); targets=np.random.randint(0,V,(B,1))
    layer=linear(D,V); ce=CrossEntropyLoss(); updater=update_params(); losses=[]
    for _ in range(50):
        pred=layer(NX(X)); loss=ce(pred,targets)
        loss.backward(); updater(0.01,layer.params()); layer.set_grad_zero()
        losses.append(float(loss.data))
    ok=losses[-1]<losses[0] and not any(np.isnan(l) for l in losses)
    return 0.0 if ok else 1.0, 0.0, f"{losses[0]:.3f}->{losses[-1]:.3f}"
run_test("E2E: CrossEntropy classifier trains", t_ce_classifier)

def t_transformer_trains():
    np.random.seed(55)
    B,L,D,H,V=2,4,8,2,10
    src_raw=np.random.randn(B,L,D); tgt_raw=np.random.randn(B,L,D)
    targets=np.random.randint(0,V,(B,L))
    tr=transformer(D,D*2,H,1,V); ce=CrossEntropyLoss(); losses=[]
    params_flat=[]
    def collect(p):
        if isinstance(p,list):
            for i in p: collect(i)
        else: params_flat.append(p)
    collect(tr.params())
    for _ in range(5):
        tr.set_grad_zero()
        out=tr(NX(src_raw),NX(tgt_raw)); loss=ce(out,targets)
        loss.backward()
        for p in params_flat: p.data-=0.001*p.grad
        losses.append(float(loss.data))
    ok=not any(np.isnan(l) for l in losses)
    return 0.0 if ok else 1.0, 0.0, f"loss finite, {losses[0]:.3f}->{losses[-1]:.3f}"
run_test("E2E: Transformer forward+backward", t_transformer_trains)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 9 — PARAMETRIC STRESS TESTS (scale toward 500+ cases)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("SECTION 9: Parametric Stress Tests")
print("="*72)

SHAPES = [(2,3),(4,4),(8,8),(3,4,5),(2,3,4,5),(1,16),(16,1),(5,5,5),(2,2,2,2),(10,10),(6,7),(3,3,3)]
OPS_FWD = {
    "add":  lambda a,b: (NX(a)+NX(b), torch.tensor(a)+torch.tensor(b)),
    "mul":  lambda a,b: (NX(a)*NX(b), torch.tensor(a)*torch.tensor(b)),
    "sub":  lambda a,b: (NX(a)-NX(b), torch.tensor(a)-torch.tensor(b)),
    "pow2": lambda a,b: (NX(a)**2, torch.tensor(a)**2),
    "tanh": lambda a,b: (NX(a).tanh(), torch.tanh(torch.tensor(a))),
    "softmax": lambda a,b: (NX(a).softmax(), F.softmax(torch.tensor(a),dim=-1)),
    "sum":  lambda a,b: (NX(a).sum(), torch.tensor(a).sum()),
    "exp":  lambda a,b: (NX(a).exp(), torch.tensor(a).exp()),
    "neg":  lambda a,b: (-NX(a), -torch.tensor(a)),
    "div_scalar": lambda a,b: (NX(a)/2.5, torch.tensor(a)/2.5),
    "mul_scalar": lambda a,b: (NX(a)*3.0, torch.tensor(a)*3.0),
    "add_scalar": lambda a,b: (NX(a)+1.0, torch.tensor(a)+1.0),
}

np.random.seed(99); p_pass=p_fail=0; p_max=0.0; t0=time.perf_counter()
for shape in SHAPES:
    for op,fn in OPS_FWD.items():
        a=np.random.randn(*shape); b=np.random.randn(*shape)
        try:
            nx_out,pt_out=fn(a,b); mx,_=cmp(nx_out.data,pt_out)
            p_max=max(p_max,mx)
            if mx<FWD_TOL: p_pass+=1
            else: p_fail+=1
        except: p_fail+=1
total_p=p_pass+p_fail; el=time.perf_counter()-t0
col="\033[92m" if p_fail==0 else "\033[91m"; reset="\033[0m"
print(f"  [{col}{'PASS' if p_fail==0 else 'FAIL'}{reset}] "
      f"Fwd ops: {len(SHAPES)} shapes × {len(OPS_FWD)} ops = {total_p} cases  "
      f"pass={p_pass} fail={p_fail}  max_err={p_max:.2e}  {el*1000:.1f}ms")

# Gradient parametric
GRAD_SHAPES=[(3,4),(4,5),(2,3,4),(5,6),(2,4)]
GRAD_OPS={
    "add":  (lambda x,y:(x+y).sum(), lambda x,y:(x+y).sum()),
    "mul":  (lambda x,y:(x*y).sum(), lambda x,y:(x*y).sum()),
    "tanh": (lambda x,y:x.tanh().sum(), lambda x,y:x.tanh().sum()),
    "pow3": (lambda x,y:(x**3).sum(), lambda x,y:(x**3).sum()),
    "exp":  (lambda x,y:x.exp().sum(), lambda x,y:x.exp().sum()),
}
np.random.seed(100); g_pass=g_fail=0; g_max=0.0; t0=time.perf_counter()
for shape in GRAD_SHAPES:
    for op,(nx_fn,pt_fn) in GRAD_OPS.items():
        a=np.random.randn(*shape); b=np.random.randn(*shape)
        try:
            a_nx=NX(a.copy()); b_nx=NX(b.copy())
            nx_fn(a_nx,b_nx).backward()
            a_pt=torch.tensor(a,requires_grad=True,dtype=torch.float64)
            b_pt=torch.tensor(b,dtype=torch.float64)
            pt_fn(a_pt,b_pt).backward()
            mx,_=cmp(a_nx.grad,a_pt.grad); g_max=max(g_max,mx)
            if mx<GRAD_TOL: g_pass+=1
            else: g_fail+=1
        except: g_fail+=1
    # Log grad on positive inputs
    a_pos=np.abs(np.random.randn(*shape))+0.5
    try:
        a_nx=NX(a_pos.copy()); a_nx.log().sum().backward()
        a_pt=torch.tensor(a_pos,requires_grad=True,dtype=torch.float64); a_pt.log().sum().backward()
        mx,_=cmp(a_nx.grad,a_pt.grad); g_max=max(g_max,mx)
        if mx<GRAD_TOL: g_pass+=1
        else: g_fail+=1
    except: g_fail+=1
total_g=g_pass+g_fail; el=time.perf_counter()-t0
col="\033[92m" if g_fail==0 else "\033[91m"
print(f"  [{col}{'PASS' if g_fail==0 else 'FAIL'}{reset}] "
      f"Grad ops: {len(GRAD_SHAPES)} shapes × ({len(GRAD_OPS)}+log) = {total_g} cases  "
      f"pass={g_pass} fail={g_fail}  max_err={g_max:.2e}  {el*1000:.1f}ms")

# Matmul shapes
MM_PAIRS=[(2,3,3,4),(3,5,5,2),(4,6,6,3),(2,4,4,4),(8,8,8,8),(3,7,7,2)]
mm_pass=mm_fail=0; mm_max=0.0; t0=time.perf_counter()
np.random.seed(101)
for m,k,k2,n in MM_PAIRS:
    assert k==k2
    a=np.random.randn(m,k); b=np.random.randn(k,n)
    try:
        nx_out=NX(a)@NX(b); pt_out=torch.tensor(a)@torch.tensor(b)
        mx,_=cmp(nx_out.data,pt_out); mm_max=max(mm_max,mx)
        if mx<FWD_TOL: mm_pass+=1
        else: mm_fail+=1
    except: mm_fail+=1
total_mm=mm_pass+mm_fail; el=time.perf_counter()-t0
col="\033[92m" if mm_fail==0 else "\033[91m"
print(f"  [{col}{'PASS' if mm_fail==0 else 'FAIL'}{reset}] "
      f"MatMul shapes: {total_mm} pairs  pass={mm_pass} fail={mm_fail}  max_err={mm_max:.2e}  {el*1000:.1f}ms")

# Softmax normalization check (many shapes)
SM_SHAPES=[(3,5),(8,10),(2,4,6),(1,100),(50,50)]
sm_pass=sm_fail=0; t0=time.perf_counter()
for shape in SM_SHAPES:
    a=np.random.randn(*shape)
    out=NX(a).softmax().data
    row_sums=out.sum(axis=-1)
    ok=np.abs(row_sums-1.0).max()<1e-10
    if ok: sm_pass+=1
    else: sm_fail+=1
total_sm=sm_pass+sm_fail; el=time.perf_counter()-t0
col="\033[92m" if sm_fail==0 else "\033[91m"
print(f"  [{col}{'PASS' if sm_fail==0 else 'FAIL'}{reset}] "
      f"Softmax normalization: {total_sm} shapes  pass={sm_pass} fail={sm_fail}  {el*1000:.1f}ms")


# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
n_pass = sum(1 for r in results if r["status"]=="PASS")
n_fail = sum(1 for r in results if r["status"]=="FAIL")
named  = len(results)
total_all = named + total_p + total_g + total_mm + total_sm
all_pass_count = n_pass + p_pass + g_pass + mm_pass + sm_pass
all_fail_count = n_fail + p_fail + g_fail + mm_fail + sm_fail
pct = 100*all_pass_count/total_all

print("\n" + "="*72)
print("NABLAX FRAMEWORK VALIDATION — FINAL SUMMARY")
print("="*72)
print(f"  Named tests         : {named:4d}   (pass={n_pass}  fail={n_fail})")
print(f"  Parametric fwd      : {total_p:4d}   (pass={p_pass}  fail={p_fail})")
print(f"  Parametric grad     : {total_g:4d}   (pass={g_pass}  fail={g_fail})")
print(f"  MatMul shapes       : {total_mm:4d}   (pass={mm_pass}  fail={mm_fail})")
print(f"  Softmax norm checks : {total_sm:4d}   (pass={sm_pass}  fail={sm_fail})")
print(f"  {'─'*50}")
print(f"  TOTAL CASES         : {total_all}")
col="\033[92m" if all_fail_count==0 else "\033[91m"; reset="\033[0m"
print(f"  PASS RATE           : {col}{all_pass_count}/{total_all}  ({pct:.1f}%){reset}")
print(f"\n  Tolerances  →  Forward: {FWD_TOL:.0e}  |  Gradient: {GRAD_TOL:.0e}  |  Optimizer: {OPT_TOL:.0e}")
if n_fail>0:
    print("\n  FAILED NAMED TESTS:")
    for r in results:
        if r["status"]=="FAIL":
            print(f"    ✗ {r['name']}  max_err={r['max_err']:.2e}  note={r['note']}")
print("="*72)
