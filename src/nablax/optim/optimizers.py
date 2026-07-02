# import numpy as np
# from nablax.core.tensor import tensor

# class update_params:
#     def __init__(self):
#         pass

#     def __call__(self, lr, parameters):
#         for params in parameters:
#             params.data -= lr*params.grad

# class loss_function:
#     def __init__(self):
#         pass

#     def __call__(self, y_batch, predictions):
#         error=y_batch-predictions
#         squarred_error=error**2
#         mse = squarred_error.sum()/y_batch.data.size
#         # mse=tensor(mse.data, (predictions,))

#         return mse

# class optimize:
#     def __init__(self, X_train, y_train, X_test, y_test, epochs, batch_size, model, lr):

#         self.X_train=X_train
#         self.y_train=y_train
#         self.X_test=X_test
#         self.y_test=y_test
#         self.epochs=epochs
#         self.batch_size=batch_size

#         self.model=model
#         self.lr=lr

#         self.loss_obj=loss_function()
#         self.update_params_obj=update_params()

#     def __call__(self):
#         for _ in range(self.epochs):
#             indices=np.arange(len(self.X_train))
#             rng=np.random.default_rng()
#             rng.shuffle(indices)

#             self.X_train=self.X_train[indices]
#             self.y_train=self.y_train[indices]

#             for i in range(0, len(indices), self.batch_size):
#                 X_batch=self.X_train[i: i + self.batch_size]
#                 y_batch=self.y_train[i: i + self.batch_size]

#                 X_batch=tensor(X_batch)
#                 y_batch=tensor(y_batch.reshape(-1,1))

#                 predictions = self.model(X_batch)
                
#                 loss=self.loss_obj(y_batch, predictions)

#                 loss.backward()
#                 self.update_params_obj(self.lr, self.model.get_params())
#                 self.model.set_grad_zero()

        
#         return self.model(self.X_test)


# class CrossEntropyLoss:
#     """
#     Cross-entropy loss with fused softmax.

#     Forward:
#         probs  = softmax(logits, axis=-1)          shape: same as logits
#         loss   = -mean over (batch, seq) of log(probs[b, t, targets[b, t]])
#                = scalar

#     Backward (d_loss / d_logits):
#         For each (batch, seq) position:
#             grad = (probs - one_hot(target)) / (batch * seq_len)
#         Shape: same as logits.

#     The /N normalisation (N = batch * seq_len) comes from the `mean`
#     in the loss definition. Using mean instead of sum keeps the loss
#     magnitude stable across different batch sizes, which makes
#     learning-rate tuning much less sensitive to dataset changes.
#     """

#     def __call__(self, logits_tensor, targets):
#         """
#         Args:
#             logits_tensor : tensor of shape (batch, seq_len, vocab_size)
#             targets       : integer np.ndarray of shape (batch, seq_len)
#                             values in [0, vocab_size)
#         Returns:
#             loss_tensor   : scalar tensor; call .backward() on it as usual
#         """
#         logits = logits_tensor.data                     # (B, T, V)
#         B, T, V = logits.shape

#         # ── numerically-stable softmax ──────────────────────────────────
#         # Subtract row-wise max BEFORE exp.
#         # exp(800) overflows float64. Subtracting the max is a mathematical
#         # no-op (the constant cancels between numerator and denominator)
#         # but keeps the exponent arguments in a safe range.
#         shifted = logits - np.max(logits, axis=-1, keepdims=True)   # (B, T, V)
#         exp_s   = np.exp(shifted)                                    # (B, T, V)
#         probs   = exp_s / np.sum(exp_s, axis=-1, keepdims=True)     # (B, T, V)

#         # ── pick log-probability of the CORRECT token per position ──────
#         # probs[b, t, targets[b,t]] is the predicted probability for the
#         # ground-truth token at each (batch, time) position.
#         # Using advanced indexing: batch_idx and time_idx broadcast to
#         # cover every (b,t) pair simultaneously.
#         batch_idx = np.arange(B)[:, None]   # (B, 1)
#         time_idx  = np.arange(T)[None, :]   # (1, T)
#         correct_log_probs = np.log(probs[batch_idx, time_idx, targets] + 1e-12)  # (B, T)

#         # ── scalar loss ─────────────────────────────────────────────────
#         loss_val = -np.mean(correct_log_probs)          # scalar

#         output = tensor(np.array(loss_val), (logits_tensor,))

#         # ── fused backward ───────────────────────────────────────────────
#         # Derived above: d_loss/d_logits[b,t,k] = (probs[b,t,k] - one_hot[b,t,k]) / N
#         # We never materialise the full (B,T,V) one-hot matrix.
#         # Instead we build a copy of probs, then subtract 1.0 at exactly
#         # the ground-truth positions using the same batch_idx/time_idx trick.
#         N = B * T  # the denominator from the mean()

#         def backward_pass():
#             grad = probs.copy()                            # (B, T, V)  — p_i term
#             grad[batch_idx, time_idx, targets] -= 1.0     # subtract y_i at correct positions
#             grad /= N                                      # scale for mean

#             # Chain-rule: multiply by whatever gradient is flowing into
#             # this loss node from above. In practice output.grad == 1.0
#             # because loss is always the root of the graph, but respecting
#             # the chain rule here makes CrossEntropyLoss composable in any
#             # graph, not just as the final node.
#             logits_tensor.grad += grad * output.grad

#         output.backward_pass = backward_pass
#         return output









import numpy as np
from nablax.core.tensor import tensor


class update_params:
    """
    Adam optimizer. Same call signature as before: instance(lr, parameters).
    State (m, v, t) is stored per parameter using id(param) as key.
    """
    def __init__(self, beta1=0.9, beta2=0.999, eps=1e-8):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps
        self._m  = {}   # first moment
        self._v  = {}   # second moment
        self._t  = {}   # step count per param

    def __call__(self, lr, parameters):
        for p in parameters:
            pid = id(p)
            if pid not in self._m:
                self._m[pid] = np.zeros_like(p.data)
                self._v[pid] = np.zeros_like(p.data)
                self._t[pid] = 0

            self._t[pid] += 1
            t = self._t[pid]

            self._m[pid] = self.beta1 * self._m[pid] + (1 - self.beta1) * p.grad
            self._v[pid] = self.beta2 * self._v[pid] + (1 - self.beta2) * p.grad**2

            m_hat = self._m[pid] / (1 - self.beta1**t)
            v_hat = self._v[pid] / (1 - self.beta2**t)

            p.data -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


class loss_function:
    def __init__(self):
        pass

    def __call__(self, y_batch, predictions):
        error = y_batch - predictions
        squarred_error = error**2
        mse = squarred_error.sum() / y_batch.data.size
        return mse


class optimize:
    def __init__(self, X_train, y_train, X_test, y_test, epochs, batch_size, model, lr):
        self.X_train    = X_train
        self.y_train    = y_train
        self.X_test     = X_test
        self.y_test     = y_test
        self.epochs     = epochs
        self.batch_size = batch_size
        self.model      = model
        self.lr         = lr
        self.loss_obj         = loss_function()
        self.update_params_obj = update_params()

    def __call__(self):
        for _ in range(self.epochs):
            indices = np.arange(len(self.X_train))
            rng = np.random.default_rng()
            rng.shuffle(indices)
            self.X_train = self.X_train[indices]
            self.y_train = self.y_train[indices]

            for i in range(0, len(indices), self.batch_size):
                X_batch = tensor(self.X_train[i: i + self.batch_size])
                y_batch = tensor(self.y_train[i: i + self.batch_size].reshape(-1, 1))

                predictions = self.model(X_batch)
                loss = self.loss_obj(y_batch, predictions)
                loss.backward()
                self.update_params_obj(self.lr, self.model.get_params())
                self.model.set_grad_zero()

        return self.model(self.X_test)


class CrossEntropyLoss:
    def __call__(self, logits_tensor, targets):
        logits = logits_tensor.data
        B, T, V = logits.shape

        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_s   = np.exp(shifted)
        probs   = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

        batch_idx = np.arange(B)[:, None]
        time_idx  = np.arange(T)[None, :]
        correct_log_probs = np.log(probs[batch_idx, time_idx, targets] + 1e-12)
        loss_val = -np.mean(correct_log_probs)

        output = tensor(np.array(loss_val), (logits_tensor,))
        N = B * T

        def backward_pass():
            grad = probs.copy()
            grad[batch_idx, time_idx, targets] -= 1.0
            grad /= N
            logits_tensor.grad += grad * output.grad

        output.backward_pass = backward_pass
        return output