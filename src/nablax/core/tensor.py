import numpy as np

class tensor:
    def __init__(self, data, parents=() ):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros(shape=(self.data.shape))
        self.parents = parents
        self.backward_pass = lambda:None

    def __repr__(self):
        return f"{self.data}"

    def __add__(self, other):
        if not isinstance(other, tensor):
            other=tensor(other)

        output=tensor(self.data+other.data, (self,other))

        def backward_pass():
            self.grad += self._match_shape(output.grad, self.grad.shape)
            other.grad += self._match_shape(output.grad, other.grad.shape)

        output.backward_pass = backward_pass
        return output
    
    def __matmul__(self, other):
        if not isinstance(other, tensor):
            other=tensor(other)

        output=tensor((self.data) @ (other.data), (self, other))

        def backward_pass():
            axes = list(range(other.data.ndim))
            axes[-1], axes[-2] = axes[-2], axes[-1]
            self.grad += self._match_shape(output.grad @ other.data.transpose(axes) , self.grad.shape)

            axes = list(range(self.data.ndim))
            axes[-1], axes[-2] = axes[-2], axes[-1]
            other.grad += self._match_shape(self.data.transpose(axes) @ output.grad, other.grad.shape)

        output.backward_pass=backward_pass

        return output
    

    def __mul__(self, other):
        if not isinstance(other, tensor):
            other=tensor(other)

        output=tensor(self.data * other.data, (self, other))

        def backward_pass():
            self.grad += self._match_shape(other.data * output.grad, self.grad.shape)
            other.grad += self._match_shape(self.data * output.grad, other.grad.shape)

        output.backward_pass=backward_pass

        return output
    
    def __pow__(self,other):
        if not isinstance(other, (int, float)):
            raise TypeError("Do not give any other power except int or float.")

        output=tensor(pow(self.data, other), (self,))

        def backward_pass():
            # Power rule derivative: n * x^(n-1)
            self.grad += (other)*pow(self.data, other-1) * output.grad

        output.backward_pass=backward_pass

        return output
    
    def __sub__(self, other):
        return self + (-other)
    
    def __rsub__(self, other):
        if not isinstance(other, tensor):
            other = tensor(other)
        return other-self
    
    def __neg__(self):
        return -1*self
    
    def __rmul__(self, other):
        return self*other
    
    def __radd__(self, other):
        return self+other
    
    def __truediv__(self, other):
        return self*(other**-1)

    def tanh(self):
        t=np.tanh(self.data)
        output = tensor(t, (self,))

        def backward_pass():
            self.grad += self._match_shape((1-t**2)*output.grad, self.grad.shape)
            # self.grad += (1-t**2)*output.grad

        output.backward_pass=backward_pass

        return output
    
    # def softmax(self):
    #     output_value = np.exp(self.data)/(np.sum(np.exp(self.data)))
    #     output = tensor(output_value, (self,))

    #     def backward_pass():
    #         self.grad += (output_value*(1-output_value)) * output.grad

    #     output.backward_pass=backward_pass

    #     return output
    def softmax(self):
    # WHY THIS REPLACES THE ORIGINAL: the original called
    # np.sum(np.exp(self.data)) with NO axis argument, which collapses
    # the ENTIRE array (all batches, all heads, all rows) into one
    # scalar denominator. For attention score tensors shaped
    # (batch, heads, L, L), every row in every head in every batch
    # element would be divided by the same single number -- the rows
    # would not individually sum to 1, which means it would not
    # actually BE a probability distribution per query position. This
    # is silent: no crash, no exception, just wrong attention weights
    # that still happen to be in [0, 1] range, so it "looks plausible"
    # without being correct. Reducing over axis=-1 (the last axis) is
    # what makes each row its own independent distribution, which is
    # the actual definition of attention weights.
    #
    # We also subtract the row-wise max before exponentiating. This is
    # NOT a cosmetic change -- exp(800) overflows float64 to inf, and
    # inf/inf = nan, which would silently poison the entire backward
    # pass with NaN gradients that are very hard to trace back to their
    # origin. Subtracting the max is mathematically a no-op
    # (softmax(x) == softmax(x - c) for any constant c, since the c
    # cancels between numerator and denominator) but is required for
    # numerical stability with real logit magnitudes during training.
        shifted = self.data - np.max(self.data, axis=-1, keepdims=True)
        exp_shifted = np.exp(shifted)
        output_value = exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)

        output = tensor(output_value, (self,))

        def backward_pass():
        # WHY THIS IS DIFFERENT FROM THE ORIGINAL `p*(1-p)`:
        # softmax's true Jacobian is NOT diagonal. For row vector
        # p = softmax(x), the full Jacobian is:
        #     J[i,j] = p_i * (delta_ij - p_j)
        # i.e. EVERY output depends on EVERY input in that row, not
        # just p_i on x_i. The original `p*(1-p)` formula is only the
        # diagonal terms (i==j) of this Jacobian; it silently drops all
        # the i!=j cross terms.
        #
        # That diagonal-only shortcut happens to give the CORRECT total
        # gradient in exactly one situation: when softmax's output
        # feeds into nothing but a final sum() over the whole tensor
        # (because summing a full Jacobian-vector product collapses the
        # off-diagonal terms to exactly cancel -- this is a special-case
        # coincidence, not a general property of softmax).
        # The moment softmax output is used for anything else --
        # multiplied by V in attention, as it always is -- the
        # off-diagonal terms do NOT cancel, and `p*(1-p)` silently
        # returns a gradient that is mathematically wrong, not just
        # imprecise. No exception is raised; training would proceed
        # using incorrect numbers.
        #
        # The correct batched Jacobian-vector product, computed without
        # ever materializing the full L x L Jacobian (which would be
        # wasteful for long sequences), is the standard identity:
        #     grad_in = p * (grad_out - sum(grad_out * p, axis=-1, keepdims=True))
        # Derivation: grad_in_i = sum_j grad_out_j * J[j,i]
        #                       = sum_j grad_out_j * p_j * (delta_ji - p_i)
        #                       = p_i * grad_out_i - p_i * sum_j(grad_out_j * p_j)
        #                       = p_i * (grad_out_i - sum_j(grad_out_j * p_j))
            dot = np.sum(output.grad * output_value, axis=-1, keepdims=True)
            self.grad += output_value * (output.grad - dot)

        output.backward_pass = backward_pass

        return output
    
    @property
    def shape(self):
        # WHY this exists: masked_multi_head_attention, cross_attention, and
        # decoder all read x.shape[-2] / x.shape[-1] to compute D_k and to
        # build the causal mask. Without this property every one of those
        # classes raises AttributeError on the first call. This was the
        # single largest reason the original file could not execute.
        return self.data.shape
    
    def __getitem__(self, idx):
        # Dimensionality contract:
        #   Forward:  self.data[idx]  ->  whatever shape NumPy indexing gives
        #   Backward: scatter output.grad back into a zero array shaped like
        #             self.data, at the SAME idx, accumulating (+=, not =)
        #             in case the same index is read more than once (e.g.
        #             the same vocabulary row appearing twice in one batch).
        # WHY np.add.at instead of self.grad[idx] += output.grad: plain
        # `+=` on a NumPy fancy-indexed view does NOT accumulate duplicate
        # indices correctly (it's a known NumPy gotcha -- repeated indices
        # in fancy indexing just overwrite, the last write wins). np.add.at
        # is the unbuffered scatter-add that handles repeated indices
        # correctly, which matters the moment a token id repeats in a batch
        # during embedding lookup in Phase 2.
        output_data = self.data[idx]
        output = tensor(output_data, (self,))

        def backward_pass():
            np.add.at(self.grad, idx, output.grad)

        output.backward_pass = backward_pass
        return output
    
    def exp(self):
        # WHY this is new: cross-entropy's numerically-stable softmax needs
        # exp() as an explicit, independently-differentiable graph node
        # (see softmax_stable below). Forward is just np.exp. Backward uses
        # the fact that d/dx[e^x] = e^x, i.e. the derivative IS the output
        # itself, so we reuse the forward result instead of recomputing it.
        e = np.exp(self.data)
        output = tensor(e, (self,))

        def backward_pass():
            self.grad += self._match_shape(e * output.grad, self.grad.shape)

        output.backward_pass = backward_pass
        return output

    def log(self):
        # WHY this is new: Categorical Cross-Entropy is literally defined as
        # -sum(y_true * log(y_pred)). Without a log() tensor op, cross
        # entropy cannot be expressed as a graph node at all, which is why
        # it could not have been added to the original engine without this.
        # d/dx[ln(x)] = 1/x.
        eps = 1e-12  # prevents log(0) = -inf when a predicted probability underflows to exactly 0.0
        out_val = np.log(self.data + eps)
        output = tensor(out_val, (self,))

        def backward_pass():
            self.grad += self._match_shape((1.0 / (self.data + eps)) * output.grad, self.grad.shape)

        output.backward_pass = backward_pass
        return output

    def sum(self):
        output = tensor(np.sum(self.data), (self,))

        def backward_pass():
            self.grad += np.ones(self.data.shape, dtype=np.float64) * (output.grad)
            
        output.backward_pass=backward_pass

        return output
    
    def mean(self, axis, keepdims):
        output = tensor(np.mean(self.data, axis=axis, keepdims=keepdims, dtype=np.float64), (self,))

        # calculating N for backward pass:
        N=1
        if axis is None:
            N=self.data.size
        elif isinstance(axis, int):
            N=self.data.shape[axis]
        else:
            for a in axis:
                N*=(self.data.shape[a])

        def backward_pass():
            grad_scaled = (1/N)*output.grad

            if keepdims==False and axis is not None:
                if isinstance(axis, int):
                    target_axis = [axis]
                else:
                    target_axis = [a if a>=0 else (self.data.ndim + a) for a in axis]
                
                target_axis = sorted(target_axis)

                grad_scaled = np.expand_dims(grad_scaled, target_axis)
            
            self.grad += np.broadcast_to(grad_scaled, self.data.shape)

        output.backward_pass=backward_pass

        return output
        
    def std(self, axis, keepdims):
        eps = 1e-5

        data_mean = np.mean(self.data, axis=axis, keepdims=True)
        data_var = np.var(self.data, axis=axis, keepdims=keepdims)
        data_std = np.sqrt(data_var + eps)

        output = tensor(data_std, (self,))

        N=1
        if axis is None:
            N = self.data.size
        elif isinstance(axis, int):
            N = self.data.shape[axis]
        else:
            for a in axis:
                N *= self.data.shape[a]


        def backward_pass():
            data_std_copy = data_std
            output_grad = output.grad
            if keepdims==False and axis is not None:
                if isinstance(axis, int):
                    target_axis = [axis]
                else:
                    target_axis = [a if a>=0 else (self.data.ndim + a) for a in axis]
                
                target_axis = sorted(target_axis)

                data_std_copy = np.expand_dims(data_std_copy, target_axis)
                output_grad = np.expand_dims(output_grad, target_axis)

            data_std_copy = np.broadcast_to(data_std_copy, self.data.shape)

            self.grad += ((self.data-data_mean)/(N * data_std_copy) * output_grad)

        output.backward_pass = backward_pass

        return output


    def reshape(self, *shape):
        if isinstance(shape, int):
            shape=tuple(shape)
        output = tensor(self.data.reshape(shape), (self,))

        def backward_pass():
            self.grad += output.grad.reshape(self.data.shape)

        output.backward_pass = backward_pass
        
        return output
    
    def transpose(self, *axes):
        if axes is None:
            axes = tuple(range(self.data.ndim))[::-1]
        
        output = tensor(self.data.transpose(axes))

        def backward_pass():
            original_axes = np.argsort(axes)
            self.grad += output.grad.transpose(original_axes)

        output.backward_pass = backward_pass

        return output
    
    
    def _match_shape(self, grad, target_shape):
        if(grad.shape==target_shape):
            return grad
        
        num_added_dims = len(grad.shape) - len(target_shape)
        if(num_added_dims>0):
            grad = np.sum(grad, tuple(range(num_added_dims)))
        
        for i, dim in enumerate(target_shape):
            if(dim==1):
                grad = np.sum(grad, axis=i, keepdims=True)
        
        return grad
    

    def backward(self):
        toposorted=[]

        visited=set()
        def topo_sort(v):
            if v not in visited:
                visited.add(v)

                for parent in v.parents:
                    topo_sort(parent)

                toposorted.append(v)


        topo_sort(self)
        self.grad=np.ones(self.data.shape, dtype=np.float64)
        # self.grad=np.ones_like(self.data)
        for nodes in reversed(toposorted):
            nodes.backward_pass()

