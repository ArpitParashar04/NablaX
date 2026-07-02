import numpy as np
from nablax.core.tensor import tensor

class linear:
    def __init__(self, D_in, D_out):
        scale = np.sqrt(2.0 / D_in)
        self.W=tensor(np.random.randn(D_in, D_out)*scale)
        self.b=tensor(np.zeros((1, D_out), dtype=np.float64))  # earlier i used random.rand, that initialized the bias to some random values. 
        # in case the values were too high or low the tanh was at -1 or 1. i.e. the results get pushed too far.
        #  so to have no bias at all start with 0, this will stabilize the results.
        # earlier accuracy was in between 64 and 71 but sometimes it give below 50 or 50.
        # after starting with bias=0, accuracy was between 62 and 64: stabilized


    def __call__(self, x):
        if not isinstance(x, tensor):
            x=tensor(x)

        return x @ self.W + self.b
    
    def params(self):
        return [self.W, self.b]
    
    def set_grad_zero(self):
        for params in self.params():
            params.grad=np.zeros((params.data.shape), dtype=np.float64)

class RNN:
    def __init__(self, timesteps, D_in, D_out):
        self.timesteps=timesteps
        
        self.W_i=tensor(np.random.randn(D_in, D_in))
        self.W_h=tensor(np.random.randn(D_in, D_in))
        self.W_o=tensor(np.random.randn(D_in, D_out))

        self.b_h=tensor(np.random.randn(1, D_in))
        self.b_o=tensor(np.random.randn(1, D_out))


# is it like this: multiply with selector, then you get the output. then when we do the backpropogation, we only update the elements which we took from x using selector, other grrads will be zero?
# i am not getting this: the output.grad is of smaller shape. the x is huge
    def __call__(self, x):
        O_prev = tensor(np.zeros(x.shape))
        O_curr = tensor(np.zeros(x.shape))

        for i in range(self.timesteps):
            # WHAT: Create a 2D row vector filled with zeros, with a single 1.0 at index 'i'.
            # WHY: This acts as a "one-hot selector matrix" to isolate the i-th timestep row.
            selector=np.zeros((1,self.timesteps), dtype=np.float64)
            selector[0][i]=1
            
            # WHAT: Wrap the mask in our custom tensor class.
            # WHY: Keeping this a tensor ensures the next operation uses our framework's custom operations.
            selector=tensor(selector)
            
            # WHAT: Perform matrix multiplication between the selector and the full input x.
            # WHY (Forward Pass): In linear algebra, multiplying a one-hot vector [0, 1, 0...] by a matrix 
            # extracts that specific row. This avoids python slicing (x.data[i]), which would drop into 
            # raw NumPy and crash the framework.
            # WHY (Backward Pass): Because selector and x are both Tensors, the autograd graph tracks this '@'. 
            # When backpropagating, the rule 'x.grad = selector.T @ x_i.grad' triggers. The transposed 
            # selector (shape timesteps x 1) multiplies by the small incoming gradient (shape 1 x D_in), 
            # naturally expanding the gradient matrix back to match the original huge shape of x. 
            # It routes 100% of the gradient directly to row 'i', leaving all other rows as 0 for this step.
            x_i = selector @ x

            Z_curr = x_i @ self.W_i + O_prev @ self.W_h + self.b_h
            O_curr = Z_curr.tanh()
            O_prev = O_curr

        output = self.O_curr @ self.W_o + self.b_o
        
        return output.tanh()
    
    def params(self):
        parameters=[self.W_i, self.W_h, self.W_o, self.b_h, self.b_o]

        return parameters
    
    def set_grad_zero(self):
        for params in self.params():
            params.grad=np.zeros(params.data.shape, dtype=np.float64)

class sequential:
    def __init__(self, layers):
        self.layers=layers

    def __call__(self, x):
        if(x.data.ndim==1):
            x=x.reshape(1,-1)
        
        if not isinstance(x, tensor):
            x=tensor(x)
        
        for layer in self.layers:
            x=layer(x)
        
        return x
    
    def get_params(self):
        parameters=[]
        for layer in self.layers:
            for p in layer.params():
                parameters.append(p)
                
        return parameters
    
    def set_grad_zero(self):
        for layer in self.layers:
            layer.set_grad_zero()

class tanh:
    def __init__(self):
        pass

    def __call__(self, x):
        if not isinstance(x, tensor):
            x=tensor(x)
        
        return x.tanh()
    
    def params(self):
        return []
    
    def set_grad_zero(self):
        pass

class Layer_Normalization:

    def __init__(self, D_out):
        self.gamma = tensor(np.ones((D_out), dtype=np.float64))
        self.beta = tensor(np.zeros((D_out), dtype=np.float64))

    def __call__(self, x):
        mean_layer = x.mean(axis=-1, keepdims=True)
        std_layer = x.std(axis=-1, keepdims=True)

        normalized_x = (x-mean_layer)/std_layer
        output = normalized_x * self.gamma + self.beta

        return output
    
    def params(self):
        return [self.gamma, self.beta]
        
    def set_grad_zero(self):
        self.gamma.grad = np.zeros(self.gamma.data.shape, dtype=np.float64)
        self.beta.grad = np.zeros(self.beta.data.shape, dtype=np.float64)


