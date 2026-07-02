import numpy as np
from nablax.core.tensor import tensor
from nablax.nn.layers import linear, Layer_Normalization

# for multi-head attention:

class masked_attention:
    
    def __init__(self, D_in, D_out):
        self.D_out = D_out

        self.W_q = tensor(np.random.rand(D_in, D_out))
        self.W_k = tensor(np.random.rand(D_in, D_out))
        self.W_v = tensor(np.random.rand(D_in, D_out))

    def __call__(self, x):
        Q = x @ self.W_q 
        K = x @ self.W_k 
        V = x @ self.W_v 

        K_T = K.transpose(0, 2, 1) if len(K.shape) == 3 else K.transpose(1, 0)

        raw_scores = (Q @ K_T)/np.sqrt(self.D_out)
        L = raw_scores.shape[-1]
        mask = tensor(np.tril( np.ones((L,L)) ))
        mask_corrected = np.where(mask.data == 0, -1e9, 0.0)
        raw_scores += mask_corrected
        attention_weights = raw_scores.softmax()

        output = attention_weights @ V

        return output
    
    def params(self):
        return [self.W_q, self.W_k, self.W_v]
    
    def set_grad_zero(self):
        self.W_q.grad = np.zeros(self.W_q.data.shape, dtype=np.float64)
        self.W_k.grad = np.zeros(self.W_k.data.shape, dtype=np.float64)
        self.W_v.grad = np.zeros(self.W_v.data.shape, dtype=np.float64)

class masked_multi_head_attention:
    def __init__(self, D_in, no_of_heads):
        self.D_in=D_in
        self.no_of_heads=no_of_heads

        self.W_q_combined=tensor(np.random.randn(D_in, D_in))
        self.W_k_combined=tensor(np.random.randn(D_in, D_in))
        self.W_v_combined=tensor(np.random.randn(D_in, D_in))

        self.W_o_combined=tensor(np.random.randn(D_in, D_in))

    def __call__(self, x):
        D_k=self.D_in//self.no_of_heads

        Q_combined=x @ self.W_q_combined
        K_combined=x @ self.W_k_combined
        V_combined=x @ self.W_v_combined

        Q=Q_combined.reshape(-1, x.shape[-2], self.no_of_heads, D_k).transpose(0, 2, 1, 3)
        K=K_combined.reshape(-1, x.shape[-2], self.no_of_heads, D_k).transpose(0, 2, 1, 3)
        V=V_combined.reshape(-1, x.shape[-2], self.no_of_heads, D_k).transpose(0, 2, 1, 3)

        raw_scores = ((Q @ K.transpose(0 ,1, 3, 2))/np.sqrt(D_k))
        L = raw_scores.shape[-1]
        mask = tensor(np.tril( np.ones((L,L)) ))
        mask_corrected = np.where(mask == 0, -1e9, 0.0)
        raw_scores += mask_corrected
        attention_weights = raw_scores.softmax()

        context = attention_weights @ V

        pre_output = context.transpose(0, 2, 1, 3)
        combined_context = pre_output.reshape(-1, x.shape[-2], self.D_in)

        output = combined_context @ self.W_o_combined

        return output

    def params(self):
        return [self.W_q_combined, self.W_k_combined, self.W_v_combined, self.W_o_combined]
        

    def set_grad_zero(self):
        self.W_q_combined.grad=np.zeros(self.W_q_combined.data.shape, dtype=np.float64)
        self.W_k_combined.grad=np.zeros(self.W_k_combined.data.shape, dtype=np.float64)
        self.W_v_combined.grad=np.zeros(self.W_v_combined.data.shape, dtype=np.float64)
    
        self.W_o_combined.grad=np.zeros(self.W_o_combined.data.shape, dtype=np.float64)

class positional_encoding:
    def __init__(self, no_of_words, d_model):
        self.pos_encode = np.zeros((no_of_words, d_model))

        for pos in range(no_of_words):
            for i in range(0, d_model, 2):
                self.pos_encode[pos][i] = np.sin(pos/(pow(10000, 2*i/d_model)))
                if i+1<d_model:
                    self.pos_encode[pos][i+1] = np.cos(pos/(pow(10000, 2*i/d_model)))

        
    def __call__(self, x):
        return x + self.pos_encode

class multi_head_attention:
    def __init__(self, D_in, no_of_heads):
        self.D_in=D_in
        self.no_of_heads=no_of_heads

        self.W_q_combined=tensor(np.random.randn(D_in, D_in))
        self.W_k_combined=tensor(np.random.randn(D_in, D_in))
        self.W_v_combined=tensor(np.random.randn(D_in, D_in))

        self.W_o_combined=tensor(np.random.randn(D_in, D_in))

    def __call__(self, x):
        D_k=self.D_in//self.no_of_heads

        Q_combined=x @ self.W_q_combined
        K_combined=x @ self.W_k_combined
        V_combined=x @ self.W_v_combined

        Q=Q_combined.reshape(-1, x.shape[-2], self.no_of_heads, D_k).transpose(0, 2, 1, 3)
        K=K_combined.reshape(-1, x.shape[-2], self.no_of_heads, D_k).transpose(0, 2, 1, 3)
        V=V_combined.reshape(-1, x.shape[-2], self.no_of_heads, D_k).transpose(0, 2, 1, 3)

        raw_scores = ((Q @ K.transpose(0 ,1, 3, 2))/np.sqrt(D_k))
        attention_weights = raw_scores.softmax()

        context = attention_weights @ V

        pre_output = context.transpose(0, 2, 1, 3)
        combined_context = pre_output.reshape(-1, x.shape[-2], self.D_in)

        output = combined_context @ self.W_o_combined

        return output

    def params(self):
        return [self.W_q_combined, self.W_k_combined, self.W_v_combined, self.W_o_combined]
        

    def set_grad_zero(self):
        self.W_q_combined.grad=np.zeros(self.W_q_combined.data.shape, dtype=np.float64)
        self.W_k_combined.grad=np.zeros(self.W_k_combined.data.shape, dtype=np.float64)
        self.W_v_combined.grad=np.zeros(self.W_v_combined.data.shape, dtype=np.float64)
    
        self.W_o_combined.grad=np.zeros(self.W_o_combined.data.shape, dtype=np.float64)

class single_head_attention:
    def __init__(self, D_in, D_out):
        self.D_out=D_out

        self.W_q=tensor(np.random.randn(D_in, D_out))
        self.W_k=tensor(np.random.randn(D_in, D_out))
        self.W_v=tensor(np.random.randn(D_in, D_out))

    def __call__(self, x):
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        scaling_factor = np.sqrt(self.D_out)
        raw_scores = (Q @ K.T)/scaling_factor

        attention_weights = raw_scores.softmax()

        output = attention_weights @ V

        return output

    def params(self):
        return [self.W_q, self.W_k, self.W_v]

    def set_grad_zero(self):
        self.W_q.grad=np.zeros(self.W_q.data.shape, dtype=np.float64)
        self.W_k.grad=np.zeros(self.W_k.data.shape, dtype=np.float64)
        self.W_v.grad=np.zeros(self.W_v.data.shape, dtype=np.float64)

class cross_attention:
    def __init__(self, D_model, no_of_heads):
        self.no_of_heads = no_of_heads
        self.D_model = D_model
        self.W_q_combined = tensor(np.random.rand(D_model, D_model))
        self.W_k_combined = tensor(np.random.rand(D_model, D_model))
        self.W_v_combined = tensor(np.random.rand(D_model, D_model))

        self.W_o_combined = tensor(np.random.rand(D_model, D_model))
        pass

    def __call__(self, x_encoder, x_decoder):
        D_k = self.D_model // self.no_of_heads
        L_dec = x_decoder.shape[-2]
        L_enc = x_encoder.shape[-2]

        Q_combined = x_decoder @ self.W_q_combined
        K_combined = x_encoder @ self.W_k_combined
        V_combined = x_encoder @ self.W_v_combined   # shape = (batch size, no of words, initial_embedding size)

        Q = Q_combined.reshape(-1, L_dec, self.no_of_heads, D_k)
        K = K_combined.reshape(-1, L_enc, self.no_of_heads, D_k)
        V = V_combined.reshape(-1, L_enc, self.no_of_heads, D_k)
        # shape = (batch size, no of words, no of heads, initial_embedding size / no of heads)

        Q = Q.transpose(0, 2, 1, 3)
        K = K.transpose(0, 2, 1, 3)
        V = V.transpose(0, 2, 1, 3)     # shape = (batch size, no of heads, no of words, initial_embedding size / no of heads)

        raw_scores = (Q @ K.transpose(0, 1, 3, 2))/np.sqrt(D_k)

        attention_weights = raw_scores.softmax()
        context = attention_weights @ V

        context = context.transpose(0, 2, 1, 3)
        concat_context = context.reshape(-1, L_dec, self.D_model)

        output = concat_context @ self.W_o_combined

        return output
    

    def params(self):
        return [self.W_q_combined, self.W_k_combined, self.W_v_combined, self.W_o_combined]
    
    def set_grad_zero(self):
        self.W_q_combined.grad = np.zeros(self.W_q_combined.data.shape, dtype=np.float64)
        self.W_k_combined.grad = np.zeros(self.W_k_combined.data.shape, dtype=np.float64)
        self.W_v_combined.grad = np.zeros(self.W_v_combined.data.shape, dtype=np.float64)
        self.W_o_combined.grad = np.zeros(self.W_o_combined.data.shape, dtype=np.float64)

class encoder:
    def __init__(self, D_in, D_ff, no_of_heads):
        self.MHA = multi_head_attention(D_in, no_of_heads)
        self.ff_1 = linear(D_in, D_ff)
        self.ff_2 = linear(D_ff, D_in)
        self.norm_1 = Layer_Normalization(D_in)
        self.norm_2 = Layer_Normalization(D_in)

    def __call__(self, x):
        attention_output = self.MHA(x)
        x_residual_1 = x + attention_output
        x_norm_1 = self.norm_1(x_residual_1)

        ff_hidden = self.ff_1(x_norm_1)
        ff_activated = ff_hidden.tanh()
        ff_output = self.ff_2(ff_activated)
        x_residual_2 = x_norm_1 + ff_output
        x_norm_2 = self.norm_2(x_residual_2)

        return x_norm_2
    
    def params(self):
        parameters = []

        parameters.append(self.MHA.params())
        parameters.append(self.norm_1.params())
        parameters.append(self.ff_1.params())
        parameters.append(self.ff_2.params())
        parameters.append(self.norm_2.params())

        return parameters
    
    def set_grad_zero(self):
        self.MHA.set_grad_zero()
        self.norm_1.set_grad_zero()
        self.ff_1.set_grad_zero()
        self.ff_2.set_grad_zero()
        self.norm_2.set_grad_zero()

class decoder:
    def __init__(self, D_in, D_ff, no_of_heads):
        self.masked_MHA = masked_multi_head_attention(D_in, no_of_heads)
        self.norm_1 = Layer_Normalization(D_in)
        self.cross_attention = cross_attention(D_in, no_of_heads)
        self.norm_2 = Layer_Normalization(D_in)
        self.ff_1 = linear(D_in, D_ff)
        self.ff_2 = linear(D_ff, D_in)
        self.norm_3 = Layer_Normalization(D_in)

    def __call__(self, x, encoder_output):
        MHA_output = self.masked_MHA(x)
        x_residual_1 = x + MHA_output
        x_norm_1 = self.norm_1(x_residual_1)
        
        CA_output = self.cross_attention(x_encoder=encoder_output, x_decoder=x_norm_1)
        x_residual_2 = x_norm_1 + CA_output
        x_norm_2 = self.norm_2(x_residual_2)

        ff_hidden = self.ff_1(x_norm_2)
        ff_activated = ff_hidden.tanh()
        ff_output = self.ff_2(ff_activated)
        x_residual_3 = x_norm_2 + ff_output
        x_norm_3 = self.norm_3(x_residual_3)

        return x_norm_3
    
    def params(self):
        parameters=[]
        parameters.append(self.masked_MHA.params())
        parameters.append(self.norm_1.params())
        parameters.append(self.cross_attention.params())
        parameters.append(self.norm_2.params())
        parameters.append(self.ff_1.params())
        parameters.append(self.ff_2.params())
        parameters.append(self.norm_3.params())
        
        return parameters

    def set_grad_zero(self):
        self.masked_MHA.set_grad_zero()
        self.norm_1.set_grad_zero()
        self.cross_attention.set_grad_zero()
        self.norm_2.set_grad_zero()
        self.ff_1.set_grad_zero()
        self.ff_2.set_grad_zero()
        self.norm_3.set_grad_zero()

class transformer:
    def __init__(self, D_in, D_ff, no_of_heads, Nx, vocab_size):
        self.encoder_stack = [encoder(D_in, D_ff, no_of_heads) for _ in range(Nx)]
        self.decoder_stack = [decoder(D_in, D_ff, no_of_heads) for _ in range(Nx)]
        self.output_layer = linear(D_in, vocab_size)

    def __call__(self, source_vec, target_vec):
        enc_output = source_vec
        for current_encoder in self.encoder_stack:
            enc_output = current_encoder(enc_output)
        
        dec_output = target_vec
        for current_decoder in self.decoder_stack:
            dec_output = current_decoder(dec_output, enc_output)
        
        logits = self.output_layer(dec_output)
        
        return logits
    
    def params(self):
        parameters=[]

        for current_encoder in self.encoder_stack:
            parameters.append(current_encoder.params())

        for current_decoder in self.decoder_stack:
            parameters.append(current_decoder.params())
        
        parameters.append(self.output_layer.params())

        return parameters
    
    def set_grad_zero(self):
        for current_encoder in self.encoder_stack:
            current_encoder.set_grad_zero()

        for current_decoder in self.decoder_stack:
            current_decoder.set_grad_zero()
        
        self.output_layer.set_grad_zero()

 
 