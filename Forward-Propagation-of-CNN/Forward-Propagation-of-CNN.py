import numpy as np

#Helper Functions
#a. zero padding
def zero_pad(X, pad):
    #X_shape = (m, n_H, n_W, n_C)
    X_pad = np.pad(X, ((0,0), (pad, pad), (pad, pad), (0, 0)))
    #X_pad_shape = (m, n_H + 2*pad, n_W + 2*pad, n_C)
    return X_pad

#b. a single step of convolution
def conv_single_step(a_slice_prev, W, b):
    #a_slice_shape = (f, f, n_C_prev)
    #W_shape = (f, f, n_C_prev)
    #b_shape = (1, 1, 1)

    s = a_slice_prev * W
    Z = np.sum(s) + float(b)
    return Z

#Complete Forward Propagation Step for a Single Layer
def conv_forward(A_prev, W, b, hyperparameters):
    (m, n_H_prev, n_W_prev, n_C_prev) = A_prev.shape
    (f, f, n_C_prev, n_C) = W.shape
    stride = hyperparameters["stride"]
    pad = hyperparameters["pad"]

    #determine the dimensions of the output
    n_H = int((n_H_prev + 2*pad - f) / stride) + 1
    n_W = int((n_W_prev + 2*pad - f) / stride) + 1
    Z = np.zeros((m, n_H, n_W, n_C))
    
    #pad the previous layer
    A_prev_pad = zero_pad(A_prev, pad)

    #start the convolution
    for i in range(m):
        a_prev_pad = A_prev_pad[i] # a single image
        for h in range(n_H):
            vert_start = h * stride
            vert_end = vert_start + f
            for w in range(n_W):
                horiz_start = w * stride
                horiz_end = horiz_start + f
                for c in range(n_C):
                    a_slice_prev = a_prev_pad[vert_start: vert_end, horiz_start: horiz_end, :]
                    weights = W[:, :, :, c]
                    biases = b[:, :, :, c]
                    Z[i, h, w, c] = conv_single_step(a_slice_prev, W, b)
    
    cache = (A_prev, W, b, hyperparameters)
    return Z, cache