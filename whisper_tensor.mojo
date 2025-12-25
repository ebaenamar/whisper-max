from memory import memcpy, memset_zero
from memory.legacy_unsafe_pointer import LegacyUnsafePointer
from math import sqrt, tanh, exp
from algorithm import parallelize
from linalg.matmul import matmul as max_matmul
from buffer import NDBuffer, DimList

# Whisper-Tiny static dimensions
alias D_MODEL: Int = 384
alias N_HEADS: Int = 6
alias HEAD_DIM: Int = 64
alias D_FFN: Int = 1536  # D_MODEL * 4
alias MAX_SEQ: Int = 1500
alias VOCAB_SIZE: Int = 51865


struct Tensor(Copyable, Movable, ImplicitlyCopyable):
    var data: LegacyUnsafePointer[Float32]
    var rows: Int
    var cols: Int
    var size: Int

    fn __init__(out self, rows: Int, cols: Int):
        self.rows = rows
        self.cols = cols
        self.size = rows * cols
        self.data = LegacyUnsafePointer[Float32].alloc(self.size)
        memset_zero(self.data, self.size)

    fn __copyinit__(out self, existing: Self):
        self.rows = existing.rows
        self.cols = existing.cols
        self.size = existing.size
        self.data = LegacyUnsafePointer[Float32].alloc(self.size)
        memcpy(self.data, existing.data, self.size)

    fn __moveinit__(out self, deinit existing: Self):
        self.rows = existing.rows
        self.cols = existing.cols
        self.size = existing.size
        self.data = existing.data
        _ = existing.data.address  # Just access it to mark as used
        existing.data = LegacyUnsafePointer[Float32]()
        _ = existing.data

    fn __del__(owned self):
        if self.data:
            self.data.free()

    fn load(self, idx: Int) -> Float32:
        return self.data[idx]

    fn store(mut self, idx: Int, val: Float32):
        self.data[idx] = val

    fn get(self, r: Int, c: Int) -> Float32:
        return self.data[r * self.cols + c]

    fn set(mut self, r: Int, c: Int, val: Float32):
        self.data[r * self.cols + c] = val


# Specialized matmul for (M, 384) @ (384, 384).T -> (M, 384) using MAX
fn matmul_384x384[M: Int](mut C: Tensor, A: Tensor, B: Tensor, bias: Tensor) raises:
    """Static matmul for attention projections: C = A @ B.T + bias"""
    var a_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_MODEL)](A.data)
    var b_buf = NDBuffer[DType.float32, 2, _, DimList(D_MODEL, D_MODEL)](B.data)
    var c_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_MODEL)](C.data)
    max_matmul[transpose_b=True](c_buf, a_buf, b_buf)
    
    if bias.size > 0:
        alias simd_w = 8
        @parameter
        fn add_bias(m: Int):
            var c_row = C.data + m * D_MODEL
            for n in range(0, D_MODEL, simd_w):
                c_row.store(n, c_row.load[width=simd_w](n) + bias.data.load[width=simd_w](n))
        parallelize[add_bias](M)


# Specialized matmul for (M, 384) @ (1536, 384).T -> (M, 1536) using MAX
fn matmul_384x1536[M: Int](mut C: Tensor, A: Tensor, B: Tensor, bias: Tensor) raises:
    """Static matmul for FFN fc1: C = A @ B.T + bias"""
    var a_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_MODEL)](A.data)
    var b_buf = NDBuffer[DType.float32, 2, _, DimList(D_FFN, D_MODEL)](B.data)
    var c_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_FFN)](C.data)
    max_matmul[transpose_b=True](c_buf, a_buf, b_buf)
    
    if bias.size > 0:
        alias simd_w = 8
        @parameter
        fn add_bias(m: Int):
            var c_row = C.data + m * D_FFN
            for n in range(0, D_FFN, simd_w):
                c_row.store(n, c_row.load[width=simd_w](n) + bias.data.load[width=simd_w](n))
        parallelize[add_bias](M)


# Specialized matmul for (M, 1536) @ (384, 1536).T -> (M, 384) using MAX
fn matmul_1536x384[M: Int](mut C: Tensor, A: Tensor, B: Tensor, bias: Tensor) raises:
    """Static matmul for FFN fc2: C = A @ B.T + bias"""
    var a_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_FFN)](A.data)
    var b_buf = NDBuffer[DType.float32, 2, _, DimList(D_MODEL, D_FFN)](B.data)
    var c_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_MODEL)](C.data)
    max_matmul[transpose_b=True](c_buf, a_buf, b_buf)
    
    if bias.size > 0:
        alias simd_w = 8
        @parameter
        fn add_bias(m: Int):
            var c_row = C.data + m * D_MODEL
            for n in range(0, D_MODEL, simd_w):
                c_row.store(n, c_row.load[width=simd_w](n) + bias.data.load[width=simd_w](n))
        parallelize[add_bias](M)


# Specialized matmul for (M, 384) @ (51865, 384).T -> (M, 51865) using MAX
fn matmul_384xVocab[M: Int](mut C: Tensor, A: Tensor, B: Tensor) raises:
    """Static matmul for token logits: C = A @ B.T (no bias)"""
    var a_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_MODEL)](A.data)
    var b_buf = NDBuffer[DType.float32, 2, _, DimList(VOCAB_SIZE, D_MODEL)](B.data)
    var c_buf = NDBuffer[DType.float32, 2, _, DimList(M, VOCAB_SIZE)](C.data)
    max_matmul[transpose_b=True](c_buf, a_buf, b_buf)


# Dynamic fallback matmul for other dimensions
fn matmul(mut C: Tensor, A: Tensor, B: Tensor, bias: Tensor):
    """Dynamic matmul fallback with SIMD optimization.
    
    C = A @ B.T + bias (B is stored transposed as NxK)
    """
    alias simd_width = 8
    alias NR = 4
    var M = A.rows
    var K = A.cols
    var N = B.rows
    var has_bias = bias.size > 0
    
    @parameter
    fn worker(m: Int):
        var a_row = A.data + m * K
        var c_row = C.data + m * N
        
        var n = 0
        while n + NR <= N:
            var b0 = B.data + n * K
            var b1 = B.data + (n + 1) * K
            var b2 = B.data + (n + 2) * K
            var b3 = B.data + (n + 3) * K
            
            var c0 = SIMD[DType.float32, simd_width](0.0)
            var c1 = SIMD[DType.float32, simd_width](0.0)
            var c2 = SIMD[DType.float32, simd_width](0.0)
            var c3 = SIMD[DType.float32, simd_width](0.0)
            
            for k in range(0, K, simd_width):
                var av = a_row.load[width=simd_width](k)
                c0 += av * b0.load[width=simd_width](k)
                c1 += av * b1.load[width=simd_width](k)
                c2 += av * b2.load[width=simd_width](k)
                c3 += av * b3.load[width=simd_width](k)
            
            if has_bias:
                c_row[n] = c0.reduce_add() + bias.data[n]
                c_row[n+1] = c1.reduce_add() + bias.data[n+1]
                c_row[n+2] = c2.reduce_add() + bias.data[n+2]
                c_row[n+3] = c3.reduce_add() + bias.data[n+3]
            else:
                c_row[n] = c0.reduce_add()
                c_row[n+1] = c1.reduce_add()
                c_row[n+2] = c2.reduce_add()
                c_row[n+3] = c3.reduce_add()
            n += NR
        
        while n < N:
            var sum = SIMD[DType.float32, simd_width](0.0)
            var b_row = B.data + n * K
            for k in range(0, K, simd_width):
                sum += a_row.load[width=simd_width](k) * b_row.load[width=simd_width](k)
            c_row[n] = sum.reduce_add() + (bias.data[n] if has_bias else 0)
            n += 1
    
    parallelize[worker](M)


fn layer_norm(
    mut out: Tensor,
    inp: Tensor,
    gamma: Tensor,
    beta: Tensor,
    eps: Float32 = 1e-5,
):
    alias width = 8
    var rows = inp.rows
    var cols = inp.cols

    @parameter
    fn worker(i: Int):
        var inp_row = inp.data + i * cols
        var out_row = out.data + i * cols
        
        # Compute mean and variance with SIMD
        var sum_vec = SIMD[DType.float32, width](0.0)
        var sq_sum_vec = SIMD[DType.float32, width](0.0)
        for j in range(0, cols, width):
            var v = inp_row.load[width=width](j)
            sum_vec += v
            sq_sum_vec += v * v
        
        var sum = sum_vec.reduce_add()
        var sq_sum = sq_sum_vec.reduce_add()
        var mean = sum / cols
        var var_val = (sq_sum / cols) - (mean * mean)
        var inv_std = 1.0 / sqrt(var_val + eps)

        # Normalize with SIMD
        var mean_vec = SIMD[DType.float32, width](mean)
        var inv_std_vec = SIMD[DType.float32, width](inv_std)
        for j in range(0, cols, width):
            var x = inp_row.load[width=width](j)
            var g = gamma.data.load[width=width](j)
            var b = beta.data.load[width=width](j)
            var res = (x - mean_vec) * inv_std_vec * g + b
            out_row.store(j, res)

    parallelize[worker](rows)


fn gelu(mut t: Tensor):
    alias width = 8
    var SQRT_2_PI = Float32(0.79788456)
    var COEFF = Float32(0.044715)

    @parameter
    fn worker(i_block: Int):
        var i = i_block * width
        var x = t.data.load[width=width](i)
        var x3 = x * x * x
        var inner = SIMD[DType.float32, width](SQRT_2_PI) * (
            x + SIMD[DType.float32, width](COEFF) * x3
        )
        var res = (
            SIMD[DType.float32, width](0.5)
            * x
            * (SIMD[DType.float32, width](1.0) + tanh(inner))
        )
        t.data.store(i, res)

    parallelize[worker](t.size // width)


fn softmax(mut t: Tensor):
    @parameter
    fn worker(i: Int):
        var row_ptr = t.data + i * t.cols
        
        # Find max
        var max_val = row_ptr[0]
        for j in range(1, t.cols):
            if row_ptr[j] > max_val:
                max_val = row_ptr[j]
        
        # Compute exp and sum
        var sum_exp: Float32 = 0.0
        for j in range(t.cols):
            var e = exp(row_ptr[j] - max_val)
            row_ptr[j] = e
            sum_exp += e
        
        # Normalize
        var inv_sum = Float32(1.0) / sum_exp
        for j in range(t.cols):
            row_ptr[j] *= inv_sum

    parallelize[worker](t.rows)


fn conv1d(
    mut out: Tensor,
    inp: Tensor,
    weight: Tensor,
    bias: Tensor,
    stride: Int,
    padding: Int,
):
    var C_out = out.rows
    var L_out = out.cols
    var C_in = inp.rows
    var L_in = inp.cols
    var K = weight.size // (C_out * C_in)

    @parameter
    fn worker(co: Int):
        var bias_val: Float32 = 0.0
        if bias.size > 0:
            bias_val = bias.data[co]
        var w_base = co * (C_in * K)
        
        for lo in range(L_out):
            var sum: Float32 = 0.0
            var start_l = lo * stride - padding
            
            # Unroll over kernel and input channels
            for ci in range(C_in):
                var inp_row = inp.data + ci * L_in
                var w_row = weight.data + w_base + ci * K
                for k in range(K):
                    var li = start_l + k
                    if li >= 0 and li < L_in:
                        sum += inp_row[li] * w_row[k]
            
            out.data[co * L_out + lo] = sum + bias_val

    parallelize[worker](C_out)


fn argmax(t: Tensor) -> Int:
    var max_val = t.load(0)
    var max_idx = 0
    for i in range(1, t.size):
        var val = t.load(i)
        if val > max_val:
            max_val = val
            max_idx = i
    return max_idx
