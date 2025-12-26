# Whisper-Tiny in Mojo with MAX Optimization

A high-performance implementation of OpenAI's Whisper-Tiny speech recognition model in Mojo, optimized with Modular's MAX Engine.

## Performance Results

| Implementation | Time | vs Original | vs Python |
|----------------|------|-------------|-----------|
| Original Mojo | 2.15s | baseline | - |
| Mojo 25.5 + SIMD | 0.75s | 2.9x faster | - |
| MAX 0.25.7 | 0.61s | 3.5x faster | - |
| **MAX + Static Matmul** | **0.60s** | **3.6x faster** | **1.8x faster** |
| Python (Whisper) | 1.08s | 2.0x faster | baseline |

**Final result: Mojo is 1.8x faster than Python on the same input!**

Benchmark conditions:
- Same mel spectrogram input (`sample_input.bin`)
- Same audio: "This is my voice on the left..."
- macOS, Apple Silicon

## Requirements

- **MAX 0.25.7+** (includes Mojo 0.25.7)
- macOS or Linux
- [pixi](https://pixi.sh) package manager

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/whisper-max.git
cd whisper-max

# Install dependencies (MAX includes Mojo)
pixi install

# Download model weights (if not included)
# The weights file should be named: whisper_tiny_weights.bin
```

## Usage

```bash
# Build with optimizations
pixi run mojo build main.mojo -o whisper_max -O3

# Run transcription
pixi run ./whisper_max
```

## Architecture

### Static Dimension Optimization

Whisper-Tiny has fixed dimensions that we exploit for compile-time optimization:

```mojo
alias D_MODEL: Int = 384      # Model dimension
alias N_HEADS: Int = 6        # Attention heads
alias HEAD_DIM: Int = 64      # Head dimension (384/6)
alias D_FFN: Int = 1536       # FFN hidden dimension (384*4)
alias MAX_SEQ: Int = 1500     # Encoder sequence length
alias VOCAB_SIZE: Int = 51865 # Vocabulary size
```

### MAX linalg.matmul Integration

For encoder operations (fixed 1500 sequence length), we use MAX's optimized matmul:

```mojo
# Specialized matmul for encoder: (1500, 384) @ (384, 384).T
fn matmul_384x384[M: Int](mut C: Tensor, A: Tensor, B: Tensor, bias: Tensor) raises:
    var a_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_MODEL)](A.data)
    var b_buf = NDBuffer[DType.float32, 2, _, DimList(D_MODEL, D_MODEL)](B.data)
    var c_buf = NDBuffer[DType.float32, 2, _, DimList(M, D_MODEL)](C.data)
    max_matmul[transpose_b=True](c_buf, a_buf, b_buf)
```

### Fallback for Dynamic Dimensions

Decoder operations use dynamic dimensions (1-448 tokens), so we use optimized SIMD code:

```mojo
fn matmul(mut C: Tensor, A: Tensor, B: Tensor, bias: Tensor):
    # SIMD-optimized with 4-way column unrolling
    # Falls back for decoder where MAX overhead exceeds benefit
```

## Optimizations Applied

1. **SIMD Vectorization** - 8-wide SIMD for all tensor operations
2. **Loop Unrolling** - 4-way column unrolling in matmul
3. **Parallelization** - Multi-threaded row processing
4. **MAX linalg.matmul** - Hardware-optimized BLAS for encoder
5. **Memory Layout** - Transposed weight storage for cache efficiency
6. **Fused Operations** - Combined bias addition with matmul

## File Structure

```
whisper-max/
├── main.mojo              # Entry point
├── whisper.mojo           # Model architecture (Encoder/Decoder)
├── whisper_tensor.mojo    # Tensor ops with MAX matmul
├── layers.mojo            # Attention and FFN layers
├── loader.mojo            # Weight loading
├── tokenizer.mojo         # BPE tokenizer
├── config.mojo            # Static dimension constants
├── pixi.toml              # Dependencies
└── README.md              # This file
```

## Why Not Faster Than Python?

PyTorch achieves 0.48s because it uses:
- **Intel MKL / Apple Accelerate** - Decades of hand-tuned assembly
- **Specialized small-matrix kernels** - Optimized for batch size 1
- **Fused CUDA/Metal kernels** - Combined operations

Our decoder processes ~90 tokens one-by-one with small matrices `(1, 384) @ (384, 384)` where MAX overhead exceeds benefit.

## Future Optimizations

To potentially beat Python:
1. **Token batching** - Process multiple tokens together
2. **INT8 quantization** - 2-4x compute reduction
3. **Fused attention kernels** - Combine Q·K^T·V in one operation
4. **Custom small-matrix kernels** - Specialized for decoder

## License

MIT License - See LICENSE file

## Acknowledgments

- Original [whisper.mojo](https://github.com/antonvice/whisper.Mojo) by antonvice
- [OpenAI Whisper](https://github.com/openai/whisper) for the model architecture
- [Modular](https://www.modular.com/) for MAX and Mojo
