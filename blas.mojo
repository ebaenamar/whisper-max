from memory import UnsafePointer
from sys.ffi import DLHandle

# BLAS constants
alias CblasRowMajor: Int32 = 101
alias CblasNoTrans: Int32 = 111
alias CblasTrans: Int32 = 112

# Function signature for cblas_sgemm
alias SgemmFn = fn(Int32, Int32, Int32, Int32, Int32, Int32, Float32, 
                   UnsafePointer[Float32], Int32, UnsafePointer[Float32], Int32,
                   Float32, UnsafePointer[Float32], Int32) -> NoneType


struct BLAS:
    """BLAS wrapper that caches the Accelerate handle."""
    var _handle: DLHandle
    var _sgemm: SgemmFn
    
    fn __init__(out self) raises:
        self._handle = DLHandle("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        self._sgemm = self._handle.get_function[SgemmFn]("cblas_sgemm")
    
    fn sgemm(self, 
             M: Int, N: Int, K: Int,
             A: UnsafePointer[Float32], 
             B: UnsafePointer[Float32], 
             C: UnsafePointer[Float32]):
        """C = A @ B^T where A is MxK, B is NxK (stored row-major), C is MxN."""
        self._sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            Int32(M),
            Int32(N),
            Int32(K),
            Float32(1.0),
            A,
            Int32(K),
            B,
            Int32(K),
            Float32(0.0),
            C,
            Int32(N),
        )
