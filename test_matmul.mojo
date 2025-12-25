from linalg.matmul import matmul
from buffer import NDBuffer, DimList
from memory import UnsafePointer
from time import perf_counter

fn main() raises:
    print("Testing MAX linalg.matmul...")
    
    # Test dimensions similar to Whisper: 1500x384 @ 384x384
    alias M = 1500
    alias K = 384
    alias N = 384
    
    # Allocate memory using List
    var a_data = List[Float32](capacity=M * K)
    var b_data = List[Float32](capacity=K * N)
    var c_data = List[Float32](capacity=M * N)
    
    # Initialize with some values
    for i in range(M * K):
        a_data.append(Float32(0.01))
    for i in range(K * N):
        b_data.append(Float32(0.01))
    for i in range(M * N):
        c_data.append(Float32(0.0))
    
    # Create NDBuffers from List data
    var a = NDBuffer[DType.float32, 2, _, DimList(M, K)](a_data.unsafe_ptr())
    var b = NDBuffer[DType.float32, 2, _, DimList(K, N)](b_data.unsafe_ptr())
    var c = NDBuffer[DType.float32, 2, _, DimList(M, N)](c_data.unsafe_ptr())
    
    # Warm up
    matmul(c, a, b)
    
    # Benchmark
    var iterations = 100
    var start = perf_counter()
    for _ in range(iterations):
        matmul(c, a, b)
    var end = perf_counter()
    
    var time_per_matmul = (end - start) / iterations
    var gflops = (2.0 * M * K * N) / (time_per_matmul * 1e9)
    
    print("Matrix size:", M, "x", K, "@", K, "x", N)
    print("Time per matmul:", time_per_matmul * 1000, "ms")
    print("GFLOPS:", gflops)
    print("Result sample:", c_data[0])
