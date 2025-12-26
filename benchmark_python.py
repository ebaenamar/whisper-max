#!/usr/bin/env python3
"""Benchmark Whisper-Tiny in Python with the same input as Mojo."""

import time
import numpy as np
import torch
import whisper

def load_mel_from_bin(path: str) -> np.ndarray:
    """Load mel spectrogram from binary file (same format as Mojo)."""
    data = np.fromfile(path, dtype=np.float32)
    # Reshape to (80, 3000) - 80 mel bins, 3000 frames
    mel = data.reshape(80, 3000)
    return mel

def benchmark_whisper():
    print("Loading Whisper-Tiny model...")
    model = whisper.load_model("tiny")
    
    print("Loading mel spectrogram from sample_input.bin...")
    mel = load_mel_from_bin("sample_input.bin")
    
    # Convert to torch tensor with correct shape for whisper
    # Whisper expects (batch, 80, 3000)
    mel_tensor = torch.from_numpy(mel).unsqueeze(0).to(model.device)
    
    # Pad to 30 seconds if needed (whisper expects 3000 frames)
    if mel_tensor.shape[2] < 3000:
        mel_tensor = torch.nn.functional.pad(mel_tensor, (0, 3000 - mel_tensor.shape[2]))
    
    print(f"Mel shape: {mel_tensor.shape}")
    
    # Warm up
    print("Warming up...")
    with torch.no_grad():
        _ = model.decode(mel_tensor, whisper.DecodingOptions(language="en", without_timestamps=True))
    
    # Benchmark
    print("Running benchmark (5 iterations)...")
    times = []
    for i in range(5):
        start = time.perf_counter()
        with torch.no_grad():
            result = model.decode(mel_tensor, whisper.DecodingOptions(language="en", without_timestamps=True))
        end = time.perf_counter()
        elapsed = end - start
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed:.4f}s")
    
    avg_time = sum(times) / len(times)
    min_time = min(times)
    
    print(f"\n{'='*40}")
    print(f"Average time: {avg_time:.4f}s")
    print(f"Best time:    {min_time:.4f}s")
    print(f"{'='*40}")
    
    # Print transcription
    print(f"\nTranscription: {result[0].text}")

if __name__ == "__main__":
    benchmark_whisper()
