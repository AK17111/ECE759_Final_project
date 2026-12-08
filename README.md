# ECE759_Final_project 
# LDPC Decoder — CUDA version (branch `parallel_CUDA`)

This branch contains the **CUDA decoder for regular (3,6) LDPC codes**
(Ridhi Lahon). It reuses my teammate's serial code for everything except the decoder itself.

## Who wrote what

**My files (Ridhi Lahon):**
| File | What it is |
|---|---|
| `decoder_Logic_CUDA.cu` | CUDA normalized min-sum decoder: kernels for initialization, check update, bit update, syndrome check and early termination, plus the host function `decode_batch_cuda` |
| `ldpc_CUDA.hpp` | Copy of `ldpc.hpp` with one added declaration for `decode_batch_cuda` |
| `main_CUDA.cpp` | Copy of the serial `main.cpp` with the serial decode call replaced by `decode_batch_cuda` |
| `run_cuda_euler.sh` | Slurm script: builds with `nvcc` and runs all CUDA sweeps on Euler |
| `results/cuda_sweep.csv` | CUDA timing and error-rate results for all code lengths and noise levels |
| `results/cuda_n2048_1.75dB.dec` | CUDA decoded output (n = 2048, 1.75 dB), used to check that CUDA matches serial |
| `results/ldpc_cuda.out` | Slurm output log of the Euler run |
| `results/error_rates_CUDA.pdf`, `speedup_CUDA.pdf`, `throughput_CUDA.pdf` | Plots of the CUDA results (the speedup plot uses my teammate's serial timings) |

**From my teammate Armaan Kanchan (not my work, included so the CUDA version builds and runs):**
| File | What it is |
|---|---|
| `ldpc.hpp`, `ldpc_code.cpp`, `channel.cpp`, `decoder.cpp` | Serial framework: code construction, encoder, AWGN channel, LLRs and the serial decoder |
| `codes/*.alist` | PEG (3,6) parity-check matrices for n = 96, 2048, 4096, 8192 |

## How to run (Euler)
```bash
sbatch run_cuda_euler.sh
```
The build command and every run are in `run_cuda_euler.sh`.

## Main result
CUDA gives the same error rates as the serial decoder and is 39–47× faster than serial
for code lengths 2048–8192.
