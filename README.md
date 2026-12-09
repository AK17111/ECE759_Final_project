# ECE759_Final_project

The Final files of the project reside in the "Final" directory of this branch. Thank you. 
These contain:
  1) Serial decoder
  2) OpenMp in codeword
  3) OpenMP per frame
  4) CUDA implementation of LDPC decoder.
This branch contains the complete **Quasi-Cyclic Low-Density Parity-Check (QC-LDPC)** encoding, AWGN channel simulation, and **Normalized Min-Sum (NMS)** decoding pipeline implemented in **C++ (Serial)**, **OpenMP (Intra-Frame & Inter-Frame CPU)**, and **CUDA (GPU Batch Decoding)**.

The primary project deliverables, test vectors, and benchmark visualizations reside in the [`Final/`](Final/) directory.

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Overview of the `Final/` Pipeline](#overview-of-the-final-pipeline)
  - [1. Base Matrix & Code Parameters (`BG1_Z352.txt`)](#1-base-matrix--code-parameters-bg1_z352txt)
  - [2. Systematic Encoder & AWGN Channel (`QC_Encoder.cpp`)](#2-systematic-encoder--awgn-channel-qc_encodercpp)
  - [3. Decoder Implementations](#3-decoder-implementations)
- [Build & Run Instructions](#build--run-instructions)
  - [Prerequisites](#prerequisites)
  - [Compiling](#compiling)
  - [Running the Pipeline](#running-the-pipeline)
- [Benchmark Results (`BG1_Z352.txt`, `Z = 352`)](#benchmark-results-bg1_z352txt-z--352)
- [Root Prototype Files](#root-prototype-files)

---

## Repository Structure

```text
.
├── Final/                                      # Primary project deliverables & benchmarks
│   ├── BG1_Z352.txt                            # 5G NR BG1-style QC base matrix (46 x 68)
│   ├── noisy_llrs_100f.txt                     # Pre-generated 100-frame noisy LLR dataset (774,400 payload bits)
│   ├── QC_Encoder.cpp                          # Universal GF(2) systematic QC-LDPC encoder + BPSK/AWGN simulator
│   ├── Serial_decoder.cpp                      # Baseline single-threaded CPU Normalized Min-Sum decoder
│   ├── Serial_decoder_openMp.cpp               # OpenMP intra-frame (in-codeword) parallel decoder
│   ├── Serial_decoder_openMp_frame.cpp         # OpenMP inter-frame (per-frame) parallel decoder
│   ├── Serial_decoder_cuda.cu                  # CUDA GPU batch-frame parallel decoder
│   ├── serial_vs_guided_vs_static_benchmark.png
│   ├── serial_vs_guided_vs_static_vs_frame.png
│   └── serial_vs_openmp_vs_cuda_cluster.png
├── Serial_Flow.txt                             # High-level notes on the LDPC encode/channel/decode flow
├── H_Matrix_Read.cpp                           # Early prototype: parity-check matrix reader
├── generate_G_matrix.cpp                       # Early prototype: generator matrix construction
├── input_data.cpp                              # Early prototype: random bit generator
├── val.cpp                                     # Early prototype: small-scale encoder & AWGN generator
├── decoder.cpp                                 # Early prototype: initial serial decoder
└── README.md
```

---
### 1. Decoder Implementations

All four decoders in `Final/` share the same **Normalized Min-Sum (NMS)** belief-propagation algorithm (`max_iter = 50`, scaling factor `alpha = 0.75f`) and dual sparse graph representation:
- **CSR** (`row_ptr`, `col_idx`) for horizontal check-node updates and parity syndrome checks.
- **CSC** (`col_ptr`, `edge_map`) for vertical variable-node updates.
- **Rate Matching (`RateMatchConfig`):** Supports optional front puncturing (`num_punctured_front`) and shortened filler LLRs (`filler_llr = 100.0f`), defaulting to unpunctured full-frame decoding (`punctured_front = 0`, `K_actual = graph.K`).
- **Verification:** Extracts the `K` systematic payload bits per frame, truncates to `orig_bit_count`, and compares against `<raw_bits_file>` to report bit errors.

| File | Parallelism Strategy | Key Implementation Details |
| :--- | :--- | :--- |
| **`Final/Serial_decoder.cpp`** | None (Serial CPU) | Baseline single-threaded NMS decoder processing one frame at a time via `decodeSingleFrame`. |
| **`Final/Serial_decoder_openMp.cpp`** | **OpenMP Intra-Frame** (within each codeword) | Parallelizes edge initialization (`schedule(guided)`), horizontal check-node updates (`schedule(guided)`), and vertical variable-node updates (`schedule(static)`) inside each frame. Frames run sequentially. |
| **`Final/Serial_decoder_openMp_frame.cpp`** | **OpenMP Inter-Frame** (across frames) | Runs `#pragma omp parallel` across frames with `#pragma omp for schedule(dynamic, 1)` so fast-converging frames do not block slower ones. Each thread reuses a private `DecoderWorkspace` (`Q`, `R`, `L_post`, `c_hat`, `L_ch`) to avoid repeated allocations and false sharing. |
| **`Final/Serial_decoder_cuda.cu`** | **CUDA Batch-Frame** (GPU) | Flattens all `F` frames into contiguous 1D device buffers (`F * N` bits, `F * E` edges) while sharing one read-only CSR/CSC Tanner graph on the GPU. Uses 1D grids (`blockSize = 512`) across `initEdgesKernel`, `checkNodeKernel`, `varNodeKernel` (keeping `L_post` in registers), and `syndromeKernel` (batch-wide early stopping via `d_any_error`). Timed end-to-end (H2D + kernels + D2H) with `cudaEvent_t`. |

---

## Benchmark Results (`BG1_Z352.txt`, `Z = 352`)

Benchmarks evaluate decoding time (ms) across **1 to 100 frames** (up to **774,400 payload bits** at 7,744 bits/frame):

| Frames | Payload Bits | Serial (CPU) | OpenMP Static (Inner) | OpenMP Guided (Inner) | OpenMP Frame-Parallel | CUDA (GPU Batch) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 7,744 | — | — | — | — | 133.5 ms *(cold start)* |
| **10** | 77,440 | 59.8 ms | — | — | — | — |
| **20** | 154,880 | 124.8 ms | — | — | 47.2 ms *(2.64x)* | 2.22 ms *(56.1x)* |
| **40** | 309,760 | 259.0 ms | 180.3 ms | 141.7 ms | 75.0 ms *(3.45x)* | 3.40 ms *(76.3x)* |
| **60** | 464,640 | 382.8 ms | 262.8 ms | 225.9 ms | 110.7 ms *(3.46x)* | 4.50 ms *(85.1x)* |
| **80** | 619,520 | 486.2 ms | 334.5 ms | 304.6 ms | 125.8 ms *(3.86x)* | 5.62 ms *(86.4x)* |
| **100** | 774,400 | 630.9 ms | 396.4 ms | 372.0 ms | 143.4 ms *(4.40x)* | 6.80 ms *(92.8x)* |

### Key Takeaways

- **OpenMP Intra-Frame (Guided vs. Static):** Guided scheduling outperforms static scheduling on check-node/variable-node loops because row degrees vary in irregular LDPC base graphs (`BG1`). However, per-iteration barrier synchronization limits scaling across many frames (`372.0 ms` vs. `630.9 ms` at 100 frames).
- **OpenMP Inter-Frame (`Serial_decoder_openMp_frame.cpp`):** Moving parallelism to the frame level with thread-private `DecoderWorkspace` buffers eliminates intra-iteration barrier overhead, achieving **`4.40x` speedup** (`143.4 ms`) at 100 frames.
- **CUDA GPU Batch (`Serial_decoder_cuda.cu`):** After a one-time GPU cold-start initialization (`133.5 ms` at 1 frame), batching all `F` frames in parallel delivers **`92.8x` speedup** (`6.80 ms` vs. `630.9 ms`) at 100 frames.

### Benchmark Visualizations

![Serial vs OpenMP Static vs OpenMP Guided](Final/serial_vs_guided_vs_static_benchmark.png)

![Serial vs OpenMP Inner-Loop vs Frame-Parallel](Final/serial_vs_guided_vs_static_vs_frame.png)

![Serial vs OpenMP vs CUDA Cluster Benchmark](Final/serial_vs_openmp_vs_cuda_cluster.png)

---

## Root Prototype Files

The files in the repository root represent earlier development stages before the unified `Final/` pipeline:
- `Serial_Flow.txt` — Design notes outlining the end-to-end LDPC encoding, BPSK/AWGN channel, and Min-Sum decoding stages.
- `input_data.cpp`, `H_Matrix_Read.cpp`, `generate_G_matrix.cpp`, `val.cpp`, `decoder.cpp` — Initial small-scale (`K = 63, N = 96`) prototypes for input generation, dense generator matrix construction, encoding, and serial decoding.
