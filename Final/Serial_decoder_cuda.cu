#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>


struct BaseMatrix {
    int mb = 0;
    int nb = 0;
    int kb = 0;
    std::vector<std::vector<int>> B;
};

bool loadBaseMatrix(const std::string& filename, BaseMatrix& bm)
{
    std::ifstream file(filename);
    if (!file.is_open())
    {
        std::cerr << "Error: Could not open the input base file " << filename << "\n";
        return false;
    }

    bm.B.clear();
    bm.kb = bm.mb = bm.nb = 0;

    std::string line;
    while (std::getline(file, line))
    {
        std::stringstream ss(line);
        std::vector<int> row;
        int val;
        while (ss >> val)
        {
            row.push_back(val);
        }
        if (!row.empty())
        {
            bm.B.push_back(row);
        }
    }

    if (bm.B.empty())
    {
        std::cerr << "Error base matrix file is empty.\n";
        return false;
    }

    bm.mb = static_cast<int>(bm.B.size());
    bm.nb = static_cast<int>(bm.B[0].size());
    bm.kb = bm.nb - bm.mb;

    return true;
}

struct Edge {
    int m;
    int n;
};

bool expandBaseMatrix(const BaseMatrix& Bm, int Z, int& M, int& N, int& K, std::vector<Edge>& Edges)
{
    if (!(Z > 0))
    {
        std::cerr << "The value of Z should be non 0.\n";
        return false;
    }

    Edges.clear();
    M = Bm.mb * Z;
    N = Bm.nb * Z;
    K = Bm.kb * Z;

    for (int i = 0; i < Bm.mb; i++)
    {
        for (int j = 0; j < Bm.nb; j++)
        {
            int b = Bm.B[i][j];
            if (b < 0) continue;

            int s = b % Z;
            for (int z = 0; z < Z; z++)
            {
                int m = i * Z + z;
                int n = j * Z + (z + s) % Z;
                Edges.push_back({m, n});
            }
        }
    }
    return true;
}

struct TannerGraph {
    int M = 0;
    int N = 0;
    int K = 0;
    int E = 0;

    std::vector<int> row_ptr, col_idx;
    std::vector<int> col_ptr, edge_map;
};

bool buildTannerGraph(int M, int N, int K, const std::vector<Edge>& edges, TannerGraph& graph)
{
    if (M <= 0 || N <= 0 || edges.empty())
    {
        std::cerr << "Error: Invalid dimensions or empty edge list.\n";
        return false;
    }
    graph.M = M;
    graph.N = N;
    graph.K = K;
    graph.E = static_cast<int>(edges.size());

    std::vector<int> row_counts(M, 0);
    for (const auto& edge : edges)
    {
        row_counts[edge.m]++;
    }

    graph.row_ptr.assign(M + 1, 0);
    for (int m = 0; m < M; m++)
    {
        graph.row_ptr[m + 1] = graph.row_ptr[m] + row_counts[m];
    }

    graph.col_idx.assign(graph.E, 0);
    std::vector<int> row_cursor = graph.row_ptr;
    for (const auto& edge : edges)
    {
        graph.col_idx[row_cursor[edge.m]++] = edge.n;
    }

    std::vector<int> col_counts(N, 0);
    for (int e = 0; e < graph.E; e++)
    {
        col_counts[graph.col_idx[e]]++;
    }

    graph.col_ptr.assign(N + 1, 0);
    for (int n = 0; n < N; n++)
    {
        graph.col_ptr[n + 1] = graph.col_ptr[n] + col_counts[n];
    }

    graph.edge_map.assign(graph.E, 0);
    std::vector<int> col_cursor = graph.col_ptr;
    for (int e = 0; e < graph.E; e++)
    {
        int n = graph.col_idx[e];
        graph.edge_map[col_cursor[n]++] = e;
    }

    return true;
}

struct RateMatchConfig {
    int num_punctured_front = 0;
    int K_actual = 0;
    float filler_llr = 100.0f;
};

bool conditionChannelLLRs(const TannerGraph& graph, const RateMatchConfig& cfg,
                          const std::vector<float>& rx_llrs, float* L_ch_out)
{
    for (int n = 0; n < graph.N; n++)
    {
        L_ch_out[n] = 0.0f;
    }

    int k_act = (cfg.K_actual > 0 && cfg.K_actual <= graph.K) ? cfg.K_actual : graph.K;
    for (int n = k_act; n < graph.K; n++)
    {
        L_ch_out[n] = cfg.filler_llr;
    }

    size_t rx_idx = 0;
    for (int n = 0; n < graph.N; n++)
    {
        if (n < cfg.num_punctured_front) continue;
        if (n >= k_act && n < graph.K) continue;
        if (rx_idx >= rx_llrs.size()) break;

        L_ch_out[n] = rx_llrs[rx_idx++];
    }

    return true;
}


// gpu replacment of inline 
__device__ __forceinline__ int d_signVal(float val)
{
    return (val >= 0.0f) ? 1 : -1;
}

//Initialize Q[e] = L_ch[n] for all F frames in parallel.
//F->total frames batched together on GPU
//idx ->global 1D thread ID across all (frame, bit) pairs [0 .. F*N - 1]
//f, n,decoded frame index (idx / N) and variable column index (idx % N)
//base_e,starting offset in flattened edge array d_Q / d_R for frame f (f * E)
__global__ void initEdgesKernel(int F, int N, int E, const int* col_ptr, const int* edge_map, const float* L_ch,
                                float* Q)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= F * N) return; // Guard extra threads in the last block

    int f = idx / N;
    int n = idx % N;
    int base_e = f * E;
    float val = L_ch[idx];

    for (int k = col_ptr[n]; k < col_ptr[n + 1]; k++)
    {
        int e = edge_map[k];
        Q[base_e + e] = val;
    }
}


__global__ void checkNodeKernel(int F, int M, int E, float alpha, const int* row_ptr, const float* Q, float* R)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= F * M) return;

    int f = idx / M;
    int m = idx % M;

    int start = row_ptr[m];
    int end = row_ptr[m + 1];
    int base_e = f * E;

    int total_sign = 1;
    float min1 = 1e9f, min2 = 1e9f;
    int min1_edge = -1;

    for (int e = start; e < end; e++)
    {
        float val = Q[base_e + e];
        total_sign *= d_signVal(val);
        float mag = fabsf(val);

        if (mag < min1)
        {
            min2 = min1;
            min1 = mag;
            min1_edge = e;
        }
        else if (mag < min2)
        {
            min2 = mag;
        }
    }

    for (int e = start; e < end; e++)
    {
        int out_sign = total_sign * d_signVal(Q[base_e + e]);
        float out_mag = (e == min1_edge) ? min2 : min1;
        R[base_e + e] = alpha * out_sign * out_mag;
    }
}

// Stage 6 & 7A: Vertical Step — Variable-Node Update & Hard Decision
// Same math as CPU vertical loop, except:
//   - 1 GPU thread handles 1 (frame f, bit n) pair across F*N threads (f = idx / N, n = idx % N).
//   - Unlike CPU, we do NOT allocate a separate L_post[] array in GPU memory: 'sum' stays in a fast thread register.
__global__ void varNodeKernel(int F, int N, int E, const int* col_ptr, const int* edge_map, const float* L_ch, const float* R, float* Q, uint8_t* c_hat)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= F * N) return;

    int f = idx / N;
    int n = idx % N;

    int base_e = f * E;
    float sum = L_ch[idx];

    for (int k = col_ptr[n]; k < col_ptr[n + 1]; k++)
    {
        int e = edge_map[k];
        sum += R[base_e + e];
    }

    for (int k = col_ptr[n]; k < col_ptr[n + 1]; k++)
    {
        int e = edge_map[k];
        Q[base_e + e] = sum - R[base_e + e];
    }

    c_hat[idx] = (sum < 0.0f) ? 1 : 0;
}

// Stage 7B: Syndrome Verification
// Difference vs CPU:
//   - CPU checks each frame independently and hits 'break' on the first failed row.
//   - GPU checks all F*M rows in parallel using base_n = f * N (offset into c_hat for frame f)
//     and sets a single shared flag (*any_error = 1) if ANY row in ANY frame fails (batch-wide stopping).
__global__ void syndromeKernel(int F, int M, int N,
                               const int* row_ptr,
                               const int* col_idx,
                               const uint8_t* c_hat,
                               int* any_error)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= F * M) return;

    int f = idx / M;
    int m = idx % M;

    int base_n = f * N; // Starting bit index in c_hat for frame f
    uint8_t parity = 0;

    for (int e = row_ptr[m]; e < row_ptr[m + 1]; e++)
    {
        parity ^= c_hat[base_n + col_idx[e]];
    }

    if (parity != 0)
    {
        *any_error = 1; // Race-safe here because every failing thread only writes the same value (1)
    }
}


int main(int argc, char* argv[])
{

    std::string bg_file  = argv[1];
    int Z                = std::stoi(argv[2]);
    std::string llr_file = argv[3];
    std::string raw_file = argv[4];

    int punctured_front = 0;
    int max_iter        = 50;
    float alpha         = 0.75f;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float elapsed_ms = 0.0f;

    BaseMatrix Bm;
    if (!loadBaseMatrix(bg_file, Bm)) return 1;

    int M = 0, N = 0, K = 0;
    std::vector<Edge> edges;
    if (!expandBaseMatrix(Bm, Z, M, N, K, edges)) return 1;

    TannerGraph graph;
    if (!buildTannerGraph(M, N, K, edges, graph)) return 1;

    std::ifstream f_llr(llr_file);
    int num_frames = 0, N_rx = 0, orig_bit_count = 0;
    std::string line;
    if (std::getline(f_llr, line))
    {
        std::stringstream ss_hdr(line);
        ss_hdr >> num_frames >> N_rx >> orig_bit_count;
    }

    std::vector<std::vector<float>> all_rx_llrs;
    while (std::getline(f_llr, line))
    {
        std::stringstream ss(line);
        std::vector<float> frame_llrs;
        float val;
        while (ss >> val)
        {
            frame_llrs.push_back(val);
        }
        if (!frame_llrs.empty())
        {
            all_rx_llrs.push_back(frame_llrs);
        }
    }
    f_llr.close();

    RateMatchConfig cfg;
    cfg.num_punctured_front = punctured_front;
    cfg.K_actual = graph.K;
    int k_act = (cfg.K_actual > 0 && cfg.K_actual <= graph.K) ? cfg.K_actual : graph.K;

    // New for CUDA: flatten all F frames into 1D host buffers (size F*N) so cudaMemcpy moves them in 1 transfer.
    // (In CPU/OpenMP, each frame only needed a single-frame vector of size N.)
    std::vector<float> h_L_ch(static_cast<size_t>(num_frames) * graph.N, 0.0f);
    for (int f = 0; f < num_frames; f++)
    {
        conditionChannelLLRs(graph, cfg, all_rx_llrs[f], &h_L_ch[static_cast<size_t>(f) * graph.N]);
    }

    std::vector<uint8_t> h_c_hat(static_cast<size_t>(num_frames) * graph.N, 0);

    // Device (d_*) pointers live in GPU VRAM, allocated with cudaMalloc (CPU uses std::vector instead)
    int *d_row_ptr, *d_col_idx, *d_col_ptr, *d_edge_map; // Shared read-only Tanner Graph CSR/CSC
    float *d_L_ch, *d_Q, *d_R;                             // Flattened per-frame channel LLRs & edge messages
    uint8_t *d_c_hat;                                      // Flattened decoded bits [F * N]
    int *d_any_error;                                      // Single 4-byte GPU flag: 1 if any frame has an error

    // FN = total bits across all frames (F * N); FE = total edges across all frames (F * E)
    size_t FN = static_cast<size_t>(num_frames) * graph.N;
    size_t FE = static_cast<size_t>(num_frames) * graph.E;

    cudaMalloc(&d_row_ptr, (graph.M + 1) * sizeof(int));
    cudaMalloc(&d_col_idx, graph.E * sizeof(int));
    cudaMalloc(&d_col_ptr, (graph.N + 1) * sizeof(int));
    cudaMalloc(&d_edge_map, graph.E * sizeof(int));

    cudaMalloc(&d_L_ch, FN * sizeof(float));
    cudaMalloc(&d_Q, FE * sizeof(float));
    cudaMalloc(&d_R, FE * sizeof(float));
    cudaMalloc(&d_c_hat, FN * sizeof(uint8_t));
    cudaMalloc(&d_any_error, sizeof(int));

    // Copy read-only Tanner Graph to GPU once (all F frames reuse this single copy)
    cudaMemcpy(d_row_ptr, graph.row_ptr.data(), (graph.M + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_idx, graph.col_idx.data(), graph.E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_ptr, graph.col_ptr.data(), (graph.N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_edge_map, graph.edge_map.data(), graph.E * sizeof(int), cudaMemcpyHostToDevice);

    // CUDA launch configuration (1D grid of blocks, 256 threads per block):
    //   gridN: enough blocks to cover all F*N variable-node threads
    //   gridM: enough blocks to cover all F*M check-node threads
    int blockSize = 512;
    int gridN = (num_frames * graph.N + blockSize - 1) / blockSize;
    int gridM = (num_frames * graph.M + blockSize - 1) / blockSize;

    int iters_taken = max_iter;
    int converged_frames = 0;

    // Time the GPU decode using CUDA Events
    cudaEventRecord(start);

    cudaMemcpy(d_L_ch, h_L_ch.data(), FN * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_R, 0, FE * sizeof(float)); // Fast GPU fill (replaces std::vector R(E, 0.0f))

    initEdgesKernel<<<gridN, blockSize>>>(num_frames, graph.N, graph.E, d_col_ptr, d_edge_map, d_L_ch, d_Q);

    for (int iter = 1; iter <= max_iter; ++iter)
    {
        checkNodeKernel<<<gridM, blockSize>>>(num_frames, graph.M, graph.E, alpha, d_row_ptr, d_Q, d_R);

        varNodeKernel<<<gridN, blockSize>>>(num_frames, graph.N, graph.E,
                                            d_col_ptr, d_edge_map, d_L_ch, d_R, d_Q, d_c_hat);

        // Reset GPU flag to 0, run syndrome check, then copy back that single 4-byte int to CPU
        cudaMemset(d_any_error, 0, sizeof(int));
        syndromeKernel<<<gridM, blockSize>>>(num_frames, graph.M, graph.N, d_row_ptr, d_col_idx, d_c_hat, d_any_error);

        int any_error = 0;
        cudaMemcpy(&any_error, d_any_error, sizeof(int), cudaMemcpyDeviceToHost);
        if (any_error == 0)
        {
            iters_taken = iter;
            converged_frames = num_frames;
            break;
        }
    }

    cudaMemcpy(h_c_hat.data(), d_c_hat, FN * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    // Extract Info Bits across all frames
    std::vector<uint8_t> all_decoded_payload;
    all_decoded_payload.reserve(static_cast<size_t>(num_frames) * k_act);
    for (int f = 0; f < num_frames; f++)
    {
        size_t base = static_cast<size_t>(f) * graph.N;
        all_decoded_payload.insert(all_decoded_payload.end(),
                                     h_c_hat.begin() + base,
                                     h_c_hat.begin() + base + k_act);
    }

    if (static_cast<int>(all_decoded_payload.size()) > orig_bit_count)
    {
        all_decoded_payload.resize(orig_bit_count);
    }

    std::cout << "Graph: M=" << graph.M << ", N=" << graph.N << ", K=" << graph.K << ", E=" << graph.E << "\n";
    std::cout << "Converged frames: " << converged_frames << " / " << num_frames << "\n";
    std::cout << "Avg iterations  : " << static_cast<double>(iters_taken) << "\n";
    std::cout << "Decoded bits    : " << all_decoded_payload.size() << "\n";

    std::cout << "Total time: " << elapsed_ms << "ms\n";

    // Check accuracy against original raw file
    std::ifstream f_raw(raw_file);
    std::vector<uint8_t> orig_bits;
    while (std::getline(f_raw, line))
    {
        std::stringstream ss(line);
        int bit = 0;
        while (ss >> bit)
        {
            orig_bits.push_back(static_cast<uint8_t>(bit));
        }
    }
    f_raw.close();

    int bit_errors = 0;
    for (int i = 0; i < orig_bit_count; i++)
    {
        if (all_decoded_payload[i] != orig_bits[i])
        {
            bit_errors++;
        }
    }
    std::cout << "Bit errors      : " << bit_errors << " / " << orig_bit_count << "\n";

    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);
    cudaFree(d_col_ptr);
    cudaFree(d_edge_map);
    cudaFree(d_L_ch);
    cudaFree(d_Q);
    cudaFree(d_R);
    cudaFree(d_c_hat);
    cudaFree(d_any_error);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
