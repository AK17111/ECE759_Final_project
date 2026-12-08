#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <random>
#include <cstdint>
#include <chrono>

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
        std::cerr << "Error: Could not open base matrix file " << filename << "\n";
        return false;
    }

    bm.B.clear();
    bm.mb = bm.nb = bm.kb = 0;

    std::string line;
    while (std::getline(file, line))
    {
        std::stringstream ss(line);
        std::vector<int> row;
        int val = 0;
        while (ss >> val)
        {
            row.push_back(val);
        }
        if (!row.empty())
        {
            bm.B.push_back(row);
        }
    }
    file.close();

    if (bm.B.empty())
    {
        std::cerr << "Error: Base matrix file is empty.\n";
        return false;
    }

    bm.mb = static_cast<int>(bm.B.size());
    bm.nb = static_cast<int>(bm.B[0].size());
    bm.kb = bm.nb - bm.mb;

    for (int r = 1; r < bm.mb; r++)
    {
        if (static_cast<int>(bm.B[r].size()) != bm.nb)
        {
            std::cerr << "Error: Inconsistent column count at row " << r << "\n";
            return false;
        }
    }

    return true;
}

// Verify H * c^T == 0 (mod 2) directly from the QC base matrix shifts
bool verifyCodeword(const BaseMatrix& bm, int Z, const std::vector<uint8_t>& codeword)
{
    for (int r = 0; r < bm.mb; r++)
    {
        for (int z = 0; z < Z; z++)
        {
            uint8_t parity = 0;
            for (int c = 0; c < bm.nb; c++)
            {
                int b = bm.B[r][c];
                if (b < 0) continue;
                int s = b % Z;
                int col = c * Z + (z + s) % Z;
                parity ^= codeword[col];
            }
            if (parity != 0)
            {
                return false;
            }
        }
    }
    return true;
}

// Universal GF(2) Systematic QC-LDPC Encoder (works for 5G, Wi-Fi, SSD, or any full-rank H_p)
// Solves H_p * p^T = (H_info * u^T) mod 2 for all frames simultaneously using 64-bit packed Gauss-Jordan.
bool encodeBatchGF2(const BaseMatrix& bm,
                    int Z,
                    const std::vector<std::vector<uint8_t>>& frame_infos,
                    std::vector<std::vector<uint8_t>>& codewords)
{
    int M = bm.mb * Z;
    int N = bm.nb * Z;
    int K = bm.kb * Z;
    int num_frames = static_cast<int>(frame_infos.size());

    int words_H = (M + 63) / 64;
    int words_F = (num_frames + 63) / 64;
    int row_stride = words_H + words_F;

    // Augmented bit-packed matrix [ H_p | S_frames ] of size M x (M + num_frames)
    std::vector<uint64_t> mat(static_cast<size_t>(M) * row_stride, 0ULL);

    // 1. Populate parity submatrix H_p (base columns kb .. nb - 1)
    for (int r = 0; r < bm.mb; r++)
    {
        for (int c = bm.kb; c < bm.nb; c++)
        {
            int b = bm.B[r][c];
            if (b < 0) continue;
            int s = b % Z;
            int col_base = (c - bm.kb) * Z;
            for (int z = 0; z < Z; z++)
            {
                int row = r * Z + z;
                int col = col_base + (z + s) % Z;
                mat[static_cast<size_t>(row) * row_stride + (col >> 6)] |= (1ULL << (col & 63));
            }
        }
    }

    // 2. Compute RHS syndromes S_f = H_info * u_f^T (mod 2) directly into the RHS columns
    for (int f = 0; f < num_frames; f++)
    {
        int fw = words_H + (f >> 6);
        uint64_t fmask = 1ULL << (f & 63);
        const std::vector<uint8_t>& u = frame_infos[f];

        for (int r = 0; r < bm.mb; r++)
        {
            for (int c = 0; c < bm.kb; c++)
            {
                int b = bm.B[r][c];
                if (b < 0) continue;
                int s = b % Z;
                int col_base = c * Z;
                for (int z = 0; z < Z; z++)
                {
                    if (u[col_base + (z + s) % Z])
                    {
                        int row = r * Z + z;
                        mat[static_cast<size_t>(row) * row_stride + fw] ^= fmask;
                    }
                }
            }
        }
    }

    // 3. Bit-packed GF(2) Gauss-Jordan elimination: reduce H_p to I_M
    for (int col = 0; col < M; col++)
    {
        int w_col = col >> 6;
        uint64_t mask_col = 1ULL << (col & 63);

        int pivot_row = -1;
        for (int r = col; r < M; r++)
        {
            if (mat[static_cast<size_t>(r) * row_stride + w_col] & mask_col)
            {
                pivot_row = r;
                break;
            }
        }

        if (pivot_row == -1)
        {
            std::cerr << "Error: Parity submatrix H_p (last M columns) is rank-deficient at col " << col << ".\n";
            return false;
        }

        if (pivot_row != col)
        {
            uint64_t* row_a = &mat[static_cast<size_t>(col) * row_stride];
            uint64_t* row_b = &mat[static_cast<size_t>(pivot_row) * row_stride];
            for (int w = w_col; w < row_stride; w++)
            {
                std::swap(row_a[w], row_b[w]);
            }
        }

        const uint64_t* piv = &mat[static_cast<size_t>(col) * row_stride];
        for (int r = 0; r < M; r++)
        {
            if (r == col) continue;
            uint64_t* dst = &mat[static_cast<size_t>(r) * row_stride];
            if (dst[w_col] & mask_col)
            {
                for (int w = w_col; w < row_stride; w++)
                {
                    dst[w] ^= piv[w];
                }
            }
        }
    }

    // 4. Assemble systematic codewords c = [ u | p ] for every frame
    codewords.assign(num_frames, std::vector<uint8_t>(N, 0));
    for (int f = 0; f < num_frames; f++)
    {
        for (int j = 0; j < K; j++)
        {
            codewords[f][j] = frame_infos[f][j];
        }
        int fw = words_H + (f >> 6);
        int fb = f & 63;
        for (int m = 0; m < M; m++)
        {
            codewords[f][K + m] = static_cast<uint8_t>((mat[static_cast<size_t>(m) * row_stride + fw] >> fb) & 1ULL);
        }
    }

    return true;
}

int main(int argc, char* argv[])
{
    if (argc < 5)
    {
        std::cerr << "Usage: " << argv[0] << " <bg_file> <Z> <raw_bits_file> <out_llr_file> [sigma]\n";
        return 1;
    }

    std::string bg_file  = argv[1];
    int Z                = std::stoi(argv[2]);
    std::string raw_file = argv[3];
    std::string out_file = argv[4];
    double sigma         = (argc >= 6) ? std::stod(argv[5]) : 0.7;

    if (Z <= 0 || sigma <= 0.0)
    {
        std::cerr << "Error: Z and sigma must be positive.\n";
        return 1;
    }

    BaseMatrix bm;
    if (!loadBaseMatrix(bg_file, bm)) return 1;

    int M = bm.mb * Z;
    int N = bm.nb * Z;
    int K = bm.kb * Z;
    if (K <= 0)
    {
        std::cerr << "Error: Base matrix has non-positive information columns (kb=" << bm.kb << ").\n";
        return 1;
    }

    // Read raw input bits (same getline + stringstream format)
    std::ifstream f_raw(raw_file);
    if (!f_raw.is_open())
    {
        std::cerr << "Error: Could not open raw input file " << raw_file << "\n";
        return 1;
    }
    std::vector<uint8_t> raw_bits;
    std::string line;
    while (std::getline(f_raw, line))
    {
        std::stringstream ss(line);
        int bit = 0;
        while (ss >> bit)
        {
            raw_bits.push_back(static_cast<uint8_t>(bit & 1));
        }
    }
    f_raw.close();

    if (raw_bits.empty())
    {
        std::cerr << "Error: Raw input file is empty.\n";
        return 1;
    }

    size_t total_bits = raw_bits.size();
    size_t num_frames = (total_bits + static_cast<size_t>(K) - 1) / static_cast<size_t>(K);

    // Chunk raw bits into K-bit frames (zero-pad final frame if needed)
    std::vector<std::vector<uint8_t>> frame_infos(num_frames, std::vector<uint8_t>(K, 0));
    for (size_t f = 0; f < num_frames; f++)
    {
        for (int i = 0; i < K; i++)
        {
            size_t idx = f * static_cast<size_t>(K) + static_cast<size_t>(i);
            if (idx < total_bits)
            {
                frame_infos[f][i] = raw_bits[idx];
            }
        }
    }

    auto t_start = std::chrono::high_resolution_clock::now();

    std::vector<std::vector<uint8_t>> codewords;
    if (!encodeBatchGF2(bm, Z, frame_infos, codewords))
    {
        return 1;
    }

    for (size_t f = 0; f < num_frames; f++)
    {
        if (!verifyCodeword(bm, Z, codewords[f]))
        {
            std::cerr << "Error: Syndrome H * c^T == 0 check failed on frame " << f << "!\n";
            return 1;
        }
    }

    auto t_enc_end = std::chrono::high_resolution_clock::now();
    double encode_ms = std::chrono::duration<double, std::milli>(t_enc_end - t_start).count();

    // BPSK Modulation (0 -> +1.0, 1 -> -1.0) + AWGN Noise + LLR Conversion
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> awgn(0.0, sigma);
    double variance = sigma * sigma;

    std::ofstream f_out(out_file);
    if (!f_out.is_open())
    {
        std::cerr << "Error: Could not write to output LLR file " << out_file << "\n";
        return 1;
    }

    f_out << num_frames << " " << N << " " << total_bits << "\n";
    for (size_t f = 0; f < num_frames; f++)
    {
        for (int j = 0; j < N; j++)
        {
            double voltage = (codewords[f][j] == 0) ? 1.0 : -1.0;
            double received = voltage + awgn(gen);
            float llr = static_cast<float>((2.0 * received) / variance);
            f_out << llr << (j == N - 1 ? "" : " ");
        }
        f_out << "\n";
    }
    f_out.close();

    std::cout << "Encoded " << total_bits << " bits across " << num_frames << " frame(s) "
              << "(M=" << M << ", N=" << N << ", K=" << K << ", sigma=" << sigma << ")\n";
    std::cout << "Verified H*c^T == 0 (mod 2) on all frames in " << encode_ms << " ms.\n";
    std::cout << "Saved LLRs to " << out_file << "\n";

    return 0;
}
