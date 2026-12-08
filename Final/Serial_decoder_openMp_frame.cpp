#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdint>
#include <chrono>

//OpenMp implementaiton here
#include <omp.h>

using std::chrono::high_resolution_clock;
using std::chrono::duration;

//Read the QC base matrix (B) 
struct BaseMatrix {
    int mb = 0;
    int nb = 0;
    int kb = 0;
    std::vector<std::vector<int>> B;
};

//used const so that we do not emd up modifying by mistake the base matrix.
bool loadBaseMatrix(const std::string& filename, BaseMatrix& bm)
{
   std::ifstream file(filename); //open tht file which has the QC H matrix 
   
   //check if the file is open or not, or else give an error
   if(!file.is_open())
   {
    std::cerr << "Error: Could not open the input base file " << filename << "\n";
    return false;
   }

   //clear the matrix B if it was used before, empties all the elements
   bm.B.clear();
   bm.kb = bm.mb = bm.nb = 0;

   std::string line;
   while (std::getline(file,line)) //read the file line by line
   {
        std::stringstream ss(line);
        std::vector<int> row; //push all the integers to this vector
        int val;

        while (ss >> val)
        {
            row.push_back(val); //fill the row with integers in the file
        }

        if(!row.empty())
        {
            bm.B.push_back(row); //add this one row in the 2D matrix
        }
   }

   if(bm.B.empty())
   {
    std::cerr <<"Error base matrix file is empty. \n";
    return false;
   }

   bm.mb = static_cast<int>(bm.B.size());       //number of base parity equations (no of rows of B) 
   bm.nb = static_cast<int>(bm.B[0].size());    //number of variable bit blocks full codeword  (no of columns)
   bm.kb = bm.nb-bm.mb;                         //The actual information block is here.. total noumber of k

   return true;
}

struct Edge {
    int m; //check node or rows
    int n; //varaible node or columns
};

//Now once we read the compacted base matrix we have to expand this to a full size QC-H amtrix 
//based on the value Z

bool expandBaseMatrix(const BaseMatrix& Bm, int Z, int& M, int& N, int& K, std::vector<Edge>& Edges)
{
    if (!(Z > 0))
    {   
        std::cerr << "The value of Z should be non 0. \n";
        return false;
    }
    
    Edges.clear();

    M = Bm.mb * Z;
    N = Bm.nb * Z;
    K = Bm.kb * Z;

    for(int i = 0; i < Bm.mb; i++)
    {
        for(int j = 0; j < Bm.nb; j++)
        {
            int b = Bm.B[i][j];
            if (b < 0) //skip the -1's as they are for 0 matrix
            {
                continue;
            }
            else
            {   
                //Shift calculation in the identity matrix
                int s = b % Z; //modules will give you the reminder of this
            for (int z = 0; z < Z; z++)
            {
                int m = i * Z + z; //rownumber * Z + z
                int n = j * Z + (z + s) % Z; 
                Edges.push_back({m,n});
            }
            }
        }
    }
    return true;
}

//Now we have the expanded H matrix, from here we cant to construct a Tanner graph
//You will say isnt H matrix and Tanner graph both the same, yes, just the represnetation is 
//different. Your Edges E has the coordinates where the value is 1 rest all are 0's.
//m deontes the row and n denotes the column.. 

//CSR or compressed Sparse row.. compact way to store a matrix (mostly zero)
//H = 16 192 * 23, 936 which is huge.
// we will use both CSR and CSC and TannerGraph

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
    //Build CSR out of the "Edge"
    if(M <= 0 || N <=0 || edges.empty())
    {
        std::cerr << "Error: Invalid dimentsions or empty edge list. \n";
        return false;
    }
    graph.M = M; //add the number of check nodes here. the normal readed in B*M
    graph.N = N; //add the number of variable nodes here. same here 
    graph.K = K; //The general number of playload, input data.
    graph.E = static_cast<int>(edges.size()); //the length of the number of connections.
    
    std::vector<int> row_counts(M, 0); //vector with the length M all 0's
    //ranges based looping through the edges, edge is one element of it.
    for(const auto& edge : edges)
    {
        //for each type of M we want to know what is the count for it, for example
        //for edge 0 which is row 0 how many times 1 comes into it, in one row how many 1's
        row_counts[edge.m]++;
    }

    //row start offsest in CSR, in your column index after how many entires the next row will come up
    graph.row_ptr.assign(M+1,0);  //again a vector with M+1 entries all 0s

    //Starts with 0 for the first row and then as the number of 1's in each row increase
    //The value increases.
    for(int m = 0; m < M; m++)
    {
        graph.row_ptr[m + 1] = graph.row_ptr[m] + row_counts[m];
    }

    //Let us start with column index
    //col index will have the position of 1's in each row and the next row start will be known from the row ptr.
    graph.col_idx.assign(graph.E,0); //length will be equal to the lenght of Edge.
    std::vector<int> row_cursor = graph.row_ptr;
    for (const auto& edge: edges)
    {
        graph.col_idx[row_cursor[edge.m]++] = edge.n;
    }

    //we have the answer for check bits m, like all the positions in the row m are next to each other
    //in the CSR (col_idx strcutrue and when it ends is denoted by the row_ptr)
    //Let us go for CSC
    //Which will look that each bit, in what all checks it is participating.

    std::vector<int> col_counts(N,0); //here the n is n(base array)*Z
    for(int e=0; e < graph.E; e++)
    {
        //e goes from 0 to final element then at each of it, no of entries of that perticular column is extracted
        col_counts[graph.col_idx[e]]++;
    }

    graph.col_ptr.assign(N+1,0);
    for(int n = 0; n < N; n++)
    {
        graph.col_ptr[n+1] = graph.col_ptr[n] + col_counts[n];
    }

    //Fill the Edge map
    graph.edge_map.assign(graph.E, 0);
    std::vector<int> col_cursor = graph.col_ptr;

    for (int e = 0; e < graph.E; e++)
    {
        int n = graph.col_idx[e];
        graph.edge_map[col_cursor[n]++] = e;
    }
    //edge grpah is like a unique ID 

    return true;
}

struct RateMatchConfig {
    int num_punctured_front = 0; //this is if the code or B matrix is for 5G if 1
    //0 for normal Wifi or unpunctured test.
    //if one of our messages is less than the max number of bits per frame, we go with K actual 
    //rather than going with the K calculated from the kb*Z
    //Then put the rest of the remining bits as 0
    int K_actual = 0;

    float filler_llr = 100.0f; //denoting 0 for sure.
};


bool conditionChannelLLRs(const TannerGraph& graph, const RateMatchConfig& cfg, const std::vector<float>& rx_llrs,std::vector<float>& L_ch)
{
    L_ch.assign(graph.N, 0.0f);

    int k_act = (cfg.K_actual > 0 && cfg.K_actual <= graph.K) ? cfg.K_actual : graph.K;

    //if the k_act is less than the graph.K then only this will be taken into cosideration
    //and th
    for (int n = k_act; n < graph.K; n++)
    {
        L_ch[n] = cfg.filler_llr;
    }

    size_t rx_idx = 0;
    for(int n = 0; n < graph.N; n++)
    {
        if(n<cfg.num_punctured_front)
        {
            continue; //if 5g the first 2*Z columns are keep unknown 0.0f
        }

        if(n >= k_act && n < graph.K)
        {
            continue; // if the values are less then let us keep it at 100.0f
        }

        if(rx_idx >= rx_llrs.size())
        {
            break;
        }

        L_ch[n] = rx_llrs[rx_idx++]; //rest all the bits put it inside L_ch
    }

    return true;

}
//Finally decoding

struct DecodeResult{
    bool converged = false;
    int iterations_taken = 0;
    std::vector<uint8_t> c_hat; //
};

//Let us write a funciton to decode one frame and then repeat is multiple times as required
//Inline will copy the entire codeline during compilation.
inline int signVal(float val) 
{
    return (val >= 0.0f) ? 1 : -1;
}

struct DecoderWorkspace {
    std::vector<float> Q;
    std::vector<float> R;
    std::vector<float> L_post;
    std::vector<uint8_t> c_hat;
    std::vector<float> L_ch;
};

DecodeResult decodeSingleFrame(const TannerGraph& graph, const std::vector<float>& L_ch, int max_iter, float alpha, DecoderWorkspace& ws)
{
    ws.Q.resize(graph.E);
    ws.R.assign(graph.E, 0.0f);
    ws.L_post.resize(graph.N);
    ws.c_hat.resize(graph.N);

    //Variable bit to check node (reusing thread-private workspace buffers)
    std::vector<float>& Q = ws.Q;

    //Check bit to variable bit transfer
    std::vector<float>& R = ws.R;

    //Posterior LLR
    std::vector<float>& L_post = ws.L_post;

    //Final output
    std::vector<uint8_t>& c_hat = ws.c_hat;

    for(int n = 0; n < graph.N; n++)
    {
        for (int k = graph.col_ptr[n]; k < graph.col_ptr[n+1]; k++)
        {
            int e = graph.edge_map[k];
            Q[e] = L_ch[n];
        }
    }


    for(int iter = 1; iter <= max_iter; ++iter)
    {
        // Horizontal Step: Check-Node Update (CSR row by row)
        for (int m = 0; m < graph.M; m++) //Passsing through each and every row.
        {
            //Consider 0 and +1 and 1 as -1
            //Magnitude indicates the confidence.
            int start = graph.row_ptr[m]; //This is the start of the row
            int end = graph.row_ptr[m + 1]; //This is the end of the row

            // Pass 1: find overall sign product, smallest (min1), and second-smallest (min2) magnitudes
            int total_sign = 1;
            float min1 = 1e9f, min2 = 1e9f;
            int min1_edge = -1;


            for (int e = start; e < end; e++)
            {
                float val = Q[e];
                total_sign *= signVal(val); //return (val >= 0.0f) ? 1 : -1;
                float mag = std::fabs(val); 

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

            // Pass 2: write extrinsic check-to-variable messages R[e]
            //alpha -> normalizing factor
            for (int e = start; e < end; e++)
            {
                int out_sign = total_sign * signVal(Q[e]);
                float out_mag = (e == min1_edge) ? min2 : min1;
                R[e] = alpha * out_sign * out_mag; //Value back transfered from the check to the variable.
            }
        }

        // Vertical Step (Variable-Node Update)
        for (int n = 0; n < graph.N; n++)
        {
            float sum = L_ch[n];
            for (int k = graph.col_ptr[n]; k < graph.col_ptr[n + 1]; k++)
            {
                int e = graph.edge_map[k];
                sum += R[e];
            }
            L_post[n] = sum;

            for (int k = graph.col_ptr[n]; k < graph.col_ptr[n + 1]; k++)
            {
                int e = graph.edge_map[k];
                Q[e] = sum - R[e];
            }

            // Stage 7 (Part A): Hard Decision (negative LLR => bit 1, else 0)
            c_hat[n] = (sum < 0.0f) ? 1 : 0;
        }

        //Syndrome Check
        bool all_satisfied = true;
        for (int m = 0; m < graph.M; m++)
        {
            uint8_t parity = 0;
            for (int e = graph.row_ptr[m]; e < graph.row_ptr[m + 1]; e++)
            {
                parity ^= c_hat[graph.col_idx[e]];
            }
            if (parity != 0)
            {
                all_satisfied = false;
                break; // Early exit on first violated parity equation
            }
        }

        if (all_satisfied)
        {
            return {true, iter, c_hat};
        }
    }
    
    return {false, max_iter, c_hat};
}

// Stage 8: Information Bit Extraction
// Slices the systematic payload bits [0 .. k_act - 1], discarding parity and shortened filler bits.
std::vector<uint8_t> extractInfoBits(const TannerGraph& graph, const RateMatchConfig& cfg, const std::vector<uint8_t>& c_hat)
{
    int k_act = (cfg.K_actual > 0 && cfg.K_actual <= graph.K) ? cfg.K_actual : graph.K;
    if (static_cast<int>(c_hat.size()) < k_act)
    {
        return {};
    }
    return std::vector<uint8_t>(c_hat.begin(), c_hat.begin() + k_act);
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

    high_resolution_clock::time_point start;
    high_resolution_clock::time_point end;
    duration<double, std::milli> duration_sec;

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

    std::vector<uint8_t> all_decoded_payload(static_cast<size_t>(num_frames) * k_act, 0);
    
    int converged_frames = 0;
    int total_iters = 0;

    start = high_resolution_clock::now();
    #pragma omp parallel
    {
        DecoderWorkspace ws;
        ws.Q.resize(graph.E);
        ws.R.resize(graph.E);
        ws.L_post.resize(graph.N);
        ws.c_hat.resize(graph.N);
        ws.L_ch.resize(graph.N);

        #pragma omp for schedule(dynamic, 1)
        for (int f = 0; f < num_frames; f++)
        {
            conditionChannelLLRs(graph, cfg, all_rx_llrs[f], ws.L_ch);

            DecodeResult res = decodeSingleFrame(graph, ws.L_ch, max_iter, alpha, ws);
            if (res.converged)
            {
                #pragma omp atomic
                converged_frames++;
            }
            #pragma omp atomic
            total_iters += res.iterations_taken;

            std::vector<uint8_t> u_hat = extractInfoBits(graph, cfg, res.c_hat);
            size_t base = static_cast<size_t>(f) * static_cast<size_t>(k_act);
            for (int i = 0; i < static_cast<int>(u_hat.size()); i++)
            {
                all_decoded_payload[base + i] = u_hat[i];
            }
        }
    }
    end = high_resolution_clock::now();

    if (static_cast<int>(all_decoded_payload.size()) > orig_bit_count)
    {
        all_decoded_payload.resize(orig_bit_count);
    }

    std::cout << "Graph: M=" << graph.M << ", N=" << graph.N << ", K=" << graph.K << ", E=" << graph.E << "\n";
    std::cout << "Converged frames: " << converged_frames << " / " << num_frames << "\n";
    std::cout << "Avg iterations  : " << static_cast<double>(total_iters) / num_frames << "\n";
    std::cout << "Decoded bits    : " << all_decoded_payload.size() << "\n";
    
    duration_sec = std::chrono::duration_cast<duration<double, std::milli>>(end - start);
    std::cout << "Total time: " << duration_sec.count() << "ms\n";


    //now check with the original raw file for accuracy.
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

    return 0;
}


