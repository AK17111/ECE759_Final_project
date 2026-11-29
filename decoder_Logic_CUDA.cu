/*
   In this CUDA version of the LDPC decoder, each loop over checks or bits in the serial code becomes a kernel. 
   The main idea is, one thread does one pass of that loop so all codewords are decoded at the same time.
   The CPU will launch the kernels one after another and the GPU will finish each kernel before starting the next.
   hence we don't need  __syncthreads() in this module.
   In this module, we are using global memory. We plan on designing a version with the concepts of shared memory in next step.

    Resuing these array names as in the serial version decoder.cpp 
    llr      : channel score of every bit (negative = 1, positive = 0) 
    v2c      : bit to check messages, one per edge
    c2v      : check's advice on each edge to its bit
    chk_ptr  : check c looks at edges chk_ptr[c] to chk_ptr[c+1]-1 
    edge_var : edge e belongs to bit edge_var[e]
    var_ptr  : bit b's edges are listed in var_edge[var_ptr[b] to var_ptr[b+1]-1]
    var_edge : list of edge numbers, bit by bit
*/

#include <cstdio>
#include <cfloat> //for FLT_MAX
#include <cuda.h>
#include "ldpc.hpp"

/* send_own_score_kernel: The very first message, every bit tells each of its checks its own channel score,
since no checks or bits have sent information to one another yet. One thread per edge copies its bit's score onto its edge.
Since each bit has 3 edges, a bit's score is copied 3 times */

__global__ void send_own_score_kernel(int total_codewords, int bits_per_codeword, int edges_per_codeword,
                                      const int* edge_var, const float* llr, float* v2c)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x; 
    if (id < total_codewords * edges_per_codeword)  //extra threads will sit idle
    {
        

        int codeword_num = id / edges_per_codeword; //tells which codeword this edge belongs to
        int edge_num = id % edges_per_codeword;     //tells which edge in that codeword
        int bit_num = edge_var[edge_num];           //tells which bit this edge belongs to

/*
    llr holds one score per bit, for all codewords back to back in one long array.
    Each codeword takes bits_per_codeword = 2048 slots
    For eg , 
        codeword 0 takes slots    0 to 2047
        codeword 1 takes slots 2048 to 4095
        So codeword k's scores start at k × 2048. That's what codeword_num * bits_per_codeword computes.
        Then we add bit_num to reach this particular bit's score, and copy it onto this edge.
    
*/
        
        v2c[id] = llr[codeword_num * bits_per_codeword + bit_num];
    }
}


/* 
   guess_from_own_score_kernel: make the first guess for every bit from its channel score alone.
   negative score says the bit is likely 1, positive score says the bit is likely 0. 
   One thread works per bit
*/
__global__ void guess_from_own_score_kernel(int total_codewords, int bits_per_codeword,
                                           const float* llr, uint8_t* bits)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x; 
    if (id < total_codewords * bits_per_codeword)  
    {
        bits[id] = llr[id] < 0.0f; //1 if the score is negative, else 0
    }
}


/* 
   check_kernel : each check sends advice to each of its bits.
   Advice to a bit is based only on the other bits of that check, excluding the bit itself, to keep an even number of 1's in the group.
   Measurement of how sure the advice is the weakest other bit's confidence, times scaling_factor 0.75
   One thread per check. Pass 1 looks at all of the check's messages to find
   the smallest and second-smallest confidence, who had the smallest, and how many bits say they are 1 (negative scores)
   The 2nd pass uses this info to write each bit's advice.
   the bit that had the smallest gets the second smallest, and each bit's own vote is subtracted.
*/ 
__global__ void check_kernel(int total_codewords, int checks_per_codeword, int edges_per_codeword,
                             const int* chk_ptr, const float* v2c_all, float* c2v_all,
                             float scaling_factor, const int* done)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x; 
    if (id < total_codewords * checks_per_codeword) 
    {
        int codeword_num = id / checks_per_codeword; 
        int check_num = id % checks_per_codeword;   

        if (done[codeword_num] == 0) 
        {
            /*
               v2c_all and c2v_all hold one message per edge, for all codewords back to back
               Each codeword takes edges_per_codeword = 6144 slots (2048 bits × 3 edges per bit)
               So codeword 0 takes slots 0 to 6143 and codeword 1 takes from slots 6144 and so on 
               So codeword k's messages start at k × 6144
               After that, v2c[edge] and c2v[edge] mean "this edge of this codeword", so the
               edge numbers from chk_ptr can be used directly
            */

            //v2c: what each bit told a particular check about itself
            const float* v2c = v2c_all + codeword_num * edges_per_codeword;
            //c2v: the advice a particular check sends back to each of its bits
            float* c2v = c2v_all + codeword_num * edges_per_codeword;

            int first_edge = chk_ptr[check_num];   //check's first edge
            int end_edge = chk_ptr[check_num + 1]; //one past its last edge

            //pass 1: look at all messages once
            //we use FLT_MAX here because it is bigger than any real confidence value
            //as a result, the first real confidence value will always replace it

            float smallest = FLT_MAX;        //smallest confidence so far
            float second_smallest = FLT_MAX; //second smallest so far
            int smallest_edge = -1;          //edge that had the smallest
            int count_ones = 0;              //how many bits say they are 1 
            for (int edge = first_edge; edge < end_edge; edge++)
            {
                float message = v2c[edge];         //what this bit told the check
                float confidence = fabsf(message); //how sure, ignoring the sign
                if (message < 0.0f)
                {
                    count_ones = count_ones + 1;
                }
                if (confidence < smallest)
                {
                    second_smallest = smallest;
                    smallest = confidence;
                    smallest_edge = edge;
                }
                else if (confidence < second_smallest)
                {
                    second_smallest = confidence;
                }
            }

            //pass 2: write the advice on each edge
            for (int edge = first_edge; edge < end_edge; edge++)
            {
                float advice_size; //how sure the advice is
                if (edge == smallest_edge)
                {
                    advice_size = scaling_factor * second_smallest;
                }
                else
                {
                    advice_size = scaling_factor * smallest;
                }

                //count the 1s among the OTHER bits by excluding thebit's own vote
                int this_bit_vote = (v2c[edge] < 0.0f); 
                int ones_among_others = count_ones - this_bit_vote; 
                //%2 because we want to check odd or even number of 1's 
                int others_are_odd = ones_among_others % 2; 
                if (others_are_odd == 1)
                {
                    c2v[edge] = -advice_size;   //advice to be 1 
                }
                else
                {
                    c2v[edge] = advice_size;    //advice to be 0
                }
            }
        }
    }
}


// bit_kernel : One thread per bit
/* This handles the messages sent by each bit to the checks. Each bit adds its own channel score and all the advice it
received. It sends each check an updated message which is its total minus what that check told it since a check must never hear
its own advice echoed back
*/
__global__ void bit_kernel(int total_codewords, int bits_per_codeword, int edges_per_codeword,
                           const int* var_ptr, const int* var_edge,
                           const float* llr, const float* c2v_all, float* v2c_all,
                           uint8_t* bits, const int* done)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x; 
    if (id < total_codewords * bits_per_codeword) 
    {
        int codeword_num = id / bits_per_codeword; 
        int bit_num = id % bits_per_codeword;     

        if (done[codeword_num] == 0) 
        {
            
            const float* c2v = c2v_all + codeword_num * edges_per_codeword; //advice received by this codeword's bits 
            float* v2c = v2c_all + codeword_num * edges_per_codeword;       //messages this codeword's bits send back 

            
            int list_start = var_ptr[bit_num];   //position in var_edge where a bit's edge numbers start
            int list_end = var_ptr[bit_num + 1]; //one past this bit's last position

            float total_score = llr[id];
            for (int pos = list_start; pos < list_end; pos++)
            {
                int edge = var_edge[pos]; 
                total_score = total_score + c2v[edge];
            }

            bits[id] = total_score < 0.0f; //new guess

            for (int pos = list_start; pos < list_end; pos++)
            {
                int edge = var_edge[pos];
                v2c[edge] = total_score - c2v[edge];
            }
        }
    }
}


// syndrome_kernel: checks every rule against the current guesses. 
// If the rule is broken, and whole codeword is marked bad for that round
// One thread per check
__global__ void syndrome_kernel(int total_codewords, int checks_per_codeword, int bits_per_codeword,
                                const int* chk_ptr, const int* edge_var,
                                const uint8_t* bits_all, int* bad, const int* done)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x; 
    if (id < total_codewords * checks_per_codeword) 
    {
        int codeword_num = id / checks_per_codeword; 
        int check_num = id % checks_per_codeword;    

        if (done[codeword_num] == 0) 
        {
            //all codewords' guesses are back to back
            const uint8_t* bits = bits_all + codeword_num * bits_per_codeword; //points to the particular codeword's guesses

            int first_edge = chk_ptr[check_num];   //this check's first edge
            int end_edge = chk_ptr[check_num + 1]; //one past its last edge

            int count_ones = 0; //how many of this check's bits are currently guessed as 1
            for (int edge = first_edge; edge < end_edge; edge++)
            {
                int bit_num = edge_var[edge]; //the bit on this edge
                count_ones = count_ones + bits[bit_num];
            }

            //odd number of 1s (% 2 == 1) -> this rule is broken -> the codeword is not done yet
            if (count_ones % 2 == 1)
            {
                bad[codeword_num] = 1;
            }
        }
    }
}


/* finish_kernel: one thread per codeword. If no check marked the codeword bad this
  round, that means every rule holds so mark it done and record how many
  rounds it needed. Then reset bad[] for the next round */

__global__ void finish_kernel(int total_codewords, int round, int* bad, int* done, int* iters)
{
    int codeword_num = blockIdx.x * blockDim.x + threadIdx.x; //one thread per codeword
    if (codeword_num < total_codewords)
    {
        if (done[codeword_num] == 0 && bad[codeword_num] == 0)
        {
            done[codeword_num] = 1;
            iters[codeword_num] = round;
        }
        bad[codeword_num] = 0;
    }
}


// decode_batch_cuda: the main function that decodes a batch of codewords on the GPU
void decode_batch_cuda(const LdpcCode& code, int total_codewords, const float* llr, uint8_t* bits,
                       int* iters, const DecodeParams& p)
{
    int bits_per_codeword = code.n;            //2048
    int checks_per_codeword = code.m;          //1024
    int edges_per_codeword = code.num_edges(); //6144

    int total_bits = total_codewords * bits_per_codeword;
    int total_edges = total_codewords * edges_per_codeword;
    int total_checks = total_codewords * checks_per_codeword;

    int threads_per_block = 256;
    int num_blocks_edges = (total_edges + threads_per_block - 1) / threads_per_block;
    int num_blocks_bits = (total_bits + threads_per_block - 1) / threads_per_block;
    int num_blocks_checks = (total_checks + threads_per_block - 1) / threads_per_block;
    int num_blocks_codewords = (total_codewords + threads_per_block - 1) / threads_per_block;

    //creating arrays in GPU
    int* device_chk_ptr;  //graph
    int* device_edge_var;
    int* device_var_ptr;
    int* device_var_edge;
    float* device_llr;    
    float* device_v2c;    
    float* device_c2v;    
    uint8_t* device_bits; //current guesses
    int* device_bad;      //per codeword: 1 if a rule is broken this round
    int* device_done;     //per codeword: 1 if already decoded
    int* device_iters;    //per codeword: rounds needed
    cudaMalloc(&device_chk_ptr, (checks_per_codeword + 1) * sizeof(int));
    cudaMalloc(&device_edge_var, edges_per_codeword * sizeof(int));
    cudaMalloc(&device_var_ptr, (bits_per_codeword + 1) * sizeof(int));
    cudaMalloc(&device_var_edge, edges_per_codeword * sizeof(int));
    cudaMalloc(&device_llr, total_bits * sizeof(float));
    cudaMalloc(&device_v2c, total_edges * sizeof(float));
    cudaMalloc(&device_c2v, total_edges * sizeof(float));
    cudaMalloc(&device_bits, total_bits * sizeof(uint8_t));
    cudaMalloc(&device_bad, total_codewords * sizeof(int));
    cudaMalloc(&device_done, total_codewords * sizeof(int));
    cudaMalloc(&device_iters, total_codewords * sizeof(int));

    //copy data from CPU to GPU
    cudaMemcpy(device_chk_ptr, code.chk_ptr.data(), (checks_per_codeword + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_edge_var, code.edge_var.data(), edges_per_codeword * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_var_ptr, code.var_ptr.data(), (bits_per_codeword + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_var_edge, code.var_edge.data(), edges_per_codeword * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_llr, llr, total_bits * sizeof(float), cudaMemcpyHostToDevice);

    //starting values: nothing bad or done yet.
    // a codeword that never finishes used all rounds
    std::vector<int> host_iters(total_codewords, p.max_iters);
    cudaMemset(device_bad, 0, total_codewords * sizeof(int));
    cudaMemset(device_done, 0, total_codewords * sizeof(int));
    cudaMemcpy(device_iters, host_iters.data(), total_codewords * sizeof(int), cudaMemcpyHostToDevice);

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    //start the messages and make the first guesses
    send_own_score_kernel<<<num_blocks_edges, threads_per_block>>>(total_codewords, bits_per_codeword, edges_per_codeword,
                                                                   device_edge_var, device_llr, device_v2c);
    guess_from_own_score_kernel<<<num_blocks_bits, threads_per_block>>>(total_codewords, bits_per_codeword,
                                                                        device_llr, device_bits);

    //codewords that arrived with no mistakes are done after 0 rounds
    if (p.early_stop)
    {
        syndrome_kernel<<<num_blocks_checks, threads_per_block>>>(total_codewords, checks_per_codeword, bits_per_codeword,
                                                                  device_chk_ptr, device_edge_var, device_bits,
                                                                  device_bad, device_done);
        finish_kernel<<<num_blocks_codewords, threads_per_block>>>(total_codewords, 0, device_bad, device_done, device_iters);
    }

    //the rounds: check step, bit step, then early stop
    for (int round = 1; round <= p.max_iters; round++)
    {
        check_kernel<<<num_blocks_checks, threads_per_block>>>(total_codewords, checks_per_codeword, edges_per_codeword,
            device_chk_ptr, device_v2c, device_c2v, p.alpha, device_done); //p.alpha = scaling_factor
        bit_kernel<<<num_blocks_bits, threads_per_block>>>(total_codewords, bits_per_codeword, edges_per_codeword,
            device_var_ptr, device_var_edge, device_llr, device_c2v, device_v2c, device_bits, device_done);
        if (p.early_stop)
        {
            syndrome_kernel<<<num_blocks_checks, threads_per_block>>>(total_codewords, checks_per_codeword, bits_per_codeword,
            device_chk_ptr, device_edge_var, device_bits, device_bad, device_done);

            finish_kernel<<<num_blocks_codewords, threads_per_block>>>(total_codewords, round, device_bad, device_done, device_iters);
        }
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop); 
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    std::printf("GPU kernels time: %f ms\n", ms);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaDeviceSynchronize(); 

    //Device to host
    cudaMemcpy(bits, device_bits, total_bits * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(iters, device_iters, total_codewords * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(device_chk_ptr);
    cudaFree(device_edge_var);
    cudaFree(device_var_ptr);
    cudaFree(device_var_edge);
    cudaFree(device_llr);
    cudaFree(device_v2c);
    cudaFree(device_c2v);
    cudaFree(device_bits);
    cudaFree(device_bad);
    cudaFree(device_done);
    cudaFree(device_iters);
}