#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -J ldpc_cuda
#SBATCH -o ldpc_cuda.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1

module load nvidia/cuda

nvcc main_CUDA.cpp ldpc_code.cpp channel.cpp decoder.cpp decoder_Logic_CUDA.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 --fmad=false -o ldpc_cuda

mkdir -p data results

# Part 1: decode one test file
./ldpc_cuda genframes --code codes/peg_2048_3_6.alist --ebno 1.75 --frames 1000 --out data/n2048_1.75dB.bin
./ldpc_cuda decode --code codes/peg_2048_3_6.alist --in data/n2048_1.75dB.bin --repeat 3 --out results/cuda_n2048_1.75dB.dec

# Part 2: error rate and speed for each code length
rm -f results/cuda_sweep.csv
./ldpc_cuda sweep --code codes/peg_96_3_6.alist --sweep 0.5:0.5:4.0 --frames 20000 --repeat 3 --csv results/cuda_sweep.csv
for n in 2048 4096 8192
do
    ./ldpc_cuda sweep --code codes/peg_${n}_3_6.alist --sweep 0.5:0.25:2.5 --frames $((4096000 / n)) --repeat 3 --csv results/cuda_sweep.csv
done
