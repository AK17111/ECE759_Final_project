# ECE759_Final_project
#########
### This project is structured in branches, each branch describing different contributions and work.
#########

LDPC decoder recovers corrupted data by iteratively passing probability messages between bit nodes and parity-check nodes on a sparse graph until every parity constraint is satisfied or till max iterations are completed.

Through this project, we are trying to create faster LDPC software decoders that can be used where more flexibility in decoding different types of signals is needed, or where LDPC software decoders are preferred. 

A single GPU can decode many users' codewords at the same time, which is exactly the codeword-level parallelism proposed. We are also exploring parallelism within a codeword.

Per member/branch contribution:
  1) Armaan Kanchan (Branches: **[armaan-serial](https://github.com/AK17111/ECE759_Final_project/tree/armaan-serial)** and **[parallel-openmp](https://github.com/AK17111/ECE759_Final_project/tree/parallel-openmp)**): serial decoder framework for regular codes (PEG code construction, systematic encoder, AWGN channel and LLR generation, CSR graph representation, normalized min-sum decoder, unit tests); OpenMP decoder and the static versus dynamic scheduling study.
          
  3) Ridhi Lahon (Branch: **[parallel_CUDA](https://github.com/AK17111/ECE759_Final_project/tree/parallel_CUDA)**): CUDA decoder for regular codes, including the kernel design for the initialization, check, bit, syndrome and termination steps across all codewords of a batch, and early skipping of finished codewords; floating-point settings that match the CPU results; Euler GPU job scripts; and the CUDA error-rate, speedup and throughput results and plots.
     
  5) Pratik Khandelwal(Branch: **[pratik-serial-code](https://github.com/AK17111/ECE759_Final_project/tree/pratik-serial-code)**)(final folder): Serial decoder for irregular quasicyclic codes, including base-matrix expansion and CSR/CSC storage; OpenMP variants for irregular codes (guided scheduling, in-frame versus per-frame parallelism) and their evaluation; CUDA frame-batch decoder for irregular codes and its evaluation against serial and OpenMP.

More detailed description in each of the branches.
