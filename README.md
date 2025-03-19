# secp256k1 RISC Processor

## About

This repository contains the HLS C++ Kernel implementations for BPAP, a RISC-Like Processor for Elliptic Curve Cryptography Point Addition, and the HLS C++ kernel for the Point Multiplication Scheduler.

The kernels are implemented for the secp256k1 curve. The `bin/` folder contains the `xclbins` for both point addition and point multiplication kernels for multiple point batch configurations. The `bin/PADD` and `bin/PMUL` contain the best performing designs. All designs are implemented on the AMD Alveo U55C FPGA.

Our best BPAP-Point Adder design, clocked at 385 MHz, reached an average of 3,444,480 point additions per second. Our best Point Multiplication confguration, clocked at 320MHz, reached an average throughput of 9108 point multiplications per second.

This work was supported in part by AMD under the Heterogeneous Accelerated Compute Clusters (HACC) program (formerly known as the XACC program - Xilinx Adaptive Compute Cluster program). We would like to thank them for providing us access to the Alveo U250 platform.

## Publications

For more detailed information and paper reference, please refer to the following paper:
`Rares Ifrim and Decebal Popescu, "BPAP: FPGA Design of a RISC-Like Processor for Elliptic Curve Cryptography Using Task-Level Parallel Programming in High-Level Synthesis", Cryptography, 2025.`
```
@Article{cryptography9010020,
AUTHOR = {Ifrim, Rares and Popescu, Decebal},
TITLE = {BPAP: FPGA Design of a RISC-Like Processor for Elliptic Curve Cryptography Using Task-Level Parallel Programming in High-Level Synthesis},
JOURNAL = {Cryptography},
VOLUME = {9},
YEAR = {2025},
NUMBER = {1},
ARTICLE-NUMBER = {20},
URL = {https://www.mdpi.com/2410-387X/9/1/20},
ISSN = {2410-387X},
DOI = {10.3390/cryptography9010020}
}
```


