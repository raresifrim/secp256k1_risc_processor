#ifndef _SECP256K1_HPP_
#define _SECP256K1_HPP_

#include "hls_stream.h"
#include "hls_streamofblocks.h"
#include <ap_int.h>
#include <ap_axi_sdata.h>
#include "hls_task.h"
#ifndef __SYNTHESIS__
#include "xf_security/ecdsa_jocobian.hpp"
#include <iostream>
#endif
#include <cmath>

#define AOP_ADDMOD 0
#define AOP_SUBMOD 1
#define AOP_PRODMOD 2
#define AOP_STORE 4
#define AOP_LOAD 8

//size of a single batch that the processing unit can handle 
#define NUM_POINTS 16

typedef ap_uint<256> point_jacobian[3];

//only for point_add and point_double
#define TEST_RUNS (unsigned int)std::pow(2,20) // we should have test batches multiple of supported point batches

#define MDATA 256
#define MPORT 64
#define MPTR 12

using DType = ap_uint<MDATA>;        // raw data type
using EType = ap_uint<MPORT>;        // element type
using IType = ap_uint<MPTR>;         // index type
using OpType = ap_uint<16>;          // instruction type
#define offset_address 4 //(power of two) number of memory locations allocated for each individual point we can process
const DType opM = ap_uint<MDATA>("0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F");
#define MDEP (NUM_POINTS * (1<<offset_address) * (MDATA / MPORT)) // memory size as number of 64-bit words 
#define g_offset 10
#define c_offset 7

#define point ap_uint<MDATA>
typedef hls::axis_data<point, AXIS_DISABLE_ALL> pkt;

typedef struct
{
    IType pa = 0;
    IType pb = 0;
    IType pr = 0;
    ap_uint<4> op = 0;
} instruction_woffset;

typedef struct
{
    IType pr = 0;
    ap_uint<2> op = 0;
} aop_instr;

class BRAMmem{

    private: EType DataMemory[MDEP];

    public:
    BRAMmem(){
            #pragma HLS array_partition variable=DataMemory type=cyclic factor=4 dim=1
            #pragma HLS bind_storage variable=DataMemory type=RAM_T2P impl=bram
            #pragma HLS DEPENDENCE variable = DataMemory inter false
            #pragma HLS DEPENDENCE variable = DataMemory intra false
    }

    void load_array(IType ptr, DType &op){
        for (int i = 0; i < MDATA / MPORT; i++)
        {
            #pragma HLS unroll factor=4 skip_exit_check
            op.range(i * MPORT + MPORT - 1, i * MPORT) = DataMemory[ptr * MDATA / MPORT + i];
        }
    }


    void store_array(IType ptr, DType op){
        for (int i = 0; i < MDATA / MPORT; i++)
        {
            #pragma HLS unroll factor=4 skip_exit_check
            DataMemory[ptr * MDATA / MPORT + i] = op.range(i * MPORT + MPORT - 1, i * MPORT);
        }
    }
};

#endif
