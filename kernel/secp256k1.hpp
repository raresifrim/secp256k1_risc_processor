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

// size of a single batch that the processing unit can handle
#define NUM_POINTS 16

typedef ap_uint<256> point_jacobian[3];

//benchmarking related flags
#define VERIFY false //can be disabled during benchmarking as it takes time to verify high number of points
#define AVERAGE 10 //average number of repeated consecutive tests to get mean execution times
// only for point_add and point_double
#define TEST_RUNS (unsigned int)std::pow(2, 22) // we should have test batches multiple of supported point batches
#define MUL_TEST_RUNS 6400 //we want to always have a perfect number of two batches so this value will bedoubled by the init function

#define MDATA 256
#define MPORT 64
#define MPTR 12

using DType = ap_uint<MDATA>; // raw data type
using EType = ap_uint<MPORT>; // element type
using IType = ap_uint<MPTR>;  // index type
using OpType = ap_uint<16>;   // instruction type
#define offset_address 4      //(power of two) number of memory locations allocated for each individual point we can process
#define MDEP (NUM_POINTS * (1 << offset_address) * (MDATA / MPORT)) // memory size as number of 64-bit words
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

class BRAMmem
{

private:
    EType DataMemory[MDEP];

public:
    BRAMmem()
    {
#pragma HLS array_partition variable = DataMemory type = cyclic factor = 4 dim = 1
#pragma HLS bind_storage variable = DataMemory type = RAM_T2P impl = bram
#pragma HLS DEPENDENCE variable = DataMemory inter false
#pragma HLS DEPENDENCE variable = DataMemory intra false
    }

    void load_array(IType ptr, DType &op)
    {
        for (int i = 0; i < MDATA / MPORT; i++)
        {
#pragma HLS unroll factor = 4 skip_exit_check
            op.range(i * MPORT + MPORT - 1, i * MPORT) = DataMemory[ptr * MDATA / MPORT + i];
        }
    }

    void store_array(IType ptr, DType op)
    {
        for (int i = 0; i < MDATA / MPORT; i++)
        {
#pragma HLS unroll factor = 4 skip_exit_check
            DataMemory[ptr * MDATA / MPORT + i] = op.range(i * MPORT + MPORT - 1, i * MPORT);
        }
    }
};


/**
 * @brief: aop--all operations
 * type: 0000-addMod; 0001-subMod; 0010-prodMod
 */
class MALU
{
    private:
    const DType opM = ap_uint<MDATA>("0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F");

    void sub(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result)
    {
        #pragma HLS INLINE
        ap_uint<257> sum = A - B;
        result = sum >= opM ? ap_uint<257>(sum + opM).range(255, 0) : sum.range(255, 0);
#pragma HLS bind_op variable = sum op = add impl = fabric
#pragma HLS bind_op variable = sum op = sub impl = fabric
    };

    void add(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result)
    {
        #pragma HLS INLINE
        ap_uint<257> sum = A + B;
        result = sum >= opM ? ap_uint<257>(sum - opM).range(255, 0) : sum.range(255, 0);
#pragma HLS bind_op variable = sum op = add impl = fabric
#pragma HLS bind_op variable = sum op = sub impl = fabric
    }

    template <int INPUT_SIZE, int OUTPUT_SIZE>
    void karatsuba32(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y,
                     ap_uint<OUTPUT_SIZE> &R)
    {
        #pragma HLS INLINE

        ap_uint<INPUT_SIZE / 2> X_hi = X.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
        ap_uint<INPUT_SIZE / 2> X_lo = X.range((INPUT_SIZE / 2) - 1, 0);
        ap_uint<INPUT_SIZE / 2> Y_hi = Y.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
        ap_uint<INPUT_SIZE / 2> Y_lo = Y.range((INPUT_SIZE / 2) - 1, 0);

        ap_uint<(INPUT_SIZE / 2) + 1> r = X_hi + X_lo;
        ap_uint<(INPUT_SIZE / 2) + 1> s = Y_hi + Y_lo;
#pragma HLS bind_op variable = r op = add impl = fabric
#pragma HLS bind_op variable = s op = add impl = fabric

        // second stage
        // we rely on DSPs to calculate these 16/17 bits multiplications
        ap_uint<INPUT_SIZE> p = X_hi * Y_hi; // first multiplier
        ap_uint<INPUT_SIZE> q = X_lo * Y_lo; // second multiplier
        ap_uint<INPUT_SIZE + 2> t = r * s;
#pragma HLS bind_op variable = p op = mul impl = dsp
#pragma HLS bind_op variable = q op = mul impl = dsp
#pragma HLS bind_op variable = t op = mul impl = dsp

        ap_uint<OUTPUT_SIZE> pq = (p, q);

        // fourth stage
        ap_uint<INPUT_SIZE + 1> sumpq = p + q;
        ap_uint<INPUT_SIZE + 2> u = t - sumpq;
#pragma HLS bind_op variable = sumpq op = add impl = fabric
#pragma HLS bind_op variable = u op = sub impl = fabric

        // last stage
        ap_uint<OUTPUT_SIZE> mul = pq + (ap_uint<OUTPUT_SIZE>(u) << (INPUT_SIZE / 2));
#pragma HLS bind_op variable = mul op = add impl = fabric

        R = mul;
    }

    template <int INPUT_SIZE, int OUTPUT_SIZE>
    void karatsuba64(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y,
                     ap_uint<OUTPUT_SIZE> &R)
    {

        #pragma HLS INLINE

        ap_uint<INPUT_SIZE / 2> X_hi = X.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
        ap_uint<INPUT_SIZE / 2> X_lo = X.range((INPUT_SIZE / 2) - 1, 0);
        ap_uint<INPUT_SIZE / 2> Y_hi = Y.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
        ap_uint<INPUT_SIZE / 2> Y_lo = Y.range((INPUT_SIZE / 2) - 1, 0);

        ap_uint<34> r = (ap_uint<1>(0), ap_uint<33>(X_hi + X_lo));
        ap_uint<34> s = (ap_uint<1>(0), ap_uint<33>(Y_hi + Y_lo));
#pragma HLS bind_op variable = r op = add impl = fabric
#pragma HLS bind_op variable = s op = add impl = fabric

        // second stage
        ap_uint<INPUT_SIZE> p;
        karatsuba32<INPUT_SIZE / 2, INPUT_SIZE>(X_hi, Y_hi, p); // first multiplier

        ap_uint<INPUT_SIZE> q;
        karatsuba32<INPUT_SIZE / 2, INPUT_SIZE>(X_lo, Y_lo, q); // second multiplier

        ap_uint<68> t;
        karatsuba32<34, 68>(r, s, t); // this one gets 34 bit inputs

        ap_uint<OUTPUT_SIZE> pq = (p, q);

        // fourth stage
        ap_uint<65> sumpq = p + q;
        ap_uint<66> u = ap_uint<66>(t) - sumpq;
#pragma HLS bind_op variable = sumpq op = add impl = fabric
#pragma HLS bind_op variable = u op = sub impl = fabric

        // last stage
        ap_uint<OUTPUT_SIZE> mul = pq + (ap_uint<OUTPUT_SIZE>(u) << (INPUT_SIZE / 2));
#pragma HLS bind_op variable = mul op = add impl = fabric

        R = mul;
    }

    // we implement the 128x128 multiplication as a combination of comba+karatsuba
    // multiplication
    template <int INPUT_SIZE, int OUTPUT_SIZE>
    void karatsuba(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y,
                   ap_uint<OUTPUT_SIZE> &R)
    {
        #pragma HLS INLINE
        ap_uint<INPUT_SIZE / 2> X_hi = X.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
        ap_uint<INPUT_SIZE / 2> X_lo = X.range(INPUT_SIZE / 2 - 1, 0);
        ap_uint<INPUT_SIZE / 2> Y_hi = Y.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
        ap_uint<INPUT_SIZE / 2> Y_lo = Y.range(INPUT_SIZE / 2 - 1, 0);

        ap_uint<INPUT_SIZE> p;
        karatsuba64<INPUT_SIZE / 2, INPUT_SIZE>(X_lo, Y_lo, p);
        ap_uint<INPUT_SIZE> q;
        karatsuba64<INPUT_SIZE / 2, INPUT_SIZE>(X_hi, Y_lo, q);

        ap_uint<INPUT_SIZE> r;
        karatsuba64<INPUT_SIZE / 2, INPUT_SIZE>(X_lo, Y_hi, r);

        ap_uint<INPUT_SIZE> s;
        karatsuba64<INPUT_SIZE / 2, INPUT_SIZE>(X_hi, Y_hi, s);

        ap_uint<OUTPUT_SIZE> mid = r + q;
#pragma HLS bind_op variable = mid op = add impl = fabric

        ap_uint<OUTPUT_SIZE> mid2 = (ap_uint<OUTPUT_SIZE>(mid) << INPUT_SIZE / 2) + p;
#pragma HLS bind_op variable = mid2 op = add impl = fabric

        ap_uint<OUTPUT_SIZE> mul = (ap_uint<OUTPUT_SIZE>(s) << INPUT_SIZE) + mid2;
#pragma HLS bind_op variable = mul op = add impl = fabric

        R = mul;
    }

    void mul(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result)
    {
        #pragma HLS INLINE
        
        ap_uint<128> aH = A.range(255, 128);
        ap_uint<128> aL = A.range(127, 0);
        ap_uint<128> bH = B.range(255, 128);
        ap_uint<128> bL = B.range(127, 0);

        ap_uint<256> aLbH;
        karatsuba<128, 256>(aL, bH, aLbH);

        ap_uint<256> aHbL;
        karatsuba<128, 256>(aH, bL, aHbL);

        ap_uint<256> aHbH;
        karatsuba<128, 256>(aH, bH, aHbH);

        ap_uint<256> aLbL;
        karatsuba<128, 256>(aL, bL, aLbL);

        ap_uint<512> mid = aLbH + aHbL;
#pragma HLS bind_op variable = mid op = add impl = fabric

        ap_uint<512> mid2 = (mid << 128) + aLbL;
#pragma HLS bind_op variable = mid2 op = add impl = fabric

        ap_uint<512> mul = (ap_uint<512>(aHbH) << 256) + mid2;
#pragma HLS bind_op variable = mul op = add impl = fabric

        ap_uint<256> c0 = mul.range(255, 0);
        ap_uint<256> c1 = mul.range(511, 256);
        ap_uint<256> w1 = 0;
        ap_uint<256> w2 = 0;
        ap_uint<256> w3 = 0;
        ap_uint<256> w4 = 0;
        ap_uint<256> w5 = 0;
        ap_uint<256> w6 = 0;

        w1.range(255, 32) = c1.range(223, 0);
        w2.range(255, 9) = c1.range(246, 0);
        w3.range(255, 8) = c1.range(247, 0);
        w4.range(255, 7) = c1.range(248, 0);
        w5.range(255, 6) = c1.range(249, 0);
        w6.range(255, 4) = c1.range(251, 0);

        ap_uint<256> s1 = c1.range(255, 252) + c1.range(255, 250) +
                          c1.range(255, 249) + c1.range(255, 248) +
                          c1.range(255, 247) + c1.range(255, 224);
#pragma HLS bind_op variable = s1 op = add impl = fabric
        ap_uint<256> k11 = (s1 << 2) + (s1 << 1) + s1;
#pragma HLS bind_op variable = k11 op = add impl = fabric
        ap_uint<256> k = (s1 << 32) + (k11 << 7) + (s1 << 6) + (s1 << 4) + s1;
#pragma HLS bind_op variable = k op = add impl = fabric

        add(k, c0, result);
        add(result, w1, result);
        add(result, w2, result);
        add(result, w3, result);
        add(result, w4, result);
        add(result, w5, result);
        add(result, w6, result);
        add(result, c1, result);

        if (result >= opM)
            result -= opM;
#pragma HLS bind_op variable = result op = sub impl = fabric
    }

    public:
    MALU(){
        #pragma HLS INLINE off
    }

    void execute(ap_uint<2> type, DType opA, DType opB, DType &opR){
        #pragma HLS PIPELINE
        #pragma HLS expression_balance
        
        if (type == AOP_ADDMOD)
            add(opA, opB, opR);
        else if (type == AOP_SUBMOD)
            sub(opA, opB, opR);
        else if (type == AOP_PRODMOD)
            mul(opA, opB, opR);
    }
};

#endif
