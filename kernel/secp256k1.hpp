#include "hls_stream.h"
#include "hls_streamofblocks.h"
#include <ap_int.h>
#include <ap_axi_sdata.h>
#include "xf_utils_hw/uram_array.hpp"
#include "hls_task.h"
#ifndef __SYNTHESIS__
#include <iostream>
#endif

#define AOP_ADDMOD 0
#define AOP_SUBMOD 1
#define AOP_PRODMOD 2
#define NUM_POINTS 8
#define LOG_NUM_POINTS 3 //must be log2(NUM_POINTS)
#define AOP_DEPTH 48
typedef ap_uint<256> point_jacobian[3];

#define TEST_RUNS NUM_POINTS*1 //we should have test batches multiple of supported point batches
