#include "hls_stream.h"
#include "hls_streamofblocks.h"
#include <ap_int.h>
#include <ap_axi_sdata.h>
#ifndef __SYNTHESIS__
#include <iostream>
#endif

#include "xf_utils_hw/uram_array.hpp"

#define AOP_ADDMOD 0
#define AOP_SUBMOD 1
#define AOP_PRODMOD 2
#define NUM_POINTS 8
typedef ap_uint<256> point_jacobian[3];

#define TEST_RUNS NUM_POINTS*4 //we should have test batches multiple of supported point batches
