#include "secp256k1.hpp"

extern "C" {
    void secp256k1_stream2mem(unsigned int size, ap_uint<256>* mem, hls::stream<ap_axiu<256, 0, 0, 0>>& stream) {

        #pragma HLS INTERFACE m_axi port = mem offset = slave bundle = gmem
        #pragma HLS INTERFACE s_axilite port = mem bundle = control
        #pragma HLS INTERFACE s_axilite port = size bundle = control
        #pragma HLS INTERFACE s_axilite port = return bundle = control

        // Auto-pipeline is going to apply pipeline to this loop
        for (unsigned int i = 0; i < size; i++) {
            mem[i] = stream.read().data;
        }
    }
}