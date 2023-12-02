#include "secp256k1.hpp"

void data_writer(unsigned int size, ap_uint<256>* mem, hls::stream<ap_axiu<256, 0, 0, 0>>& stream) {

    // Auto-pipeline is going to apply pipeline to this loop
    for (unsigned int i = 0; i < size; i++) {
        mem[i] = stream.read().data;
    }
}

extern "C" {
void secp256k1_memwrite(unsigned int size, ap_uint<256>* memR, ap_uint<256>* memG,
                           hls::stream<ap_axiu<256, 0, 0, 0>>& streamR,
                           hls::stream<ap_axiu<256, 0, 0, 0>>& streamG) {

        #pragma HLS INTERFACE m_axi port = memR offset = slave bundle = gmem_a
        #pragma HLS INTERFACE m_axi port = memG offset = slave bundle = gmem_b
        #pragma HLS INTERFACE s_axilite port = memR bundle = control
        #pragma HLS INTERFACE s_axilite port = memG bundle = control
        #pragma HLS INTERFACE s_axilite port = size bundle = control
        #pragma HLS INTERFACE s_axilite port = return bundle = control

        #pragma HLS DATAFLOW
        data_writer(size, memR, streamR);
        data_writer(size, memG, streamG);
}}