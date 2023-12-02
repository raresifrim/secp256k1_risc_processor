#include "secp256k1.hpp"

void data_reader(unsigned int size, ap_uint<256>* mem, hls::stream<ap_axiu<256, 0, 0, 0>>& stream) {

    ap_axiu<256, 0, 0, 0> v; 
    // Auto-pipeline is going to apply pipeline to this loop
    for (unsigned int i = 0; i < size; i++) {
        ap_uint<256> res = mem[i];
        v.data = res;
        stream.write(v);
    }
}


extern "C"
{
    void secp256k1_memread(unsigned int size, ap_uint<256>* memP, ap_uint<256>* memQ,
                           hls::stream<ap_axiu<256, 0, 0, 0>>& streamP,
                           hls::stream<ap_axiu<256, 0, 0, 0>>& streamQ) {


        #pragma HLS INTERFACE m_axi port = memP offset = slave bundle = gmem_a
        #pragma HLS INTERFACE m_axi port = memQ offset = slave bundle = gmem_b
        #pragma HLS INTERFACE s_axilite port = memP bundle = control
        #pragma HLS INTERFACE s_axilite port = memQ bundle = control
        #pragma HLS INTERFACE s_axilite port = size bundle = control
        #pragma HLS INTERFACE s_axilite port = return bundle = control

        #pragma HLS DATAFLOW
        data_reader(size, memP, streamP);
        data_reader(size, memQ, streamQ);


    }
}