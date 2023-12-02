#include "secp256k1.hpp"

extern "C"
{
    void secp256k1_mem2stream(unsigned int size, ap_uint<256>* mem, hls::stream<ap_axiu<256, 0, 0, 0>>& stream) {


        #pragma HLS INTERFACE m_axi port = mem offset = slave bundle = gmem
        #pragma HLS INTERFACE s_axilite port = mem bundle = control
        #pragma HLS INTERFACE s_axilite port = size bundle = control
        #pragma HLS INTERFACE s_axilite port = return bundle = control

        ap_axiu<256, 0, 0, 0> v; 
        // Auto-pipeline is going to apply pipeline to this loop
        for (unsigned int i = 0; i < size; i++) {
            ap_uint<256> res = mem[i];
            v.data = res;
            stream.write(v);
        }
    }
}