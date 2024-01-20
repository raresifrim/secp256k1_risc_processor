#include "secp256k1.hpp"

void load_streamofblocks(hls::stream<pkt> &tuple_i,
                         hls::stream_of_blocks<point_jacobian> &tuple_o) {
    #pragma HLS INLINE off
    // tuple represents an affine point and the scalar which needs to be multiplied together
    for (ap_uint<8> i = 0; i < NUM_POINTS;i++){
        #pragma HLS pipeline
        hls::write_lock<point_jacobian> t(tuple_o);
        for (ap_uint<2> j = 0; j < 3; j++){
            t[j] = tuple_i.read().data;
        }
    }
}

void read_streamofblocks(hls::stream<pkt> &tuple_i,
                         hls::stream_of_blocks<point_jacobian> &tuple_o) {
    #pragma HLS INLINE off
    // tuple represents an affine point and the scalar which needs to be multiplied together
    for (ap_uint<8> i = 0; i < NUM_POINTS;i++) {
        #pragma HLS pipeline
        hls::write_lock<point_jacobian> t(tuple_o);
        for (ap_uint<2> j = 0; j < 3; j++){
            t[j] = tuple_i.read().data;
        }
    }
}

void schedule_streamofblocks(
    hls::stream_of_blocks<point_jacobian> &tuple_i,
    hls::stream_of_blocks<point_jacobian> &R,
    hls::stream_of_blocks<point_jacobian> &G,
    hls::stream_of_blocks<point_jacobian> &P,
    hls::stream_of_blocks<point_jacobian> &Q,
    hls::stream_of_blocks<point_jacobian> &tuple_o) {

    #pragma HLS INLINE off
    const ap_uint<256> R_initial[3] = {ap_uint<256>("0x1"), ap_uint<256>("0x1"), ap_uint<256>("0x0")};
    static ap_uint<9> current_iteration = 0;

    #ifndef __SYNTHESIS__
        std::cout << "Processing iteration number:" << current_iteration << std::endl;
    #endif

    if (!current_iteration) {
    INITIAL_LOAD:
        for (ap_uint<8> i = 0; i < NUM_POINTS*3;) {
            #pragma HLS pipeline
            if(!P.full() && !Q.full()){  
                hls::read_lock<point_jacobian> t(tuple_i);
                hls::write_lock<point_jacobian> p(P);
                hls::write_lock<point_jacobian> q(Q);
                for (ap_uint<2> j = 0; j < 3; j++) {
                    p[j] = R_initial[j];
                    q[j] = t[j];
                }
                i++;
            }
        }
        current_iteration++;
        return;
    }
    
    if (current_iteration < 256) {
    POINT_MULTIPLICATION:
        for (ap_uint<8> i = 0; i < NUM_POINTS*3;) {
            #pragma HLS pipeline
            if(!P.full() && !Q.full() && !R.empty() && !G.empty()){            
                hls::read_lock<point_jacobian> r(R);
                hls::read_lock<point_jacobian> g(G);
                hls::write_lock<point_jacobian> p(P);
                hls::write_lock<point_jacobian> q(Q);
                for (ap_uint<2> j = 0; j < 3; j++) {
                    p[j] = r[j];
                    q[j] = g[j];
                }
                i++;
            }
        }
        current_iteration++;
        return;
    } 

    if (current_iteration == 256) {
    OUTPUT_RESULT:
        for (ap_uint<8> i = 0; i < NUM_POINTS*3;) {
            #pragma HLS pipeline
            if(!R.empty() && !G.empty()){        
                hls::read_lock<point_jacobian> r(R);
                hls::read_lock<point_jacobian> g(G);
                hls::write_lock<point_jacobian> t(tuple_o);
                for (ap_uint<2> j = 0; j < 3; j++) {
                    t[j] = r[j];
                    ap_uint<256> discard = g[j];
                }
                i++;
            }
        }
        current_iteration=0;
        return;
        #ifndef __SYNTHESIS__
            std::cout << "Finished point multiplication" << std::endl;
        #endif
    }
}

void write_streamofblocks(hls::stream_of_blocks<point_jacobian> &tuple_i,
                          hls::stream<pkt> &tuple_o) {
    #pragma HLS INLINE off
    for (ap_uint<8> i = 0; i < NUM_POINTS;i++) {
        #pragma HLS pipeline
        hls::read_lock<point_jacobian> stream(tuple_i);
        for (ap_uint<2> j = 0; j < 3; j++) {
            pkt v;
            v.data = stream[j];
            tuple_o.write(v);
        }
    }
}

void output_streamofblocks(hls::stream_of_blocks<point_jacobian> &tuple_i,
                           hls::stream<pkt> &tuple_o) {
    #pragma HLS INLINE off
    // tuple represents an affine point + the scalar which needs to be multiplied together
    for (ap_uint<8> i = 0; i < NUM_POINTS;i++) {
        #pragma HLS pipeline
        hls::read_lock<point_jacobian> stream(tuple_i);
        for (ap_uint<2> j = 0; j < 3; j++) {
            pkt v;
            v.data = stream[j];
            tuple_o.write(v);
        }
    }
}

extern "C" {
void secp256k1_pointmul(hls::stream<pkt> &tuple_i,
                        hls::stream<pkt> &P,
                        hls::stream<pkt> &Q,
                        hls::stream<pkt> &R,
                        hls::stream<pkt> &G,
                        hls::stream<pkt> &tuple_o) {

    #pragma HLS interface ap_ctrl_none port = return

    hls_thread_local hls::stream_of_blocks<point_jacobian, 2> stream_in, stream_out;
    hls_thread_local hls::stream_of_blocks<point_jacobian, NUM_POINTS> stream_r, stream_g;
    hls_thread_local hls::stream_of_blocks<point_jacobian, NUM_POINTS> stream_p, stream_q;

    hls_thread_local hls::task load_task(load_streamofblocks, 
                                        tuple_i, stream_in);
    
    hls_thread_local hls::task schedule_task(schedule_streamofblocks,
                                        stream_in, stream_r, stream_g,
                                        stream_p, stream_q, stream_out);
    
    hls_thread_local hls::task write_task1(write_streamofblocks,
                                        stream_p, P);
    hls_thread_local hls::task write_task2(write_streamofblocks, 
                                        stream_q, Q);        
    
    hls_thread_local hls::task read_task1(read_streamofblocks,
                                        R, stream_r);
    hls_thread_local hls::task read_task2(read_streamofblocks,
                                        G, stream_g);

    hls_thread_local hls::task output_task(output_streamofblocks,
                                        stream_out, tuple_o);

    
}}
