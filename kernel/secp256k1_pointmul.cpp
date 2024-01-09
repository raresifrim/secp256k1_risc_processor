#include "secp256k1.hpp"

void load_streamofblocks(hls::stream<ap_axiu<256, 0, 0, 0>> &tuple_i,
                         hls::stream_of_blocks<point_jacobian> &tuple_o) {
    #pragma HLS INLINE off
    // tuple represents an affine point and the scalar which needs to be multiplied together
    for (unsigned int i = 0; i < NUM_POINTS*3;){
        #pragma HLS pipeline
        if(!tuple_o.full()){
            hls::write_lock<point_jacobian> t(tuple_o);
            for (unsigned int j = 0; j < 3; j++){
                t[j] = tuple_i.read().data;
            }
            i++;
        }
    }
}

void read_streamofblocks(hls::stream<ap_axiu<256, 0, 0, 0>> &tuple_i,
                         hls::stream_of_blocks<point_jacobian> &tuple_o) {
    #pragma HLS INLINE off
    // tuple represents an affine point and the scalar which needs to be multiplied together
    for (unsigned int i = 0; i < NUM_POINTS;) {
        #pragma HLS pipeline
        if(!tuple_o.full()){
            hls::write_lock<point_jacobian> t(tuple_o);
            for (unsigned int j = 0; j < 3; j++){
                t[j] = tuple_i.read().data;
            }
            i++;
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
    const ap_uint<256> R_initial[3] = {1, 1, 0};
    static unsigned int current_iteration = 0;

    if (!current_iteration) {
    INITIAL_LOAD:
        for (unsigned int i = 0; i < NUM_POINTS*3;) {
            #pragma HLS pipeline
            if(!P.full() && !Q.full()){  
                hls::read_lock<point_jacobian> t(tuple_i);
                hls::write_lock<point_jacobian> p(P);
                hls::write_lock<point_jacobian> q(Q);
                for (unsigned j = 0; j < 3; j++) {
                    p[j] = R_initial[j];
                    q[j] = t[j];
                }
                i++;
            }
        }
        current_iteration++;
    } else if (current_iteration < 256) {
    POINT_MULTIPLICATION:
        for (unsigned int i = 0; i < NUM_POINTS*3;) {
            #pragma HLS pipeline
            if(!P.full() && !Q.full() && !R.empty() && !G.empty()){            
                hls::read_lock<point_jacobian> r(R);
                hls::read_lock<point_jacobian> g(G);
                hls::write_lock<point_jacobian> p(P);
                hls::write_lock<point_jacobian> q(Q);
                for (unsigned j = 0; j < 3; j++) {
                    p[j] = r[j];
                    q[j] = g[j];
                }
                i++;
            }
        }
        current_iteration++;
    } else {
    OUTPUT_RESULT:
        for (unsigned int i = 0; i < NUM_POINTS*3;) {
            #pragma HLS pipeline
                if(!R.empty() && !G.empty()){        
                hls::read_lock<point_jacobian> r(R);
                hls::read_lock<point_jacobian> g(G);
                hls::write_lock<point_jacobian> t(tuple_o);
                for (unsigned int j = 0; j < 3; j++) {
                    t[j] = r[j];
                    ap_uint<256> discard = g[j];
                }
                i++;
            }
        }
        current_iteration=0;
        #ifndef __SYNTHESIS__
            std::cout << "Finished point multiplication" << std::endl;
        #endif
    }
    #ifndef __SYNTHESIS__
        std::cout << "Processed iteration number:" << current_iteration << std::endl;
    #endif

}

void write_streamofblocks(hls::stream_of_blocks<point_jacobian> &tuple_i,
                          hls::stream<ap_axiu<256, 0, 0, 0>> &point) {
    #pragma HLS INLINE off
    for (unsigned int i = 0; i < NUM_POINTS;) {
        #pragma HLS pipeline
        if(!tuple_i.empty()){        
            hls::read_lock<point_jacobian> stream(tuple_i);
            for (unsigned j = 0; j < 3; j++) {
                ap_axiu<256, 0, 0, 0> v;
                v.data = stream[j];
                point.write(v);
            }
            i++;
        }
    }
}

void output_streamofblocks(hls::stream_of_blocks<point_jacobian> &tuple_i,
                           hls::stream<ap_axiu<256, 0, 0, 0>> &point) {
    #pragma HLS INLINE off
    // tuple represents an affine point + the scalar which needs to be multiplied together
    for (unsigned int i = 0; i < NUM_POINTS*3;) {
        #pragma HLS pipeline
        if(!tuple_i.empty()){
            hls::read_lock<point_jacobian> stream(tuple_i);
            for (unsigned int j = 0; j < 3; j++) {
                ap_axiu<256, 0, 0, 0> v;
                v.data = stream[j];
                point.write(v);
            }
            i++;
        }
    }
}

extern "C" {
void secp256k1_pointmul(hls::stream<ap_axiu<256, 0, 0, 0>> &tuple,
                        hls::stream<ap_axiu<256, 0, 0, 0>> &P,
                        hls::stream<ap_axiu<256, 0, 0, 0>> &Q,
                        hls::stream<ap_axiu<256, 0, 0, 0>> &R,
                        hls::stream<ap_axiu<256, 0, 0, 0>> &G,
                        hls::stream<ap_axiu<256, 0, 0, 0>> &point) {

    #pragma HLS interface ap_ctrl_none port = return

    //here we need to store three batches
    hls_thread_local hls::stream_of_blocks<point_jacobian, NUM_POINTS*3> stream_in, stream_out;
    //while here point adder/doubler can only process a single batch
    hls_thread_local hls::stream_of_blocks<point_jacobian, NUM_POINTS> stream_r, stream_g, stream_p, stream_q;

    hls_thread_local hls::task load_task(load_streamofblocks, 
                                        tuple, stream_in);
    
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
                                        stream_out, point);

    
}}
