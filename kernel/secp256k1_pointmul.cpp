#include "secp256k1.hpp"

void load_streamofblocks(hls::stream<ap_axiu<256, 0, 0, 0>> &tuple_i,
                         hls::stream_of_blocks<point_jacobian> &tuple_o) {
    #pragma HLS INLINE off
    // tuple represents an affine point and the scalar which needs to be multiplied together
    for (unsigned int i = 0; i < NUM_POINTS * 3; i++){
        #pragma HLS pipeline
        #pragma HLS loop_tripcount min = 1 max = NUM_POINTS
        hls::write_lock<point_jacobian> t(tuple_o);
        for (unsigned int j = 0; j < 3; j++)
        t[j] = tuple_i.read().data;
    }
}

void read_streamofblocks(unsigned int current_iteration,
                         hls::stream<ap_axiu<256, 0, 0, 0>> &tuple_i,
                         hls::stream_of_blocks<point_jacobian> &tuple_o) {
    #pragma HLS INLINE off
    if (current_iteration == 256)
        return;

    // tuple represents an affine point and the scalar which needs to be multiplied together
    for (unsigned int i = 0; i < NUM_POINTS; i++) {
        #pragma HLS pipeline
        #pragma HLS loop_tripcount min = 1 max = NUM_POINTS
        hls::write_lock<point_jacobian> t(tuple_o);
        for (unsigned int j = 0; j < 3; j++)
            t[j] = tuple_i.read().data;
    }
}

void schedule_streamofblocks(
    unsigned int current_iteration,
    hls::stream_of_blocks<point_jacobian> &tuple_i,
    hls::stream_of_blocks<point_jacobian> &R,
    hls::stream_of_blocks<point_jacobian> &G,
    hls::stream_of_blocks<point_jacobian> &P,
    hls::stream_of_blocks<point_jacobian> &Q,
    hls::stream_of_blocks<point_jacobian> &tuple_o) {

    #pragma HLS INLINE off
    const ap_uint<256> R_initial[3] = {1, 1, 0};

    if (!current_iteration) {
    INITIAL_LOAD:
        for (unsigned int i = 0; i < NUM_POINTS; i++) {
            #pragma HLS pipeline
            #pragma HLS loop_tripcount min = 1 max = NUM_POINTS
      
            hls::read_lock<point_jacobian> t(tuple_i);
            hls::write_lock<point_jacobian> p(P);
            hls::write_lock<point_jacobian> q(Q);
            for (unsigned j = 0; j < 3; j++) {
                p[j] = R_initial[j];
                q[j] = t[j];
            }
        }
    } else if (current_iteration < 256) {
    POINT_MULTIPLICATION:
        for (unsigned int i = 0; i < NUM_POINTS; i++) {
            #pragma HLS pipeline
            #pragma HLS loop_tripcount min = 1 max = NUM_POINTS
            
            hls::read_lock<point_jacobian> r(R);
            hls::read_lock<point_jacobian> g(G);
            hls::write_lock<point_jacobian> p(P);
            hls::write_lock<point_jacobian> q(Q);
            for (unsigned j = 0; j < 3; j++) {
                p[j] = r[j];
                q[j] = g[j];
            }
        }
    } else {
    OUTPUT_RESULT:
        for (unsigned int i = 0; i < NUM_POINTS; i++) {
            #pragma HLS pipeline
            #pragma HLS loop_tripcount min = 1 max = NUM_POINTS
      
            hls::read_lock<point_jacobian> r(R);
            hls::read_lock<point_jacobian> g(G);
            hls::write_lock<point_jacobian> t(tuple_o);
            for (unsigned int j = 0; j < 3; j++) {
                t[j] = r[j];
                ap_uint<256> discard = g[j];
            }
        }
    }
}

void write_streamofblocks(unsigned int current_iteration,
                          hls::stream_of_blocks<point_jacobian> &tuple_i,
                          hls::stream<ap_axiu<256, 0, 0, 0>> &point) {
    #pragma HLS INLINE off
    // tuple represents an affine point + the scalar which needs to be multiplied
    // together
    if (current_iteration == 256)
        return;

    for (unsigned int i = 0; i < NUM_POINTS; i++) {
        #pragma HLS pipeline
        #pragma HLS loop_tripcount min = 1 max = NUM_POINTS
        
        hls::read_lock<point_jacobian> stream(tuple_i);
        for (unsigned j = 0; j < 3; j++) {
            ap_axiu<256, 0, 0, 0> v;
            v.data = stream[j];
            point.write(v);
        }
    }
}

void output_streamofblocks(hls::stream_of_blocks<point_jacobian> &tuple_i,
                           hls::stream<ap_axiu<256, 0, 0, 0>> &point) {
    #pragma HLS INLINE off
    // tuple represents an affine point + the scalar which needs to be multiplied together
    for (unsigned int i = 0; i < NUM_POINTS; i++) {
        #pragma HLS pipeline
        #pragma HLS loop_tripcount min = 1 max = NUM_POINTS
        
        hls::read_lock<point_jacobian> stream(tuple_i);
        for (unsigned int j = 0; j < 3; j++) {
            ap_axiu<256, 0, 0, 0> v;
            v.data = stream[j];
            point.write(v);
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
    hls::stream_of_blocks<pmul::point_jacobian, NUM_POINTS*3> stream_in, stream_out;
    //while here point adder/doubler can only process a single batch
    hls::stream_of_blocks<pmul::point_jacobian, NUM_POINTS> stream_r, stream_g, stream_p, stream_q;
    unsigned int counter = 0;

    #pragma HLS DATAFLOW
    
    for(unsigned int i=0; i<3; i++) //ideally we expect three batches
        pmul::load_streamofblocks(tuple, stream_in);
    
    for (counter = 0; counter <= 256; counter++) {
    #pragma HLS DATAFLOW
        for(unsigned int i=0; i<3; i++){ //ideally we expect three batches
            #pragma HLS DATAFLOW
            pmul::schedule_streamofblocks(counter, stream_in, stream_r, stream_g,
                                  stream_p, stream_q, stream_out);
            pmul::write_streamofblocks(counter, stream_p, P);
            pmul::write_streamofblocks(counter, stream_q, Q);
        }
        //we separate writes and reads as they must happen individually
        for(unsigned int i=0; i<3; i++){
            #pragma HLS DATAFLOW
            pmul::read_streamofblocks(counter, R, stream_r);
            pmul::read_streamofblocks(counter, G, stream_g);
        }
        #ifndef __SYNTHESIS__
            std::cout << "Processed iteration number:" << counter << std::endl;
        #endif
    }

    #ifndef __SYNTHESIS__
    std::cout << "Finished point multiplication" << std::endl;
    #endif
    
    for(unsigned int i=0; i<3; i++) //ideally we expect three batches
        pmul::output_streamofblocks(stream_out, point);
}}
