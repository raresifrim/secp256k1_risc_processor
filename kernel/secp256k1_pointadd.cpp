#include "secp256k1.hpp"

    template <int WDATA, int WPORT, int WPTR>
    class secp256k1PA
    {
  public:
        using DType = ap_uint<WDATA>; // raw data type
        using EType = ap_uint<WPORT>; // element type
        using IType = ap_uint<WPTR>;  // index type
        using OpType = ap_uint<16>;   // instruction type
        static const int offset_address = 4; //(power of two) number of memory locations allocated for each individual point we can process   
        const DType opM = ap_uint<WDATA>("0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F");
        static const int DEP = NUM_POINTS * (1<<offset_address) * (WDATA / WPORT); // memory size as number of 64-bit words 

        secp256k1PA()
        {
            #pragma HLS array_partition variable=DataMemory type=cyclic factor=4 dim=1
            #pragma HLS bind_storage variable=DataMemory type=RAM_1WNR impl=BRAM
        }

    private:
        //data memory declaration
        EType DataMemory[DEP];

        void load_array(DType &op, IType ptr)
        {
            #pragma HLS inline
            for (unsigned i = 0; i < WDATA / WPORT; i++)
            {
                #pragma HLS unroll factor=4 skip_exit_check
                op.range(i * WPORT + WPORT - 1, i * WPORT) = DataMemory[ptr * WDATA / WPORT + i];
            }
        }


        void store_array(DType op, IType ptr)
        {
            #pragma HLS inline
            for (unsigned i = 0; i < WDATA / WPORT; i++)
            {
                #pragma HLS unroll factor=4 skip_exit_check
                DataMemory[ptr * WDATA / WPORT + i] = op.range(i * WPORT + WPORT - 1, i * WPORT);
            }
        }

        void copy_array(DType src, DType des) {
        #pragma HLS inline off
            for (unsigned i = 0; i < WDATA / WPORT; i++) {
                #pragma HLS unroll factor=4 skip_exit_check
                DataMemory[des * WDATA / WPORT + i] = DataMemory[src * WDATA / WPORT + i];
            }
        }

        void load_streamofblocks(hls::stream<ap_axiu<WDATA, 0, 0, 0>> &tuple_iP,
                                 hls::stream<ap_axiu<WDATA, 0, 0, 0>> &tuple_iQ, 
                                 hls::stream_of_blocks<point_jacobian> &tuple_oP,
                                 hls::stream_of_blocks<point_jacobian> &tuple_oQ){
            #pragma HLS INLINE off
            // tuple represents an affine point and the scalar which needs to be multiplied together
            for (unsigned i = 0; i < NUM_POINTS; i++)
            {
                hls::write_lock<point_jacobian> tp(tuple_oP);
                hls::write_lock<point_jacobian> tq(tuple_oQ);
                for (unsigned j = 0; j < 3; j++)
                {
                    tp[j] = tuple_iP.read().data;
                    tq[j] = tuple_iQ.read().data;
                }
            }
        }

        void output_streamofblocks(hls::stream_of_blocks<point_jacobian> &tuple_iP,
                                   hls::stream_of_blocks<point_jacobian> &tuple_iQ, 
                                   hls::stream<ap_axiu<WDATA, 0, 0, 0>> &pointP,
                                   hls::stream<ap_axiu<WDATA, 0, 0, 0>> &pointQ){
            #pragma HLS INLINE off
            // tuple represents an affine point + the scalar which needs to be multiplied together
            for (unsigned i = 0; i < NUM_POINTS; i++)
            {
                hls::read_lock<point_jacobian> streamP(tuple_iP);
                hls::read_lock<point_jacobian> streamQ(tuple_iQ);
                for (unsigned j = 0; j < 3; j++)
                {
                    ap_axiu<WDATA, 0, 0, 0> vp;
                    vp.data = streamP[j];
                    pointP.write(vp);

                    ap_axiu<WDATA, 0, 0, 0> vq;
                    vq.data = streamQ[j];
                    pointQ.write(vq);
                }
            }
        }

        void sub(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result)
        {
            #pragma HLS inline
            ap_uint<257> sum = A - B;
            result = sum >= opM ? ap_uint<257>(sum + opM).range(255, 0) : sum.range(255, 0);
        }

        void add(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result)
        {
            #pragma HLS inline
            ap_uint<257> sum = A + B;
            result = sum >= opM ? ap_uint<257>(sum - opM).range(255, 0) : sum.range(255, 0);
        }

        template <int INPUT_SIZE, int OUTPUT_SIZE>
        void karatsuba32(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y, ap_uint<OUTPUT_SIZE> &R)
        {
            #pragma HLS expression_balance
            ap_uint<INPUT_SIZE / 2> X_hi = X.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
            ap_uint<INPUT_SIZE / 2> X_lo = X.range((INPUT_SIZE / 2) - 1, 0);
            ap_uint<INPUT_SIZE / 2> Y_hi = Y.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
            ap_uint<INPUT_SIZE / 2> Y_lo = Y.range((INPUT_SIZE / 2) - 1, 0);

            ap_uint<(INPUT_SIZE / 2) + 1> r = X_hi + X_lo;
            ap_uint<(INPUT_SIZE / 2) + 1> s = Y_hi + Y_lo;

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

            // last stage
            ap_uint<OUTPUT_SIZE> mul = pq + (ap_uint<OUTPUT_SIZE>(u) << (INPUT_SIZE / 2));

            R = mul;
        }

        template <int INPUT_SIZE, int OUTPUT_SIZE>
        void karatsuba64(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y, ap_uint<OUTPUT_SIZE> &R)
        {
            #pragma HLS expression_balance
            ap_uint<INPUT_SIZE / 2> X_hi = X.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
            ap_uint<INPUT_SIZE / 2> X_lo = X.range((INPUT_SIZE / 2) - 1, 0);
            ap_uint<INPUT_SIZE / 2> Y_hi = Y.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
            ap_uint<INPUT_SIZE / 2> Y_lo = Y.range((INPUT_SIZE / 2) - 1, 0);

            ap_uint<34> r = (ap_uint<1>(0), ap_uint<33>(X_hi + X_lo));
            ap_uint<34> s = (ap_uint<1>(0), ap_uint<33>(Y_hi + Y_lo));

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

            // last stage
            ap_uint<OUTPUT_SIZE> mul = pq + (ap_uint<OUTPUT_SIZE>(u) << (INPUT_SIZE / 2));
            R = mul;
        }

        // we implement the 128x128 multiplication as a combination of comba+karatsuba multiplication
        template <int INPUT_SIZE, int OUTPUT_SIZE>
        void karatsuba(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y, ap_uint<OUTPUT_SIZE> &R)
        {
            #pragma HLS expression_balance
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

            ap_uint<OUTPUT_SIZE> mid2 = (ap_uint<OUTPUT_SIZE>(mid) << INPUT_SIZE / 2) + p;

            ap_uint<OUTPUT_SIZE> mul = (ap_uint<OUTPUT_SIZE>(s) << INPUT_SIZE) + mid2;

            R = mul;
        }

        /**
         * @brief: aop--all operations
         * type: 000-addMod;    001-subMod;     010-prodMod
         */
        void aop(ap_uint<2> type, DType opA, DType opB, DType& opR, IType pr1, IType& pr2)
        {
            #pragma HLS PIPELINE
            DType sum;
            
            if(type == AOP_ADDMOD)
                add(opA, opB, sum);
            
            else if(type == AOP_SUBMOD)
                sub(opA, opB, sum);

            else if(type == AOP_PRODMOD){    
                #pragma HLS expression_balance

                ap_uint<128> aH = opA.range(255, 128);
                ap_uint<128> aL = opA.range(127, 0);
                ap_uint<128> bH = opB.range(255, 128);
                ap_uint<128> bL = opB.range(127, 0);

                ap_uint<256> aLbH;
                karatsuba<128, 256>(aL, bH, aLbH);

                ap_uint<256> aHbL;
                karatsuba<128, 256>(aH, bL, aHbL);

                ap_uint<256> aHbH;
                karatsuba<128, 256>(aH, bH, aHbH);

                ap_uint<256> aLbL;
                karatsuba<128, 256>(aL, bL, aLbL);

                ap_uint<512> mid = aLbH + aHbL;

                ap_uint<512> mid2 = (mid << 128) + aLbL;

                ap_uint<512> mul = (ap_uint<512>(aHbH) << 256) + mid2;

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

                ap_uint<256> s1 = c1.range(255, 252) + c1.range(255, 250) + c1.range(255, 249) + c1.range(255, 248) +
                                  c1.range(255, 247) + c1.range(255, 224);

                ap_uint<256> k11 = (s1 << 2) + (s1 << 1) + s1;

                ap_uint<256> k = (s1 << 32) + (k11 << 7) + (s1 << 6) + (s1 << 4) + s1;

                add(k, c0, sum);
                add(sum, w1, sum);
                add(sum, w2, sum);
                add(sum, w3, sum);
                add(sum, w4, sum);
                add(sum, w5, sum);
                add(sum, w6, sum);
                add(sum, c1, sum);

                if (sum >= opM)
                    sum -= opM;
            }

            opR = sum;
            pr2 = pr1;
        }

        void u_processor(IType pa, IType pb, IType pr, ap_uint<2> op_type){
            #pragma HLS INLINE off
            //from here we need to execute each instruction for every availale point
            for (unsigned i = 0; i < NUM_POINTS; i++)
            {
                #pragma HLS pipeline rewind
                #pragma HLS allocation function instances = aop limit = 1
                //no real dependence between loop iterations as each point accesses an address by offset
                #pragma HLS dependence variable=DataMemory type=inter false
                //in case pr=pa or pr=pb, its a false WAR dependence and can be ignored
                #pragma HLS dependence variable=DataMemory type=intra false
                    
                //Stage I: RR=read registers
                DType opA, opB;
                IType pr2 = pr + (i<<offset_address); //propagate write-back address through RR stage
                IType pa2 = pa + (i<<offset_address);
                IType pb2 = pb + (i<<offset_address); 
                ap_uint<2> op_type2 = op_type;
                load_array(opA, pa2);
                load_array(opB, pb2);
               
                //Stage II: EX=Execute instruction
                IType pr3; //propagate write-back address through Execute stage
                DType opR;
                aop(op_type2, opA, opB, opR, pr2, pr3);

                //Stage III: WB=Write Back
                store_array(opR, pr3);
            }
        }

        // st 10-36
        void addJacobian(hls::stream_of_blocks<point_jacobian>& streamP, hls::stream_of_blocks<point_jacobian>& streamQ,
                        hls::stream_of_blocks<point_jacobian>& streamR, hls::stream_of_blocks<point_jacobian>& streamG){
            #pragma HLS inline off
            #pragma HLS pipeline off
            //first operand will be stored starting with offset zero
            const int g_offset = 10; //offset address for second operand
            const int c_offset = 7; //offset address for copy of first operand

            //Instruction format:
            //opa  opb  opr  optype
            //xxxx_xxxx_xxxx_xxxx
            /*optype -> add: 0000
                 -> sub: 0001
                 -> prod:0010
            */
            const OpType InstrMem[18] = {
                OpType("0b0010001000110010"), // prodmod(2,2,3) s3 = s2^2
                OpType("0b0011001001000010"), // prodmod(3,2,4) s4 = s3*s2
                OpType("0b0011101000110010"), // prodmod(3,10,3) s3 = s3*X2
                OpType("0b0100101101000010"), // prodmod(4,11,4) s4 = s4*Y2
                OpType("0b0011000000110001"), // submod(3,0,3) s3 = s3-s0
                OpType("0b0100000101000001"), // submod(4,1,4) s4 = s4-s1
                OpType("0b0010001100100010"), // prodmod(2,3,2) s2 = s2*s3

                OpType("0b0011001101010010"), // prodMod(3,3,5) s5 = s3^2
                OpType("0b0101001101100010"), // prodMod(5,3,6) s6 = s5*s3
                OpType("0b0101000001010010"), // prodmod(5,0,5) s5 = s5*s0
                OpType("0b0101010100110000"), // addMod(5,5,3) s3 = s5 + s5
                OpType("0b0100010000000010"), // prodmod(4,4,0) s0 = s4^2
                OpType("0b0000001100000001"), // submod(0,3,0) s0 = s0-s3
                OpType("0b0000011000000001"), // submod(0,6,0) s0 = s0-s6
                
                OpType("0b0101000001010001"), // submod(5,0,5) s5 = s5-s0
                OpType("0b0101010001010010"), // prodmod(5,4,5) s5 = s5*s4
                OpType("0b0110000101100110"), // prodmod(6,1,6) s6 = s6*s1
                OpType("0b0101011000010001") // submod(5,6,1) s1 = s5-s6
            };

            #pragma HLS bind_storage variable=InstrMem type=ROM_1P impl=AUTO
            //in order to properly implement a ROM memory, it must be local to the function that uses it
            //declaring it as a class parameter will not work, and will try to implement it as RAM memory

            //flag register where we keep which results can be used and which should be discarded
            //this is based on last bit of our scalar, if last bit in scalar is 1 then we keep result from u_processor
            //otherwise it means that the addition should not take place and we can discard it
            ap_uint<NUM_POINTS> keep_flag = 0;
            //flag register to keep track which point have coordintate Z equal to zero
            //in this case the result of the addition should be the second point copied
            ap_uint<NUM_POINTS> zero_flag = 0;
            
            LOAD_INTO_MEM:{
                //tuple represents an affine point and the scalar which needs to be multiplied together
                LOAD_P:for (unsigned i = 0; i < NUM_POINTS; i++)
                {
                    hls::read_lock<point_jacobian> p(streamP);
                    for (unsigned j = 0; j < 3; j++)
                    {
                        DType coordinate = p[j];
                        zero_flag = ap_uint<NUM_POINTS>(((j == 2) & (coordinate == 0)) << i) | zero_flag;
                        store_array(coordinate, j + (i<<offset_address));
                    }
                }

                //we have to schedule the stream loading separately as we have only one write port
                LOAD_Q:for (unsigned i = 0; i < NUM_POINTS; i++)
                {
                    hls::read_lock<point_jacobian> q(streamQ);
                    for (unsigned j = 0; j < 3; j++)
                    {
                        DType coordinate = q[j];
                        keep_flag = ap_uint<NUM_POINTS>(((j == 2) & coordinate[0]) << i) | keep_flag;
                        store_array(coordinate, j + (i<<offset_address) + g_offset);
                    }
                }

                COPY_P:for (unsigned i = 0; i < NUM_POINTS; i++)
                {
                    for (unsigned j = 0; j < 3; j++)
                    {
                        copy_array(j + (i<<offset_address), j + (i<<offset_address) + c_offset); //create a copy of P
                    }
                }
            }

            PROCESS_POINTS:{
                for (ap_uint<5> pc = 0; pc < 18; pc++)
                {
                    //Stage I: IF=fetch instruction from memory
                    OpType instruct = InstrMem[pc];
                
                    //Stage II: ID=decode instruction
                    IType pa = IType(0x00F & instruct.range(15, 12));
                    IType pb = IType(0x00F & instruct.range(11, 8));
                    IType pr = IType(0x00F & instruct.range(7, 4));
                    ap_uint<2> op_type = instruct.range(2, 0);
                
                    //Stage III: EX=process batch of points
                    u_processor(pa, pb, pr, op_type);
                }
            }

            STREAM_RESULTS:{
                for (unsigned i = 0; i < NUM_POINTS; i++)
                {
                    hls::write_lock<point_jacobian> pr(streamR);
                    hls::write_lock<point_jacobian> pg(streamG);
                    for (unsigned j = 0; j < 3; j++)
                    {   
                        DType r1, r2, g;
                        load_array(r1, j + (i<<offset_address));
                        load_array(r2, j + (i<<offset_address) + c_offset);
                        load_array(g, j + (i<<offset_address) + g_offset);
                        
                        //we need to see if we can use the result computed by u_processor
                        if(keep_flag[i]){ //in this case we can use result from u_processor
                            if(zero_flag[i]){ //check if we have addition with zero, in which case we copy the second operand as result
                                pr[j] = j==2 ? ap_uint<256>("0x1") : g; //we don't have a Z coordinate for G, so we set it to 1    
                            } else {
                                pr[j] = r1; //here we can use result from u_processor
                            }
                        } else { //otherwise the addition should not have taken place and we need to stream initial value
                            pr[j] = r2;
                        }
                        
                        pg[j] = j == 2 ? g >> 1 : g; //only shift scalar by one position
                    }
                }
            }
        }

    public:
        void process(hls::stream<ap_axiu<WDATA, 0, 0, 0>> &streamP, hls::stream<ap_axiu<WDATA, 0, 0, 0>> &streamQ, // input streams
                     hls::stream<ap_axiu<WDATA, 0, 0, 0>> &streamR, hls::stream<ap_axiu<WDATA, 0, 0, 0>> &streamG) // output streams
        {
            #pragma HLS DATAFLOW
            hls::stream_of_blocks<point_jacobian, NUM_POINTS+2> stream_r, stream_p, stream_q, stream_g; //we need to extra slots to avoid deadlock
            load_streamofblocks(streamP, streamQ, stream_p, stream_q);
            addJacobian(stream_p, stream_q, stream_r, stream_g);
            output_streamofblocks(stream_r, stream_g, streamR, streamG);
        }
    };

extern "C"
{
    void secp256k1_pointadd(hls::stream<ap_axiu<256, 0, 0, 0>> &P, // this will be (Rx,Ry,Rx) point in PM algorithm
                               hls::stream<ap_axiu<256, 0, 0, 0>> &Q, // this will be (Px/Gx,Py/Gy,scalar) in PM algorithm
                               hls::stream<ap_axiu<256, 0, 0, 0>> &R, // this will be the (Rx,Ry,Rz) result point
                               hls::stream<ap_axiu<256, 0, 0, 0>> &G) // we propagate (Px/Gx,Py/Gy,scalar) further
    {
        #pragma HLS interface ap_ctrl_none port = return
        secp256k1PA<256, 64, 8> pointAdder;
        pointAdder.process(P, Q, R, G);
    }
}
