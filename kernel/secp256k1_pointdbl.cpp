
#include "secp256k1.hpp"
    
    template <int WDATA, int WPORT, int WPTR>
    class secp256k1PD{
    public:
        using DType = ap_uint<WDATA>; // raw data type
        using EType = ap_uint<WPORT>; // element type
        using IType = ap_uint<WPTR>;  // index type
        using OpType = ap_uint<16>;   // instruction type
        static const int offset_address = 4; //(power of two) number of memory locations allocated for each individual point we can process   
        const DType opM = ap_uint<WDATA>("0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F");
        static const int DEP = NUM_POINTS * (1<<offset_address) * (WDATA / WPORT); // memory size as number of 64-bit words 

        secp256k1PD(){
            #pragma HLS array_partition variable=DataMemory type=cyclic factor=4 dim=1
            #pragma HLS bind_storage variable=DataMemory type=RAM_1WNR impl=BRAM
        }

    private:
        //data memory declaration
        EType DataMemory[DEP];

        void load_array(DType &op, IType ptr){
            for (int i = 0; i < WDATA / WPORT; i++)
            {
                #pragma HLS unroll factor=4 skip_exit_check
                op.range(i * WPORT + WPORT - 1, i * WPORT) = DataMemory[ptr * WDATA / WPORT + i];
            }
        }


        void store_array(DType op, IType ptr){
            for (int i = 0; i < WDATA / WPORT; i++)
            {
                #pragma HLS unroll factor=4 skip_exit_check
                DataMemory[ptr * WDATA / WPORT + i] = op.range(i * WPORT + WPORT - 1, i * WPORT);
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
                for (unsigned int j = 0; j < 3; j++)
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
            #pragma HLS INLINE
            ap_uint<257> sum = A - B;
            result = sum >= opM ? ap_uint<257>(sum + opM).range(255, 0) : sum.range(255, 0);
        }

        void add(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result)
        {
            #pragma HLS INLINE
            ap_uint<257> sum = A + B;
            result = sum >= opM ? ap_uint<257>(sum - opM).range(255, 0) : sum.range(255, 0);
        }

        template <int INPUT_SIZE, int OUTPUT_SIZE>
        void karatsuba32(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y, ap_uint<OUTPUT_SIZE> &R)
        {
            #pragma HLS INLINE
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
            #pragma HLS INLINE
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
            #pragma HLS INLINE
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

        void mul(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result){
            #pragma HLS INLINE

            ap_uint<128> aH = A.range(255, 128);
            ap_uint<128> aL = A.range(127, 0);
            ap_uint<128> bH = B.range(255, 128);
            ap_uint<128> bL = B.range(127, 0);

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

            add(k, c0, result);
            add(result, w1, result);
            add(result, w2, result);
            add(result, w3, result);
            add(result, w4, result);
            add(result, w5, result);
            add(result, w6, result);
            add(result, c1, result);

            if (result >= opM)
                result -= opM;

        }


        /**
         * @brief: aop--all operations
         * type: 000-addMod;    001-subMod;     010-prodMod
         */
        void aop(ap_uint<2> type, DType opA, DType opB, DType& opR)
        {
            #pragma HLS PIPELINE
            #pragma HLS expression_balance
            DType sum;
            
            if(type == AOP_ADDMOD)
                add(opA, opB, sum);
            
            else if(type == AOP_SUBMOD)
                sub(opA, opB, sum);
            
            else if(type == AOP_PRODMOD)
                mul(opA, opB, sum);

            opR = sum;
        }

        //this implements the instruction fetch and instruction decode stages of the point processing unit
        void if_id_task(hls::stream<IType>& pa_stream, hls::stream<IType>& pb_stream, hls::stream<IType>& pr_stream, hls::stream<ap_uint<2>>& op_stream){ //outputs to RR stage
            
            #pragma HLS INLINE off

            //Instruction format:
            //opa  opb  opr  optype
            //xxxx_xxxx_xxxx_xxxx
            /*optype -> add: 0000
                 -> sub: 0001
                 -> prod:0010
            */
            const OpType InstrMem[24] = {
                OpType("0b0010001010000010"), // prodmod(2,2,8)
                OpType("0b0001000100110010"), // prodmod(1,1,3)
                OpType("0b0000000001000010"), // prodmod(0,0,4)
                OpType("0b0011001101010010"), // prodmod(3,3,5)

                OpType("0b0011100010000000"), // addmod(3,8,8)
                OpType("0b0001001010010000"), // addmod(1,2,9)
                OpType("0b1001100110010010"), // prodmod(9,9,9)
                OpType("0b1001100000100001"), // subMod(9,8,2) -> Z2

                OpType("0b0000001110000000"), // addMod(0,3,8)
                OpType("0b0100010110010000"), // addmod(4,5,9)
                OpType("0b1000100010000010"), // prodMod(8,8,8)
                OpType("0b1000100110000001"), // submod(8,9,8)
                OpType("0b1000100001100000"), // addmod(8,8,6)
                OpType("0b0110011010010000"), // addmod(6,6,9)
                OpType("0b0100010010000000"), // addmod(4,4,8) 
                OpType("0b1000010001110000"), // addmod(8,4,7)
                OpType("0b0111011110000010"), // prodmod(7,7,8)
                OpType("0b1000100100000001"), // submod(8,9,0) -> X2

                OpType("0b0101010110000000"), // addmod(5,5,8)
                OpType("0b0110000010010001"), // submod(6,0,9)
                OpType("0b1001011110010010"), // prodmod(9,7,9)
                OpType("0b1000100010000000"), // addmod(8,8,8)
                OpType("0b1000100010000000"), // addmod(8,8,8)
                OpType("0b1001100000010001")  // submod(9,8,1) -> Y2
            };


            #pragma HLS bind_storage variable=InstrMem type=ROM_1P impl=AUTO
            //in order to properly implement a ROM memory, it must be local to the function that uses it
            //declaring it as a class parameter will not work, and will try to implement it as RAM memory

            for (unsigned int pc = 0; pc < 24; pc++){
                #pragma HLS pipeline
                OpType instruct = InstrMem[pc];
                IType pa = IType(0x00F & instruct.range(15, 12));
                IType pb = IType(0x00F & instruct.range(11, 8));
                IType pr = IType(0x00F & instruct.range(7, 4));
                ap_uint<2> op_type = instruct.range(2, 0);
                for(unsigned int i=0; i<NUM_POINTS; i++){
                    IType pr_offset = pr + (i<<offset_address);
                    IType pa_offset = pa + (i<<offset_address);
                    IType pb_offset = pb + (i<<offset_address);
                    pa_stream.write(pa_offset);
                    pb_stream.write(pb_offset);
                    pr_stream.write(pr_offset);
                    op_stream.write(op_type);
                } 
            }
        }

        //this implements the register read stage of the point processing unit
        void rr_task(hls::stream<IType>& pa_stream, hls::stream<IType>& pb_stream, hls::stream<IType>& pr_stream_id, hls::stream<ap_uint<2>>& op_stream_id, //inputs from IF_ID stage
                    hls::stream<DType>& opA_stream, hls::stream<DType>& opB_stream, hls::stream<IType>& pr_stream_ex, hls::stream<ap_uint<2>>& op_stream_ex, //outputs to EX stage
                    hls::stream<IType>& pr_stream_wb, hls::stream<DType>& opR_stream){ //inputs from EX stage 
            
            #pragma HLS INLINE off

            static xf::common::utils_hw::UramArray<1, 4096, 1> free_list;

            //for(unsigned int i=0; i<NUM_POINTS; i++){
                //#pragma HLS pipeline
                //#pragma HLS dependence variable=DataMemory type=inter false
                //#pragma HLS dependence variable=DataMemory type=intra false
                //#pragma HLS DEPENDENCE variable = free_list.blocks inter false

                IType pa = pa_stream.read();
                IType pb = pb_stream.read();
                IType pr_id = pr_stream_id.read();
                ap_uint<2> op_id = op_stream_id.read();

                ap_uint<1> pa_blocked, pb_blocked;
                do{
                    IType pr;
                    if(pr_stream_wb.read_nb(pr)) { 
                    //check if we need to update free_list
                    //if multiple addresses available update all of them
                        DType opR = opR_stream.read();
                        store_array(opR, pr);
                        free_list.write(pr, 0);
                    }               
                    //check freelist
                    pa_blocked = free_list.read(pa);
                    pb_blocked = free_list.read(pb);
                }while(pa_blocked == ap_uint<1>("0x1") || pb_blocked == ap_uint<1>("0x1"));
                    
                DType opA, opB;
                load_array(opA, pa);
                load_array(opB, pb);
                free_list.write(pr_id, 1);
                opA_stream.write(opA);
                opB_stream.write(opB);
                pr_stream_ex.write(pr_id);
                op_stream_ex.write(op_id);        
                
            //}
        }

        //this implements the execute stage of the point processing unit
        void ex_task(hls::stream<DType>& opA_stream, hls::stream<DType>& opB_stream, hls::stream<IType>& pr_stream_rr, hls::stream<ap_uint<2>>& op_stream, //inputs from RR stage
                     hls::stream<DType>& opR_stream, hls::stream<IType>& pr_stream_ex){ //outputs to WB
            
            #pragma HLS INLINE off
            #pragma HLS pipeline
            DType opA = opA_stream.read();
            DType opB = opB_stream.read();
            IType pr = pr_stream_rr.read();
            ap_uint<2> op_type = op_stream.read();
            
            DType opR;
            aop(op_type, opA, opB, opR);
            
            opR_stream.write(opR);
            pr_stream_ex.write(pr);
        }

        void u_processor(){
            #pragma HLS INLINE off
            #pragma HLS DATAFLOW
            
            //IF_ID streams
            hls::stream<IType> pa_stream_if_id("pa_stream_if_id");
            hls::stream<IType> pb_stream_if_id("pb_stream_if_id");
            hls::stream<IType> pr_stream_if_id("pr_stream_if_id");
            hls::stream<ap_uint<2>> op_stream_if_id("op_stream_if_id");
            
            //RR streams
            hls::stream<DType> opA_stream("opA_stream");
            hls::stream<DType> opB_stream("opB_stream");
            hls::stream<IType> pr_stream_rr("pr_stream_rr");
            hls::stream<ap_uint<2>> op_stream_rr("op_stream_rr");

            //EX streams
            hls::stream<DType> opR_stream("opR_stream");
            hls::stream<IType> pr_stream_ex("pr_stream_ex");
            

            if_id_task(pa_stream_if_id, pb_stream_if_id, pr_stream_if_id, op_stream_if_id);
            
            rr_task(pa_stream_if_id, pb_stream_if_id, pr_stream_if_id, op_stream_if_id, //inputs from IF_ID stage
                    opA_stream, opB_stream, pr_stream_rr, op_stream_rr, //outputs to EX stage
                    pr_stream_ex, opR_stream);

            ex_task(opA_stream, opB_stream, pr_stream_rr, op_stream_rr, //inputs from RR stage
                    opR_stream, pr_stream_ex);
        }

        // st 10-36
        void doubleJacobian(hls::stream_of_blocks<point_jacobian>& streamP, hls::stream_of_blocks<point_jacobian>& streamQ,
                            hls::stream_of_blocks<point_jacobian>& streamR, hls::stream_of_blocks<point_jacobian>& streamG){
            #pragma HLS INLINE off
            //this module must be sequential in order to not overwrite data memory with values from new batch
            #pragma HLS PIPELINE off 
            const int g_offset = 10;
            LOAD_INTO_MEM:{
                //tuple represents an affine point and the scalar which needs to be multiplied together
                LOAD_P:for (unsigned i = 0; i < NUM_POINTS; i++)
                {
                    #pragma HLS pipeline
                    hls::read_lock<point_jacobian> p(streamP);
                    for (unsigned j = 0; j < 3; j++)
                    {
                        DType coordinate = p[j];
                        store_array(coordinate, j + (i<<offset_address));
                    }
                }

                //we have to schedule the stream loading separately as we have only one write port
                LOAD_Q:for (unsigned i = 0; i < NUM_POINTS; i++)
                {
                    #pragma HLS pipeline
                    hls::read_lock<point_jacobian> q(streamQ);
                    for (unsigned j = 0; j < 3; j++)
                    {
                        DType coordinate = q[j];
                        store_array(coordinate, j + (i<<offset_address) + g_offset);
                    }
                }
            }

            PROCESS_POINTS:{ //start our point processing unit 
                u_processor();
            }

            STREAM_RESULTS:{
                //here we can parallel load as we have two read ports
                for (unsigned i = 0; i < NUM_POINTS; i++)
                {
                    #pragma HLS pipeline
                    hls::write_lock<point_jacobian> pr(streamR);
                    hls::write_lock<point_jacobian> pg(streamG);
                    for (unsigned j = 0; j < 3; j++)
                    {   
                        DType r, g;
                        load_array(r, j + (i<<offset_address));
                        load_array(g, j + (i<<offset_address) + g_offset);
                        pr[j] = r;
                        pg[j] = g;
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
            doubleJacobian(stream_p, stream_q, stream_r, stream_g);
            output_streamofblocks(stream_r, stream_g, streamR, streamG);
        }
    };

extern "C"
{
    void secp256k1_pointdbl(hls::stream<ap_axiu<256, 0, 0, 0>> &P, // this will be (Rx,Ry,Rx) point in PM algorithm
                            hls::stream<ap_axiu<256, 0, 0, 0>> &Q, // this will be (Px/Gx,Py/Gy,scalar) in PM algorithm
                            hls::stream<ap_axiu<256, 0, 0, 0>> &R, // this will be the (Rx,Ry,Rz) result point
                            hls::stream<ap_axiu<256, 0, 0, 0>> &G) // we propagate (Px/Gx,Py/Gy,scalar) further
    {
#pragma HLS interface ap_ctrl_none port = return
        secp256k1PD<256, 64, 12> pointDouble;
        pointDouble.process(P, Q, R, G);
    }
}
