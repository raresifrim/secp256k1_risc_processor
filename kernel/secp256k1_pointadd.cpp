#include "secp256k1.hpp"

void load_streamofblocks(hls::stream<pkt> &tuple_iP,
                         hls::stream<pkt> &tuple_iQ,
                         hls::stream_of_blocks<point_jacobian> &tuple_oP,
                         hls::stream_of_blocks<point_jacobian> &tuple_oQ)
{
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
                           hls::stream<pkt> &pointP,
                           hls::stream<pkt> &pointQ)
{
    // tuple represents an affine point + the scalar which needs to be multiplied together
    for (unsigned i = 0; i < NUM_POINTS; i++)
    {
        hls::read_lock<point_jacobian> streamP(tuple_iP);
        hls::read_lock<point_jacobian> streamQ(tuple_iQ);
        for (unsigned int j = 0; j < 3; j++)
        {
            pkt vp;
            vp.data = streamP[j];
            pointP.write(vp);

            pkt vq;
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
#pragma HLS bind_op variable = sum op = add impl = fabric
#pragma HLS bind_op variable = sum op = sub impl = fabric
};

void add(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result)
{
#pragma HLS INLINE
    ap_uint<257> sum = A + B;
    result = sum >= opM ? ap_uint<257>(sum - opM).range(255, 0) : sum.range(255, 0);
#pragma HLS bind_op variable = sum op = add impl = fabric
#pragma HLS bind_op variable = sum op = sub impl = fabric
}

template <int INPUT_SIZE, int OUTPUT_SIZE>
void karatsuba32(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y,
                 ap_uint<OUTPUT_SIZE> &R)
{
#pragma HLS INLINE

    ap_uint<INPUT_SIZE / 2> X_hi = X.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
    ap_uint<INPUT_SIZE / 2> X_lo = X.range((INPUT_SIZE / 2) - 1, 0);
    ap_uint<INPUT_SIZE / 2> Y_hi = Y.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
    ap_uint<INPUT_SIZE / 2> Y_lo = Y.range((INPUT_SIZE / 2) - 1, 0);

    ap_uint<(INPUT_SIZE / 2) + 1> r = X_hi + X_lo;
    ap_uint<(INPUT_SIZE / 2) + 1> s = Y_hi + Y_lo;
#pragma HLS bind_op variable = r op = add impl = fabric
#pragma HLS bind_op variable = s op = add impl = fabric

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
#pragma HLS bind_op variable = sumpq op = add impl = fabric
#pragma HLS bind_op variable = u op = sub impl = fabric

    // last stage
    ap_uint<OUTPUT_SIZE> mul = pq + (ap_uint<OUTPUT_SIZE>(u) << (INPUT_SIZE / 2));
#pragma HLS bind_op variable = mul op = add impl = fabric

    R = mul;
}

template <int INPUT_SIZE, int OUTPUT_SIZE>
void karatsuba64(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y,
                 ap_uint<OUTPUT_SIZE> &R)
{

#pragma HLS INLINE

    ap_uint<INPUT_SIZE / 2> X_hi = X.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
    ap_uint<INPUT_SIZE / 2> X_lo = X.range((INPUT_SIZE / 2) - 1, 0);
    ap_uint<INPUT_SIZE / 2> Y_hi = Y.range(INPUT_SIZE - 1, INPUT_SIZE / 2);
    ap_uint<INPUT_SIZE / 2> Y_lo = Y.range((INPUT_SIZE / 2) - 1, 0);

    ap_uint<34> r = (ap_uint<1>(0), ap_uint<33>(X_hi + X_lo));
    ap_uint<34> s = (ap_uint<1>(0), ap_uint<33>(Y_hi + Y_lo));
#pragma HLS bind_op variable = r op = add impl = fabric
#pragma HLS bind_op variable = s op = add impl = fabric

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
#pragma HLS bind_op variable = sumpq op = add impl = fabric
#pragma HLS bind_op variable = u op = sub impl = fabric

    // last stage
    ap_uint<OUTPUT_SIZE> mul = pq + (ap_uint<OUTPUT_SIZE>(u) << (INPUT_SIZE / 2));
#pragma HLS bind_op variable = mul op = add impl = fabric

    R = mul;
}

// we implement the 128x128 multiplication as a combination of comba+karatsuba
// multiplication
template <int INPUT_SIZE, int OUTPUT_SIZE>
void karatsuba(ap_uint<INPUT_SIZE> X, ap_uint<INPUT_SIZE> Y,
               ap_uint<OUTPUT_SIZE> &R)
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
#pragma HLS bind_op variable = mid op = add impl = fabric

    ap_uint<OUTPUT_SIZE> mid2 = (ap_uint<OUTPUT_SIZE>(mid) << INPUT_SIZE / 2) + p;
#pragma HLS bind_op variable = mid2 op = add impl = fabric

    ap_uint<OUTPUT_SIZE> mul = (ap_uint<OUTPUT_SIZE>(s) << INPUT_SIZE) + mid2;
#pragma HLS bind_op variable = mul op = add impl = fabric

    R = mul;
}

void mul(ap_uint<256> A, ap_uint<256> B, ap_uint<256> &result)
{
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
#pragma HLS bind_op variable = mid op = add impl = fabric

    ap_uint<512> mid2 = (mid << 128) + aLbL;
#pragma HLS bind_op variable = mid2 op = add impl = fabric

    ap_uint<512> mul = (ap_uint<512>(aHbH) << 256) + mid2;
#pragma HLS bind_op variable = mul op = add impl = fabric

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

    ap_uint<256> s1 = c1.range(255, 252) + c1.range(255, 250) +
                      c1.range(255, 249) + c1.range(255, 248) +
                      c1.range(255, 247) + c1.range(255, 224);
#pragma HLS bind_op variable = s1 op = add impl = fabric
    ap_uint<256> k11 = (s1 << 2) + (s1 << 1) + s1;
#pragma HLS bind_op variable = k11 op = add impl = fabric
    ap_uint<256> k = (s1 << 32) + (k11 << 7) + (s1 << 6) + (s1 << 4) + s1;
#pragma HLS bind_op variable = k op = add impl = fabric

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
#pragma HLS bind_op variable = result op = sub impl = fabric
}
/**
 * @brief: aop--all operations
 * type: 0000-addMod; 0001-subMod; 0010-prodMod
 *       0100-store;  1000-load;
 */
void execute_unit(hls::stream<aop_instr> &aop_stream,
                  hls::stream<DType> &opA_stream,
                  hls::stream<DType> &opB_stream,
                  hls::stream<DType> &opR_stream,
                  hls::stream<IType> &pr_stream_sched,
                  hls::stream<IType> &pr_stream_mem)
{
#pragma HLS PIPELINE style = frp
#pragma HLS expression_balance

    aop_instr aop_current;

    if (!aop_stream.read_nb(aop_current))
        return;

    DType opA = opA_stream.read();
    DType opB = opB_stream.read();

    ap_uint<2> type = aop_current.op;
    IType pr = aop_current.pr;
    DType opR;

    if (type == AOP_ADDMOD)
        add(opA, opB, opR);

    else if (type == AOP_SUBMOD)
        sub(opA, opB, opR);

    else if (type == AOP_PRODMOD)
        mul(opA, opB, opR);

    // first update data memory
    pr_stream_mem.write(pr);
    opR_stream.write(opR);
    // then update free list so that operand values are available
    // when a blocked instruction is released
    pr_stream_sched.write(pr);
}

void schedule_unit( // inputs from fetch unit
    hls::stream<instruction_woffset> &instr_stream_i,
    // outputs to memory unit
    hls::stream<instruction_woffset> &instr_stream_o,
    // input from execute unit
    hls::stream<IType> &pr_stream)
{
#if NUM_POINTS == 8
    #pragma HLS PIPELINE OFF
#else
    #pragma HLS PIPELINE
#endif

  // status reg that holds the free state of each memory location
  static ap_uint<MDEP / (MDATA / MPORT)> free_list = 0;

  static ap_uint<1> operands_blocked = 0;
  static ap_uint<1> pa_blocked = 0;
  static ap_uint<1> pb_blocked = 0;
  static instruction_woffset instr = {};

#if NUM_POINTS == 8
    //for 8 points/batch we need to wait for all available results
    //otherwise we get wrong result because of bad sync in pipeline
    //also pipelining for 8 points per batch gives wrong behaviour while for any bigger sizes works without any problems           
    IType pr;
    if (pr_stream.read_nb(pr))
    { // write has priority first and should be hadled everytime it has data available
        free_list[pr] = ap_uint<1>("0x0");
        return;
    }

    // when operands are blocked we cannot read any new instruction
    // without processing the current one
    if (!operands_blocked)
    {
        if (instr_stream_i.read_nb(instr))
        {
            pa_blocked = free_list[instr.pa];
            pb_blocked = free_list[instr.pb];
            operands_blocked = pa_blocked || pb_blocked;
            if (operands_blocked)
                return;
        }
        else
            return; // no operands blocked and no instructions -> nothing to do
    }
    else
    {
        pa_blocked = free_list[instr.pa];
        pb_blocked = free_list[instr.pb];
        operands_blocked = pa_blocked || pb_blocked;
        if (operands_blocked)
            return;
    }

    // if no operands blocked then process current instruction
    // reset free_list when we STORE instruction as this flags a new set of inputs
    if (instr.op == AOP_STORE)
        free_list = ap_uint<MDEP / (MDATA / MPORT)>("0x0");
    else if (instr.op != AOP_LOAD) // mark that current destination register will be blocked until it's complete
        free_list[instr.pr] = ap_uint<1>("0x1");

    instr_stream_o.write(instr);

#else
  //pipeline behaviour can be leveraged when NUM_POINTS >= 16
  IType pr;
  bool write = pr_stream.read_nb(pr);
  if(!operands_blocked) //if we have a blocked instruction don't overwrite it!
    bool read = instr_stream_i.read_nb(instr);

  ap_uint<MDEP / (MDATA / MPORT)> temp_list = free_list;
  
  if (write) // write has priority first and should be hadled everytime it has data available
    temp_list[pr] = ap_uint<1>("0x0");

   // when operands are blocked we cannot read any new instruction
  // without processing the current one
  pa_blocked = temp_list[instr.pa];
  pb_blocked = temp_list[instr.pb];
  operands_blocked = pa_blocked || pb_blocked;
  if (operands_blocked)
    return;
    

  // if no operands blocked then process current instruction
  // reset free_list when we STORE instruction as this flags a new set of inputs
  if (instr.op == AOP_STORE)
    temp_list = ap_uint<MDEP / (MDATA / MPORT)>("0x0");
  else if (instr.op != AOP_LOAD) // mark that current destination register will be blocked until it's complete
    temp_list[instr.pr] = ap_uint<1>("0x1");

  free_list = temp_list; //update global free_list for next run
  instr_stream_o.write(instr);   
#endif
}

void memory_unit( // inputs from schedule unit
    hls::stream<instruction_woffset> &instr_stream,
    hls::stream_of_blocks<point_jacobian> &streamP,
    hls::stream_of_blocks<point_jacobian> &streamQ,
    // outputs to execute unit
    hls::stream<DType> &opA_stream, hls::stream<DType> &opB_stream,
    hls::stream<aop_instr> &aop_stream,
    // inputs from execution unit
    hls::stream<DType> &opR_stream, hls::stream<IType> &pr_stream,
    // final outputs to stream out
    hls::stream_of_blocks<point_jacobian> &streamR,
    hls::stream_of_blocks<point_jacobian> &streamG)
{

#pragma HLS PIPELINE off

    static BRAMmem DataMemory;
    // flag register where we keep which results can be used and which should be discarded
    // this is based on last bit of our scalar, if last bit in scalar is 1 then we keep result from u_processor
    // otherwise it means that the addition should not take place and we can discard it
    static ap_uint<NUM_POINTS> keep_flag = 0;
    // flag register to keep track which point have coordintate Z equal to zero
    // in this case the result of the addition should be the second point copied
    static ap_uint<NUM_POINTS> zero_flag = 0;
    // 1-bit FFs for checking keep and zero status of each individual point
    // will be used to update keep_flag and zero_flag status registers

    IType pr;
    if (pr_stream.read_nb(pr))
    { // write has priority first and should be hadled everytime it has data available
        DType opR = opR_stream.read();
        DataMemory.store_array(pr, opR);
        #if NUM_POINTS == 8
            //for 8 points/batch we need to wait for all available results
            //otherwise we get wrong result because of bad sync in pipeline 
            return;
        #endif

    }

    instruction_woffset instr;
    if (instr_stream.read_nb(instr))
    {
        if (instr.op == AOP_LOAD)
        { // in case of load we can output final results
            hls::write_lock<point_jacobian> rs(streamR);
            hls::write_lock<point_jacobian> gs(streamG);
            for (ap_uint<2> j = 0; j < 3; j++)
            {
                DType r, g;
                IType address_r = (keep_flag[0] == ap_uint<1>("0x1")) ? // check if we need to use result produced by PADD unit
                                    IType(j + instr.pr) : IType(j + instr.pr + c_offset);
                #pragma HLS bind_op variable = address_r op = add impl = fabric

                IType address_g = j + instr.pr + g_offset;
                #pragma HLS bind_op variable = address_g op = add impl = fabric

                DataMemory.load_array(address_r, r);
                DataMemory.load_array(address_g, g);

                if (zero_flag[0] == ap_uint<1>("0x1") && keep_flag[0] == ap_uint<1>("0x1"))
                {
                    rs[j] = (j == 2) ? DType("0x1") : g; // we don't have a Z coordinate for G, so we set it to 1
                }
                else
                {
                    rs[j] = r; // here we can use result from u_processor
                }
                gs[j] = g;
            }

            // update flags for new point
            zero_flag >>= 1;
            keep_flag >>= 1;
            // nothing to do after this instruction
            return;
        }

        if (instr.op == AOP_STORE)
        {
            ap_uint<3> p_zero = 0;
            ap_uint<3> q_keep = 0;
            hls::read_lock<point_jacobian> p(streamP);
            hls::read_lock<point_jacobian> q(streamQ);
            for (ap_uint<2> j = 0; j < 3; j++)
            {
                DType coordinate_p = p[j];
                DType coordinate_q = q[j];

                p_zero[j] = (coordinate_p == 0) ? ap_uint<1>("0x1") : ap_uint<1>("0x0");
                q_keep[j] = coordinate_q[MDATA-1];

                IType address_p = j + instr.pr;
                #pragma HLS bind_op variable = address_p op = add impl = fabric
                DataMemory.store_array(address_p, coordinate_p);

                IType address_p2 = j + instr.pr + c_offset;
                #pragma HLS bind_op variable = address_p2 op = add impl = fabric
                DataMemory.store_array(address_p2, coordinate_p);

                IType address_q = j + instr.pr + g_offset;
                #pragma HLS bind_op variable = address_q op = add impl = fabric

                if (j == 2)
                    DataMemory.store_array(address_q, DType(coordinate_q << 1));
                else
                    DataMemory.store_array(address_q, coordinate_q);
            }
            zero_flag = ap_uint<1>(p_zero[2]).concat(ap_uint<NUM_POINTS - 1>(zero_flag.range(NUM_POINTS - 1, 1)));
            keep_flag = ap_uint<1>(q_keep[2]).concat(ap_uint<NUM_POINTS - 1>(keep_flag.range(NUM_POINTS - 1, 1)));

            return;
        }

        DType opA, opB;
        DataMemory.load_array(instr.pa, opA);
        DataMemory.load_array(instr.pb, opB);
        // we also need to stream the execute unit instruction
        aop_instr aop_current;
#pragma HLS aggregate variable = aop_current compact = bit
        aop_current.pr = instr.pr;
        aop_current.op = instr.op.range(1, 0);

        opA_stream.write(opA);
        opB_stream.write(opB);
        aop_stream.write(aop_current);
    }
}

void fetch_unit( // current instruction
    hls::stream<instruction_woffset> &instr_stream)
{

    // Instruction format:
    // opa  opb  opr  optype
    // xxxx_xxxx_xxxx_xxxx
    /*optype -> add: 0000
         -> sub: 0001
         -> prod:0010
    */
    const OpType InstrMem[20] = {
        OpType("0b0000000000000100"), // store(P,Q)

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
        OpType("0b0101011000010001"), // submod(5,6,1) s1 = s5-s6

        OpType("0b0000000000001000"), // load(P,Q)
    };

#pragma HLS bind_storage variable = InstrMem type = ROM_1P impl = AUTO
// in order to properly implement a ROM memory, it must be local to the
// function that uses it declaring it as a class parameter will not work, and
// will try to implement it as RAM memory
#pragma HLS PIPELINE off
    for (unsigned pc = 0; pc < 20; pc++)
    {
#pragma HLS PIPELINE
        OpType instruct = InstrMem[pc];
        IType pa = IType(0x00F & instruct.range(15, 12));
        IType pb = IType(0x00F & instruct.range(11, 8));
        IType pr = IType(0x00F & instruct.range(7, 4));
        ap_uint<4> op_type = instruct.range(3, 0);

        for (unsigned i = 0; i < NUM_POINTS; i++)
        {
            instruction_woffset instr;
#pragma HLS aggregate variable = instr compact = bit
            instr.pr = pr + (i << offset_address);
            instr.pa = pa + (i << offset_address);
            instr.pb = pb + (i << offset_address);
            instr.op = op_type;
            instr_stream.write(instr);
        }
    }
}

extern "C"
{
    void secp256k1_pointadd(
        hls::stream<pkt> &P, // this will be (Rx,Ry,Rx) point in PM algorithm
        hls::stream<pkt> &Q, // this will be (Px/Gx,Py/Gy,scalar) in PM algorithm
        hls::stream<pkt> &R, // this will be the (Rx,Ry,Rz) result point
        hls::stream<pkt> &G) // we propagate (Px/Gx,Py/Gy,scalar) further
    {
#pragma HLS interface ap_ctrl_none port = return
#pragma HLS INTERFACE axis port = P
#pragma HLS INTERFACE axis port = Q
#pragma HLS INTERFACE axis port = R
#pragma HLS INTERFACE axis port = G

        // must add 2 extra slots to each stream buffer in order to avoid deadlock
        hls_thread_local hls::stream_of_blocks<point_jacobian> streamP, streamQ;
        hls_thread_local hls::stream_of_blocks<point_jacobian> streamR, streamG;
        hls_thread_local hls::stream<instruction_woffset> instr_stream_fu;
        hls_thread_local hls::stream<instruction_woffset> instr_stream_mu;
        hls_thread_local hls::stream<DType> opA_stream, opB_stream, opR_stream;
        hls_thread_local hls::stream<aop_instr> aop_stream;
        hls_thread_local hls::stream<IType> pr_stream_mu, pr_stream_su;

        hls_thread_local hls::task streamin_task(load_streamofblocks,
                                                 P, Q,
                                                 streamP, streamQ);

        hls_thread_local hls::task fetch_task(fetch_unit,
                                              instr_stream_fu);

        hls_thread_local hls::task schedule_task(schedule_unit,
                                                 instr_stream_fu,
                                                 instr_stream_mu,
                                                 pr_stream_su);

        hls_thread_local hls::task memory_task(memory_unit,
                                               instr_stream_mu,
                                               streamP, streamQ,
                                               opA_stream, opB_stream, aop_stream,
                                               opR_stream, pr_stream_mu,
                                               streamR, streamG);

        hls_thread_local hls::task execute_task(execute_unit,
                                                aop_stream,
                                                opA_stream, opB_stream,
                                                opR_stream, pr_stream_su,
                                                pr_stream_mu);

        hls_thread_local hls::task streamout_task(output_streamofblocks,
                                                  streamR, streamG,
                                                  R, G);
    }
}
