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

void execute_unit(hls::stream<aop_instr> &aop_stream,
                  hls::stream<DType> &opA_stream,
                  hls::stream<DType> &opB_stream,
                  hls::stream<DType> &opR_stream,
                  hls::stream<IType> &pr_stream_sched,
                  hls::stream<IType> &pr_stream_mem)
{
#pragma HLS PIPELINE style = frp
#pragma HLS expression_balance

    MALU malu_unit;
    aop_instr aop_current;

    if (!aop_stream.read_nb(aop_current))
        return;

    DType opA = opA_stream.read();
    DType opB = opB_stream.read();

    ap_uint<2> type = aop_current.op;
    IType pr = aop_current.pr;
    DType opR;

    //execute operation
    malu_unit.execute(type, opA, opB, opR);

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
