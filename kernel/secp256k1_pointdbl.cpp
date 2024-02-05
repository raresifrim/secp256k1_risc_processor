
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
#pragma HLS PIPELINE

  // status reg that holds the free state of each memory location
  static ap_uint<MDEP / (MDATA / MPORT)> free_list = 0;

  static ap_uint<1> operands_blocked = 0;
  static ap_uint<1> pa_blocked = 0;
  static ap_uint<1> pb_blocked = 0;
  static instruction_woffset instr = {};

  IType pr;
  bool write = pr_stream.read_nb(pr);
  if(!operands_blocked) //if we have a blocked instruction don't overwrite it!
    bool read = instr_stream_i.read_nb(instr);

  ap_uint<MDEP / (MDATA / MPORT)> temp_list = free_list;

  if (write)
  { // write has priority first and should be hadled everytime it has data available
    temp_list[pr] = ap_uint<1>("0x0");
  }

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

  IType pr;
  if (pr_stream.read_nb(pr))
  { // write has priority first and should be hadled everytime it has data available
    DType opR = opR_stream.read();
    DataMemory.store_array(pr, opR);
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

        IType address_r = j + instr.pr;
        #pragma HLS bind_op variable = address_r op = add impl = fabric
        DataMemory.load_array(address_r, r);

        IType address_g = j + instr.pr + g_offset;
        #pragma HLS bind_op variable = address_g op = add impl = fabric
        DataMemory.load_array(address_g, g);

        rs[j] = r;
        gs[j] = g;
      }
      return;
    }

    if (instr.op == AOP_STORE)
    {
      hls::read_lock<point_jacobian> p(streamP);
      hls::read_lock<point_jacobian> q(streamQ);
      for (ap_uint<2> j = 0; j < 3; j++)
      {
        DType coordinate_p = p[j];
        DType coordinate_q = q[j];

        IType address_p = j + instr.pr;
        #pragma HLS bind_op variable = address_p op = add impl = fabric
        IType address_q = j + instr.pr + g_offset;
        #pragma HLS bind_op variable = address_q op = add impl = fabric

        DataMemory.store_array(address_q, coordinate_q);
        DataMemory.store_array(address_p, coordinate_p);
      }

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
  const OpType InstrMem[26] = {
      OpType("0b0000000000000100"), // store(P,Q)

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
      OpType("0b1001100000010001"), // submod(9,8,1) -> Y2

      OpType("0b0000000100001000"), // load(P,Q)
  };

#pragma HLS bind_storage variable = InstrMem type = ROM_1P impl = AUTO
// in order to properly implement a ROM memory, it must be local to the
// function that uses it declaring it as a class parameter will not work, and
// will try to implement it as RAM memory
#pragma HLS PIPELINE off
  for (unsigned pc = 0; pc < 26; pc++)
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
  void secp256k1_pointdbl(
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

    // must add extra slot to each stream buffer in order to avoid deadlock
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
