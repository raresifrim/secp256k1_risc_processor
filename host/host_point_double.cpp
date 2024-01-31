#include "xcl2.hpp"
#include <ap_int.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <new>
#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <string>
#include <thread>
#include <unistd.h>
#include <iomanip>

#include "event_timer.hpp"
#include "../kernel/secp256k1.hpp"
#include "xf_security/ecdsa_jocobian.hpp"

#include <sys/time.h>

inline int tvdiff(struct timeval *tv0, struct timeval *tv1)
{
	return (tv1->tv_sec - tv0->tv_sec) * 1000000 + (tv1->tv_usec - tv0->tv_usec);
}

void init_data(std::vector<ap_uint<256>> &p,
			   std::vector<ap_uint<256>> &q,
			   std::vector<ap_uint<256>> &r,
			   std::vector<ap_uint<256>> &g)
{
	ap_uint<256> Gx = ap_uint<256>("0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798"); //GX
    ap_uint<256> Gy = ap_uint<256>("0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8"); //GY
	
	ap_uint<256> pdbx = Gx;
	ap_uint<256> pdby = Gy;
	ap_uint<256> pdbz = ap_uint<256>(0x1);
	//generate 2G, 4G...(2xTEST_RUNS)G
	//uses existing implementation of ecdsa point double from Vitis Libraries
	for (int k = 0; k < TEST_RUNS; k++){
		xf::security::ecdsaSecp256k1<256> ecdsa_engine;
    	ecdsa_engine.init();

		p.push_back(pdbx);
		p.push_back(pdby);
		p.push_back(pdbz);
		q.push_back(Gx);
		q.push_back(Gy);
		q.push_back(ap_uint<256>(0x1));

		ecdsa_engine.doubleJacobian(pdbx, pdby, pdbz, pdbx, pdby, pdbz);

		r.push_back(pdbx);
		r.push_back(pdby);
		r.push_back(pdbz);
		g.push_back(Gx);
		g.push_back(Gy);
		g.push_back(ap_uint<256>(0x1));
	}
}


bool verify(ap_uint<256> *results, std::vector<ap_uint<256>> expected_results)
{
	bool match = true;
	for (int i = 0; i < TEST_RUNS * 3; i++)
	{
		std::cout << std::hex << results[i] << " == " << expected_results[i] << std::endl;
		if (results[i] != expected_results[i])
		{
			match = false;
		}
	}
	std::cout << std::endl
			  << "TEST " << (match ? "PASSED" : "FAILED") << std::endl;
	return match;
}



void test(const char *argv)
{

	// Read FPGA binary file
	auto binaryFile = argv;

	std::vector<ap_uint<256>> p_vector;
	std::vector<ap_uint<256>> q_vector;
	std::vector<ap_uint<256>> r_vector;
	std::vector<ap_uint<256>> g_vector;
	
	init_data(p_vector, q_vector, r_vector, g_vector);


	EventTimer et;
	cl_int err;

	et.add("OpenCL Initialization");

	std::vector<cl::Device> devices = xcl::get_xil_devices();
	cl::Device device = devices[0];

	// Creating Context and Command Queue for selected Device
	cl::Context context(device, NULL, NULL, NULL, &err);

	cl::CommandQueue q(context, device, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE, &err);

	std::string devName = device.getInfo<CL_DEVICE_NAME>();
	printf("Found Device=%s\n", devName.c_str());

	cl::Program::Binaries xclBins = xcl::import_binary_file(binaryFile);
	devices.resize(1);

	cl::Program program(context, devices, xclBins, NULL, &err);

	cl::Kernel read_kernel(program, "secp256k1_memread", &err);
	cl::Kernel write_kernel(program, "secp256k1_memwrite", &err);
	
	et.finish();
	
	std::cout << "kernel has been created" << std::endl;

	std::cout << "Running kernels with " << TEST_RUNS << " elements" << std::endl;

	// Allocate Buffer in Global Memory
	// Buffers are allocated using CL_MEM_USE_HOST_PTR for efficient memory and
	// Device-to-host communication
	 
	cl::Buffer buffer_R(context,
						CL_MEM_ALLOC_HOST_PTR, // CL_MEM_WRITE_ONLY,
						sizeof(ap_uint<256>) * TEST_RUNS * 3, NULL);
	
	cl::Buffer buffer_G(context,
						CL_MEM_ALLOC_HOST_PTR, // CL_MEM_WRITE_ONLY,
						sizeof(ap_uint<256>) * TEST_RUNS * 3, NULL);

	cl::Buffer buffer_P(context,
						CL_MEM_ALLOC_HOST_PTR, // CL_MEM_READ_ONLY,
						sizeof(ap_uint<256>) * TEST_RUNS * 3, NULL);

	cl::Buffer buffer_Q(context,
						CL_MEM_ALLOC_HOST_PTR, // CL_MEM_READ_ONLY,
						sizeof(ap_uint<256>) * TEST_RUNS * 3, NULL);

	et.add("Set kernel arguments");

	read_kernel.setArg(0, TEST_RUNS*3);
	read_kernel.setArg(1, buffer_P);
	read_kernel.setArg(2, buffer_Q);
	write_kernel.setArg(0, TEST_RUNS*3);
	write_kernel.setArg(1, buffer_R);
	write_kernel.setArg(2, buffer_G);
	
	et.add("Map buffers to userspace pointers");

	ap_uint<256>* ptr_p = (ap_uint<256>*)q.enqueueMapBuffer(buffer_P, CL_TRUE, CL_MAP_WRITE, 0, sizeof(ap_uint<256>) * TEST_RUNS * 3, NULL, NULL, &err);
	ap_uint<256>* ptr_q = (ap_uint<256>*)q.enqueueMapBuffer(buffer_Q, CL_TRUE, CL_MAP_WRITE, 0, sizeof(ap_uint<256>) * TEST_RUNS * 3, NULL, NULL, &err);
	ap_uint<256>* ptr_r = (ap_uint<256>*)q.enqueueMapBuffer(buffer_R, CL_TRUE, CL_MAP_READ, 0, sizeof(ap_uint<256>) * TEST_RUNS * 3, NULL, NULL);
	ap_uint<256>* ptr_g = (ap_uint<256>*)q.enqueueMapBuffer(buffer_G, CL_TRUE, CL_MAP_READ, 0, sizeof(ap_uint<256>) * TEST_RUNS * 3, NULL, NULL);

	et.finish();

	et.add("Populating buffer inputs");

	std::copy(p_vector.begin(), p_vector.end(), ptr_p);
	std::copy(q_vector.begin(), q_vector.end(), ptr_q);
	
	et.finish();

	std::cout << "---------------     Kernel start    ---------------" << std::endl;
	std::cout << "Copying data & launching kernel..." << std::endl;
	
	et.add("Memory object migration enqueue");

	q.enqueueMigrateMemObjects({buffer_P, buffer_Q}, 0 /* 0 means from host*/);
	q.finish();
	
	et.add("OCL Enqueue task");
	
	q.enqueueTask(read_kernel);
	q.enqueueTask(write_kernel);
	q.finish();
	
	et.add("Read back computation results");

	q.enqueueMigrateMemObjects({buffer_R, buffer_G}, CL_MIGRATE_MEM_OBJECT_HOST);
	q.finish();
	
	et.finish();

	std::cout << "Getting Results..." << std::endl;
	std::cout << "---------------      Kernel end     ---------------" << std::endl;
	
	std::cout << "Verifying Results..." << std::endl;
	verify(ptr_r, r_vector);
	verify(ptr_g, g_vector);

	std::cout << "--------------- Key execution times ---------------" << std::endl;

    q.enqueueUnmapMemObject(buffer_P, ptr_p);
    q.enqueueUnmapMemObject(buffer_Q, ptr_q);
    q.enqueueUnmapMemObject(buffer_R, ptr_r);
    q.enqueueUnmapMemObject(buffer_G, ptr_g);
    q.finish();

    et.print();
}

int main(int argc, const char *argv[])
{
	if (argc != 2)
	{
		std::cout << "Usage: " << argv[0] << " <XCLBIN File>" << std::endl;
		return EXIT_FAILURE;
	}
	test(argv[1]);
	return 0;
}
