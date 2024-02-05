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

#include "../kernel/secp256k1.hpp"
#include "xf_security/ecdsa_jocobian.hpp"
#include "event_timer.hpp"

#include <sys/time.h>

inline int tvdiff(struct timeval *tv0, struct timeval *tv1)
{
	return (tv1->tv_sec - tv0->tv_sec) * 1000000 + (tv1->tv_usec - tv0->tv_usec);
}

void init_data(std::vector<ap_uint<256>> &p, std::vector<ap_uint<256>> &r) {

	std::cout << "Generating test data for benchmarking..." <<std::endl;

	ap_uint<512> P = ap_uint<512>("0xc7b15d2bdf22b4351ecd30e7eedf120124496a68b2280018ca817d1786f191b4b5b5025f28b9dc46339f0c342dceec5f7f36e3ef77e0336657d5c215975368fe");    
	ap_uint<256> n = ap_uint<256>("0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141");
	ap_uint<256> Gx = ap_uint<256>("0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798"); //GX
	ap_uint<256> Gy = ap_uint<256>("0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8"); //GY

	xf::security::ecdsaSecp256k1<256> ecdsa_engine;
    ecdsa_engine.init();

	std::ifstream myfile("/home/rares/output-cpu.txt");

	
	if (myfile.is_open())
	{ // always check whether the file is open
		for (int k = 0; k < MUL_TEST_RUNS; k++)
		{
			std::string mystring;
			//read msg and discard it
			myfile >> mystring;
			
			//read hash and signature to verify
			//first will be the digest
			myfile >> mystring;
			ap_uint<256> z = ap_uint<256>(("0x"+mystring).c_str());
			
			myfile >> mystring;
			ap_uint<512> rs = ap_uint<512>(("0x"+mystring).c_str());
			
			//read final char from row and discard it
			myfile >> mystring;

			ap_uint<256> sInv = xf::security::internal::modularInv<256>(rs.range(255,0), n);

        	ap_uint<256> u1 = xf::security::internal::productMod<256>(sInv, z, n);
            ap_uint<256> u2 = xf::security::internal::productMod<256>(sInv, rs.range(511,256), n);

            //we push two test cases per run as encountered in ECDSA verification
            //one is the scalar multiplication of the public key
            //the other is scalar multiplication of the generator
			p.push_back(P.range(511,256));
			p.push_back(P.range(255,0));
			p.push_back(u2);
			p.push_back(Gx);
			p.push_back(Gy);
			p.push_back(u1);
			
			ap_uint<256> X1, Y1, Z1;
            ap_uint<256> X2, Y2, Z2;
			

  			ecdsa_engine.productJacobian(
						 P.range(511,256),
                         P.range(255,0),
                         ap_uint<256>("0x1"),
                         u2,
                         X1,
                         Y1,
                         Z1);
			
			ecdsa_engine.productJacobian(
						 Gx,
                         Gy,
                         ap_uint<256>("0x1"),
                         u1,
                         X2,
                         Y2,
                         Z2);  

			r.push_back(X1);
			r.push_back(Y1);
			r.push_back(Z1);
            r.push_back(X2);
			r.push_back(Y2);
			r.push_back(Z2);
		}
	} else {
		std::cout<<"COULD NOT OPEN TEST FILE!" << std::endl;
		exit(1);
	}

}

bool verify(ap_uint<256> *results, std::vector<ap_uint<256>> expected_results)
{
	bool match = true;
	xf::security::ecdsaSecp256k1<256> ecdsa_engine;
    ecdsa_engine.init();
	ap_uint<256> rx, ry, ex, ey;
	for (int i = 0; i < expected_results.size(); i=i+3)
	{
		ecdsa_engine.fromJacobian(results[i], results[i+1], results[i+2], rx, ry);
		ecdsa_engine.fromJacobian(expected_results[i], expected_results[i+1], expected_results[i+2], ex, ey);

		//std::cout << std::hex << rx << " == " << ex << " && " << std::endl << ry <<  " == " << ey << std::endl << std::endl;
		if ((rx != ex) || (ry != ey))
		{
			match = false;
			break;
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
	std::vector<ap_uint<256>> r_vector;
	
	init_data(p_vector, r_vector);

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

	cl::Kernel read_kernel(program, "secp256k1_mem2stream", &err);
	cl::Kernel write_kernel(program, "secp256k1_stream2mem", &err);
	
	et.finish();

	std::cout << "kernel has been created" << std::endl;

	std::cout << "Running secp256k1 ECC scalar multiplication with " << MUL_TEST_RUNS*2 << " elements" << std::endl;

	// Allocate Buffer in Global Memory
	// Buffers are allocated using CL_MEM_USE_HOST_PTR for efficient memory and
	// Device-to-host communication

    //here we multiply by 6 as we store two sets of test inputs (P,G), and each one has three 256-bit elements
	cl::Buffer buffer_R(context,
						CL_MEM_ALLOC_HOST_PTR, // CL_MEM_WRITE_ONLY,
						sizeof(ap_uint<256>) * MUL_TEST_RUNS * 6, NULL);

	cl::Buffer buffer_P(context,
						CL_MEM_ALLOC_HOST_PTR, // CL_MEM_READ_ONLY,
						sizeof(ap_uint<256>) * MUL_TEST_RUNS * 6, NULL);

	et.add("Set kernel arguments");

	read_kernel.setArg(0, MUL_TEST_RUNS * 6);
	read_kernel.setArg(1, buffer_P);
	write_kernel.setArg(0, MUL_TEST_RUNS * 6);
	write_kernel.setArg(1, buffer_R);
	
	et.add("Map buffers to userspace pointers");

	ap_uint<256>* ptr_p = (ap_uint<256>*)q.enqueueMapBuffer(buffer_P, CL_TRUE, CL_MAP_WRITE, 0, sizeof(ap_uint<256>) * MUL_TEST_RUNS * 6, NULL, NULL, &err);
	ap_uint<256>* ptr_r = (ap_uint<256>*)q.enqueueMapBuffer(buffer_R, CL_TRUE, CL_MAP_READ, 0, sizeof(ap_uint<256>) * MUL_TEST_RUNS * 6, NULL, NULL);

	et.finish();

	et.add("Populating buffer inputs");

	std::copy(p_vector.begin(), p_vector.end(), ptr_p);
	
	et.finish();

	//execute kernel AVERAGE times and get mean times
	for(int i=0; i<AVERAGE; i++){

		std::cout << std::endl << "--------------- Kernel start ---------------" << std::endl;
		std::cout << "Copying data & launching kernel..." << std::endl;
	
		et.add("OCL 1. Host -> FPGA Memory enqueue");

		q.enqueueMigrateMemObjects({buffer_P}, 0 /* 0 means from host*/);
		q.finish();

		et.add("OCL 2. FPGA Kernels Enqueue task");

		q.enqueueTask(read_kernel);
		q.enqueueTask(write_kernel);
		q.finish();

		et.add("OCL 3. FPGA -> Host Memory enqueue");

		q.enqueueMigrateMemObjects({buffer_R}, CL_MIGRATE_MEM_OBJECT_HOST);
		q.finish();

		et.finish();

		std::cout << "Getting Results..." << std::endl;
		std::cout << "--------------- Kernel end ---------------" << std::endl;

		#if VERIFY
		std::cout << "Verifying Results..." << std::endl;
		verify(ptr_r, r_vector);
		#endif

		std::cout << std::endl << "-------------- Key execution times ---------------" << std::endl;
		et.print();
	}
	std::cout << std::endl << "----------- Average Key execution times ----------" << std::endl;
    et.print_average(AVERAGE);
	
	q.enqueueUnmapMemObject(buffer_P, ptr_p);
    q.enqueueUnmapMemObject(buffer_R, ptr_r);
    q.finish();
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
