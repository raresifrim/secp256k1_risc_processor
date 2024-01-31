
#
# Copyright 2019-2021 Xilinx, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# makefile-generator v1.0.3
#

############################## Help Section ##############################
help:
	$(ECHO) "Makefile Usage:"
	$(ECHO) "  make all TARGET=<sw_emu/hw_emu/hw> PLATFORM=<FPGA platform> DESIGN=<point_double/point_add/point_mul>"
	$(ECHO) "      Command to generate the selected design for specified Target and Shell."
	$(ECHO) ""
	$(ECHO) "  make run TARGET=<sw_emu/hw_emu/hw> PLATFORM=<FPGA platform> DESIGN=<point_double/point_add/point_mul/ecdsa_backend/ecdsa_engine>"
	$(ECHO) "      Command to run application in emulation."
	$(ECHO) ""
	$(ECHO) "  make build/xclbin TARGET=<sw_emu/hw_emu/hw> PLATFORM=<FPGA platform> DESIGN=<point_double/point_add/point_mul/ecdsa_backend/ecdsa_engine>"
	$(ECHO) "      Command to build xclbin application."
	$(ECHO) ""
	$(ECHO) "  make host"
	$(ECHO) "      Command to build host application."
	$(ECHO) ""
	$(ECHO) "  make clean "
	$(ECHO) "      Command to remove the generated non-hardware files."
	$(ECHO) ""
	$(ECHO) "  make cleanall"
	$(ECHO) "      Command to remove all the generated files."
	$(ECHO) ""

############################## Setting up Project Variables ##############################
TARGET := hw
DESIGN := point_double
VPP_LDFLAGS :=
include ./utils.mk

TEMP_DIR := ./_x.$(TARGET).$(XSA).$(DESIGN)
BUILD_DIR := ./build_dir.$(TARGET).$(XSA).$(DESIGN)

LINK_OUTPUT := $(BUILD_DIR)/krnl_$(DESIGN).link.xclbin
PACKAGE_OUT = ./package.$(TARGET).$(DESIGN)

VPP_PFLAGS := 
CMD_ARGS = $(BUILD_DIR)/krnl_$(DESIGN).xclbin
CXXFLAGS += -I$(XILINX_XRT)/include -I/tools/Xilinx/Vitis_HLS/2023.2/include -Wall -O0 -g -std=c++14
LDFLAGS += -L$(XILINX_XRT)/lib -pthread -lOpenCL -lrt -Wno-unused-label -Wno-narrowing -DVERBOSE

########################## Checking if PLATFORM in allowlist #######################
PLATFORM_BLOCKLIST += samsung vck zc u2_ nodma v70 
############################## Setting up Host Variables ##############################
#Include Required Host Source Files

HOST_SRCS += host/host_$(DESIGN).cpp
HOST_SRCS += host/event_timer.cpp
HOST_SRCS += kernel/secp256k1.hpp
HOST_SRCS += ext/xcl2.cpp
CXXFLAGS += -I$(XFLIB_DIR)/security/L1/include #security library for software validation
CXXFLAGS += -Ihost
CXXFLAGS += -Ikernel
CXXFLAGS += -Iext

# Host compiler global settings
CXXFLAGS += -fmessage-length=0
CXXFLAGS += -D USE_HBM
############################## Setting up Kernel Variables ##############################
# Kernel compiler global settings
VPP_FLAGS += --save-temps
VPP_FLAGS += --hls.jobs 8
VPP_LDFLAGS += --optimize 2 --vivado.impl.job 8 --vivado.synth.jobs 8

VPP_FLAGS += -I$(XFLIB_DIR)/security/L1/include

EXECUTABLE = ./host_$(DESIGN)
EMCONFIG_DIR = $(TEMP_DIR)

############################## Setting Targets ##############################
.PHONY: all clean cleanall docs emconfig
all: check-platform check-device check-vitis $(EXECUTABLE) $(BUILD_DIR)/krnl_$(DESIGN).xclbin emconfig

.PHONY: host
host: $(EXECUTABLE)

.PHONY: build
build: check-vitis check-device $(BUILD_DIR)/krnl_$(DESIGN).xclbin

.PHONY: xclbin
xclbin: build

############################## Setting Rules for Binary Containers (Building Kernels) ##############################
$(TEMP_DIR)/secp256k1_pointadd.xo: kernel/secp256k1_pointadd.cpp
	mkdir -p $(TEMP_DIR)
	v++ -c $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) -k secp256k1_pointadd --temp_dir $(TEMP_DIR)  -I'$(<D)' -o'$@' '$<'
$(TEMP_DIR)/secp256k1_pointdbl.xo: kernel/secp256k1_pointdbl.cpp
	mkdir -p $(TEMP_DIR)
	v++ -c $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) -k secp256k1_pointdbl --temp_dir $(TEMP_DIR)  -I'$(<D)' -o'$@' '$<'
$(TEMP_DIR)/secp256k1_pointmul.xo: kernel/secp256k1_pointmul.cpp
	mkdir -p $(TEMP_DIR)
	v++ -c $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) -k secp256k1_pointmul --temp_dir $(TEMP_DIR)  -I'$(<D)' -o'$@' '$<'
$(TEMP_DIR)/secp256k1_memread.xo: kernel/secp256k1_memread.cpp
	mkdir -p $(TEMP_DIR)
	v++ -c $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) -k secp256k1_memread --temp_dir $(TEMP_DIR)  -I'$(<D)' -o'$@' '$<'
$(TEMP_DIR)/secp256k1_memwrite.xo: kernel/secp256k1_memwrite.cpp
	mkdir -p $(TEMP_DIR)
	v++ -c $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) -k secp256k1_memwrite --temp_dir $(TEMP_DIR)  -I'$(<D)' -o'$@' '$<'
$(TEMP_DIR)/secp256k1_mem2stream.xo: kernel/secp256k1_mem2stream.cpp
	mkdir -p $(TEMP_DIR)
	v++ -c $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) -k secp256k1_mem2stream --temp_dir $(TEMP_DIR)  -I'$(<D)' -o'$@' '$<'
$(TEMP_DIR)/secp256k1_stream2mem.xo: kernel/secp256k1_stream2mem.cpp
	mkdir -p $(TEMP_DIR)
	v++ -c $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) -k secp256k1_stream2mem --temp_dir $(TEMP_DIR)  -I'$(<D)' -o'$@' '$<'

$(BUILD_DIR)/krnl_point_double.xclbin: $(TEMP_DIR)/secp256k1_pointdbl.xo $(TEMP_DIR)/secp256k1_memread.xo $(TEMP_DIR)/secp256k1_memwrite.xo 
	mkdir -p $(BUILD_DIR)
	v++ -l $(VPP_FLAGS) $(VPP_LDFLAGS) -t $(TARGET) --platform $(PLATFORM) --temp_dir $(TEMP_DIR) -o'$(LINK_OUTPUT)' --kernel_frequency 385 --config conn_$(DESIGN).cfg  $(+)
	v++ -p $(LINK_OUTPUT) $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) --package.out_dir $(PACKAGE_OUT) -o $(BUILD_DIR)/krnl_point_double.xclbin

$(BUILD_DIR)/krnl_point_add.xclbin: $(TEMP_DIR)/secp256k1_pointadd.xo $(TEMP_DIR)/secp256k1_memread.xo $(TEMP_DIR)/secp256k1_memwrite.xo 
	mkdir -p $(BUILD_DIR)
	v++ -l $(VPP_FLAGS) $(VPP_LDFLAGS) -t $(TARGET) --platform $(PLATFORM) --temp_dir $(TEMP_DIR) -o'$(LINK_OUTPUT)' --kernel_frequency 385 --config conn_$(DESIGN).cfg  $(+)
	v++ -p $(LINK_OUTPUT) $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) --package.out_dir $(PACKAGE_OUT) -o $(BUILD_DIR)/krnl_point_add.xclbin

$(BUILD_DIR)/krnl_point_mul.xclbin: $(TEMP_DIR)/secp256k1_pointmul.xo $(TEMP_DIR)/secp256k1_pointdbl.xo $(TEMP_DIR)/secp256k1_pointadd.xo $(TEMP_DIR)/secp256k1_mem2stream.xo $(TEMP_DIR)/secp256k1_stream2mem.xo
	mkdir -p $(BUILD_DIR)
	v++ -l $(VPP_FLAGS) $(VPP_LDFLAGS) -t $(TARGET) --platform $(PLATFORM) --temp_dir $(TEMP_DIR) -o'$(LINK_OUTPUT)' --kernel_frequency 320 --config conn_$(DESIGN).cfg  $(+)
	v++ -p $(LINK_OUTPUT) $(VPP_FLAGS) -t $(TARGET) --platform $(PLATFORM) --package.out_dir $(PACKAGE_OUT) -o $(BUILD_DIR)/krnl_point_mul.xclbin
############################## Setting Rules for Host (Building Host Executable) ####################################
$(EXECUTABLE): $(HOST_SRCS) | check-xrt
		g++ -w -o $@ $^ $(CXXFLAGS) $(LDFLAGS)

emconfig:$(EMCONFIG_DIR)/emconfig.json
$(EMCONFIG_DIR)/emconfig.json:
	emconfigutil --platform $(PLATFORM) --od $(EMCONFIG_DIR)

############################## Setting Essential Checks and Running Rules ##############################
run: all
ifeq ($(TARGET),$(filter $(TARGET),sw_emu hw_emu))
	cp -rf $(EMCONFIG_DIR)/emconfig.json .
	XCL_EMULATION_MODE=$(TARGET) $(EXECUTABLE) $(CMD_ARGS)
else
	$(EXECUTABLE) $(CMD_ARGS)
endif

.PHONY: test
test: $(EXECUTABLE)
ifeq ($(TARGET),$(filter $(TARGET),sw_emu hw_emu))
	XCL_EMULATION_MODE=$(TARGET) $(EXECUTABLE) $(CMD_ARGS)
else
	$(EXECUTABLE) $(CMD_ARGS)
endif

############################## Cleaning Rules ##############################
# Cleaning stuff
clean:
	-$(RMDIR) profile_* TempConfig system_estimate.xtxt *.rpt *.csv 
	-$(RMDIR) src/*.ll *v++* .Xil dltmp* xmltmp* *.log *.jou *.wcfg *.wdb

cleanall: clean
	-$(RMDIR) build_dir*
	-$(RMDIR) package.*
	-$(RMDIR) .ipcache
	-$(RMDIR) .run
	-$(RMDIR) _x* *xclbin.run_summary qemu-memory-_* emulation _vimage pl* start_simulation.sh *.xclbin emconfig* *.protoinst
