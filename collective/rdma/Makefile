ABS_ROOT_PATH := $(shell dirname $(realpath $(lastword $(MAKEFILE_LIST))))
ABS_REPO_ROOT := $(shell realpath $(ABS_ROOT_PATH)/../..)

NCCL_HOME:=$(ABS_REPO_ROOT)/thirdparty/nccl
CUDA_HOME?=/usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc

INC = -I./ -I$(CUDA_HOME)/include -I$(ABS_REPO_ROOT)/include -I$(ABS_REPO_ROOT)/thirdparty/json/include
LIBS = -lglog -lgflags -lgtest -lz -lelf -libverbs -L /usr/local/cuda/lib64 -lcudart -lpthread -lcuda
LIBS_SHARED = -lglog -lgflags -lgtest -lz -lelf -libverbs -lcuda
# Added -MMD -MP for automatic dependency generation
override CXXFLAGS += -O3 -g -std=c++17 -Wno-pointer-arith -Wno-interference-size -fPIC -DUSE_CUDA -MMD -MP
NVCC_GENCODE ?= -gencode=arch=compute_80,code=sm_80 \
				-gencode=arch=compute_90,code=sm_90
override NVCCFLAGS += -O3 -g -std=c++17 -Xcompiler -fPIC -DUSE_CUDA $(NVCC_GENCODE)
PLUGIN_SO = libnccl-net-uccl.so
NCCL_INC:= -I$(NCCL_HOME)/build/include -I$(NCCL_HOME)/src/include -I$(CUDA_HOME)/include

lib_src = $(wildcard *.cc)
lib_src += $(wildcard *.cpp)
lib_src := $(filter-out %_main.cc,$(lib_src))
lib_src := $(filter-out %_test.cc,$(lib_src))
lib_src := $(filter-out %_plugin.cc,$(lib_src))
lib_obj = $(patsubst %.cc,%.o,$(patsubst %.cpp,%.o,$(lib_src)))
cu_src = $(wildcard *.cu)
cu_obj = $(patsubst %.cu,%.cu.o,$(cu_src))

test_src = $(wildcard *_test.cc)
test_bin = $(test_src:.cc=)

# Include automatically generated dependency files
-include $(lib_obj:.o=.d)
-include $(patsubst %,%.d,$(test_bin))

.PHONY: build
build: $(test_bin) $(lib_obj) $(cu_obj) $(PLUGIN_SO) librdma.a librdma_plugin.a

azure: $(test_bin) $(lib_obj) $(cu_obj)

%_test: %_test.cc $(lib_obj) $(cu_obj)
	g++ $< -o $@ $(lib_obj) $(cu_obj) $(INC) $(LIBS) $(CXXFLAGS)

%.o: %.cc
	g++ -c $< -o $@ $(INC) $(CXXFLAGS)

%.o: %.cpp
	g++ -c $< -o $@ $(INC) $(CXXFLAGS)

%.cu.o: %.cu
	$(NVCC) -c $< -o $@ $(INC) $(NVCCFLAGS)

$(PLUGIN_SO): nccl_plugin.cc $(lib_obj) $(cu_obj)
	g++ $(NCCL_INC) -fPIC -shared -o $@ -Wl,-soname,$(PLUGIN_SO) nccl_plugin.cc $(lib_obj) $(cu_obj) $(INC) $(LIBS_SHARED) $(CXXFLAGS)

librdma.a: $(lib_obj) $(cu_obj)
	ar rcs $@ $(lib_obj) $(cu_obj)

librdma_plugin.a: $(lib_obj) $(cu_obj)
	ar rcs $@ $(lib_obj) $(cu_obj)

.PHONY: clean
clean:
	rm -f *.o *.cu.o *.d $(test_bin) $(PLUGIN_SO) librdma.a librdma_plugin.a
