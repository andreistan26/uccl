ifeq ($(origin UCCL_HOME),undefined)
$(error UCCL_HOME env var not set)
endif

NCCL_HOME := $(UCCL_HOME)/thirdparty/nccl
CUDA_HOME ?= /usr/local/cuda

CXX ?= g++
NVCC ?= $(CUDA_HOME)/bin/nvcc

CXXFLAGS += -O3 -g -std=c++17
INC = -I$(CUDA_HOME)/include -I$(NCCL_HOME)/build/include
LIBS = -L$(CUDA_HOME)/lib64 -lcudart -L$(NCCL_HOME)/build/lib -lnccl -lpthread -lm

TARGETS = nccl_reduce_multi

.PHONY: all clean

all: $(TARGETS)

nccl_reduce_multi: nccl_reduce_multi.cc
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $< $(LIBS)

clean:
	rm -f $(TARGETS)
