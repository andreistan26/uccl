ifeq ($(origin UCCL_HOME), undefined)
$(error UCCL_HOME env var not set)
endif

CUDA_HOME ?= /usr/local/cuda
CXX ?= g++-14

RDMA_DIR := $(UCCL_HOME)/collective/rdma

CXXFLAGS += -O3 -g -std=c++17
INC = -I$(RDMA_DIR) -I$(UCCL_HOME)/include -I$(CUDA_HOME)/include
LIBS = $(RDMA_DIR)/librdma.a \
	-L$(CUDA_HOME)/lib64 -lcudart -lcuda \
	-lpthread -lglog -lgflags -libverbs -lz -lelf -ldl -lm

TARGETS = proxy_connect_multi_sender

.PHONY: all clean

all: $(TARGETS)

proxy_connect_multi_sender: proxy_connect_multi_sender.cc $(RDMA_DIR)/librdma.a
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $< $(LIBS)

clean:
	rm -f $(TARGETS)
