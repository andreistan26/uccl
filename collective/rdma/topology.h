#pragma once

#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>

namespace uccl {

using ScaleUpID = uint16_t;
using TopoPeerID = uint16_t;

// For each GPU in the topology
struct TopologyPeer {
	TopoPeerID peer_id;
	ScaleUpID scaleup_id;
	uint16_t node_id; // unique per scaleup-id
	uint16_t scaleup_local_id; // TODO(andrei): add the index in the scaleup domain
	uint32_t ip_addr;
	uint16_t port;
  int gpu_idx = -1;
	int dev = -1;
  int rail = -1;
};

class TopologyDb {
public:
  bool loadFromFile(std::vector<uint32_t> const& local_ip_addrs,
                    std::map<int, int> const& local_gpu_to_dev);

	TopoPeerID getLocalPeerID(int gpu_idx);
	std::vector<TopologyPeer> findNextHopSenderSide(int rail);
	std::vector<TopologyPeer> findNextHopReciverSide(int rail, ScaleUpID scaleup_id);

	inline TopologyPeer getTopologyPeer(TopoPeerID id) {
		return topo_peers_[id];
	}

	inline uint16_t getLocalPort() {
		return local_port_;
	}

	inline ScaleUpID getLocalScaleupID() {
		return local_id_;
	}

	inline size_t getScaleupSize(ScaleUpID id) {
		return scaleup_to_peers_[id].size();
	}

private:
	void appendPeer(ScaleUpID suid, uint16_t node_id, uint32_t ip_addr,
									uint16_t port, int gpu_idx,
									int dev, int rail);

	// maps rail to peers of the current scaleup domain
	std::unordered_map<int, std::vector<TopoPeerID>> rail_to_peers_;
	std::unordered_map<ScaleUpID, uint32_t> suid_to_ip_addrs_;
  std::unordered_map<ScaleUpID, std::vector<TopoPeerID>> scaleup_to_peers_;
	std::unordered_map<uint32_t, std::vector<TopoPeerID>> ip_addr_to_peer_id_;
	std::vector<TopologyPeer> topo_peers_;

	uint32_t local_ip_addr_;
	uint16_t local_port_;
	ScaleUpID local_id_;
};

}  // namespace uccl
