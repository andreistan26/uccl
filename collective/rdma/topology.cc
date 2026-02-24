#include "topology.h"
#include "util/util.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>

namespace uccl {

namespace {
using json = nlohmann::json;
bool parse_ip(json const& v, uint32_t* out) {
  if (v.is_string()) {
    *out = str_to_ip(v.get<std::string>());
    return true;
  }
  return false;
}
}  // namespace

void TopologyDb::appendPeer(ScaleUpID scaleup_id, uint16_t node_id, uint32_t ip_addr, 
														uint16_t port, int gpu_idx,
                 						int dev, int rail) {
  TopologyPeer peer = {};
  peer.peer_id = static_cast<TopoPeerID>(topo_peers_.size());
  peer.scaleup_id = scaleup_id;
	peer.node_id = node_id;
  peer.ip_addr = ip_addr;
  peer.port = port;
  peer.gpu_idx = gpu_idx;
  peer.dev = dev;
  peer.rail = rail;
	peer.scaleup_local_id = scaleup_to_peers_[scaleup_id].size();
  topo_peers_.push_back(peer);
  scaleup_to_peers_[scaleup_id].push_back(peer.peer_id);
  ip_addr_to_peer_id_[ip_addr].push_back(peer.peer_id);
}

bool TopologyDb::loadFromFile(std::vector<uint32_t> const& local_ip_addrs,
                              std::map<int, int> const& local_gpu_to_dev) {
  rail_to_peers_.clear();
  suid_to_ip_addrs_.clear();
  scaleup_to_peers_.clear();
  ip_addr_to_peer_id_.clear();
  topo_peers_.clear();
  local_ip_addr_ = 0;
  local_port_ = 0;
  local_id_ = 0;

  char const* topo_file = std::getenv("UCCL_TOPO_FILE");
  if (!topo_file || std::strlen(topo_file) == 0) {
    UCCL_LOG_ERROR << "UCCL_TOPO_FILE is not set";
    return false;
  }
	UCCL_LOG_EP << "Parsing topology file " << topo_file;

  std::ifstream in(topo_file);
  if (!in.is_open()) {
    UCCL_LOG_ERROR << "Failed to open topology file: " << topo_file;
    return false;
  }

  json doc;
  try {
    in >> doc;
  } catch (std::exception const& e) {
    UCCL_LOG_ERROR << "Failed to parse topology json: " << e.what();
    return false;
  }

  std::set<uint32_t> local_ips(local_ip_addrs.begin(), local_ip_addrs.end());
  bool local_found = false;

  if (!doc.contains("scale-up") && doc["scale-up"].is_array()) {
    UCCL_LOG_ERROR << "Topology file must contain top level scale-up node";
    return false;
  }
	for (auto const& su : doc["scale-up"]) {
		if (!su.is_object() || !su.contains("id") || !su.contains("nodes") ||
				!su["nodes"].is_array()) {
			UCCL_LOG_ERROR << "Invalid scale-up entry in topology file";
			return false;
		}
		ScaleUpID scaleup_id = static_cast<ScaleUpID>(su["id"].get<uint32_t>());
		int node_id = 0;
		for (auto const& node : su["nodes"]) {
			if (!node.is_object() || !node.contains("ip") || !node.contains("port") ||
					!node.contains("peers") || !node["peers"].is_array()) {
				UCCL_LOG_ERROR << "Invalid node entry in topology file";
				return false;
			}
			uint32_t ip_addr = 0;
			if (!parse_ip(node["ip"], &ip_addr)) {
				UCCL_LOG_ERROR << "Invalid node ip entry in topology file";
				return false;
			}
			uint16_t port = static_cast<uint16_t>(node["port"].get<uint32_t>());
			suid_to_ip_addrs_.try_emplace(scaleup_id, ip_addr);

			bool has_local_gpu = false;
			for (auto const& gpu : node["peers"]) {
				if (!gpu.is_object() || !gpu.contains("gpu_idx") || !gpu.contains("rail")) {
					UCCL_LOG_ERROR << "Invalid peer entry in topology file";
					return false;
				}
				int gpu_idx = gpu["gpu_idx"].get<int>();
				int rail = gpu["rail"].get<int>();
				int dev = -1;
				auto it = local_gpu_to_dev.find(gpu_idx);
				if (it != local_gpu_to_dev.end() && local_ips.count(ip_addr)) dev = it->second;

				appendPeer(scaleup_id, node_id, ip_addr, port, gpu_idx, dev, rail);
			}
			if (local_ips.count(ip_addr) ) {
				DCHECK(!local_found) << "Found local ip twice in topology";
				local_found = true;
				local_ip_addr_ = ip_addr;
				local_port_ = port;
				local_id_ = scaleup_id;
			}
			node_id += 1;
		}
	}

  if (!local_found) {
    UCCL_LOG_ERROR << "Failed to find local node in topology file";
    return false;
  }

  for (auto const& peer : topo_peers_) {
    if (peer.scaleup_id == local_id_) {
      rail_to_peers_[peer.rail].push_back(peer.peer_id);
    }
  }

  return true;
}

TopoPeerID TopologyDb::getLocalPeerID(int gpu_idx) {
  for (auto const& peer : topo_peers_) {
    if (peer.gpu_idx == gpu_idx && peer.scaleup_id == local_id_ &&
        peer.ip_addr == local_ip_addr_) {
      return peer.peer_id;
    }
  }
  for (auto const& peer : topo_peers_) {
    if (peer.gpu_idx == gpu_idx && peer.scaleup_id == local_id_) {
      return peer.peer_id;
    }
  }
  UCCL_LOG_ERROR << "Failed to find local topology peer for gpu_idx " << gpu_idx;
  return 0;
}

std::vector<TopologyPeer> TopologyDb::findNextHopSenderSide(int rail) {
  std::vector<TopologyPeer> out;
  auto it = rail_to_peers_.find(rail);
  if (it == rail_to_peers_.end()) return out;
  out.reserve(it->second.size());
  for (auto peer_id : it->second) out.push_back(topo_peers_[peer_id]);
  return out;
}

std::vector<TopologyPeer> TopologyDb::findNextHopReciverSide(
    int rail, ScaleUpID scaleup_id) {
  std::vector<TopologyPeer> out;
  auto it = scaleup_to_peers_.find(scaleup_id);
  if (it == scaleup_to_peers_.end()) return out;
  for (auto peer_id : it->second) {
    auto const& peer = topo_peers_[peer_id];
    if (peer.rail == rail) out.push_back(peer);
  }
  return out;
}
}  // namespace uccl
