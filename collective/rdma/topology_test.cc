#include <vector>
#include <map>
#include <iostream>
#include <cstdint>
#include "topology.h"
#include "util/util.h"

int main() {
	uccl::TopologyDb db;
	auto ips = std::vector<uint32_t>();
	auto dev_map = std::map<int, int>();
	ips.push_back(uccl::str_to_ip("172.16.33.1"));
	dev_map[0] = 0;
	dev_map[1] = 1;
	dev_map[2] = 2;
	dev_map[3] = 3;

	db.loadFromFile(ips, dev_map);
	std::cout << db.findNextHopReciverSide(2, 2)[0].scaleup_id;
}
