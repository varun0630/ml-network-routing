import json
from typing import Dict, List, Optional, Tuple

from .packet import Packet
from .link import Link


class Network:
    """Manages network topology and step-based packet simulation."""

    def __init__(self):
        self.nodes: List[str] = []
        self.links: Dict[Tuple[str, str], Link] = {}
        self.adjacency: Dict[str, Dict[str, Link]] = {}
        self.step = 0
        self.pending_packets: Dict[str, List[Packet]] = {}
        self.delivered: List[Packet] = []
        self.dropped: List[Packet] = []

    def add_node(self, name: str):
        if name not in self.nodes:
            self.nodes.append(name)
            self.adjacency[name] = {}
            self.pending_packets[name] = []

    def add_link(self, node_a: str, node_b: str, latency: int = 1,
                 capacity: int = 10, loss_prob: float = 0.0):
        link = Link(node_a, node_b, latency, capacity, loss_prob)
        self.links[(node_a, node_b)] = link
        self.links[(node_b, node_a)] = link
        self.adjacency[node_a][node_b] = link
        self.adjacency[node_b][node_a] = link

    def get_neighbors(self, node: str) -> List[str]:
        return list(self.adjacency.get(node, {}).keys())

    def inject_packet(self, packet: Packet):
        packet.created_at = self.step
        packet.path.append(packet.src)
        self.pending_packets[packet.src].append(packet)

    def forward_packet(self, node: str, packet: Packet, next_hop: str) -> bool:
        if next_hop not in self.adjacency.get(node, {}):
            return False

        link = self.adjacency[node][next_hop]
        packet.hop_count += 1
        success = link.send(packet, node, self.step)

        if not success:
            self.dropped.append(packet)

        return success

    def tick(self):
        """Advance simulation by one step and deliver arrived packets."""
        self.step += 1

        for node in self.nodes:
            for _neighbor, link in self.adjacency[node].items():
                packet = link.recv(node, self.step)
                while packet:
                    packet.path.append(node)
                    if node == packet.dst:
                        packet.delivered_at = self.step
                        self.delivered.append(packet)
                    elif packet.is_expired:
                        self.dropped.append(packet)
                    else:
                        self.pending_packets[node].append(packet)
                    packet = link.recv(node, self.step)

    def get_link_state(self, node: str) -> Dict[str, dict]:
        state = {}
        for neighbor, link in self.adjacency[node].items():
            state[neighbor] = {
                "queue_length": link.queue_length,
                "latency": link.latency,
                "capacity": link.capacity,
                "loss_prob": link.loss_prob,
            }
        return state

    def reset(self):
        self.step = 0
        self.delivered.clear()
        self.dropped.clear()
        for node in self.nodes:
            self.pending_packets[node].clear()
        seen = set()
        for link in self.links.values():
            if id(link) not in seen:
                link.reset()
                seen.add(id(link))

    @classmethod
    def from_json(cls, filepath: str) -> "Network":
        with open(filepath) as f:
            config = json.load(f)

        net = cls()
        for node in config["nodes"]:
            net.add_node(node)
        for link_cfg in config["links"]:
            net.add_link(
                link_cfg["from"],
                link_cfg["to"],
                latency=link_cfg.get("latency", 1),
                capacity=link_cfg.get("capacity", 10),
                loss_prob=link_cfg.get("loss_prob", 0.0),
            )
        return net

    def summary(self) -> str:
        unique_links = len(set(id(l) for l in self.links.values()))
        return f"Network({len(self.nodes)} nodes, {unique_links} links)"
