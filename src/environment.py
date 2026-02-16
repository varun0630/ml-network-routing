import random
from typing import Dict, List

from .network import Network
from .packet import Packet
from .agents import RoutingAgent, QLearningAgent, DQNAgent


class NetworkEnvironment:
    """Step-based environment for training and evaluating routing agents."""

    def __init__(self, network: Network, src_nodes: List[str],
                 dst_nodes: List[str], traffic_rate: int = 3,
                 max_steps: int = 200):
        self.network = network
        self.src_nodes = src_nodes
        self.dst_nodes = dst_nodes
        self.traffic_rate = traffic_rate
        self.max_steps = max_steps
        self._packet_counter = 0

    def _generate_traffic(self):
        for _ in range(self.traffic_rate):
            src = random.choice(self.src_nodes)
            dst = random.choice(self.dst_nodes)
            if src == dst:
                continue
            self._packet_counter += 1
            pkt = Packet(src=src, dst=dst, packet_id=self._packet_counter)
            self.network.inject_packet(pkt)

    def run_episode(self, agent: RoutingAgent, training: bool = True) -> Dict:
        """Run one full episode and return summary metrics."""
        self.network.reset()
        self._packet_counter = 0
        total_reward = 0.0

        for step in range(self.max_steps):
            if step % 5 == 0:
                self._generate_traffic()

            # Route all pending packets
            for node in list(self.network.nodes):
                packets = list(self.network.pending_packets[node])
                self.network.pending_packets[node].clear()

                for pkt in packets:
                    neighbors = self.network.get_neighbors(node)
                    if not neighbors:
                        self.network.dropped.append(pkt)
                        continue

                    link_state = self.network.get_link_state(node)

                    # Directly deliver if destination is a neighbor
                    if pkt.dst in neighbors:
                        next_hop = pkt.dst
                    else:
                        next_hop = agent.choose_next_hop(
                            node, pkt.dst, neighbors, link_state
                        )

                    if next_hop is None:
                        self.network.dropped.append(pkt)
                        continue

                    # Capture pre-forward state for learning
                    pre_state = None
                    pre_encoded = None
                    if training:
                        if isinstance(agent, QLearningAgent):
                            pre_state = agent.get_state(node, pkt.dst, link_state)
                        elif isinstance(agent, DQNAgent):
                            pre_encoded = agent.encode_state(
                                node, pkt.dst, neighbors, link_state
                            )

                    success = self.network.forward_packet(node, pkt, next_hop)

                    # Compute reward
                    if not success:
                        reward = -10.0
                    elif next_hop == pkt.dst:
                        reward = 10.0 - 0.1 * pkt.hop_count
                    else:
                        reward = -0.1

                    total_reward += reward

                    # Agent updates
                    if training and success:
                        if isinstance(agent, QLearningAgent) and pre_state is not None:
                            if next_hop == pkt.dst:
                                agent.update(pre_state, next_hop, reward, None, [])
                            else:
                                nls = self.network.get_link_state(next_hop)
                                nn = self.network.get_neighbors(next_hop)
                                ns = agent.get_state(next_hop, pkt.dst, nls)
                                agent.update(pre_state, next_hop, reward, ns, nn)

                        elif isinstance(agent, DQNAgent) and pre_encoded is not None:
                            if next_hop == pkt.dst:
                                agent.store_transition(
                                    pre_encoded, next_hop, reward, None, []
                                )
                            else:
                                nn = self.network.get_neighbors(next_hop)
                                nls = self.network.get_link_state(next_hop)
                                ne = agent.encode_state(next_hop, pkt.dst, nn, nls)
                                agent.store_transition(
                                    pre_encoded, next_hop, reward, ne, nn
                                )
                            agent.train_step()

            self.network.tick()

        # Collect metrics
        delivered = len(self.network.delivered)
        dropped = len(self.network.dropped)
        total = delivered + dropped
        latencies = [p.latency for p in self.network.delivered if p.is_delivered]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        avg_hops = (
            sum(p.hop_count for p in self.network.delivered) / delivered
            if delivered else 0.0
        )

        return {
            "total_reward": round(total_reward, 2),
            "delivered": delivered,
            "dropped": dropped,
            "delivery_rate": round(delivered / total, 4) if total else 0.0,
            "avg_latency": round(avg_latency, 2),
            "avg_hops": round(avg_hops, 2),
        }
