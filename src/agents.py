import random
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class RoutingAgent:
    """Base class for all routing agents."""

    name: str = "base"

    def choose_next_hop(self, current_node: str, destination: str,
                        neighbors: List[str], link_state: dict) -> Optional[str]:
        raise NotImplementedError

    def update(self, *args, **kwargs):
        pass

    def reset(self):
        pass


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

class RandomAgent(RoutingAgent):
    """Forwards packets to a uniformly random neighbor."""

    name = "random"

    def choose_next_hop(self, current_node: str, destination: str,
                        neighbors: List[str], link_state: dict) -> str:
        return random.choice(neighbors)


class ShortestPathAgent(RoutingAgent):
    """Static shortest-path routing using Dijkstra's algorithm."""

    name = "shortest_path"

    def __init__(self):
        self.routing_table: Dict[str, Dict[str, str]] = {}

    def build_tables(self, nodes: List[str], adjacency: dict):
        """Precompute next-hop tables for every (source, destination) pair."""
        for dst in nodes:
            dist = {n: float("inf") for n in nodes}
            prev = {n: None for n in nodes}
            dist[dst] = 0
            unvisited = set(nodes)

            while unvisited:
                current = min(unvisited, key=lambda n: dist[n])
                if dist[current] == float("inf"):
                    break
                unvisited.remove(current)
                for neighbor, link in adjacency[current].items():
                    alt = dist[current] + link.latency
                    if alt < dist[neighbor]:
                        dist[neighbor] = alt
                        prev[neighbor] = current

            for src in nodes:
                if src == dst:
                    continue
                node = dst
                while prev.get(node) is not None and prev[node] != src:
                    node = prev[node]
                if prev.get(node) == src:
                    self.routing_table.setdefault(src, {})[dst] = node

    def choose_next_hop(self, current_node: str, destination: str,
                        neighbors: List[str], link_state: dict) -> str:
        table = self.routing_table.get(current_node, {})
        if destination in table and table[destination] in neighbors:
            return table[destination]
        return random.choice(neighbors)


# ---------------------------------------------------------------------------
# Q-Learning
# ---------------------------------------------------------------------------

class QLearningAgent(RoutingAgent):
    """Tabular Q-learning agent for adaptive routing."""

    name = "q_learning"

    def __init__(self, lr: float = 0.1, gamma: float = 0.95,
                 epsilon: float = 1.0, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01):
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.q_table: Dict[Tuple, Dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self.total_updates = 0

    # -- state helpers -------------------------------------------------------

    @staticmethod
    def _discretize_congestion(link_state: dict) -> str:
        levels = []
        for neighbor in sorted(link_state.keys()):
            q_len = link_state[neighbor]["queue_length"]
            if q_len == 0:
                levels.append("L")
            elif q_len < 5:
                levels.append("M")
            else:
                levels.append("H")
        return "".join(levels)

    def get_state(self, current_node: str, destination: str,
                  link_state: dict) -> Tuple:
        congestion = self._discretize_congestion(link_state)
        return (current_node, destination, congestion)

    # -- core ----------------------------------------------------------------

    def choose_next_hop(self, current_node: str, destination: str,
                        neighbors: List[str], link_state: dict) -> str:
        state = self.get_state(current_node, destination, link_state)

        if random.random() < self.epsilon:
            return random.choice(neighbors)

        q_values = self.q_table[state]
        valid = {n: q_values[n] for n in neighbors}
        if not valid or all(v == 0 for v in valid.values()):
            return random.choice(neighbors)
        return max(valid, key=valid.get)

    def update(self, state: Tuple, action: str, reward: float,
               next_state: Optional[Tuple], next_neighbors: List[str]):
        current_q = self.q_table[state][action]

        if next_state is None:
            target = reward
        else:
            next_q = self.q_table[next_state]
            future = max((next_q[n] for n in next_neighbors), default=0.0)
            target = reward + self.gamma * future

        self.q_table[state][action] = current_q + self.lr * (target - current_q)
        self.total_updates += 1

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset(self):
        self.epsilon = 1.0
        self.q_table.clear()
        self.total_updates = 0


# ---------------------------------------------------------------------------
# Deep Q-Network (numpy-only)
# ---------------------------------------------------------------------------

class _MiniNetwork:
    """Minimal feedforward neural network built with numpy."""

    def __init__(self, layer_sizes: List[int]):
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(
                2.0 / layer_sizes[i]
            )
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._activations = [x]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = x @ w + b
            x = np.maximum(0, z) if i < len(self.weights) - 1 else z
            self._activations.append(x)
        return x

    def backward(self, loss_grad: np.ndarray, lr: float):
        grad = loss_grad
        for i in reversed(range(len(self.weights))):
            if i < len(self.weights) - 1:
                grad = grad * (self._activations[i + 1] > 0).astype(float)
            dw = self._activations[i].T @ grad
            db = grad.sum(axis=0, keepdims=True)
            grad = grad @ self.weights[i].T
            self.weights[i] -= lr * np.clip(dw, -1, 1)
            self.biases[i] -= lr * np.clip(db, -1, 1)


class DQNAgent(RoutingAgent):
    """Deep Q-Network agent using a small numpy neural network."""

    name = "dqn"

    def __init__(self, state_dim: int, max_actions: int,
                 lr: float = 0.001, gamma: float = 0.95,
                 epsilon: float = 1.0, epsilon_decay: float = 0.998,
                 epsilon_min: float = 0.02, hidden: int = 64,
                 buffer_size: int = 2048, batch_size: int = 64):
        self.state_dim = state_dim
        self.max_actions = max_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size

        self.network = _MiniNetwork([state_dim, hidden, hidden, max_actions])
        self.target_network = _MiniNetwork([state_dim, hidden, hidden, max_actions])
        self._sync_target()

        self.buffer: List = []
        self.buffer_size = buffer_size
        self.total_updates = 0
        self.action_map: Dict[str, int] = {}
        self.action_list: List[str] = []

    def set_action_space(self, all_nodes: List[str]):
        self.action_list = sorted(all_nodes)
        self.action_map = {n: i for i, n in enumerate(self.action_list)}

    def _sync_target(self):
        for i in range(len(self.network.weights)):
            self.target_network.weights[i] = self.network.weights[i].copy()
            self.target_network.biases[i] = self.network.biases[i].copy()

    def encode_state(self, current_node: str, destination: str,
                     neighbors: List[str], link_state: dict) -> np.ndarray:
        """Encode routing state into a fixed-size feature vector."""
        vec = np.zeros(self.state_dim)
        idx = 0
        # one-hot current node
        if current_node in self.action_map and idx + len(self.action_list) <= self.state_dim:
            vec[idx + self.action_map[current_node]] = 1.0
        idx += len(self.action_list)
        # one-hot destination
        if destination in self.action_map and idx + len(self.action_list) <= self.state_dim:
            vec[idx + self.action_map[destination]] = 1.0
        idx += len(self.action_list)
        # link features (queue, latency, loss) for each possible neighbor
        for node in self.action_list:
            if idx + 3 > self.state_dim:
                break
            if node in link_state:
                info = link_state[node]
                vec[idx] = info["queue_length"] / 10.0
                vec[idx + 1] = info["latency"] / 10.0
                vec[idx + 2] = info["loss_prob"]
            idx += 3
        return vec.reshape(1, -1)

    def choose_next_hop(self, current_node: str, destination: str,
                        neighbors: List[str], link_state: dict) -> str:
        if random.random() < self.epsilon:
            return random.choice(neighbors)

        state = self.encode_state(current_node, destination, neighbors, link_state)
        q_values = self.network.forward(state)[0]

        # mask invalid actions
        valid_indices = [self.action_map[n] for n in neighbors if n in self.action_map]
        if not valid_indices:
            return random.choice(neighbors)

        best_idx = max(valid_indices, key=lambda i: q_values[i])
        return self.action_list[best_idx]

    def store_transition(self, state: np.ndarray, action: str, reward: float,
                         next_state: Optional[np.ndarray],
                         next_neighbors: List[str]):
        action_idx = self.action_map.get(action, -1)
        if action_idx < 0:
            return
        valid_next = [self.action_map[n] for n in next_neighbors if n in self.action_map]
        self.buffer.append((state, action_idx, reward, next_state, valid_next))
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return

        indices = np.random.choice(len(self.buffer), self.batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        states = np.vstack([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = [t[3] for t in batch]
        next_valids = [t[4] for t in batch]

        current_q = self.network.forward(states)
        target_q = current_q.copy()

        for i in range(self.batch_size):
            if next_states[i] is None:
                target_q[i, actions[i]] = rewards[i]
            else:
                next_q = self.target_network.forward(next_states[i])[0]
                if next_valids[i]:
                    future = max(next_q[a] for a in next_valids[i])
                else:
                    future = 0.0
                target_q[i, actions[i]] = rewards[i] + self.gamma * future

        loss_grad = (2.0 / self.batch_size) * (current_q - target_q)
        self.network.backward(loss_grad, self.lr)

        self.total_updates += 1
        if self.total_updates % 50 == 0:
            self._sync_target()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset(self):
        self.epsilon = 1.0
        self.buffer.clear()
        self.total_updates = 0
        self.network = _MiniNetwork(
            [self.state_dim] + [64, 64] + [self.max_actions]
        )
        self.target_network = _MiniNetwork(
            [self.state_dim] + [64, 64] + [self.max_actions]
        )
        self._sync_target()
