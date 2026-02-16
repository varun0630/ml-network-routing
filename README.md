# ML Network Routing

Reinforcement learning agents that learn optimal packet routing policies in simulated network topologies. Compares Q-Learning and Deep Q-Network (DQN) agents against traditional baselines (random forwarding, Dijkstra shortest path).

## Overview

In networks with multiple paths between sources and destinations, choosing the best route depends on dynamic factors like congestion, link latency, and packet loss. Traditional routing protocols use static metrics, while this project trains RL agents that **adapt routing decisions based on real-time network state**.

The simulation engine models:
- Configurable network topologies (nodes, links, latency, capacity, loss probability)
- Step-based discrete event packet forwarding
- Traffic generation with multiple source/destination pairs

## Agents

| Agent | Type | Description |
|---|---|---|
| **Random** | Baseline | Forwards packets to a uniformly random neighbor |
| **Shortest Path** | Baseline | Static routing via Dijkstra's algorithm |
| **Q-Learning** | RL | Tabular Q-learning with epsilon-greedy exploration. State encodes current node, destination, and discretized congestion levels |
| **DQN** | RL | Deep Q-Network with a numpy-built feedforward neural net, experience replay buffer, and target network |

## Results

Evaluated on a 12-node network with 19 links, heterogeneous latencies, and packet loss:

| Agent | Delivery Rate | Avg Latency | Avg Hops |
|---|---|---|---|
| Random | 95.3% | 9.4 | 7.3 |
| Shortest Path | 95.4% | 9.6 | 7.5 |
| **Q-Learning** | **99.5%** | **5.1** | **3.9** |
| **DQN** | **98.9%** | **6.3** | **5.0** |

Both ML agents learn shorter, more reliable paths compared to traditional approaches.

## Setup

```bash
git clone https://github.com/varun0630/ml-network-routing.git
cd ml-network-routing
pip install -r requirements.txt
```

## Usage

### Train agents

```bash
# Train both Q-Learning and DQN on the simple topology
python main.py train --config configs/simple.json --episodes 500

# Train only Q-Learning on the complex topology
python main.py train --config configs/complex.json --agent q_learning --episodes 1000

# Train only DQN
python main.py train --config configs/simple.json --agent dqn --episodes 300
```

### Evaluate and compare

```bash
# Compare all agents on the simple topology
python main.py evaluate --config configs/simple.json

# Evaluate on the complex topology with more episodes
python main.py evaluate --config configs/complex.json --eval-episodes 100 --train-episodes 500
```

### CLI options

```
train:
  --config          Path to topology JSON (default: configs/simple.json)
  --agent           q_learning | dqn | both (default: both)
  --episodes        Training episodes (default: 500)
  --traffic-rate    Packets injected per generation step (default: 3)
  --max-steps       Max simulation steps per episode (default: 200)

evaluate:
  --config          Path to topology JSON
  --eval-episodes   Episodes per agent for evaluation (default: 50)
  --train-episodes  Training episodes for ML agents before eval (default: 500)
```

## Network Topologies

Topologies are defined in JSON:

```json
{
  "nodes": ["S1", "R1", "R2", "D1"],
  "links": [
    {"from": "S1", "to": "R1", "latency": 1, "capacity": 10, "loss_prob": 0.0},
    {"from": "R1", "to": "R2", "latency": 2, "capacity": 8, "loss_prob": 0.01},
    {"from": "R2", "to": "D1", "latency": 1, "capacity": 10, "loss_prob": 0.0}
  ],
  "sources": ["S1"],
  "destinations": ["D1"]
}
```

Two topologies are included:
- **`configs/simple.json`** — 8 nodes, 11 links, 2 source/destination pairs
- **`configs/complex.json`** — 12 nodes, 19 links, 3 source/destination pairs with lossy links

## Project Structure

```
ml-network-routing/
├── src/
│   ├── packet.py        # Packet dataclass
│   ├── link.py          # Network link simulation
│   ├── network.py       # Topology manager and simulation engine
│   ├── agents.py        # All routing agents (Random, Shortest Path, Q-Learning, DQN)
│   └── environment.py   # RL training environment
├── configs/
│   ├── simple.json      # 8-node topology
│   └── complex.json     # 12-node topology
├── train.py             # Training script
├── evaluate.py          # Evaluation and comparison script
├── main.py              # CLI entry point
└── requirements.txt
```

## How It Works

1. **Network simulation** runs in discrete time steps. Each step, links deliver packets that have completed their latency delay, and routers process pending packets.

2. **Traffic generation** periodically injects packets with random source/destination pairs into the network.

3. **Routing decisions** happen at each intermediate router. The agent observes the current node, packet destination, and link congestion, then selects a neighbor to forward to.

4. **Reward signal** for RL agents:
   - `+10 - 0.1 * hops` for successful delivery (encourages shorter paths)
   - `-0.1` per intermediate hop (discourages loops)
   - `-10` for dropped packets (link full or packet loss)

5. **Q-Learning** maintains a lookup table mapping (node, destination, congestion_level) to Q-values for each possible next hop.

6. **DQN** encodes the state as a feature vector (one-hot node/destination + link utilization metrics) and approximates Q-values with a 2-layer neural network, using experience replay and a target network for stability.
