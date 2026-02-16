"""Train ML routing agents on simulated network topologies."""

import argparse
import json
import os
import sys

from src.network import Network
from src.environment import NetworkEnvironment
from src.agents import (
    RandomAgent,
    ShortestPathAgent,
    QLearningAgent,
    DQNAgent,
)


def train_q_learning(env: NetworkEnvironment, episodes: int = 500,
                     eval_interval: int = 25) -> QLearningAgent:
    """Train a Q-learning routing agent."""
    agent = QLearningAgent(lr=0.1, gamma=0.95, epsilon=1.0,
                           epsilon_decay=0.995, epsilon_min=0.01)

    print(f"\n{'Episode':>8} {'Reward':>10} {'Delivered':>10} "
          f"{'Del.Rate':>10} {'AvgLat':>8} {'Epsilon':>8}")
    print("-" * 64)

    best_rate = 0.0
    for ep in range(1, episodes + 1):
        metrics = env.run_episode(agent, training=True)
        agent.decay_epsilon()

        if ep % eval_interval == 0 or ep == 1:
            eval_m = env.run_episode(agent, training=False)
            print(f"{ep:>8} {eval_m['total_reward']:>10.1f} "
                  f"{eval_m['delivered']:>10} {eval_m['delivery_rate']:>10.2%} "
                  f"{eval_m['avg_latency']:>8.1f} {agent.epsilon:>8.3f}")
            if eval_m["delivery_rate"] > best_rate:
                best_rate = eval_m["delivery_rate"]

    print(f"\nTraining complete. Best delivery rate: {best_rate:.2%}")
    print(f"Q-table size: {len(agent.q_table)} states")
    return agent


def train_dqn(env: NetworkEnvironment, network: Network,
              episodes: int = 300, eval_interval: int = 25) -> DQNAgent:
    """Train a DQN routing agent."""
    n_nodes = len(network.nodes)
    state_dim = 2 * n_nodes + 3 * n_nodes  # one-hot src/dst + link features
    agent = DQNAgent(state_dim=state_dim, max_actions=n_nodes,
                     lr=0.001, gamma=0.95, epsilon=1.0,
                     epsilon_decay=0.998, epsilon_min=0.02)
    agent.set_action_space(network.nodes)

    print(f"\n{'Episode':>8} {'Reward':>10} {'Delivered':>10} "
          f"{'Del.Rate':>10} {'AvgLat':>8} {'Epsilon':>8}")
    print("-" * 64)

    best_rate = 0.0
    for ep in range(1, episodes + 1):
        metrics = env.run_episode(agent, training=True)
        agent.decay_epsilon()

        if ep % eval_interval == 0 or ep == 1:
            eval_m = env.run_episode(agent, training=False)
            print(f"{ep:>8} {eval_m['total_reward']:>10.1f} "
                  f"{eval_m['delivered']:>10} {eval_m['delivery_rate']:>10.2%} "
                  f"{eval_m['avg_latency']:>8.1f} {agent.epsilon:>8.3f}")
            if eval_m["delivery_rate"] > best_rate:
                best_rate = eval_m["delivery_rate"]

    print(f"\nTraining complete. Best delivery rate: {best_rate:.2%}")
    print(f"Total DQN updates: {agent.total_updates}")
    return agent


def main():
    parser = argparse.ArgumentParser(description="Train ML routing agents")
    parser.add_argument("--config", default="configs/simple.json",
                        help="Path to network topology config")
    parser.add_argument("--agent", choices=["q_learning", "dqn", "both"],
                        default="both", help="Agent type to train")
    parser.add_argument("--episodes", type=int, default=500,
                        help="Number of training episodes")
    parser.add_argument("--traffic-rate", type=int, default=3,
                        help="Packets injected per traffic generation step")
    parser.add_argument("--max-steps", type=int, default=200,
                        help="Max simulation steps per episode")
    args = parser.parse_args()

    print("=" * 64)
    print("  ML Network Routing - Training")
    print("=" * 64)

    # Load topology
    network = Network.from_json(args.config)
    print(f"\nTopology: {args.config}")
    print(f"Network:  {network.summary()}")

    # Read source/destination nodes from config
    with open(args.config) as f:
        cfg = json.load(f)
    src_nodes = cfg.get("sources", [network.nodes[0]])
    dst_nodes = cfg.get("destinations", [network.nodes[-1]])
    print(f"Sources:  {src_nodes}")
    print(f"Targets:  {dst_nodes}")

    env = NetworkEnvironment(network, src_nodes, dst_nodes,
                             traffic_rate=args.traffic_rate,
                             max_steps=args.max_steps)

    if args.agent in ("q_learning", "both"):
        print("\n" + "=" * 64)
        print("  Q-Learning Agent")
        print("=" * 64)
        train_q_learning(env, episodes=args.episodes)

    if args.agent in ("dqn", "both"):
        print("\n" + "=" * 64)
        print("  Deep Q-Network Agent")
        print("=" * 64)
        train_dqn(env, network, episodes=min(args.episodes, 300))


if __name__ == "__main__":
    main()
