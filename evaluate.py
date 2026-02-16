"""Evaluate and compare routing agents on a network topology."""

import argparse
import json

from src.network import Network
from src.environment import NetworkEnvironment
from src.agents import (
    RandomAgent,
    ShortestPathAgent,
    QLearningAgent,
    DQNAgent,
)


def evaluate_agent(env: NetworkEnvironment, agent, label: str,
                   episodes: int = 50, training_episodes: int = 0):
    """Run multiple evaluation episodes and return averaged metrics."""
    # Optional training phase
    for _ in range(training_episodes):
        env.run_episode(agent, training=True)
        if hasattr(agent, "decay_epsilon"):
            agent.decay_epsilon()

    totals = {"delivered": 0, "dropped": 0, "total_reward": 0.0,
              "avg_latency": 0.0, "avg_hops": 0.0}

    for _ in range(episodes):
        m = env.run_episode(agent, training=False)
        for k in totals:
            totals[k] += m[k]

    for k in totals:
        totals[k] /= episodes

    total_pkts = totals["delivered"] + totals["dropped"]
    rate = totals["delivered"] / total_pkts if total_pkts else 0.0

    print(f"  {label:<20} | Delivered: {totals['delivered']:>7.1f} | "
          f"Dropped: {totals['dropped']:>6.1f} | "
          f"Rate: {rate:>6.2%} | "
          f"Latency: {totals['avg_latency']:>6.1f} | "
          f"Hops: {totals['avg_hops']:>5.1f} | "
          f"Reward: {totals['total_reward']:>8.1f}")

    return {**totals, "delivery_rate": rate, "label": label}


def main():
    parser = argparse.ArgumentParser(description="Evaluate routing agents")
    parser.add_argument("--config", default="configs/simple.json",
                        help="Path to network topology config")
    parser.add_argument("--eval-episodes", type=int, default=50,
                        help="Evaluation episodes per agent")
    parser.add_argument("--train-episodes", type=int, default=500,
                        help="Training episodes for ML agents before eval")
    parser.add_argument("--traffic-rate", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=200)
    args = parser.parse_args()

    print("=" * 100)
    print("  ML Network Routing - Evaluation")
    print("=" * 100)

    network = Network.from_json(args.config)
    with open(args.config) as f:
        cfg = json.load(f)

    src_nodes = cfg.get("sources", [network.nodes[0]])
    dst_nodes = cfg.get("destinations", [network.nodes[-1]])

    print(f"\nTopology: {args.config} ({network.summary()})")
    print(f"Sources:  {src_nodes}  |  Destinations: {dst_nodes}")
    print(f"Traffic rate: {args.traffic_rate} pkts/step  |  "
          f"Eval episodes: {args.eval_episodes}")
    print()

    env = NetworkEnvironment(network, src_nodes, dst_nodes,
                             traffic_rate=args.traffic_rate,
                             max_steps=args.max_steps)

    header = (f"  {'Agent':<20} | {'Delivered':>12} | {'Dropped':>9} | "
              f"{'Rate':>8} | {'Latency':>9} | {'Hops':>7} | {'Reward':>10}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    results = []

    # 1. Random baseline
    results.append(evaluate_agent(env, RandomAgent(), "Random"))

    # 2. Shortest path
    sp = ShortestPathAgent()
    sp.build_tables(network.nodes, network.adjacency)
    results.append(evaluate_agent(env, sp, "Shortest Path"))

    # 3. Q-Learning
    ql = QLearningAgent(lr=0.1, gamma=0.95, epsilon=1.0,
                        epsilon_decay=0.995, epsilon_min=0.01)
    results.append(evaluate_agent(env, ql, "Q-Learning",
                                  training_episodes=args.train_episodes))

    # 4. DQN
    n = len(network.nodes)
    dqn = DQNAgent(state_dim=5 * n, max_actions=n)
    dqn.set_action_space(network.nodes)
    results.append(evaluate_agent(env, dqn, "DQN",
                                  training_episodes=min(args.train_episodes, 300)))

    # Summary
    print()
    best = max(results, key=lambda r: r["delivery_rate"])
    print(f"  Best agent: {best['label']} "
          f"(delivery rate: {best['delivery_rate']:.2%})")
    print()


if __name__ == "__main__":
    main()
