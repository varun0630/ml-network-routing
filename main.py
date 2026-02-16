"""ML Network Routing - Entry point."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="ML-powered network routing with reinforcement learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train --config configs/simple.json --episodes 500
  python main.py train --config configs/complex.json --agent q_learning
  python main.py evaluate --config configs/simple.json
  python main.py evaluate --config configs/complex.json --eval-episodes 100
        """,
    )
    parser.add_argument("command", choices=["train", "evaluate"],
                        help="Command to run")
    args, remaining = parser.parse_known_args()

    if args.command == "train":
        from train import main as train_main
        sys.argv = [sys.argv[0]] + remaining
        train_main()
    elif args.command == "evaluate":
        from evaluate import main as eval_main
        sys.argv = [sys.argv[0]] + remaining
        eval_main()


if __name__ == "__main__":
    main()
