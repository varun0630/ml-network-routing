import random
from collections import deque
from typing import Optional

from .packet import Packet


class Link:
    """Simulates a network link with latency, capacity, and packet loss."""

    def __init__(self, node_a: str, node_b: str, latency: int = 1,
                 capacity: int = 10, loss_prob: float = 0.0):
        self.node_a = node_a
        self.node_b = node_b
        self.latency = latency
        self.capacity = capacity
        self.loss_prob = loss_prob

        self._queue_ab: deque = deque()
        self._queue_ba: deque = deque()

        self.total_sent = 0
        self.total_dropped = 0

    def send(self, packet: Packet, sender: str, current_step: int) -> bool:
        queue = self._queue_ab if sender == self.node_a else self._queue_ba

        if len(queue) >= self.capacity:
            self.total_dropped += 1
            return False

        if random.random() < self.loss_prob:
            self.total_dropped += 1
            return False

        queue.append((current_step + self.latency, packet))
        self.total_sent += 1
        return True

    def recv(self, receiver: str, current_step: int) -> Optional[Packet]:
        queue = self._queue_ab if receiver == self.node_b else self._queue_ba

        if queue and queue[0][0] <= current_step:
            return queue.popleft()[1]
        return None

    def get_neighbor(self, node: str) -> str:
        return self.node_b if node == self.node_a else self.node_a

    @property
    def queue_length(self) -> int:
        return len(self._queue_ab) + len(self._queue_ba)

    def reset(self):
        self._queue_ab.clear()
        self._queue_ba.clear()
        self.total_sent = 0
        self.total_dropped = 0

    def __repr__(self) -> str:
        return (f"Link({self.node_a}<->{self.node_b}, "
                f"lat={self.latency}, cap={self.capacity}, loss={self.loss_prob:.2f})")
