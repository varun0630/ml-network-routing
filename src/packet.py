from dataclasses import dataclass, field
from typing import List


@dataclass
class Packet:
    """A network packet with routing metadata."""

    src: str
    dst: str
    packet_id: int = 0
    size: int = 512
    hop_count: int = 0
    max_hops: int = 32
    created_at: int = 0
    delivered_at: int = -1
    path: List[str] = field(default_factory=list)

    @property
    def is_expired(self) -> bool:
        return self.hop_count >= self.max_hops

    @property
    def is_delivered(self) -> bool:
        return self.delivered_at >= 0

    @property
    def latency(self) -> int:
        if self.is_delivered:
            return self.delivered_at - self.created_at
        return -1

    def __repr__(self) -> str:
        status = "delivered" if self.is_delivered else "in-transit"
        return f"Packet({self.packet_id}: {self.src}->{self.dst}, hops={self.hop_count}, {status})"
