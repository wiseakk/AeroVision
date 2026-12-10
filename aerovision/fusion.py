from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from .domain import Box, Observation, Reading, intersection_over_union


@dataclass(frozen=True)
class Consensus:
    text: str | None
    tentative: str
    support: int
    observations: int
    agreement: float


def vote(readings: list[Reading]) -> Consensus:
    accepted = [item for item in readings if item.text]
    if not accepted:
        return Consensus(None, "", 0, len(readings), 0.0)
    weights = defaultdict(float)
    counts = Counter()
    for item in accepted:
        weights[item.text] += item.confidence * (0.25 + 0.75 * item.quality)
        counts[item.text] += 1
    best = max(weights, key=weights.get)
    total = sum(weights.values())
    if total <= 0:
        return Consensus(None, "", 0, len(readings), 0.0)
    agreement = weights[best] / total
    tentative = []
    for index, expected in enumerate(best):
        consistent = sum(weight for text, weight in weights.items()
                         if len(text) == len(best) and text[index] == expected)
        tentative.append(expected if counts[best] >= 2 and consistent / total >= 0.72 else "?")
    confirmed = counts[best] >= 2 and agreement >= 0.72 and len(accepted) * 2 >= len(readings)
    return Consensus(best if confirmed else None, "".join(tentative), counts[best], len(readings), agreement)


@dataclass
class Track:
    box: Box
    last_frame: int
    readings: deque[Reading] = field(default_factory=deque)


class Fusion:
    def __init__(self, window: int = 8, gap: int = 3):
        self.window = window
        self.gap = gap
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, frame_index: int, observations: list[Observation]) -> list[tuple[int, Consensus]]:
        self.tracks = {key: track for key, track in self.tracks.items()
                       if frame_index - track.last_frame <= self.gap}
        available = set(self.tracks)
        output = []
        for observation in observations:
            box = observation.detection.box
            ranked = [(intersection_over_union(box, self.tracks[key].box), key) for key in available]
            overlap, key = max(ranked, default=(0.0, 0))
            if overlap < 0.32:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(box, frame_index, deque(maxlen=self.window))
            else:
                available.remove(key)
            track = self.tracks[key]
            track.box, track.last_frame = box, frame_index
            track.readings.append(observation.reading)
            output.append((key, vote(list(track.readings))))
        return output
