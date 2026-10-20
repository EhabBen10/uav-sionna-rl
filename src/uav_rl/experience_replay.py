# Define memory for Experience Replay
from collections import deque
import random
class ReplayMemory():
    def __init__(self, maxlen, seed=None):
        self.memory = deque([], maxlen=maxlen)

        # Optional seed for reproducibility
        if seed is not None:
            random.seed(seed)

    def append(self, transition):
        self.memory.append(transition)

    def sample(self, sample_size, terminal_count=0):
        # Default: ordinary uniform replay.
        if terminal_count == 0:
            return random.sample(self.memory, sample_size)

        if not 0 <= terminal_count <= sample_size:
            raise ValueError("terminal_count must be between 0 and sample_size")

        # Each transition is:
        # (state, action, reward, next_state, done, next_action_mask)
        terminal = [t for t in self.memory if t[4]]
        nonterminal = [t for t in self.memory if not t[4]]

        nonterminal_count = sample_size - terminal_count

        # Early in training, there may not be enough terminal examples.
        if (
            len(terminal) < terminal_count
            or len(nonterminal) < nonterminal_count
        ):
            return random.sample(self.memory, sample_size)

        batch = (
            random.sample(terminal, terminal_count)
            + random.sample(nonterminal, nonterminal_count)
        )
        random.shuffle(batch)
        return batch

    def __len__(self):
        return len(self.memory)