import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):

    def __init__(self, state_dim, action_dim, hidden_dim=256, hidden_layers=1):
        super(DQN, self).__init__()
        if hidden_layers not in (1, 2):
            raise ValueError("hidden_layers must be 1 or 2.")
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.extra_hidden = (
            nn.Linear(hidden_dim, hidden_dim) if hidden_layers == 2 else None
        )
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        if self.extra_hidden is not None:
            x = F.relu(self.extra_hidden(x))
        return self.fc2(x)

if __name__ == '__main__':
    state_dim = 2
    action_dim = 5
    net = DQN(state_dim, action_dim)
    state = torch.randn(10, state_dim)
    output = net(state)
    print(output)