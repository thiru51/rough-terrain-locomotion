"""Fixed-length windows over recorded episodes, front-padded like the live context."""

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass
class Episode:
    obs: torch.Tensor  # (T, obs_dim), raw proprioception
    actions: torch.Tensor  # (T, act_dim), the action that was executed
    teacher_actions: torch.Tensor  # (T, act_dim), the label

    def __len__(self) -> int:
        return self.obs.shape[0]


class TrajectoryWindowDataset(Dataset):
    """One item per episode; each access samples a random window ending inside it.

    With probability `warm_start_prob` the window ends near the episode start, so
    the model also learns the zero-padded regime it meets right after a reset.
    """

    def __init__(self, episodes, context_len, normalizer, warm_start_prob: float = 0.1):
        self.episodes = list(episodes)
        self.context_len = context_len
        self.normalizer = normalizer
        self.warm_start_prob = warm_start_prob

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx):
        ep = self.episodes[idx]
        T, K = len(ep), self.context_len
        if T <= K:
            end = T  # the whole episode fits in one window
        elif torch.rand(()) < self.warm_start_prob:
            end = int(torch.randint(1, K + 1, ()))  # window covers [0, end)
        else:
            end = int(torch.randint(K, T + 1, ()))
        start = max(end - K, 0)
        n, pad = end - start, K - (end - start)

        obs = torch.zeros(K, ep.obs.shape[1])
        actions = torch.zeros(K, ep.actions.shape[1])
        teacher = torch.zeros(K, ep.teacher_actions.shape[1])
        obs[pad:] = self.normalizer(ep.obs[start:end].float().cpu())
        actions[pad:] = ep.actions[start:end]
        teacher[pad:] = ep.teacher_actions[start:end]
        timesteps = torch.zeros(K, dtype=torch.long)
        timesteps[pad:] = torch.arange(start, end)
        mask = torch.zeros(K)
        mask[pad:] = 1.0
        return {
            "obs": obs,
            "actions": actions,
            "teacher_actions": teacher,
            "timesteps": timesteps,
            "mask": mask,
        }
