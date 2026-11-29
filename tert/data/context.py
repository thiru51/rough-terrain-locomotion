"""Rolling observation-action window, shared by online correction and deployment.

Slot i holds (o_i, a_i), the same pairing the training windows use. `push_obs`
opens a new slot whose action is still zero; the model reads the window; then
`push_action` fills that slot. The zero action in the newest slot is never seen,
because the action head reads the observation token, which comes before it.

History is cleared per environment on termination: carrying it across a reset
would condition on a discontinuity that never happens on a real robot.
"""

import torch


class ContextWindow:
    def __init__(self, num_envs, obs_dim, act_dim, context_len, device="cpu"):
        self.context_len = context_len
        self.obs = torch.zeros(num_envs, context_len, obs_dim, device=device)
        self.actions = torch.zeros(num_envs, context_len, act_dim, device=device)
        self.timestep = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._offsets = torch.arange(context_len - 1, -1, -1, device=device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.obs.zero_(), self.actions.zero_(), self.timestep.zero_()
        elif env_ids.numel():
            self.obs[env_ids] = 0.0
            self.actions[env_ids] = 0.0
            self.timestep[env_ids] = 0

    def push_obs(self, obs: torch.Tensor) -> None:
        self.obs = torch.roll(self.obs, -1, dims=1)
        self.obs[:, -1] = obs
        self.actions = torch.roll(self.actions, -1, dims=1)
        self.actions[:, -1] = 0.0

    def push_action(self, action: torch.Tensor) -> None:
        self.actions[:, -1] = action
        self.timestep += 1

    def timesteps(self) -> torch.Tensor:
        """Absolute episode step per slot; slots before the episode began pin to 0."""
        return (self.timestep.unsqueeze(1) - self._offsets).clamp_min(0)

    @torch.no_grad()
    def act(self, model, obs: torch.Tensor) -> torch.Tensor:
        """Push a (normalised) observation, query the model, commit and return its action."""
        self.push_obs(obs)
        action = model.act(self.timesteps(), self.obs, self.actions)
        self.push_action(action)
        return action
