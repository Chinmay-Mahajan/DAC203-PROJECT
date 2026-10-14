import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from typing import Tuple, List, Optional, Dict, Any
from ..rl.meta_controller_env import META_STATE_DIM, NUM_META_ACTIONS, ACTION_MENU


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic Network for PPO Meta-Controller.
    Actor: maps 11-dim state to logits over discrete (H, epsilon) action menu.
    Critic: maps 11-dim state to scalar baseline value V(s).
    """
    def __init__(self, state_dim: int = META_STATE_DIM, action_dim: int = NUM_META_ACTIONS, hidden_dim: int = 64):
        super().__init__()
        # Actor
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
        # Critic
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        val = self.critic(x)
        return logits, val.squeeze(-1)

    def get_action_and_value(
        self,
        state: torch.Tensor,
        action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, val = self.forward(state)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), val


class PPORolloutBuffer:
    """Stores on-policy rollouts and computes GAE (Generalized Advantage Estimation)."""
    def __init__(self, gamma: float = 0.95, gae_lambda: float = 0.95):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.reset()

    def reset(self):
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []

    def add(self, state: np.ndarray, action: int, reward: float, done: bool, log_prob: float, value: float):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def compute_returns_and_advantages(self, last_val: float) -> Tuple[torch.Tensor, torch.Tensor]:
        rewards = self.rewards
        dones = self.dones
        values = self.values + [last_val]
        n = len(rewards)
        advantages = [0.0] * n
        last_gae = 0.0

        for t in reversed(range(n)):
            non_terminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * values[t + 1] * non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae

        adv_tensor = torch.tensor(advantages, dtype=torch.float32)
        returns = adv_tensor + torch.tensor(self.values, dtype=torch.float32)
        # Normalize advantages
        if len(adv_tensor) > 1:
            adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)
        return returns, adv_tensor

    def __len__(self):
        return len(self.states)


class PPOMetaControllerAgent:
    """
    Proximal Policy Optimization (PPO) agent for meta-controller depth and epsilon selection.
    Uses clipped surrogate objective, entropy regularization, and GAE.
    """
    def __init__(
        self,
        state_dim: int = META_STATE_DIM,
        action_dim: int = NUM_META_ACTIONS,
        hidden_dim: int = 64,
        lr: float = 5e-4,
        gamma: float = 0.95,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        ppo_epochs: int = 4,
        batch_size: int = 64
    ):
        self.action_dim = action_dim
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        self.net = ActorCriticNetwork(state_dim, action_dim, hidden_dim)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.buffer = PPORolloutBuffer(gamma=gamma, gae_lambda=gae_lambda)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        """Returns (action, log_prob, value)."""
        self.net.eval()
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            logits, val = self.net(s)
            if deterministic:
                action = int(torch.argmax(logits, dim=-1).item())
                log_prob = 0.0
            else:
                dist = Categorical(logits=logits)
                a = dist.sample()
                action = int(a.item())
                log_prob = float(dist.log_prob(a).item())
            value = float(val.item())
        return action, log_prob, value

    def update(self, last_val: float = 0.0) -> Dict[str, float]:
        """Performs PPO clipped update over collected rollouts."""
        if len(self.buffer) == 0:
            return {}

        returns, advantages = self.buffer.compute_returns_and_advantages(last_val)
        states = torch.tensor(np.array(self.buffer.states), dtype=torch.float32)
        actions = torch.tensor(self.buffer.actions, dtype=torch.int64)
        old_log_probs = torch.tensor(self.buffer.log_probs, dtype=torch.float32)

        dataset_size = len(states)
        total_loss_accum = 0.0
        policy_loss_accum = 0.0
        value_loss_accum = 0.0
        num_updates = 0

        self.net.train()
        for _ in range(self.ppo_epochs):
            indices = np.random.permutation(dataset_size)
            for start in range(0, dataset_size, self.batch_size):
                end = min(start + self.batch_size, dataset_size)
                batch_idx = indices[start:end]

                b_states = states[batch_idx]
                b_actions = actions[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]
                b_returns = returns[batch_idx]
                b_advantages = advantages[batch_idx]

                _, new_log_probs, entropy, new_values = self.net.get_action_and_value(b_states, b_actions)

                # Ratio
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (clipped)
                value_loss = 0.5 * ((new_values - b_returns) ** 2).mean()

                # Entropy loss
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
                self.optimizer.step()

                total_loss_accum += float(loss.item())
                policy_loss_accum += float(policy_loss.item())
                value_loss_accum += float(value_loss.item())
                num_updates += 1

        self.buffer.reset()
        denom = max(1, num_updates)
        return {
            'loss': total_loss_accum / denom,
            'policy_loss': policy_loss_accum / denom,
            'value_loss': value_loss_accum / denom
        }

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(self.net.state_dict(), path)

    def load(self, path: str):
        self.net.load_state_dict(torch.load(path, map_location='cpu'))
        self.net.eval()
