import os
import torch
from .world_model import GaussianMLPWorldModel, EnsembleWorldModel
from .critic import ModelBasedDijkstraCritic

__all__ = [
    "GaussianMLPWorldModel",
    "EnsembleWorldModel",
    "ModelBasedDijkstraCritic",
    "PPOMetaControllerAgent",
    "load_saved_world_model",
    "load_saved_meta_controller",
    "load_saved_ppo_meta_controller"
]

MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
WORLD_MODEL_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "world_model_ensemble_nonlinear.pt")
DQN_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "dqn_meta_controller.pt")
PPO_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "ppo_meta_controller.pt")


def load_saved_world_model(path: str = WORLD_MODEL_CHECKPOINT_PATH) -> EnsembleWorldModel:
    """Convenience helper to load the trained ensemble world model from models/."""
    wm = EnsembleWorldModel()
    if os.path.exists(path):
        wm.load(path)
    return wm


def load_saved_meta_controller(path: str = DQN_CHECKPOINT_PATH):
    """Convenience helper to load the trained Double DQN agent from models/."""
    from ..rl.dqn_meta_controller import DoubleDQNAgent
    agent = DoubleDQNAgent()
    if os.path.exists(path):
        agent.load(path)
    return agent


def load_saved_ppo_meta_controller(path: str = PPO_CHECKPOINT_PATH):
    """Convenience helper to load the trained PPO agent from models/."""
    from .ppo_meta_controller import PPOMetaControllerAgent
    agent = PPOMetaControllerAgent()
    if os.path.exists(path):
        agent.load(path)
    return agent

