import argparse
import uuid
import os
import time
from datetime import datetime
import numpy as np
import gym
import gym_donkeycar
import gymnasium
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.logger import configure
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from shimmy.openai_gym_compatibility import GymV21CompatibilityV0
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================
# VAE Encoder (matching train_vae.py architecture)
# ============================================

class VAEEncoder(nn.Module):
    """VAE Encoder - must match the architecture in train_vae.py"""

    def __init__(self, input_channels=3, latent_dim=32):
        super().__init__()
        self.latent_dim = latent_dim

        # CNN layers (same as train_vae.py)
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)

        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)

        # Flattened size for 80x160 input
        self.flatten_size = 256 * 5 * 10

        # Latent space
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        return mu  # Return mean for deterministic encoding


class VAEFeaturesExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor using pre-trained VAE encoder.
    This replaces the CNN in CnnPolicy with the VAE encoder.
    """

    def __init__(self, observation_space: spaces.Box, encoder_path: str,
                 latent_dim: int = 32, freeze_encoder: bool = True):
        # Features dim is the latent dimension
        super().__init__(observation_space, features_dim=latent_dim)

        self.latent_dim = latent_dim
        self.freeze_encoder = freeze_encoder

        # Create encoder
        n_input_channels = observation_space.shape[0]
        self.encoder = VAEEncoder(input_channels=n_input_channels, latent_dim=latent_dim)

        # Load pre-trained weights
        if encoder_path and os.path.exists(encoder_path):
            checkpoint = torch.load(encoder_path, map_location='cpu')
            if 'encoder_state_dict' in checkpoint:
                self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
                print(f"[VAE] Loaded encoder weights from {encoder_path}")
            else:
                print(f"[VAE] Warning: Could not find encoder_state_dict in {encoder_path}")
        else:
            print(f"[VAE] Warning: Encoder path not found, using random initialization")

        # Freeze encoder if specified
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            self.encoder.eval()
            print("[VAE] Encoder weights frozen")

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Normalize observations to [0, 1] if needed
        if observations.max() > 1.0:
            observations = observations / 255.0

        # Get latent representation
        if self.freeze_encoder:
            with torch.no_grad():
                return self.encoder(observations)
        else:
            return self.encoder(observations)


# ============================================
# Logging Setup
# ============================================
def setup_logging(log_dir):
    """Configure logging to both file and console."""
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


class CenterlineRewardWrapper(gymnasium.RewardWrapper):
    """
    Custom reward wrapper using AWS DeepRacer-style reward function.
    Optimized for Waveshare environment characteristics.
    """

    def __init__(self, env, track_width=2.0):
        super().__init__(env)
        self.track_width = track_width  # Approximate track width for Waveshare
        self.step_count = 0
        self.episode_rewards = []
        self.current_episode_reward = 0.0
        self._last_info = {}

    def step(self, action):
        """Override step to capture info for reward calculation."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_info = info
        self._base_reward = reward

        # Debug: print info on first few steps of first episode
        if self.step_count < 5:
            cte = info.get('cte', 0.0)
            speed = info.get('speed', 0.0)
            hit = info.get('hit', 'none')
            print(f"[DEBUG] Step {self.step_count}: cte={cte:.3f}, "
                  f"speed={speed:.3f}, hit={hit}, base_reward={reward:.3f}")

        modified_reward = self.reward(reward)
        self.step_count += 1
        self.current_episode_reward += modified_reward
        return obs, modified_reward, terminated, truncated, info

    def reward(self, reward):
        """
        AWS DeepRacer-style reward function adapted for DonkeyCar.

        Reward components:
        1. Off-track penalty: Very low reward if wheels off track
        2. Distance reward: Higher reward closer to centerline (tiered)
        3. Speed bonus: Faster = more reward (when safe)
        """
        info = self._last_info

        # Extract parameters
        cte = abs(info.get('cte', 0.0))  # Cross-track error = distance from center
        speed = info.get('speed', 0.0)
        hit = info.get('hit', 'none')

        # Map to DeepRacer-style params
        distance_from_center = cte
        track_width = self.track_width

        # Check if "all wheels on track" - use CTE threshold and hit detection
        # In Waveshare, max_cte is typically 4.0, so use half track_width as threshold
        all_wheels_on_track = (cte < track_width * 0.5) and (hit == 'none')

        # ============================================
        # DeepRacer-style reward function
        # ============================================

        # 1. Off-track penalty: if out of bounds, give minimal reward
        if not all_wheels_on_track:
            return 1e-3

        # 2. Distance reward: closer to centerline = higher score (tiered)
        marker_1 = 0.1 * track_width   # Very close to center
        marker_2 = 0.25 * track_width  # Reasonably close
        marker_3 = 0.5 * track_width   # Still on track

        calc_reward = 1e-3
        if distance_from_center <= marker_1:
            calc_reward = 1.0
        elif distance_from_center <= marker_2:
            calc_reward = 0.5
        elif distance_from_center <= marker_3:
            calc_reward = 0.1

        # 3. Speed incentive: faster = more reward (when safe)
        calc_reward += speed * 0.5

        return float(calc_reward)

    def reset(self, **kwargs):
        """Reset episode tracking."""
        if self.current_episode_reward != 0:
            self.episode_rewards.append(self.current_episode_reward)
        self.current_episode_reward = 0.0
        self.step_count = 0
        return self.env.reset(**kwargs)


class DetailedLoggingCallback(BaseCallback):
    """
    Custom callback for detailed logging during training.
    """

    def __init__(self, log_freq=100, save_freq=5000, save_path="./models/", verbose=1):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.save_freq = save_freq
        self.save_path = save_path
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_ctes = []
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.current_episode_cte_sum = 0.0
        self.best_mean_reward = -np.inf
        self.start_time = None
        self.logger_instance = logging.getLogger(__name__)

        os.makedirs(save_path, exist_ok=True)

    def _on_training_start(self):
        self.start_time = time.time()
        self.logger_instance.info("=" * 60)
        self.logger_instance.info("Training started")
        self.logger_instance.info(f"Model: PPO | Environment: Waveshare")
        self.logger_instance.info("=" * 60)

    def _on_step(self):
        # Accumulate episode stats
        self.current_episode_reward += self.locals.get('rewards', [0])[0]
        self.current_episode_length += 1

        # Get CTE from info - handle both list and dict formats
        infos = self.locals.get('infos', [{}])
        if infos:
            info = infos[0] if isinstance(infos, list) else infos
            cte_value = info.get('cte', 0.0)
            if cte_value is not None:
                self.current_episode_cte_sum += abs(float(cte_value))

        # Check for episode end - handle both 'dones' and 'terminateds'/'truncateds'
        dones = self.locals.get('dones', None)
        if dones is None:
            terminateds = self.locals.get('terminateds', [False])
            truncateds = self.locals.get('truncateds', [False])
            dones = [t or tr for t, tr in zip(terminateds, truncateds)]

        if dones[0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            avg_cte = self.current_episode_cte_sum / max(1, self.current_episode_length)
            self.episode_ctes.append(avg_cte)

            # Reset episode tracking
            self.current_episode_reward = 0.0
            self.current_episode_length = 0
            self.current_episode_cte_sum = 0.0

        # Periodic logging
        if self.num_timesteps % self.log_freq == 0 and len(self.episode_rewards) > 0:
            elapsed_time = time.time() - self.start_time
            fps = self.num_timesteps / elapsed_time

            # Calculate statistics
            recent_rewards = self.episode_rewards[-10:]
            recent_lengths = self.episode_lengths[-10:]
            recent_ctes = self.episode_ctes[-10:] if self.episode_ctes else [0]

            mean_reward = np.mean(recent_rewards)
            std_reward = np.std(recent_rewards)
            mean_length = np.mean(recent_lengths)
            mean_cte = np.mean(recent_ctes)

            self.logger_instance.info("-" * 60)
            self.logger_instance.info(f"Timestep: {self.num_timesteps:,}")
            self.logger_instance.info(f"Episodes completed: {len(self.episode_rewards)}")
            self.logger_instance.info(f"FPS: {fps:.1f}")
            self.logger_instance.info(f"Mean reward (last 10): {mean_reward:.2f} ± {std_reward:.2f}")
            self.logger_instance.info(f"Mean episode length (last 10): {mean_length:.1f}")
            self.logger_instance.info(f"Mean CTE (last 10): {mean_cte:.3f}")
            self.logger_instance.info(f"Best mean reward: {self.best_mean_reward:.2f}")

            # Update best reward
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                self.logger_instance.info(">>> New best mean reward! Saving model...")
                self.model.save(os.path.join(self.save_path, "best_model"))

        # Periodic checkpoint save
        if self.num_timesteps % self.save_freq == 0:
            checkpoint_path = os.path.join(
                self.save_path,
                f"checkpoint_{self.num_timesteps}"
            )
            self.model.save(checkpoint_path)
            self.logger_instance.info(f"Checkpoint saved: {checkpoint_path}")

        return True

    def _on_training_end(self):
        total_time = time.time() - self.start_time
        self.logger_instance.info("=" * 60)
        self.logger_instance.info("Training completed!")
        self.logger_instance.info(f"Total timesteps: {self.num_timesteps:,}")
        self.logger_instance.info(f"Total episodes: {len(self.episode_rewards)}")
        self.logger_instance.info(f"Total time: {total_time/60:.1f} minutes")
        self.logger_instance.info(f"Final mean reward: {np.mean(self.episode_rewards[-10:]):.2f}")
        self.logger_instance.info(f"Best mean reward: {self.best_mean_reward:.2f}")
        self.logger_instance.info("=" * 60)


def create_waveshare_env(conf, use_centerline_reward=True):
    """Create and wrap the Waveshare environment with optimizations."""
    # Create the old gym environment
    old_env = gym.make("donkey-waveshare-v0", conf=conf)

    # Convert old gym env to gymnasium using shimmy
    env = GymV21CompatibilityV0(env=old_env)

    if use_centerline_reward:
        # Track width of ~2.0 works well for Waveshare
        # Adjust if your track is wider/narrower
        env = CenterlineRewardWrapper(env, track_width=2.0)

    env = Monitor(env)
    return env


def get_optimized_ppo_params(use_vae=False, encoder_path=None, latent_dim=32, freeze_encoder=True):
    """
    Return optimized PPO hyperparameters for Waveshare environment.

    Args:
        use_vae: If True, use VAE encoder for feature extraction
        encoder_path: Path to pre-trained VAE encoder weights
        latent_dim: Latent dimension of VAE (must match trained VAE)
        freeze_encoder: If True, freeze VAE encoder weights during training
    """
    base_params = {
        # Learning parameters
        "learning_rate": 1e-4,          # Lower learning rate for stability
        "n_steps": 2048,                # Steps per update (good for driving)
        "batch_size": 64,               # Mini-batch size
        "n_epochs": 5,                  # Reduced epochs to prevent overfitting
        "gamma": 0.99,                  # Discount factor (high for driving)
        "gae_lambda": 0.95,             # GAE parameter
        "clip_range": 0.2,              # PPO clip range
        "clip_range_vf": None,          # Value function clip range
        "ent_coef": 0.02,               # Higher entropy for more exploration
        "vf_coef": 0.5,                 # Value function coefficient
        "max_grad_norm": 0.5,           # Gradient clipping
        "target_kl": None,              # Disable KL early stopping
        "verbose": 1,
    }

    if use_vae:
        # VAE-based policy: smaller network since features are already extracted
        base_params["policy_kwargs"] = {
            "features_extractor_class": VAEFeaturesExtractor,
            "features_extractor_kwargs": {
                "encoder_path": encoder_path,
                "latent_dim": latent_dim,
                "freeze_encoder": freeze_encoder,
            },
            "net_arch": [dict(pi=[128, 128], vf=[128, 128])],  # Smaller network
            "activation_fn": torch.nn.ReLU,
        }
        # Can use higher learning rate with VAE since features are stable
        if freeze_encoder:
            base_params["learning_rate"] = 3e-4
    else:
        # CNN-based policy: standard architecture
        base_params["policy_kwargs"] = {
            "net_arch": [dict(pi=[256, 256], vf=[256, 256])],
            "activation_fn": torch.nn.ReLU,
        }

    return base_params


def test_model(env, model_path, num_episodes=10, logger=None):
    """Test a trained model with detailed metrics."""
    if logger is None:
        logger = logging.getLogger(__name__)

    model = PPO.load(model_path)
    logger.info(f"Loaded model from: {model_path}")

    episode_rewards = []
    episode_lengths = []
    episode_ctes = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0
        steps = 0
        cte_sum = 0

        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            cte_sum += abs(info.get('cte', 0))

            try:
                env.render()
            except Exception as e:
                pass

        avg_cte = cte_sum / max(1, steps)
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        episode_ctes.append(avg_cte)

        logger.info(f"Episode {episode + 1}: Reward={total_reward:.2f}, "
                   f"Length={steps}, Avg CTE={avg_cte:.3f}")

    logger.info("-" * 40)
    logger.info(f"Test Results over {num_episodes} episodes:")
    logger.info(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    logger.info(f"Mean Length: {np.mean(episode_lengths):.1f}")
    logger.info(f"Mean CTE: {np.mean(episode_ctes):.3f}")

    return episode_rewards, episode_lengths, episode_ctes


if __name__ == "__main__":
    env_list = [
        "donkey-warehouse-v0",
        "donkey-generated-roads-v0",
        "donkey-avc-sparkfun-v0",
        "donkey-generated-track-v0",
        "donkey-roboracingleague-track-v0",
        "donkey-waveshare-v0",
        "donkey-minimonaco-track-v0",
        "donkey-warren-track-v0",
        "donkey-thunderhill-track-v0",
        "donkey-circuit-launch-track-v0",
    ]

    parser = argparse.ArgumentParser(description="Optimized PPO Training for Waveshare Environment")
    parser.add_argument(
        "--sim",
        type=str,
        default="sim_path",
        help="Path to Unity simulator executable",
    )
    parser.add_argument("--port", type=int, default=9091, help="TCP port for simulator")
    parser.add_argument("--test", action="store_true", help="Test a trained model")
    parser.add_argument("--multi", action="store_true", help="Start multiple simulators")
    parser.add_argument(
        "--env_name",
        type=str,
        default="donkey-waveshare-v0",
        help="Environment name",
        choices=env_list
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100000,
        help="Total training timesteps"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/ppo_waveshare",
        help="Path to save/load model"
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="./logs",
        help="Directory for logs"
    )
    parser.add_argument(
        "--no_centerline_reward",
        action="store_true",
        help="Disable centerline reward wrapper"
    )

    # VAE options
    parser.add_argument(
        "--use_vae",
        action="store_true",
        help="Use VAE encoder instead of CnnPolicy"
    )
    parser.add_argument(
        "--encoder_path",
        type=str,
        default=None,
        help="Path to pre-trained VAE encoder (encoder.pth)"
    )
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=32,
        help="VAE latent dimension (must match trained VAE)"
    )
    parser.add_argument(
        "--unfreeze_encoder",
        action="store_true",
        help="Allow VAE encoder weights to be fine-tuned during PPO training"
    )

    args = parser.parse_args()

    # Validation
    if args.sim == "sim_path" and args.multi:
        print("ERROR: You must supply the sim path with --sim when running multiple environments")
        exit(1)

    # VAE validation
    if args.use_vae and not args.encoder_path:
        print("ERROR: --encoder_path is required when using --use_vae")
        print("  First train a VAE with train_vae.py, then provide the encoder.pth path")
        exit(1)

    if args.use_vae and args.encoder_path and not os.path.exists(args.encoder_path):
        print(f"ERROR: Encoder path not found: {args.encoder_path}")
        exit(1)

    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    policy_type = "vae" if args.use_vae else "cnn"
    log_dir = os.path.join(args.log_dir, f"run_{policy_type}_{timestamp}")
    model_dir = os.path.join(args.model_path, f"run_{policy_type}_{timestamp}")

    # Setup logging
    logger = setup_logging(log_dir)

    # Environment configuration optimized for Waveshare
    conf = {
        "exe_path": args.sim,
        "host": "127.0.0.1",
        "port": args.port,
        "body_style": "donkey",
        "body_rgb": (128, 128, 128),
        "car_name": "t",
        "font_size": 100,
        "racer_name": "PPO_Optimized",
        "country": "USA",
        "bio": "Optimized PPO for Waveshare with centerline tracking",
        "guid": str(uuid.uuid4()),
        "max_cte": 4.0,  # Stricter CTE limit for Waveshare
        "throttle_min": 0.2,  # Minimum throttle
        "throttle_max": 0.8,  # Maximum throttle for safety
    }

    logger.info("=" * 60)
    logger.info("Configuration:")
    logger.info("=" * 60)
    logger.info(f"  Environment: {args.env_name}")
    logger.info(f"  Simulator: {args.sim}")
    logger.info(f"  Port: {args.port}")
    logger.info(f"  Timesteps: {args.timesteps}")
    logger.info(f"  Centerline Reward: {not args.no_centerline_reward}")
    logger.info(f"  Log Directory: {log_dir}")
    logger.info(f"  Model Directory: {model_dir}")
    logger.info(f"  Policy Type: {'VAE-based' if args.use_vae else 'CnnPolicy'}")
    if args.use_vae:
        logger.info(f"  VAE Encoder: {args.encoder_path}")
        logger.info(f"  Latent Dim: {args.latent_dim}")
        logger.info(f"  Freeze Encoder: {not args.unfreeze_encoder}")

    if args.test:
        # Testing mode
        logger.info("=" * 60)
        logger.info("TESTING MODE")
        logger.info("=" * 60)

        env = create_waveshare_env(conf, use_centerline_reward=False)

        # Try to load best model first, then fall back to latest
        best_model_path = os.path.join(args.model_path, "best_model")
        if os.path.exists(best_model_path + ".zip"):
            model_to_load = best_model_path
        else:
            model_to_load = args.model_path

        test_model(env, model_to_load, num_episodes=10, logger=logger)

    else:
        # Training mode
        logger.info("=" * 60)
        logger.info("TRAINING MODE")
        logger.info("=" * 60)

        # Create environment with centerline reward
        env = create_waveshare_env(
            conf,
            use_centerline_reward=not args.no_centerline_reward
        )

        # Get optimized PPO parameters
        ppo_params = get_optimized_ppo_params(
            use_vae=args.use_vae,
            encoder_path=args.encoder_path,
            latent_dim=args.latent_dim,
            freeze_encoder=not args.unfreeze_encoder
        )

        logger.info("PPO Hyperparameters:")
        for key, value in ppo_params.items():
            if key != "policy_kwargs":
                logger.info(f"  {key}: {value}")

        # Choose policy type
        if args.use_vae:
            # Use MlpPolicy with custom VAE feature extractor
            policy_class = "MlpPolicy"
            logger.info("Using MlpPolicy with VAE feature extractor")
        else:
            # Use standard CnnPolicy
            policy_class = "CnnPolicy"
            logger.info("Using CnnPolicy")

        # Create PPO model
        model = PPO(
            policy_class,
            env,
            tensorboard_log=os.path.join(log_dir, "tensorboard"),
            **ppo_params
        )

        # Log model architecture info
        n_params = sum(p.numel() for p in model.policy.parameters())
        logger.info(f"Total policy parameters: {n_params:,}")

        # Setup callbacks
        logging_callback = DetailedLoggingCallback(
            log_freq=500,
            save_freq=10000,
            save_path=model_dir,
            verbose=1
        )

        # Train the model
        logger.info("Starting training...")
        model.learn(
            total_timesteps=args.timesteps,
            callback=logging_callback,
            progress_bar=True
        )

        # Save final model
        final_model_path = os.path.join(model_dir, "final_model")
        model.save(final_model_path)
        logger.info(f"Final model saved to: {final_model_path}")

        # Quick evaluation after training
        logger.info("Running post-training evaluation...")
        obs, info = env.reset()
        eval_rewards = []
        current_reward = 0

        for i in range(2000):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            current_reward += reward

            try:
                env.render()
            except Exception as e:
                pass

            if done:
                eval_rewards.append(current_reward)
                current_reward = 0
                obs, info = env.reset()

        if eval_rewards:
            logger.info(f"Post-training evaluation:")
            logger.info(f"  Episodes: {len(eval_rewards)}")
            logger.info(f"  Mean reward: {np.mean(eval_rewards):.2f}")

        logger.info("Training complete!")

    env.close()
    logger.info("Environment closed.")
