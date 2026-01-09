import argparse
import uuid
import os
import time
from datetime import datetime
import numpy as np
import gym
import gym_donkeycar
import gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.logger import configure
from shimmy.openai_gym_compatibility import GymV21CompatibilityV0
import logging


# Set up logging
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


def get_optimized_ppo_params():
    """
    Return optimized PPO hyperparameters for Waveshare environment.
    These are tuned for the visual input and driving task characteristics.
    """
    return {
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

        # Policy network architecture
        "policy_kwargs": {
            "net_arch": [dict(pi=[256, 256], vf=[256, 256])],
            "activation_fn": __import__('torch').nn.ReLU,
        },

        "verbose": 1,
    }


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

    args = parser.parse_args()

    # Validation
    if args.sim == "sim_path" and args.multi:
        print("ERROR: You must supply the sim path with --sim when running multiple environments")
        exit(1)

    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(args.log_dir, f"run_{timestamp}")
    model_dir = os.path.join(args.model_path, f"run_{timestamp}")

    # Setup logging
    logger = setup_logging(log_dir)

    # Environment configuration optimized for Waveshare
    conf = {
        "exe_path": args.sim,
        "host": "127.0.0.1",
        "port": args.port,
        "body_style": "donkey",
        "body_rgb": (128, 128, 128),
        "car_name": "waveshare_ppo",
        "font_size": 100,
        "racer_name": "PPO_Optimized",
        "country": "USA",
        "bio": "Optimized PPO for Waveshare with centerline tracking",
        "guid": str(uuid.uuid4()),
        "max_cte": 4.0,  # Stricter CTE limit for Waveshare
        "throttle_min": 0.2,  # Minimum throttle
        "throttle_max": 0.8,  # Maximum throttle for safety
    }

    logger.info("Configuration:")
    logger.info(f"  Environment: {args.env_name}")
    logger.info(f"  Simulator: {args.sim}")
    logger.info(f"  Port: {args.port}")
    logger.info(f"  Timesteps: {args.timesteps}")
    logger.info(f"  Centerline Reward: {not args.no_centerline_reward}")
    logger.info(f"  Log Directory: {log_dir}")
    logger.info(f"  Model Directory: {model_dir}")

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
        ppo_params = get_optimized_ppo_params()

        logger.info("PPO Hyperparameters:")
        for key, value in ppo_params.items():
            if key != "policy_kwargs":
                logger.info(f"  {key}: {value}")

        # Create PPO model with CnnPolicy for image input
        model = PPO(
            "CnnPolicy",
            env,
            tensorboard_log=os.path.join(log_dir, "tensorboard"),
            **ppo_params
        )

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
