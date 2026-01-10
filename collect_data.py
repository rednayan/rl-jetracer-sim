"""
Data Collection Script for DonkeySim
=====================================
Collects images from the simulator by driving with random/manual actions.
Saves images for training the VAE autoencoder.

Usage:
    python collect_data.py --sim /path/to/simulator --num_steps 10000 --mode manual
    python collect_data.py --sim /path/to/simulator --num_steps 10000 --mode smooth_random

Manual Controls:
    W / Up Arrow    - Accelerate
    S / Down Arrow  - Brake/Reverse
    A / Left Arrow  - Steer Left
    D / Right Arrow - Steer Right
    SPACE           - Emergency Stop
    R               - Reset car position
    Q / ESC         - Quit collection
"""

import argparse
import uuid
import os
import time
from datetime import datetime
import numpy as np
from PIL import Image
import gym
import gym_donkeycar
import json
import logging
from tqdm import tqdm
import threading


# Try to import keyboard libraries
try:
    from pynput import keyboard
    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


def setup_logging(log_dir):
    """Configure logging."""
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'collection.log')),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


class DataCollector:
    """Collects image data from DonkeySim."""
    
    def __init__(self, save_dir, image_size=(120, 160)):
        self.save_dir = save_dir
        self.image_size = image_size
        self.images_dir = os.path.join(save_dir, 'images')
        self.metadata_file = os.path.join(save_dir, 'metadata.json')
        
        os.makedirs(self.images_dir, exist_ok=True)
        
        self.metadata = {
            'image_size': image_size,
            'samples': [],
            'collection_date': datetime.now().isoformat(),
        }
        self.sample_count = 0
        
    def save_image(self, obs, info, action):
        """Save a single observation image with metadata."""
        # Convert observation to image
        if obs.shape[0] == 3:  # CHW format
            obs = np.transpose(obs, (1, 2, 0))
        
        # Resize if needed
        img = Image.fromarray(obs.astype(np.uint8))
        if img.size != (self.image_size[1], self.image_size[0]):
            img = img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        
        # Save image
        filename = f'img_{self.sample_count:06d}.png'
        filepath = os.path.join(self.images_dir, filename)
        img.save(filepath)
        
        # Save metadata
        sample_meta = {
            'filename': filename,
            'index': self.sample_count,
            'action': action.tolist() if isinstance(action, np.ndarray) else action,
            'cte': float(info.get('cte', 0.0)),
            'speed': float(info.get('speed', 0.0)),
            'hit': str(info.get('hit', 'none')),
        }
        self.metadata['samples'].append(sample_meta)
        self.sample_count += 1
        
        return filepath
    
    def save_metadata(self):
        """Save metadata to JSON file."""
        self.metadata['total_samples'] = self.sample_count
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)


class KeyboardController:
    """Handles keyboard input for manual driving using pynput."""
    
    def __init__(self):
        self.steering = 0.0
        self.throttle = 0.0
        self.quit_requested = False
        self.reset_requested = False
        
        # Key states
        self.keys_pressed = set()
        
        # Control parameters
        self.steering_speed = 0.1      # How fast steering changes
        self.steering_decay = 0.15     # How fast steering returns to center
        self.throttle_speed = 0.1      # How fast throttle changes
        self.throttle_decay = 0.05     # How fast throttle decreases
        self.max_steering = 1.0
        self.max_throttle = 0.8
        
        # Start listener
        self.listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release
        )
        self.listener.start()
        
    def _on_press(self, key):
        try:
            # Handle character keys
            if hasattr(key, 'char') and key.char:
                char = key.char.lower()
                self.keys_pressed.add(char)
                
                if char == 'q':
                    self.quit_requested = True
                elif char == 'r':
                    self.reset_requested = True
            
            # Handle special keys
            if key == keyboard.Key.up:
                self.keys_pressed.add('up')
            elif key == keyboard.Key.down:
                self.keys_pressed.add('down')
            elif key == keyboard.Key.left:
                self.keys_pressed.add('left')
            elif key == keyboard.Key.right:
                self.keys_pressed.add('right')
            elif key == keyboard.Key.space:
                self.keys_pressed.add('space')
            elif key == keyboard.Key.esc:
                self.quit_requested = True
                
        except AttributeError:
            pass
    
    def _on_release(self, key):
        try:
            if hasattr(key, 'char') and key.char:
                char = key.char.lower()
                self.keys_pressed.discard(char)
            
            if key == keyboard.Key.up:
                self.keys_pressed.discard('up')
            elif key == keyboard.Key.down:
                self.keys_pressed.discard('down')
            elif key == keyboard.Key.left:
                self.keys_pressed.discard('left')
            elif key == keyboard.Key.right:
                self.keys_pressed.discard('right')
            elif key == keyboard.Key.space:
                self.keys_pressed.discard('space')
                
        except AttributeError:
            pass
    
    def update(self):
        """Update control values based on pressed keys."""
        # Emergency stop
        if 'space' in self.keys_pressed:
            self.throttle = 0.0
            self.steering = 0.0
            return
        
        # Throttle control (W/Up = forward, S/Down = brake/reverse)
        if 'w' in self.keys_pressed or 'up' in self.keys_pressed:
            self.throttle = min(self.throttle + self.throttle_speed, self.max_throttle)
        elif 's' in self.keys_pressed or 'down' in self.keys_pressed:
            self.throttle = max(self.throttle - self.throttle_speed, -0.3)
        else:
            # Decay throttle when no input
            if self.throttle > 0:
                self.throttle = max(0, self.throttle - self.throttle_decay)
            elif self.throttle < 0:
                self.throttle = min(0, self.throttle + self.throttle_decay)
        
        # Steering control (A/Left = left, D/Right = right)
        if 'a' in self.keys_pressed or 'left' in self.keys_pressed:
            self.steering = max(self.steering - self.steering_speed, -self.max_steering)
        elif 'd' in self.keys_pressed or 'right' in self.keys_pressed:
            self.steering = min(self.steering + self.steering_speed, self.max_steering)
        else:
            # Decay steering back to center
            if self.steering > 0:
                self.steering = max(0, self.steering - self.steering_decay)
            elif self.steering < 0:
                self.steering = min(0, self.steering + self.steering_decay)
    
    def get_action(self):
        """Get current action as numpy array."""
        self.update()
        return np.array([self.steering, self.throttle])
    
    def check_reset(self):
        """Check if reset was requested and clear the flag."""
        if self.reset_requested:
            self.reset_requested = False
            return True
        return False
    
    def stop(self):
        """Stop the keyboard listener."""
        self.listener.stop()


class PygameController:
    """Handles keyboard input using pygame (alternative to pynput)."""
    
    def __init__(self):
        pygame.init()
        # Create a small window to capture input
        self.screen = pygame.display.set_mode((400, 200))
        pygame.display.set_caption("DonkeySim Controller - Press keys here!")
        
        self.steering = 0.0
        self.throttle = 0.0
        self.quit_requested = False
        self.reset_requested = False
        
        # Control parameters
        self.steering_speed = 0.08
        self.steering_decay = 0.12
        self.throttle_speed = 0.08
        self.throttle_decay = 0.04
        self.max_steering = 1.0
        self.max_throttle = 0.8
        
        self.font = pygame.font.Font(None, 36)
        
    def update(self):
        """Update control values based on pressed keys."""
        # Process pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit_requested = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    self.quit_requested = True
                elif event.key == pygame.K_r:
                    self.reset_requested = True
        
        # Get current key states
        keys = pygame.key.get_pressed()
        
        # Emergency stop
        if keys[pygame.K_SPACE]:
            self.throttle = 0.0
            self.steering = 0.0
            self._render()
            return
        
        # Throttle control
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            self.throttle = min(self.throttle + self.throttle_speed, self.max_throttle)
        elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
            self.throttle = max(self.throttle - self.throttle_speed, -0.3)
        else:
            if self.throttle > 0:
                self.throttle = max(0, self.throttle - self.throttle_decay)
            elif self.throttle < 0:
                self.throttle = min(0, self.throttle + self.throttle_decay)
        
        # Steering control
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            self.steering = max(self.steering - self.steering_speed, -self.max_steering)
        elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            self.steering = min(self.steering + self.steering_speed, self.max_steering)
        else:
            if self.steering > 0:
                self.steering = max(0, self.steering - self.steering_decay)
            elif self.steering < 0:
                self.steering = min(0, self.steering + self.steering_decay)
        
        self._render()
    
    def _render(self):
        """Render control status to pygame window."""
        self.screen.fill((30, 30, 30))
        
        # Draw steering bar
        bar_width = 300
        bar_height = 20
        bar_x = 50
        
        # Steering bar background
        pygame.draw.rect(self.screen, (60, 60, 60), (bar_x, 50, bar_width, bar_height))
        # Steering indicator
        steer_pos = bar_x + bar_width // 2 + int(self.steering * bar_width // 2)
        pygame.draw.rect(self.screen, (0, 255, 0), (steer_pos - 5, 45, 10, 30))
        # Center line
        pygame.draw.line(self.screen, (255, 255, 255), (bar_x + bar_width // 2, 45), 
                        (bar_x + bar_width // 2, 75), 2)
        
        # Throttle bar background
        pygame.draw.rect(self.screen, (60, 60, 60), (bar_x, 100, bar_width, bar_height))
        # Throttle indicator
        throttle_width = int(abs(self.throttle) * bar_width / self.max_throttle)
        color = (0, 200, 0) if self.throttle >= 0 else (200, 0, 0)
        if self.throttle >= 0:
            pygame.draw.rect(self.screen, color, (bar_x, 100, throttle_width, bar_height))
        else:
            pygame.draw.rect(self.screen, color, (bar_x, 100, throttle_width, bar_height))
        
        # Text labels
        steer_text = self.font.render(f"Steering: {self.steering:.2f}", True, (255, 255, 255))
        throttle_text = self.font.render(f"Throttle: {self.throttle:.2f}", True, (255, 255, 255))
        help_text = self.font.render("WASD/Arrows | R=Reset | Q=Quit", True, (150, 150, 150))
        
        self.screen.blit(steer_text, (bar_x, 20))
        self.screen.blit(throttle_text, (bar_x, 130))
        self.screen.blit(help_text, (bar_x, 165))
        
        pygame.display.flip()
    
    def get_action(self):
        """Get current action as numpy array."""
        self.update()
        return np.array([self.steering, self.throttle])
    
    def check_reset(self):
        """Check if reset was requested and clear the flag."""
        if self.reset_requested:
            self.reset_requested = False
            return True
        return False
    
    def stop(self):
        """Clean up pygame."""
        pygame.quit()


def get_controller(prefer_pygame=False):
    """Get the best available controller."""
    if prefer_pygame and PYGAME_AVAILABLE:
        print("[Controller] Using Pygame (window must be focused)")
        return PygameController()
    elif PYNPUT_AVAILABLE:
        print("[Controller] Using pynput (global keyboard capture)")
        return KeyboardController()
    elif PYGAME_AVAILABLE:
        print("[Controller] Using Pygame (window must be focused)")
        return PygameController()
    else:
        raise ImportError(
            "No keyboard library available. Install one of:\n"
            "  pip install pynput     (recommended, works globally)\n"
            "  pip install pygame     (requires window focus)"
        )


def random_action(action_space):
    """Generate a random action with some smoothness."""
    steering = np.random.uniform(-0.5, 0.5)
    throttle = np.random.uniform(0.3, 0.7)
    return np.array([steering, throttle])


def smooth_random_action(prev_action, action_space, smoothness=0.8):
    """Generate smooth random actions (less jerky)."""
    new_action = random_action(action_space)
    # Blend with previous action for smoothness
    smoothed = smoothness * prev_action + (1 - smoothness) * new_action
    return np.clip(smoothed, [-1, 0], [1, 1])


class PIDController:
    """
    A simple math-based controller that uses the simulator's CTE 
    (Cross Track Error) to drive the car automatically.
    
    This is the "cheat" method - we use ground truth data from the simulator
    to create a competent driver that collects good training data.
    """
    def __init__(self, kp=0.6, ki=0.0, kd=0.1, max_steer=1.0, 
                 wobble_amount=0.15, base_throttle=0.6):
        """
        Args:
            kp: Proportional gain (how hard to turn back toward center)
            ki: Integral gain (correct accumulated error - usually 0)
            kd: Derivative gain (dampening to prevent oscillation)
            max_steer: Maximum steering angle
            wobble_amount: Standard deviation of random noise (for VAE diversity)
            base_throttle: Default throttle on straights
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_steer = max_steer
        self.wobble_amount = wobble_amount
        self.base_throttle = base_throttle
        
        self.prev_error = 0.0
        self.integral = 0.0
        
    def reset(self):
        """Reset controller state."""
        self.prev_error = 0.0
        self.integral = 0.0

    def get_action(self, cte, current_speed=0.0):
        """
        Calculate steering and throttle based on CTE.
        
        Args:
            cte: Cross Track Error (positive = right of center, negative = left)
            current_speed: Current car speed
            
        Returns:
            numpy array [steering, throttle]
        """
        # 1. PID Steering Calculation
        # If CTE is positive, we are right of center -> steer left (negative)
        # If CTE is negative, we are left of center -> steer right (positive)
        
        error = cte
        self.integral += error
        derivative = error - self.prev_error
        
        # The PID Formula: Steer = - (P * error + I * integral + D * derivative)
        steer = - (self.kp * error + self.ki * self.integral + self.kd * derivative)
        self.prev_error = error
        
        # 2. Add "Wobble" (CRITICAL FOR VAE TRAINING!)
        # We add random noise so the car doesn't drive perfectly straight.
        # This ensures we collect data showing recovery from slight errors.
        # Without this, the VAE would never see edge cases!
        noise = np.random.normal(0, self.wobble_amount)
        steer += noise

        # Clip steering to valid range
        steer = np.clip(steer, -self.max_steer, self.max_steer)

        # 3. Dynamic Throttle
        # Slow down if steering is sharp or CTE is high (safer driving)
        if abs(steer) > 0.5 or abs(cte) > 1.5:
            throttle = 0.3  # Slow for corners/corrections
        elif abs(steer) > 0.3 or abs(cte) > 0.8:
            throttle = 0.45  # Medium speed
        else:
            throttle = self.base_throttle  # Fast on straights
            
        return np.array([steer, throttle])


class AggressivePIDController(PIDController):
    """
    A more aggressive PID controller that intentionally drives 
    closer to track edges for more diverse training data.
    """
    def __init__(self):
        super().__init__(
            kp=0.4,           # Lower P = slower correction = more edge data
            kd=0.15,          # Higher D = smoother
            wobble_amount=0.25,  # More wobble!
            base_throttle=0.5
        )
        self.edge_bias = 0.0
        self.bias_timer = 0
        
    def get_action(self, cte, current_speed=0.0):
        # Occasionally add a bias to drive toward one edge
        self.bias_timer += 1
        if self.bias_timer > 50:  # Every ~50 steps
            if np.random.random() < 0.3:  # 30% chance to change bias
                self.edge_bias = np.random.uniform(-0.5, 0.5)
            self.bias_timer = 0
        
        # Get base PID action
        action = super().get_action(cte + self.edge_bias, current_speed)
        
        return action


def collect_data(env, collector, num_steps, mode='auto_pid', logger=None, prefer_pygame=False):
    """
    Collect data from the environment.
    
    Args:
        env: Gym environment
        collector: DataCollector instance
        num_steps: Total steps to collect
        mode: 'random', 'smooth_random', 'forward', 'manual', 'auto_pid', or 'auto_pid_aggressive'
        logger: Logger instance
        prefer_pygame: If True, use pygame for manual control
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Initialize controller based on mode
    controller = None
    pid = None
    
    if mode == 'manual':
        controller = get_controller(prefer_pygame=prefer_pygame)
        logger.info("")
        logger.info("=" * 60)
        logger.info("MANUAL CONTROL MODE")
        logger.info("=" * 60)
        logger.info("Controls:")
        logger.info("  W / Up Arrow    - Accelerate")
        logger.info("  S / Down Arrow  - Brake/Reverse")
        logger.info("  A / Left Arrow  - Steer Left")
        logger.info("  D / Right Arrow - Steer Right")
        logger.info("  SPACE           - Emergency Stop")
        logger.info("  R               - Reset car position")
        logger.info("  Q / ESC         - Quit collection")
        logger.info("=" * 60)
        logger.info("")
    elif mode == 'auto_pid':
        pid = PIDController(kp=0.6, kd=0.1, wobble_amount=0.15, base_throttle=0.6)
        logger.info("")
        logger.info("=" * 60)
        logger.info("AUTO PID MODE (with wobble)")
        logger.info("=" * 60)
        logger.info("Using CTE-based PID controller with random wobble")
        logger.info("The car will drive itself while collecting diverse data")
        logger.info("Press Ctrl+C to stop collection")
        logger.info("=" * 60)
        logger.info("")
    elif mode == 'auto_pid_aggressive':
        pid = AggressivePIDController()
        logger.info("")
        logger.info("=" * 60)
        logger.info("AGGRESSIVE PID MODE")
        logger.info("=" * 60)
        logger.info("Using aggressive PID with more wobble and edge driving")
        logger.info("This collects more diverse edge-case data")
        logger.info("Press Ctrl+C to stop collection")
        logger.info("=" * 60)
        logger.info("")
    
    obs = env.reset()
    prev_action = np.array([0.0, 0.5])  # Start with forward motion
    info = {}  # Initialize info for first step
    
    episode_count = 0
    episode_steps = 0
    lap_count = 0
    
    logger.info(f"Starting data collection: {num_steps} steps, mode={mode}")
    
    # Use different progress display for manual/auto modes
    if mode in ['manual', 'auto_pid', 'auto_pid_aggressive']:
        print(f"\nCollecting... (0/{num_steps} samples)")
    else:
        pbar = tqdm(total=num_steps, desc="Collecting")
    
    step = 0
    while step < num_steps:
        # Check for quit in manual mode
        if controller and controller.quit_requested:
            logger.info("Quit requested by user")
            break
        
        # Check for reset in manual mode
        if controller and controller.check_reset():
            logger.info("Reset requested by user")
            obs = env.reset()
            info = {}
            episode_steps = 0
            if pid:
                pid.reset()
            continue
        
        # Generate action based on mode
        if mode == 'manual':
            action = controller.get_action()
        elif mode in ['auto_pid', 'auto_pid_aggressive']:
            # Use PID controller with CTE from simulator
            current_cte = info.get('cte', 0.0)
            print("[INFO]current cte: ",current_cte)
            current_speed = info.get('speed', 0.0)
            action = pid.get_action(current_cte, current_speed)
        elif mode == 'random':
            action = random_action(env.action_space)
        elif mode == 'smooth_random':
            action = smooth_random_action(prev_action, env.action_space)
        elif mode == 'forward':
            # Mostly forward with slight random steering
            action = np.array([np.random.uniform(-0.2, 0.2), 0.5])
        else:
            action = random_action(env.action_space)
        
        # Step environment
        obs, reward, done, info = env.step(action)
        episode_steps += 1
        step += 1
        
        # Track laps
        current_lap = info.get('lap_count', 0)
        if current_lap > lap_count:
            lap_count = current_lap
            logger.info(f"Completed lap {lap_count}!")
        
        # Save data
        collector.save_image(obs, info, action)
        
        prev_action = action
        
        # Update progress
        if mode in ['manual', 'auto_pid', 'auto_pid_aggressive']:
            if step % 100 == 0:
                cte = info.get('cte', 0.0)
                speed = info.get('speed', 0.0)
                print(f"\rSamples: {step}/{num_steps} | Episode: {episode_count+1} | "
                      f"Steps: {episode_steps} | CTE: {cte:.2f} | Speed: {speed:.1f} | "
                      f"Laps: {lap_count}    ", end="", flush=True)
        else:
            pbar.update(1)
        
        if done:
            episode_count += 1
            logger.info(f"Episode {episode_count} finished after {episode_steps} steps. "
                       f"Total samples: {collector.sample_count}")
            obs = env.reset()
            info = {}
            episode_steps = 0
            prev_action = np.array([0.0, 0.5])
            if pid:
                pid.reset()
    
    # Cleanup
    if mode in ['manual', 'auto_pid', 'auto_pid_aggressive']:
        print()  # New line after progress
        if controller:
            controller.stop()
    else:
        pbar.close()
    
    logger.info(f"Collection complete! Episodes: {episode_count}, Samples: {collector.sample_count}, Laps: {lap_count}")


def main():
    parser = argparse.ArgumentParser(description="Collect training data from DonkeySim")
    parser.add_argument("--sim", type=str, required=True, help="Path to simulator")
    parser.add_argument("--port", type=int, default=9091, help="Simulator port")
    parser.add_argument("--num_steps", type=int, default=10000, help="Number of steps to collect")
    parser.add_argument("--save_dir", type=str, default="./vae_data", help="Directory to save data")
    parser.add_argument("--mode", type=str, default="auto_pid", 
                       choices=['random', 'smooth_random', 'forward', 'manual', 'auto_pid', 'auto_pid_aggressive'],
                       help="Action generation mode (default: auto_pid)")
    parser.add_argument("--image_size", type=int, nargs=2, default=[120, 160],
                       help="Image size (height width)")
    parser.add_argument("--env_name", type=str, default="donkey-waveshare-v0",
                       help="Environment name")
    parser.add_argument("--use_pygame", action="store_true",
                       help="Use pygame for manual control (shows control window)")
    
    args = parser.parse_args()
    
    # Check for keyboard library if manual mode
    if args.mode == 'manual':
        if not PYNPUT_AVAILABLE and not PYGAME_AVAILABLE:
            print("ERROR: Manual mode requires a keyboard library.")
            print("Install one of:")
            print("  pip install pynput     (recommended)")
            print("  pip install pygame")
            exit(1)
    
    # Setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, f"collection_{timestamp}")
    log_dir = os.path.join(save_dir, "logs")
    
    logger = setup_logging(log_dir)
    
    logger.info("=" * 60)
    logger.info("DonkeySim Data Collection")
    logger.info("=" * 60)
    logger.info(f"Simulator: {args.sim}")
    logger.info(f"Environment: {args.env_name}")
    logger.info(f"Steps to collect: {args.num_steps}")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Image size: {args.image_size}")
    logger.info(f"Save directory: {save_dir}")
    
    if args.mode == 'manual':
        logger.info(f"Controller: {'pygame' if args.use_pygame else 'pynput (global)'}")
    elif args.mode == 'auto_pid':
        logger.info("PID Controller: Standard (with wobble for diversity)")
    elif args.mode == 'auto_pid_aggressive':
        logger.info("PID Controller: Aggressive (more edge driving)")
    
    # Environment config
    conf = {
        "exe_path": args.sim,
        "host": "127.0.0.1",
        "port": args.port,
        "body_style": "donkey",
        "body_rgb": (128, 128, 128),
        "car_name": "data_collector",
        "font_size": 100,
        "racer_name": "DataCollector",
        "country": "USA",
        "bio": "Collecting VAE training data",
        "guid": str(uuid.uuid4()),
        "max_cte": 8.0,  # More lenient for data collection
    }
    
    # Create environment
    logger.info("Creating environment...")
    env = gym.make(args.env_name, conf=conf)
    
    # Create collector
    collector = DataCollector(
        save_dir=save_dir,
        image_size=tuple(args.image_size)
    )
    
    try:
        # Collect data
        collect_data(
            env=env,
            collector=collector,
            num_steps=args.num_steps,
            mode=args.mode,
            logger=logger,
            prefer_pygame=args.use_pygame
        )
        
        # Save metadata
        collector.save_metadata()
        logger.info(f"Metadata saved to {collector.metadata_file}")
        
    except KeyboardInterrupt:
        logger.info("Collection interrupted by user")
        collector.save_metadata()
        
    finally:
        env.close()
        logger.info("Environment closed")
    
    logger.info("=" * 60)
    logger.info(f"Data collection complete!")
    logger.info(f"Total images: {collector.sample_count}")
    logger.info(f"Saved to: {save_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
