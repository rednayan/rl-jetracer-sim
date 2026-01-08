import gym
import gym_donkeycar
from stable_baselines3 import PPO

env = gym.make("donkey-waveshare-v0")
model = PPO("CnnPolicy", env, n_steps=120, verbose=1)
obs = env.reset()

model.learn(10000)

# for _ in range(1000):
#     action, _ = model.predict(obs, deterministic=True)
#     obs, reward, done, infos = env.step(action)
#     if done:
#         obs = env.reset()

env.reset()
