import gym
import gym_donkeycar
import torch
import pufferlib
import pufferlib.vector
import pufferlib.emulation
import pufferlib.pytorch
from pufferlib import pufferl

# Custom policy for DonkeyCar (CNN for images, continuous actions)
class DonkeyPolicy(torch.nn.Module):
    def __init__(self, env):
        super().__init__()
        # CNN for image observations (120, 160, 3)
        self.encoder = torch.nn.Sequential(
            pufferlib.pytorch.layer_init(torch.nn.Conv2d(3, 32, 8, stride=4)),
            torch.nn.ReLU(),
            pufferlib.pytorch.layer_init(torch.nn.Conv2d(32, 64, 4, stride=2)),
            torch.nn.ReLU(),
            pufferlib.pytorch.layer_init(torch.nn.Conv2d(64, 64, 3, stride=1)),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
        )
        # Calculate CNN output size
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 120, 160)
            cnn_out = self.encoder(dummy).shape[1]

        self.fc = pufferlib.pytorch.layer_init(torch.nn.Linear(cnn_out, 512))

        # Continuous action: mean and log_std for 2 actions (steering, throttle)
        self.action_mean = torch.nn.Linear(512, 2)
        self.action_logstd = torch.nn.Parameter(torch.zeros(2))
        self.value_head = torch.nn.Linear(512, 1)

        # Action space bounds
        self.action_low = torch.tensor([-0.5, 0.0])
        self.action_high = torch.tensor([0.5, 1.0])

    def forward(self, obs, state=None):
        # Convert (B, H, W, C) -> (B, C, H, W) and normalize
        obs = obs.permute(0, 3, 1, 2).float() / 255.0
        hidden = torch.relu(self.fc(self.encoder(obs)))

        # Get action mean and clamp to valid range
        action_mean = self.action_mean(hidden)
        action_mean = torch.tanh(action_mean)  # [-1, 1]

        # Scale to action space: steering [-0.5, 0.5], throttle [0, 1]
        low = self.action_low.to(obs.device)
        high = self.action_high.to(obs.device)
        action_mean = low + (action_mean + 1) * 0.5 * (high - low)

        value = self.value_head(hidden)
        return action_mean, value

    def forward_eval(self, obs, state=None):
        return self.forward(obs, state)


# Environment creator function
def make_env(buf=None, seed=None):
    env = gym.make("donkey-waveshare-v0")
    gymnasium_env = pufferlib.GymToGymnasium(env)
    return pufferlib.emulation.GymnasiumPufferEnv(env=gymnasium_env, buf=buf)

# Create vectorized environment
vecenv = pufferlib.vector.make(
    make_env,
    num_envs=1,
    backend=pufferlib.vector.Serial
)

# Create policy
device = "cuda" if torch.cuda.is_available() else "cpu"
policy = DonkeyPolicy(vecenv.driver_env).to(device)

# Load default config and train
args = pufferl.load_config('default')
args['train']['env'] = 'donkey-waveshare-v0'
args['train']['total_timesteps'] = 10000
args['train']['device'] = device
args['train']['batch_size'] = 120
args['train']['minibatch_size'] = 32
args['train']['bptt_horizon'] = 16

trainer = pufferl.PuffeRL(args['train'], vecenv, policy)

while trainer.epoch < trainer.total_epochs:
    trainer.evaluate()
    trainer.train()

trainer.print_dashboard()
trainer.close()
torch.save(policy.state_dict(), "ppo_donkey.pt")
print("Done!")
