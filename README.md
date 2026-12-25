
# Flappy Bird with Deep Q-Learning

A Deep Q-Network (DQN) agent that learns to play Flappy Bird, built with PyTorch and [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium).

## Features

- DQN with one hidden layer of 256 units
- Experience replay buffer
- Separate target network
- Epsilon-greedy exploration with decay
- Hyperparameters set in a YAML file
- Saves the model with the best episode reward
- Manual play mode

## Project Structure

```
.
├── agent.py              # Training and testing
├── dqn.py                # Q-network
├── experience_replay.py  # Replay memory
├── parameters.yaml       # Hyperparameters
├── flappybirdgame.py     # Play the game yourself
└── runs/                 # Logs and saved models (created automatically)
```

## Installation

```bash
python -m venv myenv
myenv\Scripts\activate        # Windows
# source myenv/bin/activate   # Linux / macOS

pip install torch gymnasium flappy-bird-gymnasium pyyaml pygame
```

For GPU training, install the CUDA build of PyTorch using the command from [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

Train the agent (press `Ctrl+C` to stop):

```bash
python agent.py flappybirdv0 --train
```

Watch the trained agent play:

```bash
python agent.py flappybirdv0
```

Play the game yourself (press `Space` to flap):

```bash
python flappybirdgame.py
```

## How It Works

1. The agent observes the game through 180 LIDAR readings.
2. It chooses to do nothing or flap, either at random (explore) or using the network (exploit).
3. Each transition is stored in replay memory.
4. A random mini-batch is used to update the policy network toward:

   `target = reward + gamma * max Q_target(next_state)`

   For terminal states, the target is just the reward.
5. The target network is periodically synced with the policy network.

## Hyperparameters

| Parameter              | Value  | Meaning                                  |
| ---------------------- | ------ | ---------------------------------------- |
| `epsilon_init`       | 1      | Starting exploration rate                |
| `epsilon_min`        | 0.05   | Minimum exploration rate                 |
| `epsilon_decay`      | 0.9995 | Multiplier applied after each episode    |
| `replay_memory_size` | 100000 | Maximum stored transitions               |
| `mini_batch_size`    | 32     | Transitions per update                   |
| `network_sync_rate`  | 1000   | Steps between target network syncs       |
| `alpha`              | 0.001  | Learning rate                            |
| `gamma`              | 0.9    | Discount factor                          |
| `reward_threshold`   | 1000   | Episode ends once this reward is reached |

`env_id` is listed in `parameters.yaml`, but `agent.py` currently hardcodes `FlappyBird-v0`.

## Output

- `runs/flappybirdv0.pt`: weights from the best episode
- `runs/flappybirdv0.log`: history of new best rewards

Starting a new training run overwrites the saved model, so back it up first if you want to keep it.

## Possible Improvements

- Resume training from a saved model
- Double DQN
- Plot rewards over episodes
- Try `use_lidar=False` for a smaller, 12-feature input (requires training a new model)
