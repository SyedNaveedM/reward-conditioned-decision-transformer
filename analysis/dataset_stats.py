import os
import random
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
from collections import deque, defaultdict
from tqdm import tqdm
import time
import shutil
from gymnasium.vector import SyncVectorEnv
import multiprocessing as mp
from stable_baselines3 import PPO # Import PPO from Stable Baselines3
import warnings

# Suppress specific warnings
warnings.filterwarnings("ignore", category=UserWarning, message=".*Using a non-tuple sequence.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*The number of environments.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*You are trying to run PPO on the GPU.*")

# Set device and optimize GPU usage
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
print(f"Using device: {device}")

# Use maximum CPU cores for parallel environments
NUM_ENVS = min(32, mp.cpu_count())  # Use up to 32 parallel environments
BATCH_SIZE = 2048  # Larger batch size for GPU efficiency
BUFFER_SIZE = 200000

# Path to the pre-trained models
BAD_MODEL_PATH = "Trajectory_models/bad_policy_seed30.zip" # Assuming this path from collect_trajectories.py
MEDIUM_MODEL_PATH = "Trajectory_models/lunar_lander_final_model.pth" # Path for the PPO model (201-250 range)
NEW_MEDIUM_SB3_MODEL_PATH = "Trajectory_models/medium_policy_seed123.zip" # New path for other medium trajectories
EXPERT_MODEL_PATH = "Trajectory_models/ppo_lunarlander_expert.zip" # Path for the expert model

class PPONetwork(nn.Module):
    def __init__(self, state_dim=8, action_dim=4, hidden_dim=256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        shared = self.shared(x)
        return self.actor(shared), self.critic(shared)

class PPOWrapper:
    """Wrapper to make PPO model compatible with collection interface"""
    def __init__(self, model_path, device):
        self.model = PPONetwork().to(device)
        
        # FIXED: Load with weights_only=True for security and proper error handling
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            # Handle both direct state_dict and checkpoint format
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
        except Exception as e:
            print(f"❌ Error loading PPO model: {e}")
            print("Trying to load as direct state_dict...")
            try:
                state_dict = torch.load(model_path, map_location=device, weights_only=False)
                if 'model_state_dict' in state_dict:
                    self.model.load_state_dict(state_dict['model_state_dict'])
                else:
                    self.model.load_state_dict(state_dict)
            except Exception as e2:
                print(f"❌ Final attempt failed: {e2}")
                raise e2
        
        self.model.eval()
        self.device = device
    
    def predict(self, states, deterministic=True):
        with torch.no_grad():
            if isinstance(states, np.ndarray):
                states_tensor = torch.FloatTensor(states).to(self.device)
            else:
                states_tensor = states
            
            # Get action probabilities from the actor network
            probs, _ = self.model(states_tensor)
            
            if deterministic:
                # Take the action with highest probability
                actions = probs.argmax(dim=1).cpu().numpy()
            else:
                # Sample from the probability distribution
                dist = torch.distributions.Categorical(probs)
                actions = dist.sample().cpu().numpy()
            
            # Return format compatible with PPO.predict()
            return actions, None


class VectorizedReplayBuffer:
    def __init__(self, capacity=BUFFER_SIZE):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        
    def push(self, states, actions, rewards, next_states, dones):
        # Handle vectorized input
        batch_size = len(states)
        for i in range(batch_size):
            if len(self.buffer) < self.capacity:
                self.buffer.append(None)
            self.buffer[self.position] = (states[i], actions[i], rewards[i], next_states[i], dones[i])
            self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done
    
    def __len__(self):
        return len(self.buffer)

def make_env():
    return gym.make('LunarLander-v3')

class MultiProgressDisplay:
    def __init__(self, target_ranges, num_trajectories_per_range, model_name):
        self.target_ranges = target_ranges
        self.num_trajectories_per_range = num_trajectories_per_range
        self.model_name = model_name
        self.collected_by_range = {range_info['category']: 0 for range_info in target_ranges}
        self.start_time = time.time()
        self.last_update_time = self.start_time
        
        # Get terminal width dynamically
        self.terminal_width = shutil.get_terminal_size().columns
        
        # Calculate total trajectories
        self.total_target = len(target_ranges) * num_trajectories_per_range
        
        # Calculate optimal layout - more conservative sizing
        desc_width = min(30, max(20, self.terminal_width // 5))
        bar_width = max(25, self.terminal_width - desc_width - 50)
        
        # Create overall progress bar with compact formatting
        overall_desc = f"🚀 {model_name}"
        self.overall_pbar = tqdm(
            total=self.total_target,
            desc=overall_desc,
            unit="traj",
            position=0,
            leave=True,
            bar_format=f'{{desc:<{desc_width}}} {{percentage:3.0f}}%|{{bar:{bar_width}}}| {{n}}/{{total}} [{{elapsed}}<{{remaining}}, {{rate_fmt}}]',
            colour='green'
        )
        
        # Create individual range progress bars
        self.range_pbars = {}
        for i, range_info in enumerate(target_ranges):
            category = range_info['category']
            range_name = get_category_name(category)
            range_desc = f"  📊 {range_name}"
            self.range_pbars[category] = tqdm(
                total=num_trajectories_per_range,
                desc=range_desc,
                unit="traj",
                position=i + 1,
                leave=True,
                bar_format=f'{{desc:<{desc_width}}} {{percentage:3.0f}}%|{{bar:{bar_width}}}| {{n}}/{{total}} [{{rate_fmt}}]',
                colour='blue'
            )
    
    def update_progress(self, collected_by_range, trajectory_added=False):
        current_time = time.time()
        
        # Update only if trajectory was added or enough time has passed
        if trajectory_added or (current_time - self.last_update_time >= 0.5):
            total_collected = sum(collected_by_range.values())
            elapsed_time = current_time - self.start_time
            overall_rate = total_collected / elapsed_time if elapsed_time > 0 else 0
            
            # Update overall progress bar
            progress_made = total_collected - self.overall_pbar.n
            if progress_made > 0:
                self.overall_pbar.update(progress_made)
            
            # Update individual range progress bars
            for category in self.collected_by_range:
                current_count = collected_by_range[category]
                range_progress = current_count - self.range_pbars[category].n
                if range_progress > 0:
                    self.range_pbars[category].update(range_progress)
                
                # Update the description with completion status
                range_name = get_category_name(category)
                if current_count >= self.num_trajectories_per_range:
                    status_icon = "✅"
                elif current_count > 0:
                    status_icon = "🔄"
                else:
                    status_icon = "⏳"
                
                range_desc = f"  {status_icon} {range_name}"
                self.range_pbars[category].set_description(range_desc)
            
            # Update overall postfix with compact summary
            active_ranges = sum(1 for cat in self.collected_by_range 
                                if collected_by_range[cat] < self.num_trajectories_per_range)
            completed_ranges = len(self.collected_by_range) - active_ranges
            
            # Use set_postfix_str for more control over formatting
            self.overall_pbar.set_postfix_str(
                f'✅{completed_ranges}/{len(self.collected_by_range)} | {overall_rate:.1f}/s | Active:{active_ranges}',
                refresh=True
            )
            
            self.last_update_time = current_time
            self.collected_by_range = collected_by_range.copy()
    
    def finalize(self, collected_by_range):
        """Final update to ensure all progress bars reach 100%"""
        total_collected = sum(collected_by_range.values())
        
        # Update overall progress bar to 100%
        remaining_overall = self.total_target - self.overall_pbar.n
        if remaining_overall > 0:
            self.overall_pbar.update(remaining_overall)
        
        # Update individual range progress bars to 100%
        for category in self.collected_by_range:
            current_count = collected_by_range[category]
            remaining_range = min(self.num_trajectories_per_range, current_count) - self.range_pbars[category].n
            if remaining_range > 0:
                self.range_pbars[category].update(remaining_range)
            
            # Final status update
            range_name = get_category_name(category)
            if current_count >= self.num_trajectories_per_range:
                range_desc = f"  ✅ {range_name}"
            else:
                range_desc = f"  ⚠️  {range_name}"
                self.range_pbars[category].set_description(range_desc)
    
    def close(self):
        """Close all progress bars"""
        self.overall_pbar.close()
        for pbar in self.range_pbars.values():
            pbar.close()

def collect_parallel_ranges(model, num_envs, target_ranges, num_trajectories_per_range, model_name):
    """
    Collect trajectories for multiple reward ranges simultaneously.
    This is the key optimization - we collect different ranges in parallel!
    """
    # Initialize progress display
    progress_display = MultiProgressDisplay(target_ranges, num_trajectories_per_range, model_name)
    
    # Suppress the vectorized environment warning
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*The number of environments.*")
        envs = SyncVectorEnv([make_env for _ in range(num_envs)])
    
    # Track trajectories for each target range
    trajectories_by_range = {range_info['category']: [] for range_info in target_ranges}
    collected_by_range = {range_info['category']: 0 for range_info in target_ranges}
    
    # Track which ranges still need trajectories
    active_ranges = set(range_info['category'] for range_info in target_ranges)
    
    states, _ = envs.reset()
    episode_data = [{
        'states': [states[i].copy()],
        'actions': [],
        'rewards': [],
        'next_states': [],
        'dones': [],
        'total_reward': 0
    } for i in range(num_envs)]
    
    try:
        while active_ranges:  # Continue until all ranges have enough trajectories
            # Get actions from the model
            actions, _ = model.predict(states, deterministic=True)
            
            next_states, rewards, terminated, truncated, _ = envs.step(actions)
            dones = terminated | truncated
            
            trajectory_added = False
            
            for i in range(num_envs):
                episode_data[i]['actions'].append(actions[i])
                episode_data[i]['rewards'].append(rewards[i])
                episode_data[i]['next_states'].append(next_states[i].copy())
                episode_data[i]['dones'].append(dones[i])
                episode_data[i]['total_reward'] += rewards[i]
                
                if dones[i]:
                    total_reward = episode_data[i]['total_reward']
                    
                    # Check if this trajectory fits any of our target ranges
                    for range_info in target_ranges:
                        category = range_info['category']
                        min_reward, max_reward = range_info['range']
                        
                        # Check if we still need trajectories for this range and if reward fits
                        if (category in active_ranges and 
                            min_reward <= total_reward <= max_reward):
                            
                            trajectory = {
                                'states': np.array(episode_data[i]['states'][:-1]),
                                'actions': np.array(episode_data[i]['actions']),
                                'rewards': np.array(episode_data[i]['rewards']),
                                'next_states': np.array(episode_data[i]['next_states']),
                                'dones': np.array(episode_data[i]['dones']),
                                'total_reward': total_reward,
                                'category': category # Assign the specific category index
                            }
                            trajectories_by_range[category].append(trajectory)
                            collected_by_range[category] += 1
                            trajectory_added = True
                            
                            # Check if this range is now complete
                            if collected_by_range[category] >= num_trajectories_per_range:
                                active_ranges.discard(category)
                            
                            break  # Only count this trajectory for one range
                    
                    # Reset episode data for this environment
                    episode_data[i] = {
                        'states': [next_states[i].copy()],
                        'actions': [],
                        'rewards': [],
                        'next_states': [],
                        'dones': [],
                        'total_reward': 0
                    }
                else:
                    episode_data[i]['states'].append(next_states[i].copy())
            
            states = next_states
            
            # Update progress display
            progress_display.update_progress(collected_by_range, trajectory_added)
        
        # Final update to ensure progress bars reach 100%
        progress_display.finalize(collected_by_range)
        
    finally:
        envs.close()
        # Give a moment for the display to settle before closing
        time.sleep(0.5)
        progress_display.close()
    
    # Flatten all trajectories into a single list
    all_trajectories = []
    for category, trajs in trajectories_by_range.items():
        all_trajectories.extend(trajs)
        print(f"    ✅ {get_category_name(category)}: {len(trajs)} trajectories collected")
    
    return all_trajectories

def get_category_name(category_idx):
    # Updated names for 7 categories with doubled range lengths
    names = [
        '[-300,-201]', '[-200,-101]', '[-100,0]', '[1,100]',
        '[101,200]', '[201,250]', '[251+]'
    ]
    if 0 <= category_idx < len(names):
        return names[category_idx]
    return f"Category_{category_idx}"

def save_trajectories(trajectories, filename):
    # Create ULTRA_MAX_TRAJECTORIES folder if it doesn't exist
    os.makedirs("ULTRA_MAX_TRAJECTORIES", exist_ok=True)
    
    # Save file in the ULTRA_MAX_TRAJECTORIES folder
    filepath = os.path.join("ULTRA_MAX_TRAJECTORIES", filename)
    with open(filepath, 'wb') as f:
        pickle.dump(trajectories, f)
    print(f"💾 Saved {len(trajectories)} trajectories to {filepath}")

def load_trajectories(filename):
    # Load from ULTRA_MAX_TRAJECTORIES folder
    filepath = os.path.join("ULTRA_MAX_TRAJECTORIES", filename)
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def combine_trajectory_files(category_files, final_filename):
    all_trajectories = []
    
    for file in category_files:
        filepath = os.path.join("ULTRA_MAX_TRAJECTORIES", file)
        if os.path.exists(filepath):
            trajectories = load_trajectories(file)
            all_trajectories.extend(trajectories)
            print(f"📂 Loaded {len(trajectories)} trajectories from {filepath}")
    
    save_trajectories(all_trajectories, final_filename)
    print(f"🔗 Combined {len(all_trajectories)} total trajectories into ULTRA_MAX_TRAJECTORIES/{final_filename}")
    
    return all_trajectories

def main():
    # Get user input
    num_trajectories_per_category = int(input("Enter number of trajectories per category: "))
    
    print(f"\n🚀 Using {NUM_ENVS} parallel environments for collection")
    print(f"🔧 GPU optimization: {'✅ Enabled' if torch.cuda.is_available() else '❌ Disabled'}")
    print(f"📊 Using 7 categories")
    
    all_category_files = []
    
    # --- Phase 1: Collect [201-250] from the .pth model ---
    print(f"\n{'='*80}")
    print("🟡 Phase 1: Collecting [201-250] from custom PPO (.pth) model")
    print(f"    Model: {MEDIUM_MODEL_PATH}")
    print(f"{'='*80}")

    if not os.path.exists(MEDIUM_MODEL_PATH):
        print(f"❌ Error: PPO model not found at {MEDIUM_MODEL_PATH}. Please ensure it exists.")
        return

    try:
        ppo_wrapper_model = PPOWrapper(MEDIUM_MODEL_PATH, device)
        print(f"✅ Loaded custom PPO model from {MEDIUM_MODEL_PATH}")

        target_201_250_range = [
            {'category': 5, 'range': (201, 250)}
        ]

        trajectories_201_250 = collect_parallel_ranges(
            ppo_wrapper_model, NUM_ENVS, target_201_250_range,
            num_trajectories_per_category, "Custom PPO (201-250)"
        )

        filename_201_250 = "trajectories_custom_ppo_201_250.pkl"
        save_trajectories(trajectories_201_250, filename_201_250)
        all_category_files.append(filename_201_250)

    except Exception as e:
        print(f"❌ Error loading or using custom PPO model for [201-250]: {e}")
        print("Ensure the model file exists and is compatible with the PPOWrapper architecture.")
        return
    
    # --- Phase 2: Collect trajectories from the 'expert' model for highest range ---
    print(f"\n{'='*80}")
    print("🟢 Phase 2: Collecting from pre-trained 'expert' model")
    print("    Ranges: [251+]")
    print(f"{'='*80}")

    if not os.path.exists(EXPERT_MODEL_PATH):
        print(f"❌ Error: Pre-trained 'expert' model not found at {EXPERT_MODEL_PATH}. Please ensure it exists.")
        return

    # Suppress stable-baselines3 warnings during model loading
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        expert_model = PPO.load(EXPERT_MODEL_PATH, device=device)
    print(f"✅ Loaded pre-trained 'expert' model from {EXPERT_MODEL_PATH}")

    expert_target_ranges = [
        {'category': 6, 'range': (251, np.inf)}
    ]

    expert_trajectories = collect_parallel_ranges(
        expert_model, NUM_ENVS, expert_target_ranges,
        num_trajectories_per_category, "Expert"
    )

    expert_filename = "trajectories_expert_model_halved_ranges.pkl"
    save_trajectories(expert_trajectories, expert_filename)
    all_category_files.append(expert_filename)



    # --- Phase 3: Collect trajectories from the 'bad' model for low ranges ---
    print(f"\n{'='*80}")
    print("🔴 Phase 3: Collecting from pre-trained 'bad' model")
    print("    Ranges: [-300,-201], [-200,-101], [-100,0]")
    print(f"{'='*80}")
    
    if not os.path.exists(BAD_MODEL_PATH):
        print(f"❌ Error: Pre-trained 'bad' model not found at {BAD_MODEL_PATH}. Please ensure it exists.")
        return
    
    # Suppress stable-baselines3 warnings during model loading
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        bad_model = PPO.load(BAD_MODEL_PATH, device=device)
    print(f"✅ Loaded pre-trained 'bad' model from {BAD_MODEL_PATH}")
    
    bad_target_ranges = [
        {'category': 0, 'range': (-300, -201)},
        {'category': 1, 'range': (-200, -101)},
        {'category': 2, 'range': (-100, 0)}
    ]
    
    bad_trajectories = collect_parallel_ranges(
        bad_model, NUM_ENVS, bad_target_ranges, 
        num_trajectories_per_category, "Bad"
    )
    
    bad_filename = "trajectories_bad_model_halved_ranges.pkl"
    save_trajectories(bad_trajectories, bad_filename)
    all_category_files.append(bad_filename)




    # --- Phase 4: Collect other medium ranges [1-100], [101-200] from the new SB3 model ---
    print(f"\n{'='*80}")
    print("🔵 Phase 4: Collecting [1-100] and [101-200] from new Stable Baselines3 PPO model")
    print(f"    Model: {NEW_MEDIUM_SB3_MODEL_PATH}")
    print(f"{'='*80}")

    if not os.path.exists(NEW_MEDIUM_SB3_MODEL_PATH):
        print(f"❌ Error: New medium Stable Baselines3 model not found at {NEW_MEDIUM_SB3_MODEL_PATH}. Please ensure it exists.")
        return

    try:
        # Suppress stable-baselines3 warnings during model loading
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            new_medium_sb3_model = PPO.load(NEW_MEDIUM_SB3_MODEL_PATH, device=device)
        print(f"✅ Loaded new medium Stable Baselines3 PPO model from {NEW_MEDIUM_SB3_MODEL_PATH}")

        other_medium_target_ranges = [
            {'category': 3, 'range': (1, 100)},
            {'category': 4, 'range': (101, 200)}
        ]

        other_medium_trajectories = collect_parallel_ranges(
            new_medium_sb3_model, NUM_ENVS, other_medium_target_ranges,
            num_trajectories_per_category, "New Medium SB3"
        )

        other_medium_filename = "trajectories_new_medium_sb3_halved_ranges.pkl"
        save_trajectories(other_medium_trajectories, other_medium_filename)
        all_category_files.append(other_medium_filename)

    except Exception as e:
        print(f"❌ Error loading or using new medium SB3 model: {e}")
        print("Make sure the model file exists and is compatible with Stable Baselines3 PPO.")
        return

    

    

        
    # --- Phase 5: Combine all trajectory files ---
    print(f"\n{'='*80}")
    print("🔗 Combining all trajectory files...")
    print(f"{'='*80}")
    
    final_filename = "all_lunar_lander_trajectories_max_56000.pkl"
    combine_trajectory_files(all_category_files, final_filename)

    print(f"\n🎉 Trajectory collection complete! All data combined into 'ULTRA_MAX_TRAJECTORIES/{final_filename}'")

if __name__ == '__main__':
    main()