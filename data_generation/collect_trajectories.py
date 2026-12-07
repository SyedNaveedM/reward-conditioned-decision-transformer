import os
import random
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
from collections import deque, defaultdict
from tqdm import tqdm # For progress bars
import time
import shutil # For terminal size
from gymnasium.vector import SyncVectorEnv # For parallel environments
import multiprocessing as mp # For CPU core count
from stable_baselines3 import PPO # Import PPO from Stable Baselines3 for pre-trained models
import warnings

# --- Global Configuration and Setup ---

# Suppress specific warnings that might clutter the output
warnings.filterwarnings("ignore", category=UserWarning, message=".*Using a non-tuple sequence.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*The number of environments.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*You are trying to run PPO on the GPU.*")

# Set the device for computations (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    # Enable cuDNN benchmark mode for faster training if input sizes don't change much
    torch.backends.cudnn.benchmark = True
    # Disable cuDNN deterministic mode for slight performance gain (can make results non-reproducible)
    torch.backends.cudnn.deterministic = False
print(f"Using device: {device}")

# Configure parallel environments and buffer sizes
# Use a maximum of 32 parallel environments or the number of available CPU cores, whichever is smaller
NUM_ENVS = min(32, mp.cpu_count())
BATCH_SIZE = 2048  # Larger batch size for potentially better GPU efficiency
BUFFER_SIZE = 200000 # Size of the replay buffer (not directly used in this script, but good to keep)

# Paths to pre-trained reinforcement learning models
# These models are assumed to be pre-trained and saved in specific formats (.zip for SB3, .pth for custom)
BAD_MODEL_PATH = "Trajectory_models/bad_policy_seed30.zip"
MEDIUM_MODEL_PATH = "Trajectory_models/lunar_lander_final_model.pth"
NEW_MEDIUM_SB3_MODEL_PATH = "Trajectory_models/medium_policy_seed123.zip"
EXPERT_MODEL_PATH = "Trajectory_models/ppo_lunarlander_expert.zip"

# --- Neural Network Architecture for PPO (Custom Implementation) ---

class PPONetwork(nn.Module):
    """
    Defines the neural network architecture for a custom PPO agent.
    It consists of a shared feature extractor, an actor network (policy),
    and a critic network (value function).
    """
    def __init__(self, state_dim=8, action_dim=4, hidden_dim=256):
        """
        Initializes the PPO network.
        Args:
            state_dim (int): Dimension of the observation space (e.g., 8 for LunarLander-v3).
            action_dim (int): Dimension of the action space (e.g., 4 for LunarLander-v3).
            hidden_dim (int): Number of neurons in the hidden layers.
        """
        super().__init__()
        # Shared layers: Process the input state into a common feature representation
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(), # Activation function
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        # Actor network: Takes shared features and outputs action probabilities
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1) # Softmax to get a probability distribution over actions
        )
        # Critic network: Takes shared features and outputs the estimated value of the state
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # Output a single value for the state value
        )
    
    def forward(self, x):
        """
        Defines the forward pass of the network.
        Args:
            x (torch.Tensor): Input state tensor.
        Returns:
            tuple: A tuple containing (action_probabilities, state_value).
        """
        shared = self.shared(x)
        return self.actor(shared), self.critic(shared)

# --- PPO Model Wrapper for Compatibility ---

class PPOWrapper:
    """
    A wrapper class to make a custom PPO model (PPONetwork) compatible with
    the `collect_parallel_ranges` function, which expects a `predict` method
    similar to Stable Baselines3 models.
    """
    def __init__(self, model_path, device):
        """
        Initializes the PPOWrapper by loading the custom PPO model.
        Args:
            model_path (str): Path to the saved PyTorch model (.pth file).
            device (torch.device): The device (CPU/GPU) to load the model onto.
        """
        self.model = PPONetwork().to(device) # Instantiate the network
        
        # Load the model's state dictionary
        try:
            # Attempt to load the checkpoint. weights_only=False is used for broader compatibility
            # with older PyTorch versions or custom save formats.
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            
            # Handle both direct state_dict and checkpoint formats (e.g., if saved with optimizer state)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            print(f"✅ Loaded custom PPO model from {model_path}")
        except Exception as e:
            # Provide more informative error messages if loading fails
            print(f"❌ Error loading PPO model from {model_path}: {e}")
            print("Trying to load as direct state_dict (alternative format)...")
            try:
                state_dict = torch.load(model_path, map_location=device, weights_only=False)
                if 'model_state_dict' in state_dict:
                    self.model.load_state_dict(state_dict['model_state_dict'])
                else:
                    self.model.load_state_dict(state_dict)
                print(f"✅ Successfully loaded model as direct state_dict from {model_path}")
            except Exception as e2:
                print(f"❌ Final attempt to load model from {model_path} failed: {e2}")
                raise e2 # Re-raise the exception if all attempts fail
        
        self.model.eval() # Set the model to evaluation mode (disables dropout, batch norm updates, etc.)
        self.device = device
    
    def predict(self, states, deterministic=True):
        """
        Predicts actions based on the input states.
        Args:
            states (np.ndarray or torch.Tensor): The current observation(s) from the environment.
            deterministic (bool): If True, returns the action with the highest probability.
                                  If False, samples an action from the probability distribution.
        Returns:
            tuple: (actions, None). The second element is None for compatibility with SB3's predict signature.
        """
        with torch.no_grad(): # Disable gradient calculation for inference to save memory and speed up
            if isinstance(states, np.ndarray):
                # Convert numpy array states to PyTorch tensor and move to the correct device
                states_tensor = torch.FloatTensor(states).to(self.device)
            else:
                states_tensor = states # Assume it's already a tensor
            
            # Get action probabilities from the actor network
            probs, _ = self.model(states_tensor)
            
            if deterministic:
                # For deterministic policy, choose the action with the highest probability
                actions = probs.argmax(dim=1).cpu().numpy()
            else:
                # For stochastic policy, sample an action from the categorical distribution
                dist = torch.distributions.Categorical(probs)
                actions = dist.sample().cpu().numpy()
            
            # Return format compatible with PPO.predict() (actions, optional_hidden_state)
            return actions, None

# --- Replay Buffer (Not actively used in this script, but a common RL component) ---

class VectorizedReplayBuffer:
    """
    A simple replay buffer implementation designed to store transitions
    from vectorized environments.
    (Note: This class is defined but not actively used in the main logic of this script
    for trajectory collection, as trajectories are directly processed and saved.)
    """
    def __init__(self, capacity=BUFFER_SIZE):
        """
        Initializes the replay buffer.
        Args:
            capacity (int): The maximum number of transitions the buffer can store.
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0 # Current position for adding new elements
        
    def push(self, states, actions, rewards, next_states, dones):
        """
        Adds a batch of transitions (from vectorized environments) to the buffer.
        Args:
            states (np.ndarray): Batch of current states.
            actions (np.ndarray): Batch of actions taken.
            rewards (np.ndarray): Batch of rewards received.
            next_states (np.ndarray): Batch of next states.
            dones (np.ndarray): Batch of done flags.
        """
        batch_size = len(states)
        for i in range(batch_size):
            if len(self.buffer) < self.capacity:
                self.buffer.append(None) # Expand buffer if not at capacity
            self.buffer[self.position] = (states[i], actions[i], rewards[i], next_states[i], dones[i])
            self.position = (self.position + 1) % self.capacity # Circular buffer
    
    def sample(self, batch_size):
        """
        Randomly samples a batch of transitions from the buffer.
        Args:
            batch_size (int): The number of transitions to sample.
        Returns:
            tuple: (states, actions, rewards, next_states, dones) as stacked numpy arrays.
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        # Unzip and stack the sampled transitions
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done
    
    def __len__(self):
        """Returns the current number of transitions in the buffer."""
        return len(self.buffer)

# --- Environment Creation Helper ---

def make_env():
    """
    A factory function to create a single instance of the LunarLander-v3 environment.
    This is used by `SyncVectorEnv` to create multiple parallel environments.
    """
    return gym.make('LunarLander-v3')

# --- Multi-Progress Display for User Feedback ---

class MultiProgressDisplay:
    """
    Manages and displays multiple progress bars (using `tqdm`) to show the
    overall trajectory collection progress and individual category progress.
    """
    def __init__(self, target_ranges, num_trajectories_per_range, model_name):
        """
        Initializes the progress display.
        Args:
            target_ranges (list): List of dictionaries, each defining a reward category.
            num_trajectories_per_range (int): The target number of trajectories for each category.
            model_name (str): The name of the model currently collecting trajectories.
        """
        self.target_ranges = target_ranges
        self.num_trajectories_per_range = num_trajectories_per_range
        self.model_name = model_name
        # Keep track of collected trajectories per range
        self.collected_by_range = {range_info['category']: 0 for range_info in target_ranges}
        self.start_time = time.time()
        self.last_update_time = self.start_time
        
        # Get terminal width for dynamic progress bar sizing
        self.terminal_width = shutil.get_terminal_size().columns
        
        # Calculate total number of trajectories to collect across all categories
        self.total_target = len(target_ranges) * num_trajectories_per_range
        
        # Calculate optimal layout for progress bars based on terminal width
        desc_width = min(30, max(20, self.terminal_width // 5)) # Width for description text
        bar_width = max(25, self.terminal_width - desc_width - 50) # Width for the progress bar itself
        
        # Create the overall progress bar
        overall_desc = f"🚀 {model_name}"
        self.overall_pbar = tqdm(
            total=self.total_target, # Total number of trajectories to collect
            desc=overall_desc,       # Description for the bar
            unit="traj",             # Unit for the progress
            position=0,              # Position in the terminal (top bar)
            leave=True,              # Keep the bar after completion
            # Custom format for the progress bar
            bar_format=f'{{desc:<{desc_width}}} {{percentage:3.0f}}%|{{bar:{bar_width}}}| {{n}}/{{total}} [{{elapsed}}<{{remaining}}, {{rate_fmt}}]',
            colour='green'           # Color of the bar
        )
        
        # Create individual progress bars for each target reward range category
        self.range_pbars = {}
        for i, range_info in enumerate(target_ranges):
            category = range_info['category']
            range_name = get_category_name(category) # Get human-readable name for the category
            range_desc = f"  📊 {range_name}"
            self.range_pbars[category] = tqdm(
                total=num_trajectories_per_range, # Target for this specific category
                desc=range_desc,
                unit="traj",
                position=i + 1, # Position below the overall bar
                leave=True,
                bar_format=f'{{desc:<{desc_width}}} {{percentage:3.0f}}%|{{bar:{bar_width}}}| {{n}}/{{total}} [{{rate_fmt}}]',
                colour='blue'
            )
    
    def update_progress(self, collected_by_range, trajectory_added=False):
        """
        Updates the progress bars based on the current collection status.
        Args:
            collected_by_range (dict): A dictionary mapping category IDs to collected counts.
            trajectory_added (bool): True if a new trajectory was just added, triggering an immediate update.
        """
        current_time = time.time()
        
        # Update only if a trajectory was added or a minimum time has passed (to avoid excessive updates)
        if trajectory_added or (current_time - self.last_update_time >= 0.5):
            total_collected = sum(collected_by_range.values())
            elapsed_time = current_time - self.start_time
            overall_rate = total_collected / elapsed_time if elapsed_time > 0 else 0 # Trajectories per second
            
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
                
                # Update the description with completion status icon
                range_name = get_category_name(category)
                if current_count >= self.num_trajectories_per_range:
                    status_icon = "✅" # Completed
                elif current_count > 0:
                    status_icon = "🔄" # In progress
                else:
                    status_icon = "⏳" # Waiting
                
                range_desc = f"  {status_icon} {range_name}"
                self.range_pbars[category].set_description(range_desc)
            
            # Update overall postfix with a compact summary of active/completed ranges
            active_ranges = sum(1 for cat in self.collected_by_range 
                                if collected_by_range[cat] < self.num_trajectories_per_range)
            completed_ranges = len(self.collected_by_range) - active_ranges
            
            # set_postfix_str allows for more flexible string formatting
            self.overall_pbar.set_postfix_str(
                f'✅{completed_ranges}/{len(self.collected_by_range)} | {overall_rate:.1f}/s | Active:{active_ranges}',
                refresh=True # Force refresh
            )
            
            self.last_update_time = current_time
            self.collected_by_range = collected_by_range.copy() # Store a copy of the current counts
    
    def finalize(self, collected_by_range):
        """
        Ensures all progress bars reach 100% at the end of collection.
        Args:
            collected_by_range (dict): Final dictionary of collected counts.
        """
        total_collected = sum(collected_by_range.values())
        
        # Update overall progress bar to its total
        remaining_overall = self.total_target - self.overall_pbar.n
        if remaining_overall > 0:
            self.overall_pbar.update(remaining_overall)
        
        # Update individual range progress bars to their respective totals
        for category in self.collected_by_range:
            current_count = collected_by_range[category]
            # Ensure the bar updates to the target, or to the actual collected count if less than target
            remaining_range = min(self.num_trajectories_per_range, current_count) - self.range_pbars[category].n
            if remaining_range > 0:
                self.range_pbars[category].update(remaining_range)
            
            # Final status update for each range
            range_name = get_category_name(category)
            if current_count >= self.num_trajectories_per_range:
                range_desc = f"  ✅ {range_name}" # Completed
            else:
                range_desc = f"  ⚠️  {range_name}" # Not fully completed (shouldn't happen if logic is correct)
            self.range_pbars[category].set_description(range_desc)
    
    def close(self):
        """Closes all active progress bars."""
        self.overall_pbar.close()
        for pbar in self.range_pbars.values():
            pbar.close()

# --- Trajectory Collection Logic ---

def collect_parallel_ranges(model, num_envs, target_ranges, num_trajectories_per_range, model_name):
    """
    Collects trajectories from a given reinforcement learning model across multiple
    parallel environments, categorizing them into specified reward ranges.
    This function is optimized to collect trajectories for different reward ranges
    simultaneously, improving efficiency.

    Args:
        model: The reinforcement learning model (e.g., SB3 PPO model or PPOWrapper instance)
               with a `predict(states, deterministic=True)` method.
        num_envs (int): The number of parallel environments to run.
        target_ranges (list): A list of dictionaries, where each dictionary defines
                              a reward category with a 'category' ID and a 'range' tuple (min_reward, max_reward).
        num_trajectories_per_range (int): The desired number of trajectories for each category.
        model_name (str): A descriptive name for the model being used (for display purposes).

    Returns:
        list: A flattened list of all collected trajectories, each being a dictionary
              containing 'states', 'actions', 'rewards', 'next_states', 'dones',
              'total_reward', and 'category'.
    """
    # Initialize the multi-progress display for visual feedback
    progress_display = MultiProgressDisplay(target_ranges, num_trajectories_per_range, model_name)
    
    # Suppress a specific warning from Gymnasium's vectorized environments
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*The number of environments.*")
        # Create vectorized environments for parallel simulation
        envs = SyncVectorEnv([make_env for _ in range(num_envs)])
    
    # Dictionaries to store collected trajectories and their counts, categorized by reward range
    trajectories_by_range = {range_info['category']: [] for range_info in target_ranges}
    collected_by_range = {range_info['category']: 0 for range_info in target_ranges}
    
    # Keep track of which reward ranges still need more trajectories
    active_ranges = set(range_info['category'] for range_info in target_ranges)
    
    # Reset all parallel environments to get initial states
    states, _ = envs.reset()
    
    # Initialize data structures to hold episode information for each parallel environment
    episode_data = [{
        'states': [states[i].copy()], # Store initial state
        'actions': [],
        'rewards': [],
        'next_states': [],
        'dones': [],
        'total_reward': 0
    } for i in range(num_envs)]
    
    try:
        # Main collection loop: continues until all target ranges have enough trajectories
        while active_ranges:
            # Get actions for the current batch of states from the model
            actions, _ = model.predict(states, deterministic=True) # Use deterministic policy for collection
            
            # Step the environments forward with the chosen actions
            next_states, rewards, terminated, truncated, _ = envs.step(actions)
            dones = terminated | truncated # An episode is done if it's terminated or truncated
            
            trajectory_added = False # Flag to indicate if any trajectory was added in this step
            
            # Process results from each parallel environment
            for i in range(num_envs):
                # Append current step's data to the respective environment's episode data
                episode_data[i]['actions'].append(actions[i])
                episode_data[i]['rewards'].append(rewards[i])
                episode_data[i]['next_states'].append(next_states[i].copy())
                episode_data[i]['dones'].append(dones[i])
                episode_data[i]['total_reward'] += rewards[i]
                
                # If an episode in this environment is done
                if dones[i]:
                    total_reward = episode_data[i]['total_reward']
                    
                    # Check if this completed trajectory fits into any of the target reward ranges
                    for range_info in target_ranges:
                        category = range_info['category']
                        min_reward, max_reward = range_info['range']
                        
                        # Only consider if this category still needs trajectories and the reward fits the range
                        if (category in active_ranges and 
                            min_reward <= total_reward <= max_reward):
                            
                            # Construct the trajectory dictionary
                            trajectory = {
                                'states': np.array(episode_data[i]['states'][:-1]), # Exclude the last state (next_state of final step)
                                'actions': np.array(episode_data[i]['actions']),
                                'rewards': np.array(episode_data[i]['rewards']),
                                'next_states': np.array(episode_data[i]['next_states']),
                                'dones': np.array(episode_data[i]['dones']),
                                'total_reward': total_reward,
                                'category': category # Assign the specific category ID
                            }
                            # Add the trajectory to the appropriate category list
                            trajectories_by_range[category].append(trajectory)
                            collected_by_range[category] += 1
                            trajectory_added = True # Mark that a trajectory was added
                            
                            # If this category has now reached its target number of trajectories, remove it from active_ranges
                            if collected_by_range[category] >= num_trajectories_per_range:
                                active_ranges.discard(category)
                            
                            break  # A trajectory should only count for one range, so break after finding a match
                    
                    # Reset episode data for the environment that just completed an episode
                    episode_data[i] = {
                        'states': [next_states[i].copy()], # Start new episode with the last next_state
                        'actions': [],
                        'rewards': [],
                        'next_states': [],
                        'dones': [],
                        'total_reward': 0
                    }
                else:
                    # If episode is not done, continue accumulating states
                    episode_data[i]['states'].append(next_states[i].copy())
            
            # Update the current states for the next step in the loop
            states = next_states
            
            # Update the progress display
            progress_display.update_progress(collected_by_range, trajectory_added)
        
        # After the loop, ensure all progress bars are finalized (reach 100%)
        progress_display.finalize(collected_by_range)
        
    finally:
        # Always close the environments to release resources
        envs.close()
        # Give a small delay for the progress display to finish rendering
        time.sleep(0.5)
        progress_display.close() # Close the tqdm progress bars
    
    # Flatten the dictionary of lists into a single list of all collected trajectories
    all_trajectories = []
    for category, trajs in trajectories_by_range.items():
        all_trajectories.extend(trajs)
        print(f"    ✅ {get_category_name(category)}: {len(trajs)} trajectories collected")
    
    return all_trajectories

# --- Utility Functions ---

def get_category_name(category_idx):
    """
    Returns a human-readable name for a given reward category index.
    Args:
        category_idx (int): The numerical index of the reward category.
    Returns:
        str: The descriptive name of the category.
    """
    # Define names for 7 categories based on reward ranges
    names = [
        '[-300,-201]', '[-200,-101]', '[-100,0]', '[1,100]',
        '[101,200]', '[201,250]', '[251+]'
    ]
    if 0 <= category_idx < len(names):
        return names[category_idx]
    return f"Category_{category_idx}" # Fallback for unknown categories

def save_trajectories(trajectories, filename):
    """
    Saves a list of trajectories to a pickle file within the 'ULTRA_MAX_TRAJECTORIES' folder.
    Args:
        trajectories (list): The list of trajectory dictionaries to save.
        filename (str): The name of the file (e.g., "my_trajectories.pkl").
    """
    # Create the directory if it doesn't exist
    os.makedirs("ULTRA_MAX_TRAJECTORIES", exist_ok=True)
    
    # Construct the full file path
    filepath = os.path.join("ULTRA_MAX_TRAJECTORIES", filename)
    with open(filepath, 'wb') as f:
        pickle.dump(trajectories, f) # Serialize and save the trajectories
    print(f"💾 Saved {len(trajectories)} trajectories to {filepath}")

def load_trajectories(filename):
    """
    Loads trajectories from a pickle file located in the 'ULTRA_MAX_TRAJECTORIES' folder.
    Args:
        filename (str): The name of the file to load.
    Returns:
        list: The loaded list of trajectory dictionaries.
    """
    filepath = os.path.join("ULTRA_MAX_TRAJECTORIES", filename)
    with open(filepath, 'rb') as f:
        return pickle.load(f) # Deserialize and load the trajectories

def combine_trajectory_files(category_files, final_filename):
    """
    Combines trajectories from multiple pickle files into a single file.
    Args:
        category_files (list): A list of filenames (relative to 'ULTRA_MAX_TRAJECTORIES')
                               to be combined.
        final_filename (str): The name of the output file for the combined trajectories.
    Returns:
        list: The combined list of all trajectories.
    """
    all_trajectories = []
    
    for file in category_files:
        filepath = os.path.join("ULTRA_MAX_TRAJECTORIES", file)
        if os.path.exists(filepath):
            trajectories = load_trajectories(file) # Load each file
            all_trajectories.extend(trajectories) # Add its contents to the main list
            print(f"📂 Loaded {len(trajectories)} trajectories from {filepath}")
        else:
            print(f"⚠️ Warning: File not found: {filepath}. Skipping.")
    
    save_trajectories(all_trajectories, final_filename) # Save the combined data
    print(f"🔗 Combined {len(all_trajectories)} total trajectories into ULTRA_MAX_TRAJECTORIES/{final_filename}")
    
    return all_trajectories

# --- Main Execution Flow ---

def main():
    """
    The main function orchestrates the entire trajectory collection process.
    It prompts the user for the number of trajectories per category,
    loads various pre-trained models, collects trajectories for different
    reward ranges using these models, and finally combines all collected data.
    """
    # Get user input for the desired number of trajectories per reward category
    num_trajectories_per_category = int(input("Enter number of trajectories per category: "))
    
    print(f"\n🚀 Using {NUM_ENVS} parallel environments for collection")
    print(f"🔧 GPU optimization: {'✅ Enabled' if torch.cuda.is_available() else '❌ Disabled'}")
    print(f"📊 Using 7 categories for reward ranges")
    
    # List to keep track of all generated trajectory filenames
    all_category_files = []
    
    # --- Phase 1: Collect [201-250] from the custom .pth model ---
    print(f"\n{'='*80}")
    print("🟡 Phase 1: Collecting [201-250] from custom PPO (.pth) model")
    print(f"    Model: {MEDIUM_MODEL_PATH}")
    print(f"{'='*80}")

    # Check if the model file exists before attempting to load
    if not os.path.exists(MEDIUM_MODEL_PATH):
        print(f"❌ Error: PPO model not found at {MEDIUM_MODEL_PATH}. Please ensure it exists.")
        return # Exit if model is not found

    try:
        # Load the custom PPO model using the PPOWrapper
        ppo_wrapper_model = PPOWrapper(MEDIUM_MODEL_PATH, device)
        
        # Define the target reward range for this phase
        target_201_250_range = [
            {'category': 5, 'range': (201, 250)}
        ]

        # Collect trajectories using the custom PPO model
        trajectories_201_250 = collect_parallel_ranges(
            ppo_wrapper_model, NUM_ENVS, target_201_250_range,
            num_trajectories_per_category, "Custom PPO (201-250)"
        )

        # Save the collected trajectories and add the filename to the list
        filename_201_250 = "trajectories_custom_ppo_201_250.pkl"
        save_trajectories(trajectories_201_250, filename_201_250)
        all_category_files.append(filename_201_250)

    except Exception as e:
        print(f"❌ Error loading or using custom PPO model for [201-250]: {e}")
        print("Ensure the model file exists and is compatible with the PPOWrapper architecture.")
        return # Exit on error

    # --- Phase 2: Collect trajectories from the 'expert' model for highest range ---
    print(f"\n{'='*80}")
    print("🟢 Phase 2: Collecting from pre-trained 'expert' model")
    print("    Ranges: [251+]")
    print(f"{'='*80}")

    if not os.path.exists(EXPERT_MODEL_PATH):
        print(f"❌ Error: Pre-trained 'expert' model not found at {EXPERT_MODEL_PATH}. Please ensure it exists.")
        return

    try:
        # Suppress stable-baselines3 warnings during model loading
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            # Load the Stable Baselines3 PPO model
            expert_model = PPO.load(EXPERT_MODEL_PATH, device=device)
        print(f"✅ Loaded pre-trained 'expert' model from {EXPERT_MODEL_PATH}")

        # Define the target reward range for the expert model
        expert_target_ranges = [
            {'category': 6, 'range': (251, np.inf)} # np.inf for unbounded upper range
        ]

        # Collect trajectories using the expert model
        expert_trajectories = collect_parallel_ranges(
            expert_model, NUM_ENVS, expert_target_ranges,
            num_trajectories_per_category, "Expert"
        )

        expert_filename = "trajectories_expert_model_halved_ranges.pkl"
        save_trajectories(expert_trajectories, expert_filename)
        all_category_files.append(expert_filename)

    except Exception as e:
        print(f"❌ Error loading or using expert model: {e}")
        print("Make sure the model file exists and is compatible with Stable Baselines3 PPO.")
        return

    # --- Phase 3: Collect trajectories from the 'bad' model for low ranges ---
    print(f"\n{'='*80}")
    print("🔴 Phase 3: Collecting from pre-trained 'bad' model")
    print("    Ranges: [-300,-201], [-200,-101], [-100,0]")
    print(f"{'='*80}")
    
    if not os.path.exists(BAD_MODEL_PATH):
        print(f"❌ Error: Pre-trained 'bad' model not found at {BAD_MODEL_PATH}. Please ensure it exists.")
        return
    
    try:
        # Suppress stable-baselines3 warnings during model loading
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            bad_model = PPO.load(BAD_MODEL_PATH, device=device)
        print(f"✅ Loaded pre-trained 'bad' model from {BAD_MODEL_PATH}")
        
        # Define target reward ranges for the bad model
        bad_target_ranges = [
            {'category': 0, 'range': (-300, -201)},
            {'category': 1, 'range': (-200, -101)},
            {'category': 2, 'range': (-100, 0)}
        ]
        
        # Collect trajectories using the bad model
        bad_trajectories = collect_parallel_ranges(
            bad_model, NUM_ENVS, bad_target_ranges, 
            num_trajectories_per_category, "Bad"
        )
        
        bad_filename = "trajectories_bad_model_halved_ranges.pkl"
        save_trajectories(bad_trajectories, bad_filename)
        all_category_files.append(bad_filename)

    except Exception as e:
        print(f"❌ Error loading or using bad model: {e}")
        print("Make sure the model file exists and is compatible with Stable Baselines3 PPO.")
        return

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

        # Define target reward ranges for the new medium SB3 model
        other_medium_target_ranges = [
            {'category': 3, 'range': (1, 100)},
            {'category': 4, 'range': (101, 200)}
        ]

        # Collect trajectories using the new medium SB3 model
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
    
    # Define the final combined filename
    final_filename = "all_lunar_lander_trajectories_max_56000.pkl"
    combine_trajectory_files(all_category_files, final_filename)

    print(f"\n🎉 Trajectory collection complete! All data combined into 'ULTRA_MAX_TRAJECTORIES/{final_filename}'")

# Entry point for the script
if __name__ == '__main__':
    main()
