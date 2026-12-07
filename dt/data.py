"""Trajectory dataset: returns-to-go, return-weighted trajectory sampling, fixed-length context windows."""
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class DecisionTransformerDataset(Dataset):
    """
    A custom PyTorch Dataset for the Decision Transformer.
    It processes raw trajectories, calculates returns-to-go,
    and prepares fixed-length sequences (context windows) for the model.

    Key features and improvements:
    1. Correct return-to-go (RTG) calculation: RTG is the sum of future rewards.
    2. Proper trajectory filtering: Removes very short or invalid trajectories.
    3. Performance-biased data augmentation: Samples more from high-reward trajectories.
    4. Handles sequence padding to ensure consistent input length for the transformer.
    """

    def __init__(self, trajectories, context_len, rtg_scale=1000.0):
        """
        Initializes the DecisionTransformerDataset.

        Args:
            trajectories (list): A list of raw trajectory dictionaries. Each dict is expected
                                 to contain 'states', 'actions', and 'rewards' lists.
            context_len (int): The fixed length of the sequence (context window) that
                               the Decision Transformer will process.
            rtg_scale (float): A scaling factor for returns-to-go. Normalizing RTG can
                               improve training stability.
        """
        self.context_len = context_len
        self.rtg_scale = rtg_scale  # Scale returns for better training stability

        # Process raw trajectories: calculate RTG, filter, and sort
        self.trajectories = self._process_trajectories(trajectories)
        # Determine the maximum timestep across all trajectories for positional embeddings
        self.max_timestep = self._calculate_max_timesteps()

        # Pre-calculate sampling weights for each trajectory based on its total return
        self._calculate_sampling_weights()

        print(f"Dataset: {len(self.trajectories)} trajectories after processing")
        print(f"Max timestep observed: {self.max_timestep}")
        self._print_dataset_stats() # Print statistics about the processed dataset

    def _process_trajectories(self, trajectories):
        """
        Internal method to process and filter raw trajectories.
        Calculates returns-to-go (RTG) for each timestep in a trajectory.

        Args:
            trajectories (list): List of raw trajectory dictionaries.

        Returns:
            list: A list of processed trajectory dictionaries, each containing:
                  'states', 'actions', 'rewards', 'returns_to_go', 'length', 'total_return'.
        """
        processed = []

        # Use tqdm for a progress bar during trajectory processing
        for traj in tqdm(trajectories, desc="Processing trajectories", colour='blue'):
            # Convert lists to NumPy arrays for efficient numerical operations
            states = np.array(traj['states'], dtype=np.float32)
            actions = np.array(traj['actions'], dtype=np.int64)
            rewards = np.array(traj['rewards'], dtype=np.float32)

            # Skip trajectories that are too short to form a meaningful context
            if len(states) < 5: # Arbitrary minimum length, can be adjusted
                continue

            # Calculate returns-to-go (RTG)
            # RTG[i] = sum of rewards from timestep i to the end of the trajectory
            returns_to_go = np.zeros_like(rewards, dtype=np.float32)
            # The RTG at the last timestep is simply the last reward
            returns_to_go[-1] = rewards[-1]
            # Iterate backwards to calculate RTG for previous timesteps
            for i in range(len(rewards) - 2, -1, -1):
                returns_to_go[i] = rewards[i] + returns_to_go[i + 1]

            # Store the processed trajectory data
            processed.append({
                'states': states,
                'actions': actions,
                'rewards': rewards,
                'returns_to_go': returns_to_go,
                'length': len(states), # Length of the trajectory
                'total_return': np.sum(rewards) # Total reward for the trajectory
            })

        # Sort trajectories by their total return in descending order.
        # This is useful for prioritized sampling, giving preference to high-performing trajectories.
        processed.sort(key=lambda x: x['total_return'], reverse=True)
        return processed

    def _calculate_max_timesteps(self):
        """
        Internal method to find the maximum timestep encountered across all trajectories.
        This value is used to determine the size of the timestep embeddings.
        """
        max_t = max(traj['length'] for traj in self.trajectories)
        # Add a buffer to max_t to ensure that timestep embeddings are available
        # for timesteps slightly beyond the longest observed trajectory.
        return max_t + 100

    def _calculate_sampling_weights(self):
        """
        Internal method to calculate sampling weights for each trajectory.
        Trajectories with higher total returns will have a higher probability of being sampled.
        This helps the model learn more from successful behaviors.
        """
        returns = np.array([traj['total_return'] for traj in self.trajectories])

        # Use a softmax-like function to create weights.
        # (returns - returns.max()) normalizes returns relative to the max.
        # Division by 50.0 acts as a "temperature" parameter:
        # - Higher temperature (larger divisor) makes the distribution flatter (less biased).
        # - Lower temperature (smaller divisor) makes the distribution sharper (more biased).
        # Here, 50.0 is a moderate temperature to maintain some diversity while favoring good trajectories.
        weights = np.exp((returns - returns.max()) / 50.0)
        self.traj_weights = weights / weights.sum() # Normalize weights to sum to 1

    def _print_dataset_stats(self):
        """
        Internal method to print descriptive statistics of the dataset,
        including mean, standard deviation, min, and max returns and lengths.
        """
        returns = [traj['total_return'] for traj in self.trajectories]
        lengths = [traj['length'] for traj in self.trajectories]

        print(f"Return stats: mean={np.mean(returns):.1f}, "
              f"std={np.std(returns):.1f}, "
              f"min={np.min(returns):.1f}, "
              f"max={np.max(returns):.1f}")
        print(f"Length stats: mean={np.mean(lengths):.1f}, "
              f"std={np.std(lengths):.1f}, "
              f"min={np.min(lengths)}, "
              f"max={np.max(lengths)}")

    def __len__(self):
        """
        Returns the total number of samples available from the dataset.
        We multiply the number of trajectories by a factor (20x) to effectively
        create more samples per epoch by drawing multiple segments from each trajectory.
        This acts as a form of data augmentation.
        """
        return len(self.trajectories) * 20

    def __getitem__(self, idx):
        """
        Retrieves a single sample (a fixed-length trajectory segment) from the dataset.
        This method is called by the DataLoader.

        Args:
            idx (int): The index of the sample to retrieve (ignored, as we sample randomly).

        Returns:
            dict: A dictionary containing PyTorch tensors for 'states', 'actions',
                  'rewards', 'returns_to_go', and 'timesteps' for the sampled segment.
        """

        # Sample a trajectory based on the pre-calculated performance-biased weights
        traj_idx = np.random.choice(len(self.trajectories), p=self.traj_weights)
        traj = self.trajectories[traj_idx]

        traj_len = traj['length']

        # Sample an ending timestep for the segment within the chosen trajectory.
        # This introduces variability in the segments sampled from each trajectory.
        if np.random.random() < 0.4: # 40% chance of uniform sampling
            end_t = np.random.randint(0, traj_len)
        else: # 60% chance of biased sampling towards the later (and often better) part of the trajectory
            start_bias = max(0, traj_len // 3) # Start sampling from at least 1/3rd into the trajectory
            end_t = np.random.randint(start_bias, traj_len)

        # Determine the actual sequence length and starting timestep for the segment.
        # The segment length will be at most `self.context_len`.
        seq_len = min(end_t + 1, self.context_len)
        start_t = end_t + 1 - seq_len

        # Extract the relevant slices of data for the sampled segment
        states = traj['states'][start_t:end_t + 1]
        actions = traj['actions'][start_t:end_t + 1]
        rewards = traj['rewards'][start_t:end_t + 1]
        returns_to_go = traj['returns_to_go'][start_t:end_t + 1]
        # Timesteps are absolute positions within the original trajectory
        timesteps = np.arange(start_t, end_t + 1, dtype=np.int64)

        # Pad sequences if the sampled segment is shorter than the `context_len`.
        # Padding ensures all input sequences to the transformer have the same length.
        if seq_len < self.context_len:
            pad_len = self.context_len - seq_len

            # Pad states with zeros (or a suitable default)
            states = np.pad(states, ((0, pad_len), (0, 0)), 'constant')
            # Pad actions, rewards, and returns-to-go with zeros
            actions = np.pad(actions, (0, pad_len), 'constant')
            rewards = np.pad(rewards, (0, pad_len), 'constant')
            returns_to_go = np.pad(returns_to_go, (0, pad_len), 'constant')
            # Pad timesteps with the last valid timestep value. This is important
            # because timestep embeddings are absolute.
            timesteps = np.pad(timesteps, (0, pad_len), 'constant',
                             constant_values=timesteps[-1] if len(timesteps) > 0 else 0)

        # Convert NumPy arrays to PyTorch tensors with appropriate data types
        return {
            'states': torch.from_numpy(states).float(),
            'actions': torch.from_numpy(actions).long(),
            'rewards': torch.from_numpy(rewards).float(),
            'returns_to_go': torch.from_numpy(returns_to_go).float(),
            'timesteps': torch.from_numpy(timesteps).long()
        }
