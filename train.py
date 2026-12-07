"""Train a reward-conditioned Decision Transformer on mixed-quality LunarLander-v3 trajectories.

Usage:
    python train.py --data data/trajectories.pkl --out-dir checkpoints

The training logic (dataset, model, loss, schedule) is the code used to produce the
reported checkpoint; only paths and hyperparameters were moved to command-line flags.
"""
import argparse
import os
import random
import time
import pickle
import warnings

import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.parallel import DataParallel
from tqdm import tqdm

from dt import DecisionTransformer, DecisionTransformerDataset

warnings.filterwarnings("ignore")

ENV_ID = "LunarLander-v3"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Defaults used for the reported run
DT_N_HEADS = 8
DT_N_LAYERS = 6
DT_EMBED_DIM = 256
DT_DROPOUT = 0.1
DT_WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 0.001
EVAL_EPISODES = 10
ENABLE_RENDERING = False


def seed_everything(seed: int):
    """Seed Python, NumPy and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """
    Implements early stopping to prevent overfitting during training.
    Monitors a validation metric (e.g., validation loss) and stops training
    if the metric does not improve for a specified number of epochs (patience).
    Also saves the model state corresponding to the best observed metric.
    """

    def __init__(self, patience=7, min_delta=0, verbose=False):
        """
        Initializes the EarlyStopping instance.

        Args:
            patience (int): How many epochs to wait for improvement before stopping.
            min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
            verbose (bool): If True, print messages when the validation loss improves or counter increments.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0 # Counts epochs without improvement
        self.best_loss = None # Stores the best validation loss seen so far
        self.early_stop = False # Flag to indicate if early stopping should trigger
        self.best_model_state = None # Stores the model's state_dict at the best loss

    def __call__(self, val_loss, model):
        """
        Call method for EarlyStopping, typically invoked at the end of each epoch.

        Args:
            val_loss (float): The current validation loss.
            model (nn.Module): The PyTorch model instance.
        """
        if self.best_loss is None:
            # First epoch, initialize best_loss and save current model state
            self.best_loss = val_loss
            self.best_model_state = model.state_dict().copy()
        elif val_loss < self.best_loss - self.min_delta:
            # Validation loss has improved significantly (more than min_delta)
            self.best_loss = val_loss
            self.best_model_state = model.state_dict().copy() # Save the new best model state
            self.counter = 0 # Reset counter as improvement occurred
            if self.verbose:
                print(f"Validation loss improved to {val_loss:.6f}")
        else:
            # Validation loss has not improved sufficiently
            self.counter += 1 # Increment counter
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                # Patience limit reached, trigger early stopping
                self.early_stop = True

def train_model(model, train_loader, val_loader, optimizer, scheduler,
                num_epochs, device, early_stopping, out_dir="checkpoints"):
    """
    Main training loop for the Decision Transformer.
    Handles forward pass, loss calculation, backward pass, optimization,
    learning rate scheduling, and validation.

    Args:
        model (nn.Module): The Decision Transformer model.
        train_loader (DataLoader): DataLoader for the training dataset.
        val_loader (DataLoader): DataLoader for the validation dataset (can be None).
        optimizer (torch.optim.Optimizer): The optimizer used for training.
        scheduler (torch.optim.lr_scheduler._LRScheduler): Learning rate scheduler.
        num_epochs (int): Total number of epochs to train for.
        device (torch.device): The device (CPU or GPU) to perform computations on.
        early_stopping (EarlyStopping): An instance of the EarlyStopping class.
    """

    model.train() # Set the model to training mode (enables dropout, batch norm updates)
    criterion = nn.CrossEntropyLoss() # Loss function for multi-class classification (action prediction)

    # Create a directory to save model checkpoints if it doesn't exist
    os.makedirs(out_dir, exist_ok=True)

    best_val_loss = float('inf') # Initialize best validation loss to infinity for comparison

    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train() # Ensure model is in training mode at the start of each training epoch
        total_train_loss = 0
        num_batches = 0

        # Use tqdm for a progress bar over the training batches
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", colour='green')

        for batch in pbar:
            # Move all batch data to the specified device (CPU/GPU)
            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            rtgs = batch['returns_to_go'].to(device)
            timesteps = batch['timesteps'].to(device)

            optimizer.zero_grad() # Clear gradients from the previous optimization step

            # Forward pass: Get action predictions from the model
            action_preds = model(states, actions, rtgs, timesteps)

            # Calculate the loss.
            # action_preds: (batch_size, seq_len, action_dim) -> reshape to (batch_size * seq_len, action_dim)
            # actions: (batch_size, seq_len) -> reshape to (batch_size * seq_len)
            # CrossEntropyLoss expects raw logits for predictions and class indices for targets.
            loss = criterion(action_preds.reshape(-1, model.action_dim), actions.reshape(-1))

            loss.backward() # Compute gradients of the loss with respect to model parameters
            # Clip gradients to a maximum norm to prevent exploding gradients, common in transformers
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step() # Update model parameters using the computed gradients
            scheduler.step() # Update the learning rate according to the scheduler

            total_train_loss += loss.item() # Accumulate training loss
            num_batches += 1

            # Update the progress bar with current training loss and learning rate
            pbar.set_postfix({
                'train_loss': f"{loss.item():.4f}",
                'lr': f"{scheduler.get_last_lr()[0]:.2e}"
            })

        avg_train_loss = total_train_loss / num_batches
        pbar.close() # Close the progress bar for training phase

        # --- Validation Phase ---
        if val_loader is not None:
            model.eval() # Set the model to evaluation mode (disables dropout, batch norm updates)
            total_val_loss = 0
            val_batches = 0

            # Disable gradient calculation during validation to save memory and speed up computation
            with torch.no_grad():
                val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", colour='blue')
                for batch in val_pbar:
                    states = batch['states'].to(device)
                    actions = batch['actions'].to(device)
                    rtgs = batch['returns_to_go'].to(device)
                    timesteps = batch['timesteps'].to(device)

                    action_preds = model(states, actions, rtgs, timesteps)

                    loss = criterion(
                        action_preds.reshape(-1, model.action_dim),
                        actions.reshape(-1)
                    )

                    total_val_loss += loss.item()
                    val_batches += 1
                val_pbar.close()

            avg_val_loss = total_val_loss / val_batches

            print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}, "
                  f"Val Loss = {avg_val_loss:.6f}")

            # Check for early stopping
            early_stopping(avg_val_loss, model)
            if early_stopping.early_stop:
                print("Early stopping triggered! Loading best model state.")
                # Load the model state corresponding to the best validation loss
                model.load_state_dict(early_stopping.best_model_state)
                break # Exit the training loop

            # Save the model if current validation loss is the best seen so far
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                }, os.path.join(out_dir, "best_model.pth"))
                print(f"New best model saved at epoch {epoch+1} with Val Loss: {avg_val_loss:.6f}")
        else:
            # If no validation loader is provided, just print training loss
            print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}")

            # Save a checkpoint periodically even without validation
            if (epoch + 1) % 5 == 0: # Save every 5 epochs
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_loss': avg_train_loss,
                }, os.path.join(out_dir, f"checkpoint_epoch_{epoch+1}.pth"))
                print(f"Checkpoint saved at epoch {epoch+1}")

@torch.no_grad() # Decorator to disable gradient calculations for this function
def evaluate_model(model, env_id, state_mean, state_std, num_episodes=10,
                  target_return=250, rtg_scale=1.0, render=False, context_len=50):
    """
    Evaluates the trained Decision Transformer model in the specified environment.
    The model is prompted with a `target_return` and attempts to achieve it.

    Args:
        model (nn.Module): The trained Decision Transformer model.
        env_id (str): The ID of the Gymnasium environment.
        state_mean (np.ndarray): Mean used for state normalization.
        state_std (np.ndarray): Standard deviation used for state normalization.
        num_episodes (int): Number of episodes to run for evaluation.
        target_return (float): The desired return (total reward) the agent should aim for.
                               This is the conditioning signal for the Decision Transformer.
        rtg_scale (float): Scaling factor for the target return (should match training).
        render (bool): If True, render the environment visually during evaluation.

    Returns:
        tuple: A tuple containing (mean_return, std_return) over the evaluation episodes.
    """

    model.eval() # Set the model to evaluation mode

    # Create the Gymnasium environment, with or without rendering
    if render:
        env = gym.make(env_id, render_mode="human")
    else:
        env = gym.make(env_id)

    episode_returns = [] # List to store total returns for each episode

    print(f"Evaluating for {num_episodes} episodes with target return: {target_return}...")

    for episode in range(num_episodes):
        # Reset the environment and get the initial state
        state, _ = env.reset()
        # Normalize the initial state using the pre-computed mean and standard deviation
        state = (state - state_mean) / state_std

        episode_return = 0 # Initialize episode return

        # Initialize the context buffers for states, actions, returns-to-go, and timesteps.
        # These buffers will hold the last `context_len` observations.
        states = torch.zeros(1, context_len, model.state_dim, device=DEVICE)
        actions = torch.zeros(1, context_len, device=DEVICE, dtype=torch.long)
        rtgs = torch.zeros(1, context_len, device=DEVICE)
        timesteps = torch.zeros(1, context_len, device=DEVICE, dtype=torch.long)

        # Set the initial target return at the last position of the RTG context.
        # This is how we "prompt" the Decision Transformer to achieve a specific return.
        rtgs[0, -1] = target_return / rtg_scale # Scale the target return as done during training

        # Loop for a maximum episode length (e.g., 1000 steps for LunarLander)
        for t in range(1000):
            # --- Update Context ---
            # Shift the context tensors to the left, discarding the oldest element.
            # This makes space for the new observation at the end of the context.
            states = torch.roll(states, -1, dims=1)
            # Place the current normalized state at the end of the states context.
            states[0, -1] = torch.from_numpy(state).to(DEVICE)

            timesteps = torch.roll(timesteps, -1, dims=1)
            # Place the current timestep at the end of the timesteps context.
            # Clamp to `max_timestep - 1` to ensure it doesn't exceed embedding size.
            timesteps[0, -1] = min(t, model.timestep_emb.num_embeddings - 1)

            # --- Get Action Prediction ---
            # Pass the current context (states, actions, RTGs, timesteps) to the model
            # to get action predictions.
            action_preds = model(states, actions, rtgs, timesteps)
            # Select the action with the highest predicted probability (greedy action).
            # action_preds[0, -1] refers to the predictions for the most recent timestep.
            action = torch.argmax(action_preds[0, -1]).item()

            # --- Update Action Context ---
            # Shift the actions context and add the chosen action.
            actions = torch.roll(actions, -1, dims=1)
            actions[0, -1] = action

            # --- Environment Step ---
            # Take the chosen action in the environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated # Check if episode is finished

            # --- Update Return-to-Go ---
            # Shift the RTG context.
            rtgs = torch.roll(rtgs, -1, dims=1)
            # Update the RTG at the end of the context. The new RTG is the previous RTG
            # minus the reward received. This dynamically adjusts the target return
            # as the episode progresses.
            rtgs[0, -1] = rtgs[0, -2] - reward / rtg_scale # Scale reward back for RTG calculation

            # Normalize the next state
            next_state = (next_state - state_mean) / state_std
            episode_return += reward # Accumulate total reward for the episode
            state = next_state # Update current state

            if done: # If episode is finished, break the loop
                break

        episode_returns.append(episode_return) # Store the total return for the episode
        print(f"Episode {episode+1}: Return = {episode_return:.2f}")

    # Calculate and print evaluation statistics
    mean_return = np.mean(episode_returns)
    std_return = np.std(episode_returns)

    print(f"\nEvaluation Results for {num_episodes} episodes:")
    print(f"Mean return: {mean_return:.2f} ± {std_return:.2f}")
    print(f"Min return: {np.min(episode_returns):.2f}")
    print(f"Max return: {np.max(episode_returns):.2f}")

    env.close() # Close the environment to free resources
    return mean_return, std_return

def main(args):
    """
    Main function to run the Decision Transformer training and evaluation pipeline.
    This orchestrates the entire process: data loading, preprocessing, model creation,
    training, and final evaluation.
    """

    seed_everything(args.seed) # Set seeds for reproducibility

    print(f"Using device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # --- Load Trajectories ---
    print(f"\nLoading trajectories from {args.data}...")
    if not os.path.exists(args.data):
        print(f"Error: Trajectory file '{args.data}' not found! Please ensure it exists.")
        return # Exit if trajectory file is not found

    with open(args.data, 'rb') as f:
        trajectories = pickle.load(f) # Load trajectories using pickle
    print(f"Loaded {len(trajectories)} trajectories.")

    # --- Compute State Normalization Statistics ---
    print("Computing state normalization statistics...")
    # Concatenate all states from all valid trajectories to compute global mean and std
    all_states = np.concatenate([t['states'] for t in trajectories if len(t['states']) > 0])
    state_mean = np.mean(all_states, axis=0).astype(np.float32)
    # Add a small epsilon to std to prevent division by zero in case of zero variance features
    state_std = np.std(all_states, axis=0).astype(np.float32) + 1e-6

    # --- Normalize States in Trajectories ---
    # Apply the computed normalization to all states within each trajectory
    for traj in tqdm(trajectories, desc="Normalizing states"):
        if len(traj['states']) > 0: # Only normalize if states exist in the trajectory
            traj['states'] = (np.array(traj['states']) - state_mean) / state_std

    print("State normalization complete.")

    # --- Split Trajectories into Train/Validation Sets ---
    random.shuffle(trajectories) # Shuffle trajectories before splitting
    split_idx = int(0.9 * len(trajectories)) # 90% for training, 10% for validation
    train_trajectories = trajectories[:split_idx]
    val_trajectories = trajectories[split_idx:]

    print(f"Train trajectories: {len(train_trajectories)}")
    print(f"Validation trajectories: {len(val_trajectories)}")

    # --- Create Datasets ---
    train_dataset = DecisionTransformerDataset(train_trajectories, args.context_len)
    val_dataset = DecisionTransformerDataset(val_trajectories, args.context_len)

    # --- Create DataLoaders ---
    # DataLoaders handle batching, shuffling, and multi-process data loading.
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=True # num_workers=0 for Windows compatibility, pin_memory for faster GPU transfer
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, # No need to shuffle validation data
        num_workers=0, pin_memory=True
    )

    # --- Get Environment Information ---
    # Create a dummy environment instance to get state and action dimensions
    env = gym.make(ENV_ID)
    state_dim = env.observation_space.shape[0] # Number of features in the state observation
    action_dim = env.action_space.n # Number of discrete actions
    env.close() # Close the dummy environment

    print(f"\nEnvironment: {ENV_ID}")
    print(f"State dimension: {state_dim}, Action dimension: {action_dim}")

    # --- Create Decision Transformer Model ---
    model = DecisionTransformer(
        state_dim=state_dim,
        action_dim=action_dim,
        embed_dim=DT_EMBED_DIM,
        num_layers=DT_N_LAYERS,
        num_heads=DT_N_HEADS,
        dropout=DT_DROPOUT,
        max_len=args.context_len, # Context length for the transformer
        max_timestep=train_dataset.max_timestep # Max timestep for timestep embeddings
    ).to(DEVICE) # Move model to the specified device

    # --- Multi-GPU Support ---
    # If multiple GPUs are available, wrap the model with DataParallel for distributed training
    if torch.cuda.device_count() > 1:
        model = DataParallel(model)
        print(f"Using {torch.cuda.device_count()} GPUs for training.")

    # --- Create Optimizer and Scheduler ---
    # AdamW optimizer is a popular choice for transformers, includes weight decay regularization
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=DT_WEIGHT_DECAY,
        betas=(0.9, 0.95) # AdamW beta parameters
    )

    # CosineAnnealingLR scheduler: Adjusts the learning rate during training following a cosine curve.
    # It starts with the initial LR, decreases to eta_min, then increases back.
    total_steps = len(train_loader) * args.epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=args.lr * 0.1 # Minimum learning rate
    )

    # --- Initialize Early Stopping ---
    early_stopping = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=EARLY_STOPPING_MIN_DELTA,
        verbose=True # Print messages about early stopping progress
    )

    # Calculate and print the total number of trainable parameters in the model
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal trainable model parameters: {num_params:,}")

    # --- Start Training ---
    print(f"\nStarting training for {args.epochs} epochs...")
    start_time = time.time() # Record training start time

    train_model(
        model, train_loader, val_loader, optimizer, scheduler,
        args.epochs, DEVICE, early_stopping, out_dir=args.out_dir
    )

    training_time = time.time() - start_time # Calculate total training duration
    print(f"\nTraining completed in {training_time:.1f} seconds.")

    # --- Final Evaluation ---
    print("\n" + "="*50)
    print("FINAL EVALUATION")
    print("="*50)

    # Evaluate the trained model on the environment
    mean_return, std_return = evaluate_model(
        model, ENV_ID, state_mean, state_std,
        num_episodes=EVAL_EPISODES, render=ENABLE_RENDERING,
        context_len=args.context_len
    )

    # --- Save Final Model ---
    final_save_path = os.path.join(args.out_dir, "final_model.pth")
    # Save the model's state dictionary, normalization statistics, configuration, and results.
    # This allows for loading and using the trained model later.
    torch.save({
        'model_state_dict': model.state_dict(),
        'state_mean': state_mean,
        'state_std': state_std,
        'config': { # Save model configuration for re-instantiation
            'state_dim': state_dim,
            'action_dim': action_dim,
            'embed_dim': DT_EMBED_DIM,
            'num_layers': DT_N_LAYERS,
            'num_heads': DT_N_HEADS,
            'dropout': DT_DROPOUT,
            'context_len': args.context_len,
            'max_timestep': train_dataset.max_timestep
        },
        'results': { # Save final evaluation results and training time
            'mean_return': mean_return,
            'std_return': std_return,
            'training_time': training_time
        }
    }, final_save_path)

    print(f"\nFinal model and training results saved to {final_save_path}")
    print("Training and evaluation pipeline complete!")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/trajectories.pkl", help="pickle: list of dicts with states/actions/rewards")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--context-len", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
