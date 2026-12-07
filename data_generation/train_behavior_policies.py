import os
import gymnasium as gym
import torch
import numpy as np
import pickle
from tqdm import trange, tqdm
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv  # Changed from SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback
import time
import psutil
import gc
import warnings
warnings.filterwarnings("ignore")

# Enable optimizations but be conservative with memory
torch.backends.cudnn.benchmark = True
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Create model output folder
os.makedirs("models", exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {device}")
if device == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name()}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory // 1024**3}GB")

class ProgressCallback(BaseCallback):
    """Lightweight callback for progress tracking without multiprocessing issues"""
    def __init__(self, pbar, check_freq=1000, verbose=0):
        super().__init__(verbose)
        self.pbar = pbar
        self.check_freq = check_freq
        self.episode_rewards = []
        self.episode_count = 0
        
    def _on_step(self) -> bool:
        # Update progress bar every step
        self.pbar.update(1)
        
        # Update stats less frequently to avoid overhead
        if self.num_timesteps % self.check_freq == 0:
            # Get recent episode rewards if available
            if hasattr(self.training_env, 'get_attr'):
                try:
                    episode_rewards = []
                    for env in self.training_env.get_attr('episode_rewards'):
                        if env:
                            episode_rewards.extend(env[-10:])  # Last 10 episodes per env
                    
                    if episode_rewards:
                        recent_mean = np.mean(episode_rewards)
                        self.pbar.set_postfix({
                            'Reward': f'{recent_mean:.1f}',
                            'RAM': f'{psutil.Process().memory_info().rss / 1024**3:.1f}GB'
                        })
                except:
                    pass  # Ignore errors in progress tracking
        
        return True

def make_env_simple(env_id="LunarLander-v3", seed=0):
    """Simple environment factory without multiprocessing complications"""
    def _init():
        env = gym.make(env_id)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init

def evaluate_model_simple(model, env_id="LunarLander-v3", n_eval_episodes=100, seed=0):
    """Simple evaluation without complex progress tracking"""
    eval_env = gym.make(env_id)
    eval_env.reset(seed=seed)
    
    episode_rewards = []
    
    print(f"🔍 Evaluating over {n_eval_episodes} episodes...")
    with tqdm(total=n_eval_episodes, desc="Evaluating", leave=False, ncols=80) as pbar:
        for episode in range(n_eval_episodes):
            obs, _ = eval_env.reset()
            done = False
            episode_reward = 0
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                done = terminated or truncated
                episode_reward += reward
            
            episode_rewards.append(episode_reward)
            
            if episode % 10 == 0:  # Update every 10 episodes
                pbar.set_postfix({'Mean': f'{np.mean(episode_rewards):.1f}'})
            pbar.update(1)
    
    eval_env.close()
    return np.mean(episode_rewards), np.std(episode_rewards)

def train_model_fixed(seed, steps, tag, env_id="LunarLander-v3", n_envs=4):
    """Fixed training function with better memory management"""
    print(f"\n🚀 Training [{tag}] model with seed {seed} for {steps:,} steps")
    
    # Set seeds
    set_random_seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Create environments using DummyVecEnv to avoid multiprocessing issues
    # Use fewer environments to reduce memory pressure
    n_envs = min(n_envs, 4)  # Limit to 4 environments max
    env_fns = [make_env_simple(env_id, seed + i) for i in range(n_envs)]
    env = DummyVecEnv(env_fns)
    
    print(f"   Using {n_envs} parallel environments")
    
    # Conservative PPO settings to avoid memory issues
    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        n_steps=1024 // n_envs,  # Reduce steps per environment
        batch_size=64,           # Smaller batch size
        gae_lambda=0.95,
        gamma=0.99,
        n_epochs=4,              # Fewer epochs to save memory
        learning_rate=3e-4,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        device=device,
        use_sde=False,
        policy_kwargs=dict(
            net_arch=[128, 128],  # Smaller network to save memory
            activation_fn=torch.nn.ReLU,
        )
    )
    
    # Train with progress bar
    print(f"   Training in progress...")
    with tqdm(total=steps, desc=f"Training {tag}_seed{seed}", 
              ncols=100, 
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
        
        callback = ProgressCallback(pbar)
        start_time = time.time()
        
        try:
            model.learn(
                total_timesteps=steps,
                callback=callback,
                progress_bar=False
            )
            training_time = time.time() - start_time
            print(f"\n⏱️  Training completed in {training_time:.1f}s ({steps/training_time:.0f} steps/sec)")
            
        except Exception as e:
            print(f"\n❌ Training failed: {e}")
            env.close()
            return None, None, None
    
    # Evaluate model
    try:
        mean_reward, std_reward = evaluate_model_simple(model, env_id, n_eval_episodes=100, seed=seed)
        print(f"🎯 Final Eval [{tag}] Seed {seed}: Return = {mean_reward:.2f} ± {std_reward:.2f}")
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        env.close()
        return None, None, training_time
    
    # Save model based on criteria
    save_model = False
    if tag == "bad" and mean_reward < 0:
        save_model = True
    elif tag == "medium" and 0 <= mean_reward <= 249:
        save_model = True
    elif tag == "good" and mean_reward > 249:
        save_model = True
    
    if save_model:
        try:
            print(f"💾 Saving model...")
            
            # Save only the ZIP file to avoid pickling issues
            zip_path = f"models/{tag}_policy_seed{seed}.zip"
            model.save(zip_path)
            print(f"✅ Model saved: {zip_path}")
            
            # Save summary separately
            summary = {
                'tag': tag,
                'seed': seed,
                'steps': steps,
                'mean_reward': mean_reward,
                'std_reward': std_reward,
                'training_time': training_time,
                'model_path': zip_path
            }
            summary_path = f"models/{tag}_summary_seed{seed}.txt"
            with open(summary_path, "w") as f:
                for key, value in summary.items():
                    f.write(f"{key}: {value}\n")
            print(f"✅ Summary saved: {summary_path}")
            
        except Exception as e:
            print(f"❌ Failed to save model: {e}")
            save_model = False
    else:
        print(f"❌ Model not saved: Return {mean_reward:.2f} not in desired range for '{tag}'")
    
    # Cleanup
    env.close()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    
    return mean_reward, std_reward, training_time

def train_single_model(seed, steps, tag):
    """Train a single model with proper error handling"""
    try:
        return train_model_fixed(seed, steps, tag)
    except Exception as e:
        print(f"❌ Failed to train {tag} model with seed {seed}: {e}")
        return None, None, None

def check_system_resources():
    """Check if system has enough resources"""
    memory = psutil.virtual_memory()
    print(f"💾 System Memory: {memory.total // 1024**3}GB total, {memory.available // 1024**3}GB available")
    
    if memory.available < 4 * 1024**3:  # Less than 4GB available
        print("⚠️  Warning: Low memory available. Consider closing other applications.")
    
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory
        print(f"🎮 GPU Memory: {gpu_memory // 1024**3}GB")

# Example usage function
def run_training_example():
    """Run training with conservative settings"""
    print("🚀 Starting PPO Training")
    print("=" * 50)
    
    # Check system resources first
    check_system_resources()
    
    # Conservative training configurations
    configs = [
        (42, 200_000, "bad"),      # Reduced steps
        (123, 300_000, "medium"),  
        (456, 500_000, "good"),    
    ]
    
    results = []
    for i, (seed, steps, tag) in enumerate(configs, 1):
        print(f"\n📋 Training Model {i}/{len(configs)}")
        print("-" * 30)
        
        mean_reward, std_reward, training_time = train_single_model(seed, steps, tag)
        
        if mean_reward is not None:
            results.append({
                'seed': seed,
                'steps': steps,
                'tag': tag,
                'mean_reward': mean_reward,
                'std_reward': std_reward,
                'training_time': training_time
            })
            print(f"✅ Model {i} completed successfully")
        else:
            print(f"❌ Model {i} failed")
        
        # Force cleanup between models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        print(f"💾 Memory after model {i}: {psutil.Process().memory_info().rss / 1024**3:.1f}GB")
    
    print("\n" + "=" * 50)
    print("🏁 Training Complete!")
    print(f"✅ Successfully trained: {len(results)}/{len(configs)} models")
    
    return results

if __name__ == "__main__":
    # Run the training
    results = run_training_example()
    
    # Print final summary
    if results:
        print("\n📊 Final Results:")
        for result in results:
            print(f"  {result['tag']} (seed {result['seed']}): {result['mean_reward']:.1f} ± {result['std_reward']:.1f}")
    
    print("\n🎉 Check the 'models/' directory for saved models!")