import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import matplotlib.pyplot as plt
import pandas as pd
from typing import Tuple, List, Optional, Dict, Any
import logging
from dataclasses import dataclass
import json
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    """
    Configuration parameters for training.
    
    These parameters correspond to the learning parameters discussed in Chapter 1:
    - episodes: Number of training episodes (Section 1.3.2)
    - batch_size: Size of mini-batch for experience replay (Section 1.4.1)
    - learning_rate: Step size for gradient descent (Equation 1.12)
    - gamma: Discount factor for future rewards (Equation 1.5)
    - epsilon_start: Initial exploration rate (Section 1.3.1)
    - epsilon_min: Minimum exploration rate
    - epsilon_decay: Rate of exploration decay
    - target_update_frequency: How often to update target network (Section 1.4.2)
    - memory_size: Size of experience replay buffer (Section 1.4.1)
    """
    episodes: int = 1000
    batch_size: int = 32
    learning_rate: float = 0.001
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995
    target_update_frequency: int = 10
    memory_size: int = 2000

class PricingEnv:
    """
    Simulates an e-commerce market for dynamic pricing with a single retailer.
    
    This environment implements the dynamic pricing model discussed in Chapter 1:
    - State space: [demand, competitor_price, time] (Section 1.2.1)
    - Action space: Discrete prices [10, 15, 20] (Section 1.2.2)
    - Reward: Revenue = price * demand (Equation 1.1)
    
    The demand function follows Equation 1.2 from Chapter 1:
    D(p) = D_base - β*p + κ*p_comp + ε
    where:
    - D_base: Base demand level
    - β: Price sensitivity coefficient
    - κ: Competitor price influence coefficient
    - ε: Random demand adjustment
    
    Attributes:
        prices (List[float]): Possible prices the retailer can set
        demand_base (float): Base demand level (D_base in Equation 1.2)
        beta (float): Price sensitivity coefficient (β in Equation 1.2)
        kappa (float): Competitor price influence coefficient (κ in Equation 1.2)
        max_steps (int): Maximum steps per episode
        state (Optional[np.ndarray]): Current state vector
        step_count (int): Current time step
        dataset (Optional[pd.DataFrame]): Historical pricing data
        dataset_index (int): Current index in the dataset
    """
    def __init__(self, dataset_path: str = "pricing_data.csv"):
        self.prices = [10, 15, 20]  # Possible prices the retailer can set
        self.demand_base = 100      # Base demand (D_base in Equation 1.2)
        self.beta = 0.5             # Price sensitivity (β in Equation 1.2)
        self.kappa = 0.2            # Competitor price influence (κ in Equation 1.2)
        self.max_steps = 100        # Maximum steps per episode
        self.state = None           # Current state
        self.step_count = 0         # Current time step
        self.dataset = None         # Historical data
        self.dataset_index = 0      # Current data index
        
        try:
            self.dataset = pd.read_csv(dataset_path)
            logger.info(f"Successfully loaded dataset from {dataset_path}")
        except FileNotFoundError:
            logger.warning(f"Dataset not found at {dataset_path}. Using random values instead.")
        except Exception as e:
            logger.error(f"Error loading dataset: {str(e)}")
            raise

    def reset(self) -> np.ndarray:
        """Reset the environment to initial state."""
        self.state = [self.demand_base, 15, 0]  # Initial demand, competitor price, time
        self.step_count = 0
        self.dataset_index = 0
        return np.array(self.state)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Take an action and return next state, reward, and done flag.
        
        Implements the state transition and reward function from Chapter 1:
        - State transition: Updates demand based on Equation 1.2
        - Reward: Calculates revenue as per Equation 1.1
        
        Args:
            action (int): Index of the selected price action
            
        Returns:
            Tuple[np.ndarray, float, bool]: Next state, reward, and done flag
        """
        if not 0 <= action < len(self.prices):
            raise ValueError(f"Invalid action {action}. Must be between 0 and {len(self.prices)-1}")
            
        price = self.prices[action]
        
        # Get competitor price and demand adjustment
        if self.dataset is not None and self.dataset_index < len(self.dataset):
            comp_price = self.dataset.iloc[self.dataset_index]['competitor_price']
            demand_adjustment = self.dataset.iloc[self.dataset_index]['demand_adjustment']
            self.dataset_index += 1
        else:
            comp_price = np.random.uniform(10, 20)
            demand_adjustment = np.random.normal(0, 5)
            
        # Calculate demand using Equation 1.2: D(p) = D_base - β*p + κ*p_comp + ε
        demand = max(0, self.demand_base - self.beta * price + self.kappa * comp_price + demand_adjustment)
        
        # Calculate reward using Equation 1.1: R = p * D(p)
        reward = price * demand
        
        self.step_count += 1
        self.state = [demand, comp_price, self.step_count]
        done = self.step_count >= self.max_steps
        
        return np.array(self.state), reward, done

class DQN(nn.Module):
    """
    Deep Q-Network for approximating Q-values.
    
    Implements the Q-value approximation discussed in Section 1.4.2:
    - Input: State vector [demand, competitor_price, time]
    - Output: Q-values for each possible action (price)
    
    The network architecture follows the deep Q-learning approach described in Chapter 1:
    - Three fully connected layers
    - ReLU activation functions
    - Output layer provides Q-value estimates for each action
    """
    def __init__(self, state_size: int, action_size: int):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    """
    DQN agent with experience replay and target network.
    
    Implements the DQN algorithm described in Section 1.4:
    - Experience replay buffer (Section 1.4.1)
    - Target network for stable Q-value estimation (Section 1.4.2)
    - Epsilon-greedy exploration (Section 1.3.1)
    - Q-learning update rule (Equation 1.12)
    
    The agent follows the training process outlined in Chapter 1:
    1. Collect experience (s, a, r, s')
    2. Store in replay buffer
    3. Sample mini-batch
    4. Update Q-network using target network
    5. Periodically update target network
    """
    def __init__(self, state_size: int, action_size: int, config: TrainingConfig):
        self.state_size = state_size
        self.action_size = action_size
        self.config = config
        
        self.memory = deque(maxlen=config.memory_size)
        self.gamma = config.gamma
        self.epsilon = config.epsilon_start
        self.epsilon_min = config.epsilon_min
        self.epsilon_decay = config.epsilon_decay
        
        self.model = DQN(state_size, action_size)
        self.target_model = DQN(state_size, action_size)
        self.target_model.load_state_dict(self.model.state_dict())
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.loss_fn = nn.MSELoss()
        
        # Training metrics
        self.episode_rewards = []
        self.episode_losses = []
        
    def remember(self, state: np.ndarray, action: int, reward: float, 
                next_state: np.ndarray, done: bool) -> None:
        """Store experience in replay memory (Section 1.4.1)."""
        self.memory.append((state, action, reward, next_state, done))
        
    def act(self, state: np.ndarray) -> int:
        """
        Select action using epsilon-greedy policy (Section 1.3.1).
        
        With probability ε, selects a random action (exploration)
        With probability 1-ε, selects the action with highest Q-value (exploitation)
        """
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
            
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state)
        return np.argmax(q_values.cpu().data.numpy())
        
    def replay(self, batch_size: int) -> float:
        """
        Train the model using a random sample from memory.
        
        Implements the Q-learning update rule (Equation 1.12):
        Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]
        
        where:
        - α: learning rate
        - γ: discount factor
        - r: immediate reward
        - s': next state
        - a': next action
        """
        if len(self.memory) < batch_size:
            return 0.0
            
        minibatch = random.sample(self.memory, batch_size)
        total_loss = 0.0
        
        for state, action, reward, next_state, done in minibatch:
            state = torch.FloatTensor(state).unsqueeze(0)
            next_state = torch.FloatTensor(next_state).unsqueeze(0)
            
            # Calculate target Q-value using target network
            target = reward
            if not done:
                target = reward + self.gamma * torch.max(self.target_model(next_state)).item()
                
            # Get current Q-value estimates
            target_f = self.model(state).clone().detach()
            target_f[0][action] = target
            
            # Update Q-network using gradient descent
            self.optimizer.zero_grad()
            output = self.model(state)
            loss = self.loss_fn(output, target_f)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        return total_loss / batch_size
        
    def update_target_model(self) -> None:
        """Update target network with policy network weights (Section 1.4.2)."""
        self.target_model.load_state_dict(self.model.state_dict())
        
    def save_model(self, path: str) -> None:
        """Save the model and training configuration."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'epsilon': self.epsilon
        }, path)
        logger.info(f"Model saved to {path}")
        
    def load_model(self, path: str) -> None:
        """Load a saved model and configuration."""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.config = checkpoint['config']
        self.epsilon = checkpoint['epsilon']
        logger.info(f"Model loaded from {path}")

def dqn_training(env: PricingEnv, config: TrainingConfig) -> Dict[str, List[float]]:
    """
    Train the DQN agent and return training metrics.
    
    Implements the training process described in Chapter 1:
    1. Initialize agent and environment
    2. For each episode:
       a. Reset environment
       b. For each step:
          - Select action using epsilon-greedy policy
          - Execute action and observe reward
          - Store experience in replay buffer
          - Update Q-network using experience replay
          - Periodically update target network
    3. Track and return training metrics
    """
    agent = DQNAgent(state_size=3, action_size=len(env.prices), config=config)
    metrics = {
        'rewards': [],
        'losses': [],
        'epsilons': []
    }
    
    for e in range(config.episodes):
        state = env.reset()
        total_reward = 0
        episode_loss = 0
        steps = 0
        
        for _ in range(env.max_steps):
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            
            if len(agent.memory) > config.batch_size:
                loss = agent.replay(config.batch_size)
                episode_loss += loss
                steps += 1
                
            if done:
                break
                
        if steps > 0:
            episode_loss /= steps
            
        metrics['rewards'].append(total_reward)
        metrics['losses'].append(episode_loss)
        metrics['epsilons'].append(agent.epsilon)
        
        if e % config.target_update_frequency == 0:
            agent.update_target_model()
            
        if e % 10 == 0:
            logger.info(f"Episode {e}/{config.episodes} - Reward: {total_reward:.2f} - Loss: {episode_loss:.4f} - Epsilon: {agent.epsilon:.3f}")
            
    return metrics

def plot_metrics(metrics: Dict[str, List[float]], save_path: str = 'training_metrics.png') -> None:
    """
    Plot training metrics and save to file.
    
    Visualizes the learning progress discussed in Chapter 1:
    - Episode rewards: Shows convergence of the policy
    - Training loss: Shows stability of Q-value learning
    - Exploration rate: Shows the balance between exploration and exploitation
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
    
    # Plot rewards
    ax1.plot(metrics['rewards'])
    ax1.set_title('Episode Rewards')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    
    # Plot losses
    ax2.plot(metrics['losses'])
    ax2.set_title('Training Loss')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Average Loss')
    
    # Plot epsilon
    ax3.plot(metrics['epsilons'])
    ax3.set_title('Exploration Rate (Epsilon)')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Epsilon')
    
    plt.tight_layout()
    plt.savefig(save_path)
    logger.info(f"Training metrics plot saved to {save_path}")
    plt.close()

def main():
    """
    Main execution function.
    
    Implements the complete training pipeline described in Chapter 1:
    1. Initialize environment and configuration
    2. Train the DQN agent
    3. Visualize and save results
    4. Save the trained model and configuration
    """
    # Initialize environment and configuration
    env = PricingEnv(dataset_path="pricing_data.csv")
    config = TrainingConfig()
    
    # Train the agent
    logger.info("Starting DQN training...")
    metrics = dqn_training(env, config)
    
    # Plot and save results
    plot_metrics(metrics)
    
    # Save final model
    agent = DQNAgent(state_size=3, action_size=len(env.prices), config=config)
    agent.save_model('models/final_model.pth')
    
    # Save training configuration
    config_dict = {k: v for k, v in config.__dict__.items()}
    with open('models/training_config.json', 'w') as f:
        json.dump(config_dict, f, indent=4)
    
    logger.info("Training complete!")

if __name__ == "__main__":
    main()