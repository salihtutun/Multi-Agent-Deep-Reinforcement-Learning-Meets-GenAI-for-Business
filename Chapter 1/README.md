# Dynamic Pricing with Deep Reinforcement Learning

This project implements a Deep Q-Network (DQN) for dynamic pricing in an e-commerce environment. It's based on Chapter 1 of the book, demonstrating how reinforcement learning can be used for optimal pricing strategies.

## Project Structure

```
.
├── code/
│   ├── main.py              # Main implementation of DQN and pricing environment
│   └── pricing_data.csv     # Generated pricing data
├── models/                  # Directory for saved models
│   ├── final_model.pth      # Trained model weights
│   └── training_config.json # Training configuration
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Setup

### Prerequisites
- Python 3.10 (Download from https://www.python.org/downloads/release/python-3109/)
  - Make sure to check "Add Python to PATH" during installation
- pip (Python package installer)
- A virtual environment (recommended)

### Installation Steps

1. **Install Python 3.10**
   - Download Python 3.10.9 from: https://www.python.org/downloads/release/python-3109/
   - Run the installer
   - Check "Add Python to PATH"
   - Click "Install Now"

2. **Create and Activate Virtual Environment**
   ```bash
   # Create virtual environment
   python -m venv venv
   
   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   # First install build tools
   python -m pip install --upgrade pip setuptools wheel
   
   # Install PyTorch
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   
   # Then install other project dependencies
   pip install -r requirements.txt
   ```

4. **Verify Installation**
   ```bash
   python -c "import torch; print(torch.__version__); import numpy; import pandas; print('All dependencies installed successfully!')"
   ```

### Alternative Installation Methods

If you encounter issues with the standard installation:

1. **Install PyTorch Separately**
   ```bash
   # For CPU-only installation (recommended):
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   
   # For CUDA support (if you have an NVIDIA GPU):
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Install Dependencies One by One**
   ```bash
   pip install numpy
   pip install pandas
   pip install matplotlib
   pip install scikit-learn
   pip install tqdm
   pip install seaborn
   ```

## Usage

### Train the DQN Model

Run the main training script:

```bash
python code/main.py
```

This will:
- Initialize the pricing environment
- Train the DQN agent
- Save the trained model to `models/final_model.pth`
- Save training metrics and configuration
- Generate training progress visualizations

## Understanding the Code

### Pricing Environment (`PricingEnv` class)

The environment simulates an e-commerce market with:
- State: [demand, competitor_price, time]
- Actions: Discrete prices [10, 15, 20]
- Reward: Revenue = price * demand

The demand function follows:
```
D(p) = D_base - β*p + κ*p_comp + ε
```

### DQN Implementation

The implementation includes:
- Experience replay buffer
- Target network for stable Q-value estimation
- Epsilon-greedy exploration
- Q-learning update rule

### Training Process

1. Initialize environment and agent
2. For each episode:
   - Reset environment
   - For each step:
     - Select action using epsilon-greedy policy
     - Execute action and observe reward
     - Store experience in replay buffer
     - Update Q-network using experience replay
     - Periodically update target network
3. Track and save training metrics

## Output Files

- `models/final_model.pth`: Trained model weights
- `models/training_config.json`: Training configuration
- `pricing_data_patterns.png`: Visualization of pricing data patterns
- `training_metrics.png`: Visualization of training progress

## Key Parameters

The training configuration includes:
- Number of episodes: 1000
- Batch size: 32
- Learning rate: 0.001
- Discount factor (γ): 0.95
- Initial exploration rate (ε): 1.0
- Minimum exploration rate: 0.01
- Exploration decay: 0.995
- Target network update frequency: 10
- Memory size: 2000

## Troubleshooting

### Common Issues and Solutions

1. **Python Version Issues**
   - If you're using Python 3.12, uninstall it and install Python 3.10.9 instead
   - Make sure to check "Add Python to PATH" during installation
   - Verify Python version: `python --version`

2. **ModuleNotFoundError: No module named 'torch._C'**
   - This usually means PyTorch wasn't installed correctly
   - Try these steps:
     1. Uninstall PyTorch: `pip uninstall torch torchvision torchaudio`
     2. Install PyTorch using the specific command for your system:
        ```bash
        # For CPU-only:
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ```

3. **Virtual Environment Issues**
   - If using a virtual environment, make sure it's activated
   - Try recreating the virtual environment:
     ```bash
     deactivate
     rm -rf venv
     python -m venv venv
     venv\Scripts\activate
     ```

## Contributing

Feel free to:
- Report bugs
- Suggest improvements
- Add new features
- Improve documentation

## License

This project is licensed under the MIT License - see the LICENSE file for details. 