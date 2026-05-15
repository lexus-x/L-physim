"""
Training script for L-PhySim micro-simulator.
Trains only the 3.5K parameter module with frozen VLA backbone.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time

from l_physim import LatentPhysicsSimulator, CollisionAwareLoss


def generate_collision_dataset(num_samples=1000, latent_dim=768):
    """
    Generate synthetic collision dataset for training.
    In practice, replace with real robot trajectories.
    """
    print(f"Generating {num_samples} synthetic collision samples...")
    
    # Synthetic data: images, language, proprioception, actions, collision labels
    images = torch.randn(num_samples, 3, 224, 224)
    language = torch.randn(num_samples, 16, latent_dim)
    proprioception = torch.randn(num_samples, 7)  # 7-DoF joint angles
    actions = torch.randn(num_samples, 7)
    
    # Generate collision labels (30% positive samples)
    has_collision = (torch.rand(num_samples) < 0.3).float().unsqueeze(-1)
    
    return TensorDataset(images, language, proprioception, actions, has_collision)


def train_l_physim(
    vla_model,
    device='cuda',
    epochs=50,
    batch_size=32,
    lr=1e-3,
    latent_dim=768
):
    """
    Train L-PhySim micro-simulator.
    
    Args:
        vla_model: Frozen VLA backbone
        device: Training device
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        latent_dim: Latent dimension of VLA
    """
    
    # Initialize L-PhySim
    l_physim = LatentPhysicsSimulator(vla_model, latent_dim=latent_dim).to(device)
    
    # Generate dataset
    dataset = generate_collision_dataset(num_samples=1000, latent_dim=latent_dim)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Optimizer (only L-PhySim parameters)
    optimizer = torch.optim.Adam(l_physim.micro_sim_params(), lr=lr)
    criterion = CollisionAwareLoss(alpha=1.0, beta=0.5)
    
    # Gripper and target token indices (example for Octo)
    grip_token_indices = [10, 11, 12]  # Example indices
    target_token_indices = [50, 51, 52]  # Example indices
    
    print(f"Starting training for {epochs} epochs...")
    print(f"Trainable parameters: {sum(p.numel() for p in l_physim.micro_sim_params()):,}")
    
    start_time = time.time()
    
    for epoch in range(epochs):
        l_physim.train()
        total_loss = 0.0
        
        for batch_idx, (images, language, proprio, actions, has_coll) in enumerate(dataloader):
            images = images.to(device)
            language = language.to(device)
            proprio = proprio.to(device)
            actions = actions.to(device)
            has_coll = has_coll.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            a_pred, coll_score = l_physim(
                images, language, proprio,
                grip_token_indices, target_token_indices
            )
            
            # Compute loss
            loss = criterion(a_pred, actions, coll_score, has_coll)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        
        if (epoch + 1) % 10 == 0:
            elapsed = time.time() - start_time
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Time: {elapsed:.1f}s")
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    return l_physim


if __name__ == "__main__":
    # Mock VLA model for demonstration
    class MockVLA(nn.Module):
        def __init__(self):
            super().__init__()
            
        def forward(self, images, language, proprio):
            return torch.randn(images.shape[0], 7)
        
        def get_visual_tokens(self, images, language):
            return torch.randn(images.shape[0], 64, 768)
        
        def decode_action(self, tokens, language):
            return torch.randn(tokens.shape[0], 7)
    
    vla = MockVLA()
    
    # Train
    trained_model = train_l_physim(vla, device='cpu', epochs=50, batch_size=32)
    
    print("\nModel ready for deployment!")
    print("Save with: torch.save(trained_model.state_dict(), 'l_physim.pth')")
