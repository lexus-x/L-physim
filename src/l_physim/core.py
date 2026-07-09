"""
L-PhySim: Latent Physics Simulator for VLA Models
Core implementation of the micro-simulator module.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentPhysicsSimulator(nn.Module):
    """
    A lightweight micro-simulator that operates in the latent token space
    to correct hallucinated actions before decoding.
    
    Parameters:
        vla_model: Frozen VLA backbone (Octo, RT-2, etc.)
        latent_dim: Dimension of VLA latent space (default: 768 for Octo-base)
        lambda_corr: Correction strength hyperparameter (default: 0.8)
    """
    
    def __init__(self, vla_model, latent_dim=768, lambda_corr=0.8):
        super().__init__()
        self.vla = vla_model
        self.latent_dim = latent_dim
        self.lambda_corr = lambda_corr
        
        # Freeze VLA weights
        for param in self.vla.parameters():
            param.requires_grad = False
        
        # Projection MLP: action -> latent space
        self.mlp_proj = nn.Sequential(
            nn.Linear(7, 64),  # Assuming 7-DoF action
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        
        # Dynamics MLP: (action_latent, grip_tokens) -> delta_latent
        self.mlp_dyn = nn.Sequential(
            nn.Linear(latent_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        # Collision scoring vector
        self.collision_vector = nn.Parameter(torch.randn(latent_dim))
        
    def micro_sim_params(self):
        """Return only trainable parameters (excludes frozen VLA)."""
        return list(self.mlp_proj.parameters()) + \
               list(self.mlp_dyn.parameters()) + \
               [self.collision_vector]
    
    def forward(self, images, language, proprioception, grip_token_indices, target_token_indices):
        """
        Forward pass with latent physics simulation.
        
        Args:
            images: Input image tensor
            language: Language token embeddings
            proprioception: Proprioceptive state (joint angles, gripper state)
            grip_token_indices: Indices of gripper-related tokens in V
            target_token_indices: Indices of target object tokens in V
            
        Returns:
            Corrected action tensor
        """
        # Get provisional action from frozen VLA
        with torch.no_grad():
            a_prop = self.vla(images, language, proprioception)
        
        # Get visual tokens from VLA encoder (hook into intermediate layer)
        V = self.vla.get_visual_tokens(images, language)
        
        # Extract relevant token subsets
        V_grip = V[:, grip_token_indices, :]  # [B, k, d]
        V_target = V[:, target_token_indices, :]  # [B, m, d]
        
        # 1. Project action to latent space
        h_act = self.mlp_proj(a_prop)  # [B, d]
        
        # 2. Predict latent dynamics
        # Concatenate action latent with gripper tokens (mean pooled)
        h_grip = V_grip.mean(dim=1)  # [B, d]
        h_concat = torch.cat([h_act, h_grip], dim=-1)  # [B, 2d]
        
        delta_V_hat = self.mlp_dyn(h_concat)  # [B, d]
        delta_V_hat = delta_V_hat.unsqueeze(1).expand_as(V_grip)  # [B, k, d]
        
        # 3. Compute collision score
        V_target_mean = V_target.mean(dim=1)  # [B, d]
        diff = F.relu(delta_V_hat - V_target_mean.unsqueeze(1))  # [B, k, d]
        collision_score = torch.sigmoid((diff * self.collision_vector).sum(dim=-1))  # [B, k]
        c = collision_score.mean(dim=1, keepdim=True)  # [B, 1]
        
        # 4. Apply token correction
        V_grip_corrected = V_grip - self.lambda_corr * c.unsqueeze(-1) * delta_V_hat
        
        # Replace corrected tokens back into full token sequence
        V_corrected = V.clone()
        V_corrected[:, grip_token_indices, :] = V_grip_corrected
        
        # Decode final action from corrected tokens
        a_final = self.vla.decode_action(V_corrected, language)
        
        return a_final, c


class CollisionAwareLoss(nn.Module):
    """
    Composite loss function combining action MSE and collision penalty.
    """
    
    def __init__(self, alpha=1.0, beta=0.5):
        super().__init__()
        self.alpha = alpha  # Action loss weight
        self.beta = beta    # Collision loss weight
        
    def forward(self, a_pred, a_target, collision_score, has_collision):
        """
        Args:
            a_pred: Predicted action
            a_target: Ground truth action
            collision_score: Predicted collision probability [B, 1]
            has_collision: Binary ground truth collision label [B, 1]
        """
        # Action reconstruction loss
        loss_action = F.mse_loss(a_pred, a_target)
        
        # Collision prediction loss (binary cross-entropy)
        loss_collision = F.binary_cross_entropy(collision_score.squeeze(), has_collision.float())
        
        return self.alpha * loss_action + self.beta * loss_collision
