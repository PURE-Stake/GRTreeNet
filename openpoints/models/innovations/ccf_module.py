"""
Competitive Collaboration Fusion Module (CCF)
Translated documentation.

Translated documentation.
Translated documentation.
Translated documentation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyFusion(nn.Module):
    """
    Translated documentation.
    Translated documentation.
    """
    def __init__(self, in_channels):
        super().__init__()
        
# Translated comment.
        self.point_mean = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, 1),
            nn.BatchNorm1d(in_channels),
            nn.ReLU()
        )
        self.point_var = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, 1),
            nn.Softplus() # Translated comment.
        )
        
# Translated comment.
        self.image_mean = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, 1),
            nn.BatchNorm1d(in_channels),
            nn.ReLU()
        )
        self.image_var = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, 1),
            nn.Softplus()
        )
        
    def forward(self, f_p, f_i):
        """
        Args:
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
            Translated documentation.
            Translated documentation.
        """
# Translated comment.
        mu_p = self.point_mean(f_p)
        sigma_p = self.point_var(f_p)
        
        mu_i = self.image_mean(f_i)
        sigma_i = self.image_var(f_i)
        
# Translated comment.
        w_p = 1.0 / (sigma_p + 1e-6)
        w_i = 1.0 / (sigma_i + 1e-6)
        
# Translated comment.
        f_fuse = (w_p * mu_p + w_i * mu_i) / (w_p + w_i + 1e-6)
        
        return f_fuse, sigma_p, sigma_i
    
    def uncertainty_loss(self, sigma_p, sigma_i, lambda_reg=0.1):
        """
        Translated documentation.
        Translated documentation.
        """
        loss = lambda_reg * (torch.log(sigma_p + 1e-6).mean() + 
                            torch.log(sigma_i + 1e-6).mean())
        return loss


class CrossAttentionBleed(nn.Module):
    """
    Translated documentation.
    Translated documentation.
    """
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        
# Translated comment.
        self.cross_p2i = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        
# Translated comment.
        self.cross_i2p = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        
# Translated comment.
        self.gate = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        
        # Layer Norm
        self.norm_p = nn.LayerNorm(dim)
        self.norm_i = nn.LayerNorm(dim)
        
    def forward(self, f_p, f_i):
        """
        Args:
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
            Translated documentation.
        """
# Translated comment.
        f_p = f_p.transpose(1, 2)
        f_i = f_i.transpose(1, 2)
        
# Translated comment.
        hurt_i, _ = self.cross_p2i(f_i, f_p, f_p) # Translated comment.
        hurt_i = self.norm_i(hurt_i + f_i) # Translated comment.
        
# Translated comment.
        hurt_p, _ = self.cross_i2p(f_p, f_i, f_i) # Translated comment.
        hurt_p = self.norm_p(hurt_p + f_p) # Translated comment.
        
# Translated comment.
        gate_input = torch.cat([f_p, f_i], dim=-1)  # [B, N, 2C]
        g = self.gate(gate_input)  # [B, N, C]
        
# Translated comment.
        f_fuse = g * hurt_p + (1 - g) * hurt_i
        
# Translated comment.
        f_fuse = f_fuse.transpose(1, 2)
        
        return f_fuse, g
    
    def gate_sparsity_loss(self, gate_value, lambda_sparse=0.1):
        """
        Translated documentation.
        Translated documentation.
        """
# Translated comment.
        loss = lambda_sparse * torch.abs(gate_value - 0.5).mean()
        return loss


class CCFModule(nn.Module):
    """
    Competitive Collaboration Fusion Module
    Translated documentation.
    
    Translated documentation.
    """
    def __init__(self, in_channels, fusion_type='uncertainty', num_heads=8):
        """
        Args:
            Translated documentation.
            fusion_type: 'uncertainty' | 'cross_attention' | 'both'
            Translated documentation.
        """
        super().__init__()
        self.fusion_type = fusion_type
        
# Translated comment.
        if fusion_type in ['uncertainty', 'both']:
            self.uncertainty_fusion = UncertaintyFusion(in_channels)
        
# Translated comment.
        if fusion_type in ['cross_attention', 'both']:
            self.cross_attention = CrossAttentionBleed(in_channels, num_heads)
        
# Translated comment.
        if fusion_type == 'both':
            self.final_fusion = nn.Sequential(
                nn.Conv1d(in_channels * 2, in_channels, 1),
                nn.BatchNorm1d(in_channels),
                nn.ReLU()
            )
        
    def forward(self, f_p, f_i, return_aux=False):
        """
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
            Translated documentation.
        """
        aux_dict = {}
        
        if self.fusion_type == 'uncertainty':
            f_fuse, sigma_p, sigma_i = self.uncertainty_fusion(f_p, f_i)
            aux_dict['sigma_p'] = sigma_p
            aux_dict['sigma_i'] = sigma_i
            
        elif self.fusion_type == 'cross_attention':
            f_fuse, gate = self.cross_attention(f_p, f_i)
            aux_dict['gate'] = gate
            
        elif self.fusion_type == 'both':
# Translated comment.
            f_unc, sigma_p, sigma_i = self.uncertainty_fusion(f_p, f_i)
            aux_dict['sigma_p'] = sigma_p
            aux_dict['sigma_i'] = sigma_i
            
# Translated comment.
            f_cross, gate = self.cross_attention(f_p, f_i)
            aux_dict['gate'] = gate
            
# Translated comment.
            f_fuse = self.final_fusion(torch.cat([f_unc, f_cross], dim=1))
        
        if return_aux:
            return f_fuse, aux_dict
        return f_fuse
    
    def compute_fusion_loss(self, aux_dict, lambda_unc=0.1, lambda_gate=0.1):
        """
        Translated documentation.
        """
        loss = 0.0
        
# Translated comment.
        if 'sigma_p' in aux_dict and 'sigma_i' in aux_dict:
            unc_loss = self.uncertainty_fusion.uncertainty_loss(
                aux_dict['sigma_p'], aux_dict['sigma_i'], lambda_unc
            )
            loss += unc_loss
        
# Translated comment.
        if 'gate' in aux_dict:
            gate_loss = self.cross_attention.gate_sparsity_loss(
                aux_dict['gate'], lambda_gate
            )
            loss += gate_loss
        
        return loss


class ModalityAdapter(nn.Module):
    """
    Translated documentation.
    Translated documentation.
    """
    def __init__(self, in_channels):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, 1),
            nn.BatchNorm1d(in_channels),
            nn.ReLU(),
            nn.Conv1d(in_channels, in_channels, 1),
            nn.BatchNorm1d(in_channels),
            nn.ReLU()
        )
        
    def forward(self, f_p):
        """
        Translated documentation.
        """
        f_pseudo_image = self.adapter(f_p)
        return f_pseudo_image
