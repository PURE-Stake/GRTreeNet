"""
Geometry-Template-Enhanced Analytic Prior Module (GTAP)
Translated documentation.

Translated documentation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class RubberTreeTemplate:
    """Translated documentation."""
    def __init__(self, h=15.0, r0=0.2, alpha=22.5, beta=45.0):
        """
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
        """
        self.h = h
        self.r0 = r0
        self.alpha = np.deg2rad(alpha)
        self.beta = np.deg2rad(beta)
        
    def generate_template_points(self, n_trunk=128, n_crown=896):
        """Translated documentation."""
        points = []
        
# Translated comment.
        trunk_z = np.linspace(0, self.h, n_trunk)
        trunk_r = np.ones_like(trunk_z) * self.r0
        for z, r in zip(trunk_z, trunk_r):
            theta = np.random.uniform(0, 2*np.pi, 8)
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            z_arr = np.ones_like(x) * z
            points.append(np.stack([x, y, z_arr], axis=1))
        
# Translated comment.
        crown_base_z = self.h * 0.6
        crown_top_z = self.h
        crown_r_max = self.h * np.tan(self.alpha)
        
        for _ in range(n_crown // 8):
            z = np.random.uniform(crown_base_z, crown_top_z)
            r_ratio = (z - crown_base_z) / (crown_top_z - crown_base_z)
            r = crown_r_max * (1 - r_ratio * 0.3) # Translated comment.
            
            theta = np.random.uniform(0, 2*np.pi, 8)
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            z_arr = np.ones_like(x) * z
            points.append(np.stack([x, y, z_arr], axis=1))
        
        template = np.concatenate(points, axis=0)
        return torch.from_numpy(template).float()


class EmbeddedDeformationGraph:
    """Translated documentation."""
    def __init__(self, control_node_spacing=1.0):
        self.spacing = control_node_spacing
        
    def coarse_align(self, template, target):
        """Translated documentation."""
# Translated comment.
        template_center = template.mean(dim=0, keepdim=True)
        target_center = target.mean(dim=0, keepdim=True)
        
        aligned_template = template - template_center + target_center
        return aligned_template
    
    def fine_deform(self, template, target, n_iter=20):
        """Translated documentation."""
# Translated comment.
        aligned = self.coarse_align(template, target)
        
# Translated comment.
        for _ in range(n_iter):
# Translated comment.
            dist = torch.cdist(aligned, target)
            nearest_idx = dist.argmin(dim=1)
            nearest_points = target[nearest_idx]
            
# Translated comment.
            delta = nearest_points - aligned
# Translated comment.
            trunk_mask = aligned[:, 2] < (aligned[:, 2].max() * 0.6)
            delta[trunk_mask, :2] *= 0.1 # Translated comment.
            
            aligned = aligned + delta * 0.1 # Translated comment.
        
        return aligned


class GeoGraphConv(nn.Module):
    """Translated documentation."""
    def __init__(self, in_channels, out_channels=1, k=16):
        super().__init__()
        self.k = k
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels * 2 + 3, 64, 1),  # +3 for geometric features
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, out_channels, 1),
            nn.Sigmoid() # Translated comment.
        )
        
    def knn(self, x, k):
        """Translated documentation."""
        inner = -2 * torch.matmul(x.transpose(2, 1), x)
        xx = torch.sum(x**2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)
        idx = pairwise_distance.topk(k=k, dim=-1)[1]
        return idx
    
    def get_graph_feature(self, x, k=16, idx=None):
        """Translated documentation."""
        batch_size = x.size(0)
        num_points = x.size(2)
        x = x.view(batch_size, -1, num_points)
        
        if idx is None:
            idx = self.knn(x, k=k)
        
        device = x.device
        idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        
        _, num_dims, _ = x.size()
        x = x.transpose(2, 1).contiguous()
        feature = x.view(batch_size * num_points, -1)[idx, :]
        feature = feature.view(batch_size, num_points, k, num_dims)
        x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
        
        feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()
        return feature
    
    def forward(self, x, pos):
        """
        Args:
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
        """
# Translated comment.
        batch_size, _, num_points = x.size()
        
# Translated comment.
        idx = self.knn(pos.transpose(2, 1), k=self.k)  # [B, N, k]
        
# Translated comment.
        x = self.get_graph_feature(x, k=self.k, idx=idx)  # [B, C*2, N, k]
        
# Translated comment.
# Translated comment.
        pos_t = pos.transpose(1, 2)  # [B, 3, N]
        
# Translated comment.
        idx_flat = idx.view(batch_size, -1)  # [B, N*k]
        idx_flat_expanded = idx_flat.unsqueeze(1).expand(-1, 3, -1)  # [B, 3, N*k]
        
# Translated comment.
        pos_neighbors_flat = torch.gather(pos_t, 2, idx_flat_expanded)  # [B, 3, N*k]
        pos_neighbors = pos_neighbors_flat.view(batch_size, 3, num_points, self.k)  # [B, 3, N, k]
        
# Translated comment.
        pos_expanded = pos.transpose(1, 2).unsqueeze(3)  # [B, 3, N, 1]
        geo_feat = pos_neighbors - pos_expanded  # [B, 3, N, k]
        
        x = torch.cat([x, geo_feat], dim=1)
        
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        x = x.max(dim=-1)[0]  # [B, 1, N]
        return x.squeeze(1)  # [B, N]


class GTAPModule(nn.Module):
    """
    Geometry-Template-Enhanced Analytic Prior Module
    Translated documentation.
    """
    def __init__(self, in_channels, template_params=None, use_deformation=True, 
                 use_R_conf=True, R_sigma=1.0, r_conf_weight=1.0):
        super().__init__()
        self.use_deformation = use_deformation
        self.use_R_conf = use_R_conf
        self.R_sigma = R_sigma
        
# Translated comment.
        if template_params is None:
            template_params = {'h': 15.0, 'r0': 0.2, 'alpha': 22.5, 'beta': 45.0}
        self.template_generator = RubberTreeTemplate(**template_params)
        
# Translated comment.
        if use_deformation:
            self.deformation_graph = EmbeddedDeformationGraph(control_node_spacing=1.0)
        
# Translated comment.
        self.geo_conv = GeoGraphConv(in_channels, out_channels=1, k=16)
        
# Translated comment.
        self.alpha = nn.Parameter(torch.tensor(0.5))
        
# Translated comment.
        if self.use_R_conf:
            self.r_conf_weight = nn.Parameter(torch.tensor(r_conf_weight).clamp(0.0, 1.0))
        
    def compute_R_conf(self, pos, template):
        """
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
        
        Returns:
            Translated documentation.
        """
        batch_size, num_points, _ = pos.size()
        device = pos.device
        
# Translated comment.
        template = template.to(device)
        
# Translated comment.
        R_conf_list = []
        for b in range(batch_size):
            # [N, M]
            dist = torch.cdist(pos[b], template.unsqueeze(0)).squeeze(0)
            # [N]
            min_dist = dist.min(dim=1)[0]
            
# Translated comment.
            min_dist = torch.clamp(min_dist, 0, 10 * self.R_sigma)
            
# Translated comment.
            r_conf = torch.exp(-min_dist / self.R_sigma)
            R_conf_list.append(r_conf)
        
        R_conf = torch.stack(R_conf_list, dim=0)  # [B, N]
        return R_conf
    
    def forward(self, x, pos, return_aux=False):
        """
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
            Translated documentation.
                Translated documentation.
                Translated documentation.
                Translated documentation.
                Translated documentation.
                Translated documentation.
        """
        batch_size, _, num_points = x.size()
        
# Translated comment.
        geo_confidence = self.geo_conv(x, pos)  # [B, N]
        
# Translated comment.
        R_conf = None
        if self.use_R_conf and self.use_deformation:
# Translated comment.
            template = self.template_generator.generate_template_points()
            template = template.to(pos.device) # Translated comment.
            
# Translated comment.
            aligned_template = self.deformation_graph.fine_deform(template, pos[0])
            
# Translated comment.
            R_conf = self.compute_R_conf(pos, aligned_template)  # [B, N]
            
# Translated comment.
# Translated comment.
# Translated comment.
# Translated comment.
            combined_conf = (1 - self.r_conf_weight) * geo_confidence + self.r_conf_weight * R_conf
        else:
# Translated comment.
            combined_conf = geo_confidence
        
# Translated comment.
        geo_feat = combined_conf.unsqueeze(1) * x  # [B, C, N]
        
# Translated comment.
        alpha_weighted = torch.sigmoid(self.alpha) * combined_conf.unsqueeze(1)  # [B, 1, N]
        
# Translated comment.
        feat_out = alpha_weighted * x + (1 - alpha_weighted) * geo_feat  # [B, C, N]
        
        if return_aux:
            aux_dict = {
                'geo_confidence': geo_confidence,
                'R_conf': R_conf,
                'combined_conf': combined_conf,
                'alpha_weighted': alpha_weighted
            }
            return feat_out, aux_dict
        
        return feat_out
    
    def get_fusion_weight(self, x, pos):
        """Translated documentation."""
# Translated comment.
        _, aux_dict = self.forward(x, pos, return_aux=True)
        
# Translated comment.
        alpha_weighted = aux_dict['alpha_weighted']  # [B, 1, N]
        
        return alpha_weighted
    
    def estimate_local_density(self, pos, k=16):
        """Translated documentation."""
        batch_size, num_points, _ = pos.size()
        
# Translated comment.
        dist = torch.cdist(pos, pos)  # [B, N, N]
        knn_dist, _ = dist.topk(k=k+1, dim=-1, largest=False)  # [B, N, k+1]
        knn_dist = knn_dist[:, :, 1:] # Translated comment.
        
# Translated comment.
        density = 1.0 / (knn_dist.mean(dim=-1) + 1e-6)  # [B, N]
        
# Translated comment.
        density = (density - density.min()) / (density.max() - density.min() + 1e-6)
        
        return density
