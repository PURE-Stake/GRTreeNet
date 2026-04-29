"""
Physics-inspired Transmittance and Sky-View Prior Module (PTSP)
Translated documentation.

Translated documentation.
Translated documentation.

Translated documentation.
Translated documentation.
Translated documentation.
Translated documentation.

Translated documentation.
Translated documentation.
Translated documentation.
Translated documentation.
Translated documentation.
Translated documentation.

Translated documentation.
- Beer-Lambert Law for vegetation canopy RT
- Zakšek et al., "Sky-View Factor as a Relief Visualization Technique", 2011
- DART: Gastellu-Etchegorry et al., Remote Sensing, 2015
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List


class SoftVoxelGrid(nn.Module):
    """
    Translated documentation.
    
    Translated documentation.
    Translated documentation.
    Translated documentation.
    Translated documentation.
    """
    def __init__(self, resolution: float = 0.1, padding: float = 0.1, 
                 max_grid_dim: int = 64, density_compensation: bool = True):
        """
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
        """
        super().__init__()
        self.resolution = resolution
        self.padding = padding
        self.max_grid_dim = max_grid_dim
        self.density_compensation = density_compensation
    
    def compute_sampling_density_weight(self, pos: torch.Tensor, k: int = 8) -> torch.Tensor:
        """
        Translated documentation.
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
        """
        batch_size, num_points, _ = pos.size()
        
# Translated comment.
        dist_matrix = torch.cdist(pos, pos)  # [B, N, N]
        knn_dist, _ = dist_matrix.topk(k=k+1, dim=-1, largest=False)
        knn_dist = knn_dist[:, :, 1:] # Translated comment.
        
# Translated comment.
        mean_dist = knn_dist.mean(dim=-1)  # [B, N]
        
# Translated comment.
# Translated comment.
        weights = F.softmax(mean_dist / mean_dist.mean(dim=-1, keepdim=True), dim=-1)
        weights = weights * num_points # Translated comment.
        
        return weights
    
    def forward(self, pos: torch.Tensor, 
                weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, dict]:
        """
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
            Translated documentation.
        """
        batch_size, num_points, _ = pos.size()
        device = pos.device
        
# Translated comment.
        pos_min = pos.min(dim=1)[0]  # [B, 3]
        pos_max = pos.max(dim=1)[0]  # [B, 3]
        
# Translated comment.
        extent = pos_max - pos_min + 1e-6
        padding_size = extent * self.padding
        pos_min = pos_min - padding_size
        pos_max = pos_max + padding_size
        extent = pos_max - pos_min
        
# Translated comment.
        grid_size = (extent / self.resolution).ceil().long()
        max_size = grid_size.max(dim=0)[0]
        
# Translated comment.
        scale_factor = 1.0
        if max_size.max() > self.max_grid_dim:
            scale_factor = self.max_grid_dim / max_size.max().float()
        
        D = max(int(grid_size[:, 2].max().item() * scale_factor), 4)
        H = max(int(grid_size[:, 1].max().item() * scale_factor), 4)
        W = max(int(grid_size[:, 0].max().item() * scale_factor), 4)
        
# Translated comment.
        if weights is None:
            if self.density_compensation:
                weights = self.compute_sampling_density_weight(pos, k=8)
            else:
                weights = torch.ones(batch_size, num_points, device=device)
        
# Translated comment.
        normalized_pos = (pos - pos_min.unsqueeze(1)) / (extent.unsqueeze(1) + 1e-6)
        
# Translated comment.
        density = torch.zeros(batch_size, 1, D, H, W, device=device)
        
# Translated comment.
        voxel_coords = normalized_pos * torch.tensor([W-1, H-1, D-1], device=device, dtype=torch.float32)
        
# Translated comment.
        floor_coords = voxel_coords.floor().long()
        ceil_coords = (floor_coords + 1).clamp(max=torch.tensor([W-1, H-1, D-1], device=device))
        floor_coords = floor_coords.clamp(min=0)
        
# Translated comment.
        t = voxel_coords - floor_coords.float() # Translated comment.
        
# Translated comment.
        w000 = (1 - t[:,:,0]) * (1 - t[:,:,1]) * (1 - t[:,:,2])
        w001 = (1 - t[:,:,0]) * (1 - t[:,:,1]) * t[:,:,2]
        w010 = (1 - t[:,:,0]) * t[:,:,1] * (1 - t[:,:,2])
        w011 = (1 - t[:,:,0]) * t[:,:,1] * t[:,:,2]
        w100 = t[:,:,0] * (1 - t[:,:,1]) * (1 - t[:,:,2])
        w101 = t[:,:,0] * (1 - t[:,:,1]) * t[:,:,2]
        w110 = t[:,:,0] * t[:,:,1] * (1 - t[:,:,2])
        w111 = t[:,:,0] * t[:,:,1] * t[:,:,2]
        
# Translated comment.
        for b in range(batch_size):
            fx, fy, fz = floor_coords[b, :, 0], floor_coords[b, :, 1], floor_coords[b, :, 2]
            cx, cy, cz = ceil_coords[b, :, 0], ceil_coords[b, :, 1], ceil_coords[b, :, 2]
            pw = weights[b] # Translated comment.
            
# Translated comment.
            density[b, 0].index_put_((fz, fy, fx), w000[b] * pw, accumulate=True)
            density[b, 0].index_put_((cz, fy, fx), w001[b] * pw, accumulate=True)
            density[b, 0].index_put_((fz, cy, fx), w010[b] * pw, accumulate=True)
            density[b, 0].index_put_((cz, cy, fx), w011[b] * pw, accumulate=True)
            density[b, 0].index_put_((fz, fy, cx), w100[b] * pw, accumulate=True)
            density[b, 0].index_put_((cz, fy, cx), w101[b] * pw, accumulate=True)
            density[b, 0].index_put_((fz, cy, cx), w110[b] * pw, accumulate=True)
            density[b, 0].index_put_((cz, cy, cx), w111[b] * pw, accumulate=True)
        
# Translated comment.
        voxel_volume = (extent[:, 0] * extent[:, 1] * extent[:, 2] / (D * H * W)).view(batch_size, 1, 1, 1, 1)
        density = density / (voxel_volume + 1e-6)
        density = torch.log1p(density) # Translated comment.
        density = density / (density.max() + 1e-6) # Translated comment.
        
        grid_info = {
            'pos_min': pos_min,
            'pos_max': pos_max,
            'extent': extent,
            'grid_size': (D, H, W),
            'resolution': self.resolution * (1.0 / scale_factor) if scale_factor != 1.0 else self.resolution
        }
        
        return density, grid_info


class DirectionalTransmittance(nn.Module):
    """
    Translated documentation.
    Translated documentation.
    
    Translated documentation.
    Translated documentation.
    Translated documentation.
    Translated documentation.
    Translated documentation.
    """
    def __init__(self, num_directions: int = 8, extinction_coef: float = 1.0,
                 num_steps: int = 16, fast_mode: bool = False, up_axis: int = 2):
        """
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
        """
        super().__init__()
        self.num_directions = 1 if fast_mode else num_directions
        self.num_steps = num_steps
        self.fast_mode = fast_mode
        self.up_axis = up_axis
        
# Translated comment.
        self.extinction_coef = nn.Parameter(torch.tensor(extinction_coef))
        
# Translated comment.
        self.register_buffer('directions', self._generate_directions(num_directions, fast_mode, up_axis))
    
    def _generate_directions(self, n: int, fast_mode: bool, up_axis: int = 2) -> torch.Tensor:
        """
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
        """
# Translated comment.
        zenith = [0.0, 0.0, 0.0]
        zenith[up_axis] = 1.0
        
        if fast_mode:
# Translated comment.
            return torch.tensor([zenith], dtype=torch.float32)
        
        directions = []
# Translated comment.
        directions.append(zenith)
        
# Translated comment.
# Translated comment.
        golden_ratio = (1 + np.sqrt(5)) / 2
        count = 1
        i = 0
        while count < n:
            theta = 2 * np.pi * i / golden_ratio
# Translated comment.
            phi = np.arccos(1 - 0.8 * (i + 0.5) / n) # Translated comment.
            
# Translated comment.
            local_x = np.sin(phi) * np.cos(theta)
            local_y = np.sin(phi) * np.sin(theta)
            local_z = np.cos(phi)
            
            if local_z > 0.2: # Translated comment.
# Translated comment.
                if up_axis == 2: # Translated comment.
                    directions.append([local_x, local_y, local_z])
                elif up_axis == 1:  # y-up
# Translated comment.
                    directions.append([local_x, local_z, local_y])
                elif up_axis == 0:  # x-up
                    # z-up -> x-up: (x,y,z) -> (z,y,x)
                    directions.append([local_z, local_y, local_x])
                count += 1
            i += 1
        
        directions = torch.tensor(directions[:n], dtype=torch.float32)
        return F.normalize(directions, dim=-1)
    
    def forward(self, density: torch.Tensor, pos: torch.Tensor, 
                grid_info: dict) -> torch.Tensor:
        """
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
        """
        batch_size, num_points, _ = pos.size()
        device = pos.device
        D, H, W = grid_info['grid_size']
        
# Translated comment.
        pos_min = grid_info['pos_min'].unsqueeze(1)
        extent = grid_info['extent'].unsqueeze(1)
        normalized_pos = 2 * (pos - pos_min) / (extent + 1e-6) - 1  # [B, N, 3]
        
        transmittance_list = []
        
# Translated comment.
        step_size = 2.0 / max(D, H, W) # Translated comment.
        
        for d_idx in range(self.num_directions):
            direction = self.directions[d_idx].to(device)  # [3]
            
            optical_depth = torch.zeros(batch_size, num_points, device=device)
            
            for step in range(self.num_steps):
# Translated comment.
                offset = direction * step_size * (step + 0.5)
                sample_pos = normalized_pos + offset
                
# Translated comment.
                valid_mask = (sample_pos.abs() <= 1).all(dim=-1)  # [B, N]
                
                # grid_sample: [B, 1, D, H, W] + [B, 1, 1, N, 3] -> [B, 1, 1, 1, N]
                sample_pos_5d = sample_pos.view(batch_size, 1, 1, num_points, 3)
# Translated comment.
                sample_pos_5d = sample_pos_5d[..., [0, 1, 2]] # Translated comment.
                
                sampled_density = F.grid_sample(
                    density, sample_pos_5d,
                    mode='bilinear', padding_mode='zeros', align_corners=True
                )
                sampled_density = sampled_density.view(batch_size, num_points)
                
# Translated comment.
                optical_depth = optical_depth + sampled_density * step_size * valid_mask.float()
            
            # Beer-Lambert: T = exp(-κτ)
            transmittance = torch.exp(-F.softplus(self.extinction_coef) * optical_depth)
            transmittance_list.append(transmittance)
        
        transmittance = torch.stack(transmittance_list, dim=-1)  # [B, N, num_directions]
        return transmittance


class UnifiedSkyViewFactor(nn.Module):
    """
    Translated documentation.
    
    Translated documentation.
    SVF(p) = Σ(w_k * T(p, d_k)) / Σw_k
    Translated documentation.
    
    Translated documentation.
    """
    def __init__(self, up_axis: int = 2):
        """
        Args:
            Translated documentation.
        """
        super().__init__()
        self.up_axis = up_axis
    
    def forward(self, transmittance: torch.Tensor, 
                directions: torch.Tensor) -> torch.Tensor:
        """
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
        """
# Translated comment.
        cos_weights = directions[:, self.up_axis].clamp(min=0)  # [K]
        cos_weights = cos_weights / (cos_weights.sum() + 1e-6) # Translated comment.
        
# Translated comment.
        svf = (transmittance * cos_weights.view(1, 1, -1)).sum(dim=-1)  # [B, N]
        
        return svf


class RobustIncidenceFeature(nn.Module):
    """
    Translated documentation.
    
    Translated documentation.
    Translated documentation.
    Translated documentation.
    """
    def __init__(self, num_directions: int = 8, use_abs: bool = True):
        """
        Args:
            Translated documentation.
            Translated documentation.
        """
        super().__init__()
        self.num_directions = num_directions
        self.use_abs = use_abs
        
# Translated comment.
        directions = self._generate_light_directions(num_directions)
        self.register_buffer('light_directions', directions)
    
    def _generate_light_directions(self, n: int) -> torch.Tensor:
        """Translated documentation."""
        directions = [[0, 0, 1]] # Translated comment.
        
        golden_ratio = (1 + np.sqrt(5)) / 2
        count = 1
        i = 0
        while count < n:
            theta = 2 * np.pi * i / golden_ratio
            phi = np.arccos(1 - 0.8 * (i + 0.5) / n)
            x = np.sin(phi) * np.cos(theta)
            y = np.sin(phi) * np.sin(theta)
            z = np.cos(phi)
            if z > 0.2:
                directions.append([x, y, z])
                count += 1
            i += 1
        
        directions = torch.tensor(directions[:n], dtype=torch.float32)
        return F.normalize(directions, dim=-1)
    
    def forward(self, normals: torch.Tensor) -> torch.Tensor:
        """
        Translated documentation.
        
        Args:
            Translated documentation.
        Returns:
            Translated documentation.
        """
        # n · d
        incidence = torch.einsum('bni,di->bnd', normals, 
                                  self.light_directions.to(normals.device))
        
        if self.use_abs:
# Translated comment.
            incidence = incidence.abs()
        else:
# Translated comment.
            incidence = F.relu(incidence)
        
        return incidence


def estimate_normals(pos: torch.Tensor, k: int = 16) -> torch.Tensor:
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
    dist_matrix = torch.cdist(pos, pos)  # [B, N, N]
    _, knn_idx = dist_matrix.topk(k=k, dim=-1, largest=False)  # [B, N, k]
    
# Translated comment.
    batch_idx = torch.arange(batch_size, device=device).view(-1, 1, 1).expand(-1, num_points, k)
    neighbors = pos[batch_idx, knn_idx]  # [B, N, k, 3]
    
# Translated comment.
    centroid = neighbors.mean(dim=2, keepdim=True)  # [B, N, 1, 3]
    centered = neighbors - centroid  # [B, N, k, 3]
    
# Translated comment.
    cov = torch.einsum('bnki,bnkj->bnij', centered, centered) / k  # [B, N, 3, 3]
    
# Translated comment.
    try:
        _, _, V = torch.linalg.svd(cov)
        normals = V[:, :, :, 2] # Translated comment.
    except:
# Translated comment.
        normals = torch.zeros(batch_size, num_points, 3, device=device)
        normals[:, :, 2] = 1.0
    
# Translated comment.
    normals = F.normalize(normals, dim=-1)
    
    return normals


class PTSPModule(nn.Module):
    """
    Translated documentation.
    Translated documentation.
    
    Translated documentation.
    Translated documentation.
    Translated documentation.
    Translated documentation.
    
    Translated documentation.
    """
    def __init__(self, 
                 voxel_resolution: float = 0.1,
                 num_directions: int = 8,
                 num_steps: int = 16,
                 extinction_coef: float = 1.0,
                 fast_mode: bool = False,
                 use_incidence: bool = True,
                 use_abs_incidence: bool = True,
                 max_grid_dim: int = 64,
                 density_compensation: bool = True,
                 up_axis: int = 2):
        """
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
        """
        super().__init__()
        
        self.use_incidence = use_incidence
        self.fast_mode = fast_mode
        self.up_axis = up_axis
        actual_directions = 1 if fast_mode else num_directions
        
# Translated comment.
        self.voxelizer = SoftVoxelGrid(
            resolution=voxel_resolution,
            padding=0.1,
            max_grid_dim=max_grid_dim,
            density_compensation=density_compensation
        )
        
        self.transmittance = DirectionalTransmittance(
            num_directions=num_directions,
            extinction_coef=extinction_coef,
            num_steps=num_steps,
            fast_mode=fast_mode,
            up_axis=up_axis
        )
        
        self.svf = UnifiedSkyViewFactor(up_axis=up_axis)
        
        if use_incidence:
            self.incidence = RobustIncidenceFeature(
                num_directions=num_directions,
                use_abs=use_abs_incidence
            )
        
# Translated comment.
        self.out_channels = actual_directions + 1  # transmittance + SVF
        if use_incidence:
            self.out_channels += actual_directions  # + incidence
    
    def forward(self, pos: torch.Tensor, 
                normals: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, dict]:
        """
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
            Translated documentation.
        """
        batch_size, num_points, _ = pos.size()
        device = pos.device
        
# Translated comment.
        density, grid_info = self.voxelizer(pos)
        
# Translated comment.
        trans = self.transmittance(density, pos, grid_info)  # [B, N, K]
        
# Translated comment.
        svf = self.svf(trans, self.transmittance.directions)  # [B, N]
        
# Translated comment.
        feature_list = [trans, svf.unsqueeze(-1)]
        
        if self.use_incidence:
            if normals is None:
                normals = estimate_normals(pos, k=16)
            incidence = self.incidence(normals)  # [B, N, K]
            feature_list.append(incidence)
        
# Translated comment.
        features = torch.cat(feature_list, dim=-1)  # [B, N, out_channels]
        
        info = {
            'density': density,
            'grid_info': grid_info,
            'transmittance': trans,
            'svf': svf,
            'normals': normals if self.use_incidence else None
        }
        
        return features, info


class PTSPFeatureAugmentor(nn.Module):
    """
    Translated documentation.
    Translated documentation.
    
    Translated documentation.
    Translated documentation.
    Translated documentation.
    Translated documentation.
    """
    def __init__(self, 
                 in_channels: int,
                 ptsp_channels: int,
                 out_channels: int,
                 fusion_mode: str = 'concat',
                 use_bn: bool = True):
        """
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
        """
        super().__init__()
        
        self.fusion_mode = fusion_mode
        
        if fusion_mode == 'concat':
# Translated comment.
            self.proj = nn.Sequential(
                nn.Linear(in_channels + ptsp_channels, out_channels),
                nn.BatchNorm1d(out_channels) if use_bn else nn.Identity(),
                nn.ReLU(inplace=True)
            )
        elif fusion_mode == 'add':
# Translated comment.
            self.proj_in = nn.Linear(in_channels, out_channels)
            self.proj_ptsp = nn.Linear(ptsp_channels, out_channels)
            self.norm = nn.BatchNorm1d(out_channels) if use_bn else nn.Identity()
            self.act = nn.ReLU(inplace=True)
        elif fusion_mode == 'gate':
# Translated comment.
            self.proj_in = nn.Linear(in_channels, out_channels)
            self.proj_ptsp = nn.Linear(ptsp_channels, out_channels)
            self.gate = nn.Sequential(
                nn.Linear(ptsp_channels, out_channels),
                nn.Sigmoid()
            )
            self.norm = nn.BatchNorm1d(out_channels) if use_bn else nn.Identity()
            self.act = nn.ReLU(inplace=True)
        else:
            raise ValueError(f"Unknown fusion mode: {fusion_mode}")
    
    def forward(self, point_features: torch.Tensor, 
                ptsp_features: torch.Tensor) -> torch.Tensor:
        """
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
        Returns:
            Translated documentation.
        """
        B, N, _ = point_features.size()
        
        if self.fusion_mode == 'concat':
            combined = torch.cat([point_features, ptsp_features], dim=-1)
# Translated comment.
            fused = self.proj[0](combined)  # Linear
            fused = fused.view(B * N, -1)
            fused = self.proj[1](fused)  # BN
            fused = fused.view(B, N, -1)
            fused = self.proj[2](fused)  # ReLU
            
        elif self.fusion_mode == 'add':
            proj_in = self.proj_in(point_features)
            proj_ptsp = self.proj_ptsp(ptsp_features)
            fused = proj_in + proj_ptsp
            fused = fused.view(B * N, -1)
            fused = self.norm(fused)
            fused = fused.view(B, N, -1)
            fused = self.act(fused)
            
        elif self.fusion_mode == 'gate':
            proj_in = self.proj_in(point_features)
            proj_ptsp = self.proj_ptsp(ptsp_features)
            gate = self.gate(ptsp_features)
            fused = proj_in + gate * proj_ptsp
            fused = fused.view(B * N, -1)
            fused = self.norm(fused)
            fused = fused.view(B, N, -1)
            fused = self.act(fused)
        
        return fused


# Translated comment.
def create_ptsp_module(config: dict = None) -> PTSPModule:
    """
    Translated documentation.
    
    Args:
        Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
    Returns:
        Translated documentation.
    """
    default_config = {
        'voxel_resolution': 0.1,
        'num_directions': 8,
        'num_steps': 16,
        'extinction_coef': 1.0,
        'fast_mode': False,
        'use_incidence': True,
        'use_abs_incidence': True,
        'max_grid_dim': 64,
        'density_compensation': True,
        'up_axis': 2 # Translated comment.
    }
    
    if config is not None:
        default_config.update(config)
    
    return PTSPModule(**default_config)
