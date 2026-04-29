"""
Three Innovations for Rubber Tree Part Segmentation
Segmentation model integrating the three proposed modules:
1. GTAP - Geometric Template-Enhanced Analytic Prior
2. CCF - Cooperative-Competitive Fusion
3. PTSP - Physics-inspired Transmittance and Sky-View Prior
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..build import MODELS
from ..PCM.PCM import PointMambaEncoder, PointMambaPartDecoder
from ..innovations.gtap_module import GTAPModule
from ..innovations.ccf_module import CCFModule, ModalityAdapter
from ..innovations.ptsp_module import PTSPModule, PTSPFeatureAugmentor


@MODELS.register_module()
class PCMWithInnovations(nn.Module):
    """
    PCM backbone with three innovation modules.
    """
    def __init__(self,
                 encoder_args=None,
                 decoder_args=None,
                 num_classes=3,
                 # GTAP parameters
                 use_gtap=True,
                 gtap_channels=384,
                 template_params=None,
                 # CCF parameters
                 use_ccf=True,
                 ccf_fusion_type='cross_attention',
                 ccf_num_heads=8,
                 # PTSP parameters - Physics-inspired Transmittance and Sky-View Prior
                 use_ptsp=False,
                 ptsp_num_directions=8,
                 ptsp_voxel_resolution=0.1,
                 ptsp_use_incidence=True,
                 ptsp_fusion_type='concat',
                 ptsp_num_steps=16,
                 ptsp_extinction_coef=1.0,
                 ptsp_fast_mode=False,
                 ptsp_svf_only=False,
                 up_axis=2,  # Zenith axis; should match gravity_dim (0=x, 1=y, 2=z)
                 **kwargs):
        super().__init__()
        
        self.use_gtap = use_gtap
        self.use_ccf = use_ccf
        self.use_ptsp = use_ptsp
        
        # ========== Backbone encoder-decoder ==========
        from ..PCM.PCM import PointMambaEncoder, PointMambaPartDecoder
        self.encoder = PointMambaEncoder(**encoder_args)
        self.decoder = PointMambaPartDecoder(**decoder_args)
        
        # Feature dimension after decoding
        self.feat_dim = self.decoder.out_channels
        
        # ========== Innovation 1: GTAP ==========
        if self.use_gtap:
            self.gtap = GTAPModule(
                in_channels=self.feat_dim,
                template_params=template_params,
                use_deformation=True
            )
        
        # ========== Innovation 2: CCF ==========
        if self.use_ccf:
            self.ccf = CCFModule(
                in_channels=self.feat_dim,
                fusion_type=ccf_fusion_type,
                num_heads=ccf_num_heads
            )
            self.modality_adapter = ModalityAdapter(self.feat_dim)
        
        # ========== Innovation 3: PTSP ==========
        self.ptsp_svf_only = ptsp_svf_only
        if self.use_ptsp:
            self.ptsp = PTSPModule(
                voxel_resolution=ptsp_voxel_resolution,
                num_directions=ptsp_num_directions,
                num_steps=ptsp_num_steps,
                extinction_coef=ptsp_extinction_coef,
                fast_mode=ptsp_fast_mode,
                use_incidence=ptsp_use_incidence,
                use_abs_incidence=True,
                max_grid_dim=64,
                density_compensation=True,
                up_axis=up_axis  # Pass the up-axis setting through
            )
            # PTSP output dimension: num_directions + 1 (SVF) + num_directions (incidence)
            # If svf_only is enabled, only the 1D SVF feature is used
            if ptsp_svf_only:
                ptsp_out_channels = 1
            else:
                ptsp_out_channels = self.ptsp.out_channels
            self.ptsp_augmentor = PTSPFeatureAugmentor(
                in_channels=self.feat_dim,
                ptsp_channels=ptsp_out_channels,
                out_channels=self.feat_dim,
                fusion_mode=ptsp_fusion_type,
                use_bn=True
            )

        # ========== Segmentation head ==========
        self.seg_head = nn.Sequential(
            nn.Conv1d(self.feat_dim, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv1d(256, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv1d(128, num_classes, 1)
        )
        
    def forward(self, data, return_loss_dict=False):
        """
        Args:
            data: dict with keys ['pos', 'x', 'cls']
                - pos: [B, N, 3] point coordinates
                - x: [B, C, N] point features (optional)
                - cls: [B] class labels
            return_loss_dict: whether to return the auxiliary loss dictionary
        Returns:
            logits: [B, num_classes, N] segmentation logits
            loss_dict: auxiliary loss dictionary (optional)
        """
        if isinstance(data, dict):
            pos = data['pos']  # [B, N, 3]
            x = data.get('x', None)
            cls_label = data.get('cls', None)
        else:
            pos = data
            x = None
            cls_label = None
        
        batch_size, num_points, _ = pos.size()
        
        # ========== Encoder ==========
        p_list, x_list = self.encoder.forward_seg_feat(pos, x)
        
        # ========== Decoder ==========
        if cls_label is not None:
            feat = self.decoder(p_list, x_list, cls_label)  # [B, C, N]
        else:
            cls_label = torch.zeros(batch_size, dtype=torch.long, device=pos.device)
            feat = self.decoder(p_list, x_list, cls_label)
        
        loss_dict = {}
        
        # ========== Innovation 1: GTAP - geometric prior ==========
        if self.use_gtap:
            feat, aux_dict = self.gtap(feat, pos, return_aux=True)
            # Extract geometric confidence for auxiliary losses
            geo_confidence = aux_dict['combined_conf']  # [B, N]
            loss_dict['geo_confidence'] = geo_confidence.mean()
        
        # ========== Innovation 2: CCF - multimodal fusion ==========
        if self.use_ccf:
            feat_pseudo_image = self.modality_adapter(feat)
            feat_fused, aux_dict = self.ccf(feat, feat_pseudo_image, return_aux=True)
            fusion_loss = self.ccf.compute_fusion_loss(
                aux_dict, lambda_unc=0.1, lambda_gate=0.1
            )
            loss_dict['fusion_loss'] = fusion_loss
            feat = feat_fused
        
        # ========== Innovation 3: PTSP - physics-inspired feature enhancement ==========
        if self.use_ptsp:
            # PTSP output: [B, N, ptsp_channels]
            rt_features, rt_info = self.ptsp(pos)  # [B, N, C_rt]
            
            # If svf_only is enabled, keep only the SVF feature
            if self.ptsp_svf_only:
                rt_features = rt_info['svf'].unsqueeze(-1)  # [B, N, 1]
            
            # Convert to [B, C, N] layout to match feat
            feat_transposed = feat.transpose(1, 2)  # [B, N, C]
            feat_augmented = self.ptsp_augmentor(feat_transposed, rt_features)  # [B, N, C]
            feat = feat_augmented.transpose(1, 2)  # [B, C, N]
            
            # Record PTSP statistics for monitoring
            loss_dict['ptsp_svf_mean'] = rt_info['svf'].mean()
            loss_dict['ptsp_trans_mean'] = rt_info['transmittance'].mean()
        
        # ========== Segmentation head ==========
        logits = self.seg_head(feat)  # [B, num_classes, N]
        
        if return_loss_dict:
            return logits, loss_dict
        return logits


@MODELS.register_module()
class PCMInnovationsPartSeg(nn.Module):
    """
    Full part segmentation wrapper.
    """
    def __init__(self, 
                 encoder_args=None,
                 decoder_args=None,
                 cls_args=None,
                 num_classes=3,
                 use_gtap=True,
                 use_ccf=True,
                 use_ptsp=False,
                 **kwargs):
        super().__init__()
        
        # Main model
        self.model = PCMWithInnovations(
            encoder_args=encoder_args,
            decoder_args=decoder_args,
            num_classes=num_classes,
            use_gtap=use_gtap,
            use_ccf=use_ccf,
            use_ptsp=use_ptsp,
            **kwargs
        )
        
        self.use_ptsp = use_ptsp
    
    def forward(self, data):
        """
        Args:
            data: dict with keys ['pos', 'x', 'cls']
        Returns:
            logits: [B, num_classes, N]
        """
        if self.training:
            logits, loss_dict = self.model(data, return_loss_dict=True)
            self.loss_dict = loss_dict
            return logits
        else:
            return self.model(data, return_loss_dict=False)
    
    def get_innovation_losses(self):
        """Return losses related to the innovation modules."""
        if hasattr(self, 'loss_dict'):
            return self.loss_dict
        return {}
