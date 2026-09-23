import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleTextGating(nn.Module):
    def __init__(self, text_dim=512, out_channels=1024):
        """
        text_dim: dimension of the incoming text feature, e.g. 512 from CLIP
        out_channels: the channel dimension of the last visual feature map 
                      (in your example, 1024 for the last scale)
        """
        super().__init__()
        # Project text embedding (512) -> out_channels so it can gate the feature map
        self.text_proj = nn.Linear(text_dim, out_channels)

    def forward(self, last_feat, text_feats):
        """
        last_feat: (B, C, H, W) - the visual feature map to be fused
        text_feats: (B, 1, 512), or zero vector if no text.
        
        Returns: text-fused feature map of same shape as last_feat
        """
        B, C, H, W = last_feat.shape
        
        # 1. Project the text embedding from 512 -> C
        text_emb = text_feats.squeeze(1)  # (B, 512)
        text_gate = self.text_proj(text_emb)  # (B, C)
        
        # 2. Reshape for broadcasting
        text_gate = text_gate.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        
        # 3. Gating: elementwise scaling
        fused_last_feat = last_feat * torch.sigmoid(text_gate)

        return fused_last_feat


class MLPTextVisualAligner(nn.Module):
    def __init__(self, text_dim=512):
        super().__init__()
        self.scale_gaters = nn.ModuleList([
            SimpleTextGating(text_dim=text_dim, out_channels=128),  # for 128-channel scales
            SimpleTextGating(text_dim=text_dim, out_channels=256),  # for 256-channel scales
            SimpleTextGating(text_dim=text_dim, out_channels=512),  # for 512-channel scales
            SimpleTextGating(text_dim=text_dim, out_channels=1024)  # for 1024-channel scales
        ])

    def forward(self, feats_list, text_feats):
        """
        feats_list: list of feature maps from the backbone (multi-scale).
                    e.g. feats_list[-1] has shape (B, 1024, 12, 12)
        text_feats: shape (B, 1, 512), or zero vector if no text.
        
        Returns: list of text-fused feature maps
        """
        # 2 * (B, 128, 96, 96)
        feats_list[0] = self.scale_gaters[0](feats_list[0], text_feats)
        feats_list[1] = self.scale_gaters[0](feats_list[1], text_feats)
        
        # 2 * (B, 256, 48, 48)
        feats_list[2] = self.scale_gaters[1](feats_list[2], text_feats)
        feats_list[3] = self.scale_gaters[1](feats_list[3], text_feats)

        # (B, 512, 24, 24) - multiple resolutions
        for i in range(4, len(feats_list) - 2):
            feats_list[i] = self.scale_gaters[2](feats_list[i], text_feats)

        # 2 * (B, 1024, 12, 12)
        feats_list[-2] = self.scale_gaters[3](feats_list[-2], text_feats)
        feats_list[-1] = self.scale_gaters[3](feats_list[-1], text_feats)

        return feats_list


# ================== Below are cross att based fusion ==================

class CrossAttnTextVisualFuse(nn.Module):
    """
    Cross-attention fuse for a single resolution/scale.
    - Projects visual features (B, C, H, W) -> (B, H*W, d_model)
    - Projects text (B, T, 512) -> (B, T, d_model)
    - Performs multi-head attention (visual queries -> text keys/values)
    - Reshapes back to (B, C, H, W), with optional skip connection
    """
    def __init__(self, 
                 text_dim=512, 
                 in_channels=512,  # or 1024, depending on scale
                 d_model=256,
                 num_heads=4):
        super().__init__()
        
        self.in_channels = in_channels
        self.d_model = d_model
        self.text_dim = text_dim
        
        # Project text from 512 -> d_model
        self.text_proj = nn.Linear(text_dim, d_model, bias=False)
        
        # Project visual from in_channels -> d_model
        self.visual_in_proj = nn.Linear(in_channels, d_model, bias=False)
        
        # Multi-head attention
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, 
                                                num_heads=num_heads, 
                                                batch_first=True)
        
        # Project back to in_channels
        self.visual_out_proj = nn.Linear(d_model, in_channels, bias=False)

    def forward(self, visual_feats, text_feats):
        """
        visual_feats: (B, in_channels, H, W)
        text_feats:   (B, T, 512)  # T can be 1 if you only have one embedding,
                                   # or multiple tokens if you have multiple phrases.
        
        Returns: fused_feats (B, in_channels, H, W)
        """
        B, C, H, W = visual_feats.shape
        assert C == self.in_channels, f"Expected {self.in_channels} channels, got {C}"

        # 1) Flatten visual feats -> (B, H*W, C) -> project to d_model
        x = visual_feats.flatten(2).transpose(1, 2)  # (B, H*W, C)
        x_proj = self.visual_in_proj(x)              # (B, H*W, d_model)

        # 2) Project text -> (B, T, d_model)
        text_proj = self.text_proj(text_feats)       # (B, T, d_model)

        # 3) Cross-attention: queries=x_proj, keys=text_proj, values=text_proj
        attn_out, _ = self.cross_attn(query=x_proj, key=text_proj, value=text_proj)
        
        # 4) Optional residual connection at d_model dimension
        attn_out = attn_out + x_proj  # (B, H*W, d_model)

        # 5) Project back to original channel dimension
        out = self.visual_out_proj(attn_out)         # (B, H*W, in_channels)
        out = out.transpose(1, 2).reshape(B, C, H, W)

        # 6) Final skip connection to original visual features
        out = out + visual_feats
        
        return out


class MultiScaleTextFuser(nn.Module):
    """
    Applies cross-attention fusion to the last two resolutions:
    - 24x24 with 512 channels
    - 12x12 with 1024 channels
    """
    def __init__(self,text_dim=512):
        super().__init__()
        # scale_gaters[0]: for (512, 24, 24)
        # scale_gaters[1]: for (1024, 12, 12)
        self.scale_gaters = nn.ModuleList([
            CrossAttnTextVisualFuse(text_dim, in_channels=512,  d_model=256, num_heads=4),
            CrossAttnTextVisualFuse(text_dim, in_channels=1024, d_model=256, num_heads=4),
        ])
    
    def forward(self, feats_list, text_feats):
        """
        feats_list: a list of feature maps from your backbone/DCAMA, e.g.
                    feats_list[4..(len-2)] => (B, 512, 24, 24)
                    feats_list[-2..-1]     => (B, 1024, 12, 12)
        text_feats: (B, T, 512) from CLIP or similar
        """
        # 1) Fuse the 24x24 features (512 channels)
        for i in range(4, len(feats_list) - 2):
            feats_list[i] = self.scale_gaters[0](feats_list[i], text_feats)

        # 2) Fuse the 12x12 features (1024 channels)
        feats_list[-2] = self.scale_gaters[1](feats_list[-2], text_feats)
        feats_list[-1] = self.scale_gaters[1](feats_list[-1], text_feats)

        return feats_list
