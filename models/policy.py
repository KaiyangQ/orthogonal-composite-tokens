"""
Policy models for OCT experiments.

Two variants:
  - CompositeTokenPolicy: end-to-end (ResNet + CLIP + Transformer). Legacy.
  - PrecomputedTokenPolicy: takes precomputed 512d features as input.
    Used for frozen-encoder ablation (main experiment).

Architecture (PrecomputedTokenPolicy):
    corner_feat  (512d)  ─┐
    gripper_feat (512d)  ─┤  CompositeTokenEncoder
    state        (39d)   ─┤  => tokens
    text_feat    (512d)  ─┘
                            │
                 Transformer Encoder
                            │
                      mean pooling
                            │
                 Action Head (MLP)
                            │
                 (action_horizon × action_dim)
"""
import torch
import torch.nn as nn
import clip
import math

from .vision_encoder import SingleViewEncoder
from .composite_token import CompositeTokenEncoder


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (batch_first=True)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 200):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D)"""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class CompositeTokenPolicy(nn.Module):
    """
    Full policy wrapping:
        1) Two single-view ResNet encoders (corner, gripper)
        2) CLIP text encoder (frozen)
        3) CompositeTokenEncoder (token construction)
        4) Transformer Encoder
        5) Action regression head
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        token_type   = config['token_type']
        ortho_method = config['ortho_method']

        vis_dim   = config['vision_feature_dim']   # 512
        text_dim  = config['text_feature_dim']      # 512
        state_dim = config['state_dim']             # 39
        token_dim = config['token_dim']             # 1024
        action_dim    = config['action_dim']        # 4
        action_horizon = config['action_horizon']   # 8
        history_horizon = config['history_horizon'] # 5

        # --- Vision encoders (shared weights optional, here independent) ---
        self.vis_encoder1 = SingleViewEncoder(
            model_name='resnet18', weights='DEFAULT',
            feature_dim=vis_dim, replace_bn_gn=True)
        self.vis_encoder2 = SingleViewEncoder(
            model_name='resnet18', weights='DEFAULT',
            feature_dim=vis_dim, replace_bn_gn=True)

        # --- CLIP text encoder (frozen) ---
        self.clip_model, _ = clip.load("ViT-B/32", device='cpu')
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_model.eval()

        # --- Composite token encoder ---
        self.token_encoder = CompositeTokenEncoder(
            token_type=token_type,
            ortho_method=ortho_method,
            vis_dim=vis_dim,
            text_dim=text_dim,
            state_dim=state_dim,
            token_dim=token_dim,
        )

        # --- Transformer ---
        embed_dim = self.token_encoder.output_dim  # token_dim or chord_dim
        tf_layers = config.get('transformer_layers', 6)
        tf_heads  = config.get('transformer_heads', 8)
        tf_dropout = config.get('transformer_dropout', 0.1)

        self.pos_encoder = PositionalEncoding(embed_dim, dropout=tf_dropout,
                                              max_len=history_horizon * 4 + 10)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=tf_heads,
            dim_feedforward=embed_dim * 4,
            dropout=tf_dropout,
            batch_first=True,
            activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=tf_layers)

        # --- Action head ---
        self.action_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, action_horizon * action_dim),
        )
        self.action_horizon = action_horizon
        self.action_dim = action_dim

        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"CompositeTokenPolicy ({token_type}/{ortho_method}): "
              f"{total_params:,} trainable params")

    # ------------------------------------------------------------------
    def _encode_text(self, task_descriptions: list, device: torch.device) -> torch.Tensor:
        """Encode task names with CLIP. Returns (B, 512)."""
        tokens = clip.tokenize(task_descriptions, truncate=True).to(device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(tokens).float()
        return text_features

    # ------------------------------------------------------------------
    def forward(self,
                images_v1: torch.Tensor,        # (B, T, C, H, W)
                images_v2: torch.Tensor,        # (B, T, C, H, W)
                states:    torch.Tensor,         # (B, T, state_dim)
                task_descriptions: list,         # len B
                ):
        """
        Returns:
            pred_actions: (B, action_horizon, action_dim)
            ortho_loss:   scalar tensor or None
        """
        device = images_v1.device

        # 1. encode vision
        vis1_feat = self.vis_encoder1(images_v1)           # (B, T, vis_dim)
        vis2_feat = self.vis_encoder2(images_v2)           # (B, T, vis_dim)

        # 2. encode text
        text_feat = self._encode_text(task_descriptions, device)  # (B, text_dim)

        # 3. composite tokens
        tokens, ortho_loss = self.token_encoder(
            text_feat, vis1_feat, vis2_feat, states
        )
        # tokens: (B, S, embed_dim)  where S = T or T*4

        # 4. transformer
        tokens = self.pos_encoder(tokens)
        encoded = self.transformer(tokens)                 # (B, S, embed_dim)

        # 5. mean pooling -> action head
        pooled = encoded.mean(dim=1)                       # (B, embed_dim)
        raw = self.action_head(pooled)                     # (B, action_h * action_d)
        pred_actions = raw.reshape(-1, self.action_horizon, self.action_dim)

        return pred_actions, ortho_loss

    # ------------------------------------------------------------------
    def predict_action(self,
                       images_v1: torch.Tensor,
                       images_v2: torch.Tensor,
                       states: torch.Tensor,
                       task_descriptions: list):
        """Inference wrapper (no gradient). Returns (action_horizon, action_dim)."""
        self.eval()
        with torch.no_grad():
            pred_actions, _ = self.forward(images_v1, images_v2, states,
                                           task_descriptions)
        return pred_actions


class PrecomputedTokenPolicy(nn.Module):
    """
    Policy taking precomputed frozen encoder features as input.

    No ResNet or CLIP inside -- only:
        1) CompositeTokenEncoder (projection + token construction)
        2) Transformer Encoder
        3) Action regression head

    All trainable parameters are in projection layers + Transformer + Action Head.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        token_type   = config['token_type']
        ortho_method = config['ortho_method']

        vis_dim   = config['vision_feature_dim']   # 512
        text_dim  = config['text_feature_dim']      # 512
        state_dim = config['state_dim']             # 39
        token_dim = config['token_dim']             # 1024
        action_dim    = config['action_dim']        # 4
        action_horizon = config['action_horizon']   # 8
        history_horizon = config['history_horizon'] # 5

        # --- Composite token encoder ---
        self.token_encoder = CompositeTokenEncoder(
            token_type=token_type,
            ortho_method=ortho_method,
            vis_dim=vis_dim,
            text_dim=text_dim,
            state_dim=state_dim,
            token_dim=token_dim,
        )

        # --- Transformer ---
        embed_dim = self.token_encoder.output_dim  # always token_dim now
        tf_layers = config.get('transformer_layers', 6)
        tf_heads  = config.get('transformer_heads', 8)
        tf_dropout = config.get('transformer_dropout', 0.1)

        self.pos_encoder = PositionalEncoding(embed_dim, dropout=tf_dropout,
                                              max_len=history_horizon * 4 + 10)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=tf_heads,
            dim_feedforward=embed_dim * 4,
            dropout=tf_dropout,
            batch_first=True,
            activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=tf_layers)

        # --- Action head ---
        self.action_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, action_horizon * action_dim),
        )
        self.action_horizon = action_horizon
        self.action_dim = action_dim

        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"PrecomputedTokenPolicy ({token_type}/{ortho_method}): "
              f"{total_params:,} trainable params")

    def forward(self,
                vis1_feat:  torch.Tensor,   # (B, T, 512)
                vis2_feat:  torch.Tensor,   # (B, T, 512)
                states:     torch.Tensor,   # (B, T, state_dim)
                text_feat:  torch.Tensor,   # (B, 512)
                ):
        """
        Returns:
            pred_actions: (B, action_horizon, action_dim)
            ortho_loss:   scalar tensor or None
        """
        # 1. composite tokens
        tokens, ortho_loss = self.token_encoder(
            text_feat, vis1_feat, vis2_feat, states
        )

        # 2. transformer
        tokens = self.pos_encoder(tokens)
        encoded = self.transformer(tokens)

        # 3. mean pooling -> action head
        pooled = encoded.mean(dim=1)
        raw = self.action_head(pooled)
        pred_actions = raw.reshape(-1, self.action_horizon, self.action_dim)

        return pred_actions, ortho_loss

    def predict_action(self,
                       vis1_feat: torch.Tensor,
                       vis2_feat: torch.Tensor,
                       states: torch.Tensor,
                       text_feat: torch.Tensor):
        """Inference wrapper (no gradient)."""
        self.eval()
        with torch.no_grad():
            pred_actions, _ = self.forward(vis1_feat, vis2_feat, states, text_feat)
        return pred_actions
