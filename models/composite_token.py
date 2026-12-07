"""
Composite Token Encoder -- the core module of this research.

Supports multiple token construction strategies:
  - orthogonal   : dimension-sliced orthogonal projection (our method)
  - concat       : concatenate all modalities + linear projection (baseline)
  - sequential   : return separate per-modality tokens (baseline)
  - sum_noorth   : project to full dim and sum, no orthogonality (ablation)

Supports multiple orthogonality methods (only relevant for token_type="orthogonal"):
  - hard         : disjoint dimension slices, automatic orthogonality
  - soft         : full-dim projection + orthogonality regularisation loss
  - hard_soft    : dimension slices + additional orthogonality loss
  - none         : no orthogonality (used by concat / sequential / sum_noorth)
"""
import torch
import torch.nn as nn
from typing import Tuple, Optional



class CompositeTokenEncoder(nn.Module):
    """
    Builds composite tokens from four modalities per frame:
        text    (semantic)    -- shared across all frames
        vis1    (corner cam)  -- per frame
        vis2    (gripper cam) -- per frame
        state   (proprio)     -- per frame

    Output:
        token_type in {orthogonal, concat, sum_noorth}:
            tokens: (B, T, token_dim)          -- one composite token per frame
        token_type == "sequential":
            tokens: (B, T*4, token_dim)        -- four tokens per frame (each projected to token_dim)
    """

    VALID_TOKEN_TYPES = ("orthogonal", "concat", "sequential", "sum_noorth")
    VALID_ORTHO_METHODS = ("hard", "soft", "hard_soft", "none")

    def __init__(self,
                 token_type: str,
                 ortho_method: str,
                 vis_dim: int = 512,
                 text_dim: int = 512,
                 state_dim: int = 39,
                 token_dim: int = 1024,
                 num_chords: int = 4):
        super().__init__()
        assert token_type in self.VALID_TOKEN_TYPES, \
            f"token_type must be one of {self.VALID_TOKEN_TYPES}, got '{token_type}'"
        assert ortho_method in self.VALID_ORTHO_METHODS, \
            f"ortho_method must be one of {self.VALID_ORTHO_METHODS}, got '{ortho_method}'"

        self.token_type = token_type
        self.ortho_method = ortho_method
        self.token_dim = token_dim
        self.num_chords = num_chords
        self.chord_dim = token_dim // num_chords   # 256 for 1024/4

        # ---- per-modality encoders (project raw features to chord_dim) ----
        self.text_enc = nn.Sequential(
            nn.Linear(text_dim, self.chord_dim),
            nn.GELU(),
            nn.Linear(self.chord_dim, self.chord_dim),
        )
        self.vis1_enc = nn.Sequential(
            nn.Linear(vis_dim, self.chord_dim),
            nn.GELU(),
            nn.Linear(self.chord_dim, self.chord_dim),
        )
        self.vis2_enc = nn.Sequential(
            nn.Linear(vis_dim, self.chord_dim),
            nn.GELU(),
            nn.Linear(self.chord_dim, self.chord_dim),
        )
        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, self.chord_dim),
            nn.GELU(),
            nn.Linear(self.chord_dim, self.chord_dim),
        )

        # ---- projection heads (token-type specific) ----
        if token_type == "orthogonal":
            if ortho_method in ("hard", "hard_soft"):
                # Each chord is placed into a disjoint slice of token_dim.
                # The projection just zero-pads to token_dim (handled in forward).
                pass
            elif ortho_method == "soft":
                # Project each chord to full token_dim; add ortho loss.
                self.proj_text  = nn.Linear(self.chord_dim, token_dim)
                self.proj_vis1  = nn.Linear(self.chord_dim, token_dim)
                self.proj_vis2  = nn.Linear(self.chord_dim, token_dim)
                self.proj_state = nn.Linear(self.chord_dim, token_dim)
            else:
                raise ValueError(f"ortho_method '{ortho_method}' invalid for orthogonal token")

        elif token_type == "concat":
            # concat all chord outputs → Linear to token_dim
            self.fuse = nn.Linear(self.chord_dim * num_chords, token_dim)

        elif token_type == "sum_noorth":
            # project each chord to full token_dim, then sum
            self.proj_text  = nn.Linear(self.chord_dim, token_dim)
            self.proj_vis1  = nn.Linear(self.chord_dim, token_dim)
            self.proj_vis2  = nn.Linear(self.chord_dim, token_dim)
            self.proj_state = nn.Linear(self.chord_dim, token_dim)

        elif token_type == "sequential":
            # each modality is its own token, projected to token_dim for unified Transformer
            self.seq_proj_text  = nn.Linear(self.chord_dim, token_dim)
            self.seq_proj_vis1  = nn.Linear(self.chord_dim, token_dim)
            self.seq_proj_vis2  = nn.Linear(self.chord_dim, token_dim)
            self.seq_proj_state = nn.Linear(self.chord_dim, token_dim)

        print(f"CompositeTokenEncoder: type={token_type}, ortho={ortho_method}, "
              f"token_dim={token_dim}, chord_dim={self.chord_dim}")

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------
    def forward(self,
                text_feat:  torch.Tensor,   # (B, text_dim)
                vis1_feat:  torch.Tensor,   # (B, T, vis_dim)
                vis2_feat:  torch.Tensor,   # (B, T, vis_dim)
                state_feat: torch.Tensor,   # (B, T, state_dim)
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns:
            tokens: (B, T, token_dim) or (B, T*4, chord_dim) for sequential
            ortho_loss: scalar tensor or None
        """
        B, T, _ = vis1_feat.shape

        # --- encode each modality to chord_dim ---
        e_text  = self.text_enc(text_feat)                      # (B, chord_dim)
        e_vis1  = self.vis1_enc(vis1_feat)                      # (B, T, chord_dim)
        e_vis2  = self.vis2_enc(vis2_feat)                      # (B, T, chord_dim)
        e_state = self.state_enc(state_feat)                    # (B, T, chord_dim)

        # expand text across time
        e_text_t = e_text.unsqueeze(1).expand(-1, T, -1)        # (B, T, chord_dim)

        # --- compose ---
        if self.token_type == "orthogonal":
            return self._compose_orthogonal(e_text_t, e_vis1, e_vis2, e_state)
        elif self.token_type == "concat":
            return self._compose_concat(e_text_t, e_vis1, e_vis2, e_state)
        elif self.token_type == "sequential":
            return self._compose_sequential(e_text_t, e_vis1, e_vis2, e_state)
        elif self.token_type == "sum_noorth":
            return self._compose_sum_noorth(e_text_t, e_vis1, e_vis2, e_state)

    # ------------------------------------------------------------------
    # Compose strategies
    # ------------------------------------------------------------------
    def _compose_orthogonal(self, e_text, e_vis1, e_vis2, e_state):
        """
        Orthogonal composition via dimension slicing or soft regularisation.
        """
        B, T, D = e_text.shape
        ortho_loss = None

        if self.ortho_method == "hard":
            # Each chord occupies a disjoint slice of token_dim
            tokens = torch.zeros(B, T, self.token_dim, device=e_text.device,
                                 dtype=e_text.dtype)
            cd = self.chord_dim
            tokens[:, :, 0   :cd  ] = e_text
            tokens[:, :, cd  :2*cd] = e_vis1
            tokens[:, :, 2*cd:3*cd] = e_vis2
            tokens[:, :, 3*cd:4*cd] = e_state
            return tokens, None

        elif self.ortho_method == "soft":
            p_text  = self.proj_text(e_text)    # (B, T, token_dim)
            p_vis1  = self.proj_vis1(e_vis1)
            p_vis2  = self.proj_vis2(e_vis2)
            p_state = self.proj_state(e_state)
            tokens = p_text + p_vis1 + p_vis2 + p_state
            ortho_loss = self._orthogonality_loss(p_text, p_vis1, p_vis2, p_state)
            return tokens, ortho_loss

        elif self.ortho_method == "hard_soft":
            # Dimension slicing (hard) + extra ortho loss within each slice
            tokens = torch.zeros(B, T, self.token_dim, device=e_text.device,
                                 dtype=e_text.dtype)
            cd = self.chord_dim
            tokens[:, :, 0   :cd  ] = e_text
            tokens[:, :, cd  :2*cd] = e_vis1
            tokens[:, :, 2*cd:3*cd] = e_vis2
            tokens[:, :, 3*cd:4*cd] = e_state
            # Compute soft loss on the encoded chord vectors (before slicing)
            # to encourage diversity even within each chord
            ortho_loss = self._chord_diversity_loss(e_text, e_vis1, e_vis2, e_state)
            return tokens, ortho_loss

    def _compose_concat(self, e_text, e_vis1, e_vis2, e_state):
        cat = torch.cat([e_text, e_vis1, e_vis2, e_state], dim=-1)  # (B,T,4*cd)
        tokens = self.fuse(cat)  # (B, T, token_dim)
        return tokens, None

    def _compose_sequential(self, e_text, e_vis1, e_vis2, e_state):
        """Return 4 tokens per frame, each projected to token_dim."""
        B, T, _ = e_text.shape
        p_text  = self.seq_proj_text(e_text)    # (B, T, token_dim)
        p_vis1  = self.seq_proj_vis1(e_vis1)
        p_vis2  = self.seq_proj_vis2(e_vis2)
        p_state = self.seq_proj_state(e_state)
        stacked = torch.stack([p_text, p_vis1, p_vis2, p_state], dim=2)  # (B, T, 4, token_dim)
        tokens = stacked.reshape(B, T * 4, self.token_dim)
        return tokens, None

    def _compose_sum_noorth(self, e_text, e_vis1, e_vis2, e_state):
        p_text  = self.proj_text(e_text)
        p_vis1  = self.proj_vis1(e_vis1)
        p_vis2  = self.proj_vis2(e_vis2)
        p_state = self.proj_state(e_state)
        tokens = p_text + p_vis1 + p_vis2 + p_state
        return tokens, None

    # ------------------------------------------------------------------
    # Orthogonality losses
    # ------------------------------------------------------------------
    @staticmethod
    def _orthogonality_loss(*projections) -> torch.Tensor:
        """
        Frobenius-norm based pairwise orthogonality loss:
            L = sum_{i<j} ||P_i^T P_j||_F^2
        Computed on batch-averaged covariance.
        """
        loss = torch.tensor(0.0, device=projections[0].device,
                            dtype=projections[0].dtype)
        n = len(projections)
        for i in range(n):
            for j in range(i + 1, n):
                # (B, T, D) -> (B*T, D)
                pi = projections[i].reshape(-1, projections[i].shape[-1])
                pj = projections[j].reshape(-1, projections[j].shape[-1])
                # cosine similarity matrix approximation: P_i^T P_j
                gram = torch.mm(pi.T, pj) / pi.shape[0]
                loss = loss + gram.pow(2).sum()
        return loss

    @staticmethod
    def _chord_diversity_loss(*chords) -> torch.Tensor:
        """
        Encourage different chords to be diverse from each other
        (even though they live in separate dimension slices).
        """
        loss = torch.tensor(0.0, device=chords[0].device, dtype=chords[0].dtype)
        n = len(chords)
        for i in range(n):
            for j in range(i + 1, n):
                ci = chords[i].reshape(-1, chords[i].shape[-1])
                cj = chords[j].reshape(-1, chords[j].shape[-1])
                # normalise and compute cosine similarity
                ci_n = torch.nn.functional.normalize(ci, dim=-1)
                cj_n = torch.nn.functional.normalize(cj, dim=-1)
                sim = (ci_n * cj_n).sum(dim=-1).pow(2).mean()
                loss = loss + sim
        return loss

    # ------------------------------------------------------------------
    @property
    def output_dim(self) -> int:
        return self.token_dim

    @property
    def output_seq_multiplier(self) -> int:
        """How many tokens per input frame."""
        if self.token_type == "sequential":
            return self.num_chords  # 4
        return 1
