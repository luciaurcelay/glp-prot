from __future__ import annotations
from typing import Tuple
from huggingface_hub import PyTorchModelHubMixin

import torch
import math
import numpy as np
from torch import nn
from torch import Tensor
import torch.nn.functional as F
from torch.nn import Module, ModuleList

from einops import rearrange, pack, unpack
from einops.layers.torch import Rearrange

from x_transformers.attend import Attend
from x_transformers import (
    RMSNorm,
    FeedForward
)


# mlp
def mlp(dim, dim_hidden, dim_out):
    """
    A simple Multilayer Perceptron (MLP) block.

    Args:
        dim (int): Input dimension.
        dim_hidden (int): Hidden layer dimension.
        dim_out (int): Output dimension.

    Returns:
        nn.Sequential: A sequence of Linear -> SiLU -> Linear layers.
    """
    return nn.Sequential(
        nn.Linear(dim, dim_hidden),
        nn.SiLU(),
        nn.Linear(dim_hidden, dim_out),
    )


# helpers
def exists(v):
    """Checks if a value is not None."""
    return v is not None


def default(v, d):
    """Returns v if it exists, otherwise returns d."""
    return v if exists(v) else d


def softclamp(t, value):
    """
    Applies a soft clamping function to a tensor.
    Scales t by value, applies tanh, and then scales back by value.
    This limits the range of t softly to [-value, value].
    """
    return (t / value).tanh() * value


# rmsnorm
class MultiHeadRMSNorm(Module):
    """
    Root Mean Square Normalization applied across multiple attention heads.
    Normalizes the feature dimension (d) within each head.
    """

    def __init__(self, dim, heads=1):
        """
        Args:
            dim (int): Feature dimension per head (dim_head).
            heads (int): Number of attention heads.
        """
        super().__init__()
        self.scale = dim ** 0.5  # Scaling factor for initialization (similar to ViT/DiT)
        # gamma is a learnable parameter for scaling, applied across heads and feature dim
        self.gamma = nn.Parameter(torch.ones(heads, 1, dim))

    def forward(self, x):
        """
        Args:
            x (Tensor): Input tensor of shape (batch, heads, sequence, dim_head).
        """
        # F.normalize computes RMSNorm implicitly when dim=-1 and p=2
        return F.normalize(x, dim=-1) * self.gamma * self.scale


# attention
class JointAttention(Module):
    """
    Performs joint self-attention across multiple modalities (e.g., text and image).
    It projects each modality's tokens into Q, K, V space, concatenates them,
    performs attention over the combined sequence, and then splits the outputs back.
    """

    def __init__(
            self,
            *,
            dim,
            dim_inputs: Tuple[int, ...],
            dim_head=64,
            heads=8,
            qk_rmsnorm=True,
            flash=True,
            softclamp=False,
            softclamp_value=50.,
            attend_kwargs: dict = dict()
    ):
        super().__init__()
        """
        ein notation

        b - batch
        h - heads
        n - sequence
        d - feature dimension
        """

        dim_inner = dim_head * heads

        num_inputs = len(dim_inputs)
        self.num_inputs = num_inputs

        # Separate QKV projection for each modality, mapping from dim_input to 3 * dim_inner
        self.to_qkv = ModuleList([nn.Linear(dim_input, dim_inner * 3, bias=False) for dim_input in dim_inputs])

        # Rearranges the QKV output to split into Q, K, V and heads: (b n (qkv h d)) -> (qkv b h n d)
        self.split_heads = Rearrange('b n (qkv h d) -> qkv b h n d', h=heads, qkv=3)

        # Attention mechanism from x-transformers library
        self.attend = Attend(
            flash=flash,
            softclamp_logits=softclamp,
            logit_softclamp_value=softclamp_value,
            **attend_kwargs
        )

        # Merges heads back for the output projection: (b h n d) -> (b n (h d))
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        # Separate output projection for each modality, mapping from dim_inner back to dim_input
        self.to_out = ModuleList([nn.Linear(dim_inner, dim_input, bias=False) for dim_input in dim_inputs])

        # Q/K RMSNorm setup
        self.qk_rmsnorm = qk_rmsnorm
        self.q_rmsnorms = (None,) * num_inputs
        self.k_rmsnorms = (None,) * num_inputs

        if qk_rmsnorm:
            # MultiHeadRMSNorm applied to the Q and K for each modality
            self.q_rmsnorms = ModuleList([MultiHeadRMSNorm(dim_head, heads=heads) for _ in range(num_inputs)])
            self.k_rmsnorms = ModuleList([MultiHeadRMSNorm(dim_head, heads=heads) for _ in range(num_inputs)])

        self.register_buffer('dummy', torch.tensor(0), persistent=False)

    def forward(
            self,
            inputs: Tuple[Tensor],
            masks: Tuple[Tensor | None] | None = None
    ):

        device = self.dummy.device

        assert len(inputs) == self.num_inputs

        masks = default(masks, (None,) * self.num_inputs)

        # project each modality separately for qkv
        # also handle masks, assume None means attend to all tokens

        all_qkvs = []
        all_masks = []

        # 1. Process each modality separately (QKV projection and optional Q/K RMSNorm)
        for x, mask, to_qkv, q_rmsnorm, k_rmsnorm in zip(inputs, masks, self.to_qkv, self.q_rmsnorms, self.k_rmsnorms):

            qkv = to_qkv(x)
            qkv = self.split_heads(qkv)

            # Optional QK RMSNorm per modality
            if self.qk_rmsnorm:
                q, k, v = qkv
                q = q_rmsnorm(q)
                k = k_rmsnorm(k)
                qkv = torch.stack((q, k, v))

            all_qkvs.append(qkv)

            # Handle mask per modality (create a mask of ones if None is provided)
            if not exists(mask):
                mask = torch.ones(x.shape[:2], device=device, dtype=torch.bool)

            all_masks.append(mask)

        # 2. Combine all QKV and masks for joint attention
        # Use 'pack' to concatenate the sequence dimensions of all modalities
        all_qkvs, packed_shape = pack(all_qkvs, 'qkv b h * d')
        all_masks, _ = pack(all_masks, 'b *')

        # 3. Joint Attention
        q, k, v = all_qkvs

        outs, *_ = self.attend(q, k, v, mask=all_masks)

        # 4. Merge heads and separate by modality for output projection
        outs = self.merge_heads(outs)
        # Use 'unpack' to split the combined sequence dimension back into per-modality sequences
        outs = unpack(outs, packed_shape, 'b * d')

        # 5. Output Projection for each modality
        all_outs = []

        for out, to_out in zip(outs, self.to_out):
            out = to_out(out)
            all_outs.append(out)

        return tuple(all_outs)


# adaptive layernorm
class AdaptiveLayerNorm(Module):
    def __init__(
            self,
            dim,
            dim_cond=None
    ):
        """
        A Layer Normalization module that supports conditioning, similar to AdaLN.
        If conditioned, it learns to apply a dynamic shift (beta) and scale (gamma)
        based on the condition vector (e.g., diffusion timestep embedding).
        """
        super().__init__()
        has_cond = exists(dim_cond)
        self.has_cond = has_cond

        # If conditioned, elementwise_affine is False as scale/shift are applied dynamically
        self.ln = nn.LayerNorm(dim, elementwise_affine=not has_cond)

        if has_cond:
            # Projects the condition vector to generate dynamic scale (dim) and shift (dim)
            cond_linear = nn.Linear(dim_cond, dim * 2)

            self.to_cond = nn.Sequential(
                Rearrange('b d -> b 1 d'),
                nn.SiLU(),
                cond_linear
            )

            # Initialize weights/biases for identity mapping at t=0
            nn.init.zeros_(cond_linear.weight)
            nn.init.constant_(cond_linear.bias[:dim], 1.)
            nn.init.zeros_(cond_linear.bias[dim:])

    def forward(
            self,
            x,
            cond=None
    ):
        # Assertion to ensure cond is only passed if dim_cond was set at init, and vice versa
        assert not (exists(
            cond) ^ self.has_cond), 'condition must be passed in if dim_cond is set at init. it should not be passed in if not set'

        x = self.ln(x)

        if self.has_cond:
            # Split the projected condition into scale (gamma) and shift (beta)
            gamma, beta = self.to_cond(cond).chunk(2, dim=-1)
            # Apply AdaLN: output = x * gamma + beta
            x = x * gamma + beta

        return x


# MMDiT Block Class
class MMDiTBlock(Module):
    """
    A single Multimodal Diffusion Transformer (MMDiT) block.
    It performs joint attention across all modalities followed by modality-specific
    Feed-Forward Networks (FFNs), incorporating time conditioning (AdaLN style).
    """

    def __init__(
            self,
            *,
            dim_joint_attn,
            dim_modalities: Tuple[int, ...],
            dim_conds: Tuple[int, ...],
            dim_head=64,
            heads=8,
            qk_rmsnorm=True,
            flash_attn=True,
            softclamp=False,
            softclamp_value=50.,
            ff_kwargs: dict = dict()
    ):
        super().__init__()
        self.num_modalities = len(dim_modalities)
        self.dim_modalities = dim_modalities

        # Time Conditioning (AdaDiT style) for post-attention/post-FFN scaling
        has_cond_array = [exists(dim_cond) for dim_cond in dim_conds]
        self.has_cond_array = has_cond_array
        self.cond_dict = nn.ModuleDict()

        for i, cond in enumerate(dim_conds):
            if cond is not None:
                # Linear layer to project time embedding to 2 * dim_modality
                self.cond_dict[f'cond_linear_{i}'] = nn.Linear(dim_conds[i], dim_modalities[i] * 2)

                # Sequence to generate post-branch gammas (scale factors)
                self.cond_dict[f'to_post_branch_gammas_{i}'] = nn.Sequential(
                    Rearrange('b d -> b 1 d'),
                    nn.SiLU(),
                    self.cond_dict[f'cond_linear_{i}']
                )

                # Initialize to output ones for t=0 (identity scaling)
                nn.init.zeros_(self.cond_dict[f'cond_linear_{i}'].weight)
                nn.init.constant_(self.cond_dict[f'cond_linear_{i}'].bias, 1.)

        # Joint Modality Attention
        # Adaptive Layer Norms applied *before* the joint attention (pre-norm)
        attention_layernorms = [AdaptiveLayerNorm(dim, dim_cond=dim_cond) for dim, dim_cond in
                                zip(dim_modalities, dim_conds)]
        self.attn_layernorms = ModuleList(attention_layernorms)

        self.joint_attn = JointAttention(
            dim=dim_joint_attn,
            dim_inputs=dim_modalities,
            dim_head=dim_head,
            heads=heads,
            flash=flash_attn,
            qk_rmsnorm=qk_rmsnorm,
            softclamp=softclamp,
            softclamp_value=softclamp_value,
        )

        # Feedforwards
        # Adaptive Layer Norms applied *before* the FFN (pre-norm)
        feedforward_layernorms = [AdaptiveLayerNorm(dim, dim_cond=dim_cond) for dim, dim_cond in
                                  zip(dim_modalities, dim_conds)]
        self.ff_layernorms = ModuleList(feedforward_layernorms)

        # Modality-specific Feed-Forward Networks
        feedforwards = [FeedForward(dim, **ff_kwargs) for dim in dim_modalities]
        self.feedforwards = ModuleList(feedforwards)

    def forward(
            self,
            *,
            modality_tokens: Tuple[Tensor, ...],
            modality_masks: Tuple[Tensor | None, ...] | None = None,
            time_cond=Tuple[Tensor | None, ...]
    ):
        assert len(modality_tokens) == self.num_modalities and len(time_cond) == self.num_modalities

        # Calculate post-branch gammas (scale factors) from time conditioning
        attn_gammas = [1.] * len(time_cond)  # Default to 1. if no condition
        ff_gammas = [1.] * len(time_cond)  # Default to 1. if no condition
        for i, cond in enumerate(time_cond):
            if cond is not None:
                # Splitting into attention (attn) and feedforward (ff) gammas
                attn_gammas[i], ff_gammas[i] = self.cond_dict[f'to_post_branch_gammas_{i}'](cond).chunk(2, dim=-1)

        # 1. Attention Block
        # Save residual connection
        modality_tokens_residual = list(modality_tokens)  # Create new list instead of modifying in place
        # Attention pre-norm (Adaptive Layer Norm using time_cond)
        modality_tokens = [ln(tokens, cond) for tokens, cond, ln in
                           zip(modality_tokens, time_cond, self.attn_layernorms)]

        # Joint Attention
        modality_tokens = self.joint_attn(inputs=modality_tokens, masks=modality_masks)

        # Post-attention time conditioning (scaling the attention output)
        modality_tokens = [tokens * gamma for tokens, gamma in zip(modality_tokens, attn_gammas)]

        # Add attention residual (Skip connection)
        modality_tokens = [(tokens + residual) for tokens, residual in zip(modality_tokens, modality_tokens_residual)]

        # 2. Feedforward Block
        # Save residual connection
        modality_tokens_residual = list(modality_tokens)
        # FFN pre-norm (Adaptive Layer Norm using time_cond)
        modality_tokens = [ln(tokens, cond) for tokens, cond, ln in zip(modality_tokens, time_cond, self.ff_layernorms)]
        # Modality-specific Feed-Forward Networks
        modality_tokens = [ff(tokens) for tokens, ff in zip(modality_tokens, self.feedforwards)]

        # Post-feedforward time conditioning (scaling the FFN output)
        modality_tokens = [tokens * gamma for tokens, gamma in zip(modality_tokens, ff_gammas)]

        # Add feedforward residual (Skip connection)
        modality_tokens = [(tokens + residual) for tokens, residual in zip(modality_tokens, modality_tokens_residual)]

        # Returns the updated tuple of tokens for each modality
        return modality_tokens


# MMDiT Transformer
class MMDiT(Module):
    def __init__(
            self,
            *,
            depth,
            dim_modalities: Tuple[int, ...],
            dim_conds: Tuple[int, ...],
            **block_kwargs
    ):
        """
        The main Multimodal Diffusion Transformer stack, composed of multiple MMDiTBlocks.
        It processes the tokens through a series of joint attention and FFN layers.
        """
        super().__init__()
        # Stack of MMDiTBlocks
        blocks = [MMDiTBlock(dim_modalities=dim_modalities, dim_conds=dim_conds, **block_kwargs) for _ in range(depth)]
        self.blocks = ModuleList(blocks)

        # Final RMS Normalization applied to the output of each modality
        norms = [RMSNorm(dim) for dim in dim_modalities]
        self.norms = ModuleList(norms)

    def forward(
            self,
            *,
            modality_tokens: Tuple[Tensor, ...],
            modality_masks: Tuple[Tensor | None, ...] | None = None,
            time_cond=Tuple[Tensor | None, ...]
    ):
        # Pass tokens sequentially through all MMDiT blocks
        for block in self.blocks:
            modality_tokens = block(
                time_cond=time_cond,
                modality_tokens=modality_tokens,
                modality_masks=modality_masks
            )

        # Apply final RMSNorm to the output of each modality
        modality_tokens = [norm(tokens) for tokens, norm in zip(modality_tokens, self.norms)]

        return tuple(modality_tokens)


# New stuff
class TimestepEmbedder(nn.Module):
    """
    Embeds a scalar diffusion timestep 't' into a high-dimensional vector
    using sinusoidal positional encoding and an MLP, similar to DiT/Imagen.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings (Positional Encoding style).
        :param t: a 1-D Tensor of N indices (timesteps).
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # (Implementation adapted from OpenAI's GLIDE/DiT)
        half = dim // 2
        # Frequencies: 1 / (max_period^(i / (dim/2 - 1)))
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        # Arguments for sin/cos: t * freqs
        args = t[:, None].float() * freqs[None]
        # Concatenate sin and cos components
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        # Handle odd dimensions
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        # Flattens the input time tensor (t) to a 1D tensor
        t = t.flatten()
        # Create sinusoidal frequency embedding
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        # Pass through MLP to get the final time embedding
        t_emb = self.mlp(t_freq)
        return t_emb


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    Generates 2D sinusoidal positional embeddings for a square grid (e.g., image patches).

    Args:
        embed_dim (int): The feature dimension (D).
        grid_size (int): The side length of the square grid (H=W).
        cls_token (bool): If True, reserve space for a CLS token.
        extra_tokens (int): Number of extra tokens (e.g., CLS token) to prepend.

    Returns:
        np.ndarray: Positional embedding matrix of shape [grid_size*grid_size (+ extra_tokens), embed_dim].
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    # Create the grid coordinates
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    # Prepend zeros for extra tokens if required
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    """
    Computes 2D SinCos embeddings by concatenating 1D embeddings for height and width.
    """
    assert embed_dim % 2 == 0

    # Use half of dimensions for height encoding (emb_h) and half for width (emb_w)
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    # Concatenate to get the final 2D embedding
    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    Generates 1D sinusoidal positional embeddings from a list of positions.
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    # Scale frequencies logarithmically
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    # Compute outer product: pos * omega
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding, implemented via a Conv2d layer.
    """

    def __init__(self, patch_size, in_chans=3, embed_dim=768):
        """
        Args:
            patch_size (int): The side length of the square patch.
            in_chans (int): Number of input channels (e.g., 3 for RGB).
            embed_dim (int): The feature dimension of the output patch tokens.
        """
        super().__init__()
        self.patch_size = patch_size
        # Use Conv2d with kernel_size and stride equal to patch_size to extract non-overlapping patches
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        # Input image must be divisible by patch size
        assert H % self.patch_size == 0 and W % self.patch_size == 0
        # 1. Convolution: [B, C, H, W] -> [B, embed_dim, H/P, W/P]
        x = self.proj(x)
        # 2. Flatten: [B, embed_dim, N_h, N_w] -> [B, embed_dim, N_h*N_w]
        x = x.flatten(2)
        # 3. Transpose: [B, embed_dim, N] -> [B, N, embed_dim] (Sequence-first format)
        x = x.transpose(1, 2)
        return x


class FinalLayer(nn.Module):
    """
    The final output layer of a DiT-style model (Diffusion Transformer).
    It uses an Adaptive Layer Norm (AdaLN) mechanism to condition the output
    on the diffusion timestep, followed by a linear projection.
    """

    def __init__(self, hidden_size, out_size):
        """
        Args:
            hidden_size (int): Input dimension from the DiT block.
            out_size (int): Output dimension (e.g., vocab_size for text, or patch size for image).
        """
        super().__init__()
        # Layer Norm without learnable affine parameters (scale/shift are applied dynamically by AdaLN)
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # Final linear projection
        self.linear = nn.Linear(hidden_size, out_size, bias=True)
        # MLP to generate dynamic shift and scale for the AdaLN
        self.adaLN_modulation = nn.Sequential(
            Rearrange('b d -> b 1 d'),
            nn.SiLU(),
            # Projects the time embedding (hidden_size) to 2 * hidden_size (shift and scale)
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        """
        Args:
            x (Tensor): Input tokens from the last DiT block.
            c (Tensor): Time conditioning vector.
        """
        # Generate dynamic shift and scale from the time condition
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        # Apply AdaLN: output = LayerNorm(x) * scale + shift
        x = self.norm_final(x) * scale + shift
        # Final linear projection
        x = self.linear(x)
        return x


def unpatchify(x, channels=3):
    """
    Reverses the PatchEmbed operation, reshaping a sequence of patch tokens
    back into a 4D image tensor ([B, C, H, W]).

    Args:
        x (Tensor): Input tensor of patch tokens, shape [B, N_patches, P*P*C].
        channels (int): Number of image channels (C).

    Returns:
        Tensor: Reconstructed image tensor, shape [B, C, H, W].
    """
    # Infer patch size P from the last dimension P*P*C
    patch_size = int((x.shape[2] // channels) ** 0.5)
    # Infer image height/width from the sequence length N_patches = H/P * W/P
    h = w = int(x.shape[1] ** .5)

    assert h * w == x.shape[1] and patch_size ** 2 * channels == x.shape[2]
    # Rearrange operation to transform patch tokens back to image dimensions
    x = rearrange(x, 'B (h w) (p1 p2 C) -> B C (h p1) (w p2)', h=h, p1=patch_size, p2=patch_size)
    return x


# ------------------
# Main model class
# ------------------
class MMDiTModel(nn.Module, PyTorchModelHubMixin):
    """
    A Multimodal Diffusion Transformer (MMDiT) model designed for joint
    processing of text and image modalities in a diffusion context.
    Inherits from nn.Module and PyTorchModelHubMixin for easy integration
    with Hugging Face Model Hub.
    """

    def __init__(self, activation_dim, vocab_size, context_len, text_depth, image_depth,
                 project_hidden=False, **kwargs):
        """
        Initializes the MMDiTModel.

        Args:
            activation_dim (int): Size of the flattened input vector per sample
                                  (e.g. cfg.model.activation_dim PLM activations),
                                  used for both the image-side input projection and
                                  the image output head.
            vocab_size (int): Size of the text vocabulary.
            context_len (int): Maximum sequence length for text tokens.
            text_depth (int): Number of blocks in the text-specific DiT (MMDiT) module.
            image_depth (int): Number of blocks in the image-specific DiT (MMDiT) module.
            project_hidden (bool): Whether to project the hidden states from the joint
                                   embedding block to a fixed dimension. Defaults to False.
            **kwargs: Additional arguments, typically including 'dim_modalities', 'dim_conds',
                      and arguments for the MMDiT blocks (e.g., number of attention heads).
        """
        super().__init__()
        self.activation_dim = activation_dim
        # Dimensions of the text (0) and image (1) modalities
        self.dim_modalities = kwargs['dim_modalities']
        # Dimensions of the conditioning variables (e.g., time step)
        self.dim_conds = kwargs['dim_conds']
        self.dim_text = self.dim_modalities[0]
        self.dim_image = self.dim_modalities[1]

        # Time Encoders: Separate encoders for the diffusion timestep for each modality
        # TimestepEmbedder typically converts a scalar time step 't' into a high-dimensional embedding.
        self.text_time_encoder = TimestepEmbedder(self.dim_text)
        self.image_time_encoder = TimestepEmbedder(self.dim_image)

        # Text Embeddings: Standard Transformer embedding components
        # Converts token IDs to dense vectors
        self.text_embedder = nn.Embedding(vocab_size, self.dim_text)
        # Dirichlet-FM input path: projects a noised simplex point x_t (B, S, vocab)
        # into token space. When the forward pass receives float text input, this
        # projection is used instead of the embedding table (the network then
        # conditions on x_t, t and can be sampled from a Dirichlet prior).
        self.text_simplex_embedder = nn.Linear(vocab_size, self.dim_text)
        # Positional embeddings for text sequence
        self.text_pos_embed = nn.Embedding(context_len, self.dim_text)
        nn.init.normal_(self.text_pos_embed.weight, std=0.02)

        # Image Embeddings
        # The image modality is a single flattened activation vector per sample;
        # project it to a single dim_image token (no positional embedding needed).
        self.image_embedder = nn.Linear(activation_dim, self.dim_image)

        ##
        # New
        ##
        # sep_keys = ['depth', 'dim_modalities', 'dim_conds']
        # block_kwargs = {k: v for k, v in kwargs.items() if k not in sep_keys}
        # self.initial_text_dit = MMDiT(depth = text_depth, dim_modalities = [self.dim_text], dim_conds = [self.dim_text], **block_kwargs)
        # self.initial_image_dit = MMDiT(depth = image_depth, dim_modalities = [self.dim_image], dim_conds = [self.dim_image], **block_kwargs)

        # Joint Embedding: The main MMDiT structure for cross-modal interaction
        # This part of the model performs joint attention and feature fusion between text and image tokens.
        self.joint_embedding = MMDiT(**kwargs)

        # Single Embeddings (Modality-Specific DiT blocks):
        # Additional layers of DiT blocks applied *after* the joint embedding
        # to further process each modality's features independently.
        self.has_text = text_depth > 0
        self.has_image = image_depth > 0
        sep_keys = ['depth', 'dim_modalities', 'dim_conds']
        block_kwargs = {k: v for k, v in kwargs.items() if k not in sep_keys}
        if self.has_text:
            # Text-specific DiT with text conditioning (implicitly from joint block)
            self.text_dit = MMDiT(depth=text_depth, dim_modalities=[self.dim_text], dim_conds=[self.dim_text],
                                  **block_kwargs)
        else:
            # If no text-specific blocks, potentially freeze relevant parts of the last joint block
            self.freeze_last_block(0)
        if self.has_image:
            # Image-specific DiT with image conditioning (implicitly from joint block)
            self.image_dit = MMDiT(depth=image_depth, dim_modalities=[self.dim_image], dim_conds=[self.dim_image],
                                   **block_kwargs)
        else:
            # If no image-specific blocks, potentially freeze relevant parts of the last joint block
            self.freeze_last_block(1)

        # Final Layers (Heads)
        # Converts the DiT output back to the target space (logits for text, unpatched image data for image)
        if self.has_text:
            # FinalLayer for text: maps to vocab_size (token prediction)
            self.text_final_layer = FinalLayer(self.dim_text, vocab_size)
        if self.has_image:
            # FinalLayer for image: maps back to the flattened activation_dim vector
            self.image_final_layer = FinalLayer(self.dim_image, activation_dim)

        # Hidden states projection
        # Optional projection of the joint embedding outputs to a fixed size (e.g., for compatibility with other models)
        self.project_hidden = project_hidden
        if project_hidden:
            if self.has_text:
                # Project text hidden state to 768 dimensions (e.g., BERT hidden size)
                self.text_hidden_projection = mlp(self.dim_text, self.dim_text, 768)
            if self.has_image:
                # Project image hidden state to 1024 dimensions (e.g., ViT-L hidden size)
                self.image_hidden_projection = mlp(self.dim_image, self.dim_image, 1024)

    def freeze_last_block(self, idx):
        """
        Freezes parameters related to a specific modality's output head
        in the final block of the joint embedding. This is typically done
        when no separate modality-specific blocks are used (depth=0).

        Args:
            idx (int): Modality index (0 for text, 1 for image).
        """
        last_block = self.joint_embedding.blocks[-1]
        feedforward = last_block.feedforwards[idx]
        layernorm = last_block.ff_layernorms[idx]
        # Freeze the output projection of the joint attention for this modality
        last_block.joint_attn.to_out[idx].weight.requires_grad = False
        # Freeze the conditioning block for this modality
        cond_block = last_block.cond_dict[f'cond_linear_{idx}']
        # Freeze the normalization layer for this modality
        self.joint_embedding.norms[idx].g.requires_grad = False
        # Freeze the Feed-Forward Network and its Layer Norm
        for param in feedforward.parameters():
            param.requires_grad = False
        for param in layernorm.parameters():
            param.requires_grad = False
        for param in cond_block.parameters():
            param.requires_grad = False

    def freeze_joint(self):
        """
        Freezes the entire joint embedding component, including time encoders and
        initial text/image embedders, often used in fine-tuning scenarios.
        """
        layers_to_freeze = [self.text_embedder, self.text_pos_embed, self.text_time_encoder,
                            self.image_embedder, self.image_time_encoder,
                            self.joint_embedding]
        for layer in layers_to_freeze:
            for param in layer.parameters():
                param.requires_grad = False

    def freeze_image(self):
        """
        Freezes all parameters related to the image modality.
        """
        layers_to_freeze = [self.image_embedder, self.image_time_encoder, self.image_dit, self.image_final_layer]
        for layer in layers_to_freeze:
            for param in layer.parameters():
                param.requires_grad = False

    def freeze_text(self):
        """
        Freezes all parameters related to the text modality.
        """
        layers_to_freeze = [self.text_embedder, self.text_pos_embed, self.text_time_encoder, self.text_dit,
                            self.text_final_layer]
        for layer in layers_to_freeze:
            for param in layer.parameters():
                param.requires_grad = False

    def forward(
            self,
            *,
            text_tokens,
            image,
            text_mask=None,
            image_time_cond=None,
            text_time_cond=None,
            detach_hidden=[False, False]
    ):
        """
        Forward pass of the MMDiT model.

        Args:
            text_tokens (torch.Tensor): Input for the text modality. Integer (B, S)
                token IDs (embedded via the lookup table), or float (B, S, vocab)
                noised simplex point x_t for Dirichlet flow matching (projected
                linearly; the head then emits a simplex velocity).
            image (torch.Tensor): Flattened activation vectors, shape (B, activation_dim).
            text_mask (torch.Tensor, optional): Attention mask for text tokens. Defaults to None.
            image_time_cond (torch.Tensor, optional): Diffusion timestep for image (t_image). Defaults to None.
            text_time_cond (torch.Tensor, optional): Diffusion timestep for text (t_text). Defaults to None.
            detach_hidden (list[bool], optional): If True, detach the joint embedding
                                                   output for the corresponding modality.
                                                   [detach_text, detach_image]. Defaults to [False, False].

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The output tensors for the image modality
                                                (B, 1, activation_dim) and the text modality.
        """
        # Create position indices based on sequence length for text
        positions = torch.arange(text_tokens.shape[1], device=text_tokens.device)
        # Handle batching and sequence padding/truncation
        positions = positions.unsqueeze(0).expand(text_tokens.shape[0], -1)[
            :, :text_tokens.shape[1]]  # [batch, seq_len]

        # 1. Embeddings and Positional Encoding
        # Image: flatten activation_dim vector -> single token (no positional embedding)
        image_tokens = self.image_embedder(image).unsqueeze(1)
        # Text: float input is a noised simplex point x_t (Dirichlet FM) -> linear
        # projection; integer input is token IDs -> embedding table. Positional
        # embeddings apply in both cases.
        is_simplex_input = text_tokens.is_floating_point()
        if is_simplex_input:
            text_tokens = self.text_simplex_embedder(text_tokens) + self.text_pos_embed(positions)
        else:
            text_tokens = self.text_embedder(text_tokens) + self.text_pos_embed(positions)
        # Time Conditionings: Process scalar time steps into high-dim embeddings
        text_time_cond = self.text_time_encoder(text_time_cond)
        image_time_cond = self.image_time_encoder(image_time_cond)

        ##
        # New --> Initial heads for each modality could be added here
        ##
        # text_tokens = self.initial_text_dit(
        #        modality_tokens = (text_tokens,),
        #        modality_masks = (text_mask,),
        #        time_cond = (text_time_cond,),
        #    )[0]

        # image_tokens = self.initial_image_dit(
        #        modality_tokens = (image_tokens,),
        #        modality_masks = (None,),
        #        time_cond = (image_time_cond,),
        #    )[0]

        # 2. Joint Embedding (Cross-modal processing)
        # Tokens from both modalities interact and fuse features
        text_tokens_hidden, image_tokens_hidden = self.joint_embedding(
            modality_tokens=(text_tokens, image_tokens),
            modality_masks=(text_mask, None),
            time_cond=(text_time_cond, image_time_cond),
        )

        # Optional detachment of the hidden states (e.g., for pretraining stability)
        if detach_hidden[0]:
            text_tokens_hidden = text_tokens_hidden.detach()
        if detach_hidden[1]:
            image_tokens_hidden = image_tokens_hidden.detach()

        # 3. Modality-Specific DiT Blocks and Final Layers (Heads)
        # Text Path
        if self.has_text:
            # Pass the joint hidden state through text-specific DiT blocks
            text_tokens = self.text_dit(
                modality_tokens=(text_tokens_hidden,),
                modality_masks=(text_mask,),
                time_cond=(text_time_cond,),
            )[0]
            # Apply the final layer (predict next token/noise) and condition on time
            text_tokens = self.text_final_layer(text_tokens, text_time_cond)
            if not is_simplex_input:
                # Discrete-token mode: outputs are logits. Simplex (Dirichlet FM)
                # mode: the output is a velocity on the simplex — no softmax.
                text_tokens[:, :, :-1] = text_tokens[:, :, :-1].log_softmax(dim=-1)

        # Image Path
        if self.has_image:
            # Pass the joint hidden state through image-specific DiT blocks
            image_tokens = self.image_dit(
                modality_tokens=(image_tokens_hidden,),
                modality_masks=(None,),
                time_cond=(image_time_cond,),
            )[0]

            # Apply the final layer (predict activation vector) and condition on time
            image_tokens = self.image_final_layer(image_tokens, image_time_cond)

        # 4. Project Hidden States (Optional)
        # Output the projected joint hidden states if configured
        if self.project_hidden:
            text_tokens_hidden = self.text_hidden_projection(text_tokens_hidden) if self.has_text else None
            image_tokens_hidden = self.image_hidden_projection(image_tokens_hidden) if self.has_image else None
        else:
            # Set to None if not projecting, to ensure clean return
            image_tokens_hidden = None
            text_tokens_hidden = None

        # Returns the final predictions (image noise/reconstruction, and text logits/noise)
        return image_tokens, text_tokens

