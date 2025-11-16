"""
Language-to-action models for robots.

This module provides two model variants:
- Language-Action (LA): text-only policy that maps natural language to continuous
  robot actions using a pretrained language encoder.
- Vision-Language-Action (VLA): multimodal policy that fuses camera frames and
  language using a pretrained CLIP backbone.

Both variants lean on pretrained models from Hugging Face and add a small action
head that you can fine-tune on robot trajectories.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor


def default_device(prefer: Optional[str] = None) -> torch.device:
    """Choose a device, preferring CUDA if available unless overridden."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class ActionPrediction:
    """Container for predicted actions."""

    actions: torch.Tensor  # shape: (batch, action_dim)

    def numpy(self):
        return self.actions.cpu().detach().numpy()


class ActionMLP(nn.Module):
    """Small head that turns embeddings into action vectors."""

    def __init__(self, input_dim: int, action_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or max(128, input_dim // 2)
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.net(embeddings)


class LanguageActionModel(nn.Module):
    """
    Text-only language-to-action policy (LA).

    Uses a pretrained text encoder to embed instructions, then a small head
    projects to a continuous action (default: 7-DoF pose + gripper scalar).
    """

    def __init__(
        self,
        text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        action_dim: int = 7,
        device: Optional[str] = None,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.device = default_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        if freeze_encoder:
            for p in self.text_encoder.parameters():
                p.requires_grad = False
        hidden_size = self.text_encoder.config.hidden_size
        self.action_head = ActionMLP(hidden_size, action_dim)
        self.to(self.device)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0]
        return self.action_head(cls)

    @torch.no_grad()
    def predict(self, instructions: Sequence[str]) -> ActionPrediction:
        """Predict actions for a batch of instructions."""
        self.eval()
        tokens = self.tokenizer(
            list(instructions),
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        actions = self.forward(tokens["input_ids"], tokens["attention_mask"])
        return ActionPrediction(actions=actions.cpu())


class VisionLanguageActionModel(nn.Module):
    """
    Multimodal vision-language-to-action policy (VLA).

    Builds on a pretrained CLIP backbone (vision + text) and fuses both embeddings
    to predict continuous actions.
    """

    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        action_dim: int = 7,
        device: Optional[str] = None,
        freeze_encoders: bool = True,
    ):
        super().__init__()
        self.device = default_device(device)
        # Prefer fast tokenizer and safetensors weights to avoid torch.load vulnerability checks.
        self.processor = CLIPProcessor.from_pretrained(clip_model_name, use_fast=True)
        self.clip = CLIPModel.from_pretrained(clip_model_name, use_safetensors=True)
        if freeze_encoders:
            for p in self.clip.parameters():
                p.requires_grad = False
        fusion_dim = self.clip.config.projection_dim * 2
        self.action_head = ActionMLP(fusion_dim, action_dim, hidden_dim=self.clip.config.projection_dim)
        self.to(self.device)

    def forward(self, images: List, texts: Sequence[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.device)
        outputs = self.clip(**inputs)
        fused = torch.cat([outputs.image_embeds, outputs.text_embeds], dim=-1)
        return self.action_head(fused)

    @torch.no_grad()
    def predict(self, images: List, instructions: Sequence[str]) -> ActionPrediction:
        """
        Predict actions for (image, instruction) pairs.

        Images should be PIL Images or tensors accepted by CLIPProcessor.
        """
        self.eval()
        actions = self.forward(images, instructions)
        return ActionPrediction(actions=actions.cpu())


def demo() -> None:
    """
    Small demo that runs both models on dummy inputs.

    Downloads pretrained weights on first run; a GPU is used if available.
    """
    import numpy as np
    from PIL import Image

    device = default_device()
    instructions = ["Pick up the red block and place it on the blue block."]

    la_model = LanguageActionModel(device=str(device))
    la_pred = la_model.predict(instructions)
    print("LA actions:", la_pred.numpy())

    # Create a placeholder RGB image (you would pass a real camera frame here).
    dummy_image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    vla_model = VisionLanguageActionModel(device=str(device))
    vla_pred = vla_model.predict([dummy_image], instructions)
    print("VLA actions:", vla_pred.numpy())


if __name__ == "__main__":
    demo()
