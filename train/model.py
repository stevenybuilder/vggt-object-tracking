"""Model pieces for the pilot: LoRA on the aggregator's global attention, camera-only forward, VGGT's camera loss."""
import math
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VGGT_REPO = os.path.join(ROOT, "third_party", "vggt")
sys.path.insert(0, VGGT_REPO)
from vggt.heads.camera_head import CameraHead  # noqa: E402
from vggt.models.aggregator import Aggregator  # noqa: E402
from vggt.utils.pose_enc import extri_intri_to_pose_encoding  # noqa: E402

# the local snapshot pilot_setup.py / setup_rt.py download (same as tools/colab/g0b_driver.py WEIGHTS), else the hub id
WEIGHTS = os.path.join(ROOT, "weights", "VGGT-1B") if os.path.isdir(os.path.join(ROOT, "weights", "VGGT-1B")) \
    else "facebook/VGGT-1B"


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) B A x, with B = 0 at init (Hu et al. 2021), W and b frozen."""
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scale, self.enabled = base, r, alpha / r, True
        for p in base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + (x @ self.lora_A.to(x.dtype).t() @ self.lora_B.to(x.dtype).t()) * self.scale
        return y


def inject_lora(aggregator, r=8, alpha=32.0, targets=("qkv", "proj"), blocks="global_blocks"):
    """Wrap attn.<targets> of every block in module.<blocks> (arm A: aggregator.global_blocks; arm B small:
    camera_head.trunk). Returns the LoRA parameter names relative to the module passed."""
    for blk in getattr(aggregator, blocks):
        for name in targets:
            setattr(blk.attn, name, LoRALinear(getattr(blk.attn, name), r, alpha))
    return [n for n, _ in aggregator.named_parameters() if "lora_" in n]


def set_lora(module, enabled: bool):
    for m in module.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled


class CameraVGGT(nn.Module):
    """Aggregator + camera head only (VGGT.forward minus depth/point/track heads; same call order and autocast rule)."""
    def __init__(self, aggregator, camera_head):
        super().__init__()
        self.aggregator, self.camera_head = aggregator, camera_head

    def forward(self, images, return_tokens=False):
        if images.dim() == 4:
            images = images.unsqueeze(0)
        toks, _ = self.aggregator(images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            pose_list = self.camera_head([toks[-1].float()])
        if return_tokens:
            return pose_list, toks[-1][:, :, 0].float()
        return pose_list


def load_stock(device="cuda"):
    """Stock VGGT-1B reduced to aggregator + camera head (the depth/point/track heads are never used here)."""
    from vggt.models.vggt import VGGT
    m = VGGT.from_pretrained(WEIGHTS)
    return CameraVGGT(m.aggregator, m.camera_head).to(device)


def tiny_model(embed_dim=32, depth=24, heads=4, img_size=56, patch=14, seed=0):
    """Randomly initialised VGGT-shaped model for CPU tests (conv patch embed instead of DINOv2)."""
    torch.manual_seed(seed)
    agg = Aggregator(img_size=img_size, patch_size=patch, embed_dim=embed_dim, depth=depth, num_heads=heads,
                     patch_embed="conv")
    return CameraVGGT(agg, CameraHead(dim_in=2 * embed_dim, num_heads=heads, trunk_depth=2))


def camera_loss(pose_list, gt_enc, gamma=0.6, w_trans=1.0, w_rot=1.0, w_fov=0.5, weight=5.0):
    """VGGT training/loss.py compute_camera_loss with loss_type l1, every frame kept (no valid-point mask).
    pose_list: per-iteration predictions (B,S,9); gt_enc: (B,S,9). Returns (weighted total, dict of terms)."""
    n = len(pose_list)
    lt = lr = lf = 0.0
    for i, p in enumerate(pose_list):
        w = gamma ** (n - i - 1)
        lt = lt + (p[..., :3] - gt_enc[..., :3]).abs().clamp(max=100).mean() * w
        lr = lr + (p[..., 3:7] - gt_enc[..., 3:7]).abs().mean() * w
        lf = lf + (p[..., 7:] - gt_enc[..., 7:]).abs().mean() * w
    lt, lr, lf = lt / n, lr / n, lf / n
    cam = lt * w_trans + lr * w_rot + lf * w_fov
    return cam * weight, {"loss_T": float(lt), "loss_R": float(lr), "loss_FL": float(lf), "loss_camera": float(cam)}


def gt_encoding(extrinsics, intrinsics, hw):
    """Labels (B,S,3,4) + crop K (B,S,3,3) -> VGGT pose encoding (B,S,9), absT_quaR_FoV."""
    return extri_intri_to_pose_encoding(extrinsics, intrinsics, hw, pose_encoding_type="absT_quaR_FoV")
