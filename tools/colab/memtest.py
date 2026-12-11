"""Runtime: peak GPU memory of the real VGGT call vs frame count (object mode, clip_nips_box_cov15), and which
attention kernel SDPA uses. Writes nothing into the results tree."""
import os, sys, json, time
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1")
os.chdir("/content/vggt_run"); sys.path.insert(0, "track")
import numpy as np, torch
import run_vggt as RV
m = RV.VGGTModel("weights/VGGT-1B", "cuda", "auto")
print("param dtype", next(m.model.parameters()).dtype, "weights MiB", torch.cuda.memory_allocated() / 2**20, flush=True)
print("sdpa flash", torch.backends.cuda.flash_sdp_enabled(), "mem_eff", torch.backends.cuda.mem_efficient_sdp_enabled(),
      "math", torch.backends.cuda.math_sdp_enabled(), flush=True)
import vggt.layers.attention as A
print("fused_attn default:", [ (n, getattr(mod, 'fused_attn', None)) for n, mod in list(m.model.named_modules()) if hasattr(mod, 'fused_attn')][:2], flush=True)
D = "sim/out/sweep_v1_mj41/clip_nips_box_cov15/rgb"
paths = sorted(os.path.join(D, f) for f in os.listdir(D))
for n in (8, 16, 30, 60):
    imgs = m.load(paths[:n], mode="crop").to("cuda")
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=m.dtype):
            out = m.model(imgs)
        torch.cuda.synchronize()
        print(f"frames {n}: peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, reserved "
              f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB, {time.perf_counter() - t0:.2f} s", flush=True)
        del out
    except torch.cuda.OutOfMemoryError as e:
        print(f"frames {n}: OOM", str(e)[:200], flush=True)
    torch.cuda.empty_cache()
print("MEMTEST DONE", flush=True)
