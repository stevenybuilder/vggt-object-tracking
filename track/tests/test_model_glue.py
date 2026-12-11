"""Exercise the real-model code path of run_vggt.py (class VGGTModel: imports, weight loading call,
VGGT's loader, the forward call, output unpacking, pose decoding, timers) on the Mac, with stand-ins
injected for `torch` and the `vggt` package. The stand-in model returns ground truth plus a fixed
rotation error, so the scored error must equal it. This tests the glue, not torch or VGGT.

  .venv-sim/bin/python track/tests/test_model_glue.py
"""
import os
import sys
import types
from contextlib import contextmanager

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import inputs as I  # noqa: E402
import run_vggt as RV  # noqa: E402
import score  # noqa: E402

DEMO = os.path.join(C.PROJECT_ROOT, "sim", "out", "demo_scan")
NOISE = 1.5
CURRENT = {}


class T:
    """Minimal tensor stand-in backed by numpy."""
    def __init__(self, a):
        self.a = np.asarray(a)

    shape = property(lambda self: self.a.shape)

    def to(self, *_):
        return self

    def detach(self):
        return self

    def float(self):
        return T(self.a.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self.a


@contextmanager
def _null(*_, **__):
    yield


def fake_torch():
    tm = types.ModuleType("torch")
    tm.__version__ = "stand-in"
    tm.bfloat16, tm.float16, tm.float32 = "bf16", "fp16", "fp32"
    tm.version = types.SimpleNamespace(cuda="stand-in")
    tm.no_grad, tm.autocast = _null, _null
    tm.from_numpy = T
    tm.Tensor = T  # scipy probes torch.Tensor when a module named torch is loaded
    tm.load = lambda *a, **k: {}
    tm.cuda = types.SimpleNamespace(
        get_device_capability=lambda *a: (8, 9), get_device_name=lambda *a: "stand-in GPU",
        synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 123 * 2**20, max_memory_reserved=lambda: 456 * 2**20)
    return tm


class FakeNet:
    def to(self, *_):
        return self

    def eval(self):
        return self

    def __call__(self, images, query_points=None):
        gt, geo = CURRENT["gt"], CURRENT["geo"]
        batch = {"gt": gt, "geometry": geo, "model_hw": images.shape[-2:],
                 "query_points": None if query_points is None else query_points.a.astype(np.float64)}
        o = RV.FakeVGGT(NOISE, 7.0, 1)(batch)
        out = {"pose_enc": T(o["pose_enc"][None]), "depth_conf": T(o["depth_conf"][None]),
               "depth": T(np.ones(o["depth_conf"].shape + (1,), np.float32)[None])}
        if query_points is not None:
            out.update({"track": T(o["track"][None]), "vis": T(o["vis"][None]), "conf": T(o["track_conf"][None])})
        return out


def fake_vggt_modules():
    mods = {}
    for name in ("vggt", "vggt.models", "vggt.models.vggt", "vggt.utils", "vggt.utils.load_fn",
                 "vggt.utils.pose_enc"):
        mods[name] = types.ModuleType(name)
    mods["vggt.models.vggt"].VGGT = types.SimpleNamespace(from_pretrained=lambda w: FakeNet())

    def load(paths, mode="crop"):
        return T(np.stack([I.vggt_preprocess_np(np.asarray(Image.open(p).convert("RGB")), mode)[0] for p in paths]))

    def decode(pe, hw):
        e, i = RV.pose_encoding_to_extri_intri_np(pe.a, tuple(hw))
        return T(e.astype(np.float32)), T(i.astype(np.float32))
    mods["vggt.utils.load_fn"].load_and_preprocess_images = load
    mods["vggt.utils.pose_enc"].pose_encoding_to_extri_intri = decode
    return mods


def main():
    sys.modules["torch"] = fake_torch()
    sys.modules.update(fake_vggt_modules())
    orig = RV.prepare_scan

    def stash(scan_dir, gt, *a, **k):
        geo = orig(scan_dir, gt, *a, **k)
        CURRENT.update(gt=gt, geo=geo)
        return geo
    RV.prepare_scan = stash
    root = os.path.join(C.PROJECT_ROOT, "track", "out_glue_test")
    preds = RV.main(["--scan", DEMO, "--weights", "stand-in-weights", "--tracks", "16", "--save_depth",
                     "--out_root", root])
    worst = worst_pos = 0.0
    for p in preds:
        ls = score.score_pred(p)
        doc = C.read_pred(p)
        e = np.array([x["err_deg"] for x in ls[1:]])
        worst = max(worst, float(np.abs(e - NOISE).max()))
        worst_pos = max(worst_pos, max(x["pos_err_mm"] for x in ls))  # the stand-in model injects no offset
        m = doc["meta"]
        npz = np.load(os.path.join(os.path.dirname(p), "raw_outputs.npz"))
        assert m["timing"]["peak_gpu_mem_mib"] == 123 and m["timing"]["model_wall_s"] is not None
        assert m["checks"]["preprocess_replica_max_abs_diff"] == 0
        assert m["checks"]["decode_port_max_abs_diff_extrinsic"] < 1e-5
        assert {"depth", "track", "vis", "track_conf"} <= set(npz.files)
        print(f"  {doc['settings']['input_mode']:<12} scored {e.min():.5f}..{e.max():.5f} deg (injected {NOISE}); "
              f"timing/memory recorded; npz has depth and tracks")
    assert worst < 1e-3 and worst_pos < 1e-3
    print(f"ALL PASS (largest deviation from the injected error {worst:.2e} deg; largest position error "
          f"{worst_pos:.2e} mm with no position offset injected)")
    C.dump_json({"injected_deg": NOISE, "max_abs_deviation_deg": worst, "max_pos_err_mm": worst_pos,
                 "n_preds": len(preds)},
                os.path.join(C.PROJECT_ROOT, "track", "results", "test_model_glue.json"))


if __name__ == "__main__":
    main()
