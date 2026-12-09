"""
Export a trained mixture density policy (training/mdn/MDN_periodic_eval_headingremoved.WaypointPredictor) to ONNX (fp32), and
write everything an external runtime needs to reproduce it: the normalization constants and coordinate bounds (deploy JSON) and
a few real input/output test vectors.

    python planners/mdn_onnx/export/export_onnx.py     # allrows_MDN_450.pth (epoch 450); set MDN_DATASET_PATH=dataset_naip_allrows_100gen.pt

ONE network call is the whole policy. It maps the belief maps, the position and the total variance to a Gaussian mixture over
the 8 control waypoints and the file outputs

    mixture_logits                 [B, K]      unnormalized log-weights of the K components (pi = softmax)
    component_waypoints_normalized [B, K, 3, 8] the mean trajectory of every component, xyz in [-1, 1]

The per-component scales (sigma) are NOT exported: the planner never uses them (a plan is the mean of one component), they only
matter for the training loss. onnx_reference.py shows the few steps around the call (input normalization, the position marker,
choosing a component, denormalization, the cubic spline).

IMPORTANT: the training module derives its normalization constants (belief mean/variance centers and scales, total-variance
stats) from the dataset in MDN_DATASET_PATH (default HIGHOPT_DATASET_NAIP_141026.pt, see
training/mdn/MDN_periodic_eval_headingremoved.py), at import time. It must be the dataset the checkpoint was trained on, or the
exported model is fed wrongly scaled inputs: allrows_MDN_450.pth needs MDN_DATASET_PATH=dataset_naip_allrows_100gen.pt.
"""
# --- repo root on sys.path (this file lives in a sub-package) ---
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[3]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))
# ---
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                         # scripts/
MODELS = HERE.parent                           # planners/mdn_onnx: where the exported files live
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=Path, default=ROOT / "planners" / "mdn" / "checkpoints" / "allrows_MDN_450.pth")
parser.add_argument("--out", type=Path, default=MODELS)
parser.add_argument("--name", default="allrows_MDN_450")
parser.add_argument("--opset", type=int, default=17)
args = parser.parse_args()

import numpy as np
import torch
import torch.nn as nn

from training.mdn import MDN_periodic_eval_headingremoved as m

args.out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)


class ExactAdaptiveAvgPool2d(nn.Module):
    """AdaptiveAvgPool2d(out) as two fixed matrix multiplies. Adaptive average pooling averages each
    rectangular bin [floor(i*n/out), ceil((i+1)*n/out)) and a rectangle average is the product of its row
    and column averages, so this is exactly equal to torch's op while also exporting to ONNX (the
    exporter cannot express adaptive pooling when the input size is not a multiple of the output size)."""

    def __init__(self, in_size, out_size):
        super().__init__()
        A = torch.zeros(out_size, in_size)
        for i in range(out_size):
            lo, hi = (i * in_size) // out_size, math.ceil((i + 1) * in_size / out_size)
            A[i, lo:hi] = 1.0 / (hi - lo)
        self.register_buffer("A", A)

    def forward(self, x):                                   # [B, C, H, W] -> [B, C, out, out]
        return torch.einsum("oh,bchw,pw->bcop", self.A, x, self.A)


class Policy(nn.Module):
    """The network without the sigma output: (mixture_logits [B, K], component_waypoints_normalized [B, K, 3, 8])."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, meanvarmarker_map, current_position, total_variance_condition):
        logits, means, _ = self.net(meanvarmarker_map, current_position, total_variance_condition)
        return logits, means


net = m.WaypointPredictor()
ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
state = m.remap_legacy_state_dict_keys(ck["model_state_dict"])
k_checkpoint = state["mixturehead.logit_mlp.3.weight"].shape[0]
if k_checkpoint != net.mixturehead.K:
    raise SystemExit(f"{args.checkpoint.name} has {k_checkpoint} mixture components, the model in training/mdn is built with {net.mixturehead.K}")
m.load_model_state_dict_compatible(net, state)
net.eval()

# --- exact pooling replacement, verified against torch's own op on random activations ---
pool = net.mean_var_marker_cnn.pool2
size_in = 25
ref_in = torch.randn(4, 128, size_in, size_in)
exact = ExactAdaptiveAvgPool2d(size_in, m.TOKEN_SPATIAL_DISC)
pool_err = (pool(ref_in) - exact(ref_in)).abs().max().item()
assert pool_err < 1e-6, f"pooling replacement is not exact ({pool_err})"
print(f"adaptive pool replacement: max abs difference vs torch = {pool_err:.2e}")
net.mean_var_marker_cnn.pool2 = exact
model = Policy(net).eval()

# --- real inputs from the dataset the model was trained on (already normalized by the training module) ---
idx = torch.randperm(len(m.meanvarmarkermaps))[:64]
mvm, pos, tv = m.meanvarmarkermaps[idx], m.conditions[idx], m.total_variance_conditions[idx]
with torch.no_grad():
    logits_torch, means_torch = model(mvm, pos, tv)
print("input shapes:", {k: tuple(v.shape) for k, v in dict(map=mvm, position=pos, total_variance=tv).items()},
      "-> outputs", tuple(logits_torch.shape), tuple(means_torch.shape))

onnx_path = args.out / f"{args.name}_fp32.onnx"
names_in = ["meanvarmarker_map", "current_position", "total_variance_condition"]
names_out = ["mixture_logits", "component_waypoints_normalized"]
torch.onnx.export(
    model, (mvm[:1], pos[:1], tv[:1]), str(onnx_path),
    input_names=names_in, output_names=names_out, opset_version=args.opset, do_constant_folding=True,
    dynamic_axes={n: {0: "batch"} for n in names_in + names_out}, dynamo=False,
)
print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")

# --- parity: onnxruntime fp32 vs torch ---
import onnx
import onnxruntime as ort

onnx.checker.check_model(onnx.load(str(onnx_path)))
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
feed = {"meanvarmarker_map": mvm.numpy(), "current_position": pos.numpy(), "total_variance_condition": tv.numpy()}
logits_ort, means_ort = sess.run(None, feed)
print(f"onnxruntime fp32 vs torch on {len(idx)} real inputs: logits max abs diff {np.abs(logits_ort - logits_torch.numpy()).max():.2e}, "
      f"component waypoints max abs diff {np.abs(means_ort - means_torch.numpy()).max():.2e}")
single = sess.run(None, {k: v[:1] for k, v in feed.items()})
print(f"batch-1 run vs batched run: logits {np.abs(single[0] - logits_ort[:1]).max():.2e}, waypoints {np.abs(single[1] - means_ort[:1]).max():.2e}")

# --- deploy metadata: everything the runtime needs besides the network ---
meta = {
    "checkpoint": args.checkpoint.name, "epoch": int(ck["epoch"]), "dataset_used_for_normalization": m.DATASET_PATH.name,
    "inputs": {
        "meanvarmarker_map": "float32 [B,3,51,51]: channel 0 = (mean - mean_center)/mean_scale, 1 = (variance - var_center)/var_scale, 2 = one-hot agent cell",
        "current_position": "float32 [B,3] agent xyz normalized to [-1,1]",
        "total_variance_condition": "float32 [B,1] = (log1p(sum of belief variance) - total_variance_center)/total_variance_scale",
    },
    "outputs": {
        "mixture_logits": "float32 [B,K]: unnormalized log-weights; pi = softmax over K",
        "component_waypoints_normalized": "float32 [B,K,3,8]: mean trajectory of each component, the 8 control waypoints with xyz normalized to [-1,1]",
    },
    "normalization": {k: float(getattr(m, k)) for k in ("mean_center", "mean_scale", "var_center", "var_scale", "total_variance_center", "total_variance_scale")},
    "world": {"xy_scale_m": float(m.XY_SCALE), "z_min_m": float(m.Z_MIN), "z_max_m": float(m.Z_MAX), "grid": 51,
              "marker": "one cell at round((xy / xy_scale) * 50) clamped to 0..50; row = y, column = x"},
    "policy": {"num_waypoints": int(m.NUM_CONTROL_WAYPOINTS), "num_components": int(k_checkpoint),
               "use": "ONE network call per plan. pi = softmax(mixture_logits). A plan is ONE component's waypoints: argmax(pi) (deterministic) or a component "
                      "drawn with probability pi (what the PyTorch planner does by default). meters = clamp(denormalize(waypoints)): x, y = (v + 1) * xy_scale / 2 "
                      "clamped to 0..xy_scale; z = (v + 1) * (z_max - z_min) / 2 + z_min clamped to z_min..z_max. The component scales are not exported "
                      "(unused at flight time). See onnx_reference.py."},
}
(args.out / f"{args.name}_deploy.json").write_text(json.dumps(meta, indent=1))
np.savez(args.out / f"{args.name}_test_vectors.npz", **feed, expected_mixture_logits_torch=logits_torch.numpy(),
         expected_component_waypoints_normalized_torch=means_torch.numpy())
print("wrote deploy JSON and test vectors")
