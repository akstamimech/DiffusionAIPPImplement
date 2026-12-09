"""
Quantize the exported fp32 ONNX MDN policy to INT8 and measure what it costs in accuracy.

Same recipe as the imitation and diffusion policies (dynamic quantization, uint8 weights; activations quantized at run time):
  <name>_int8.onnx             per-channel weights   (recommended)
  <name>_int8_per_tensor.onnx  per-tensor weights    (slightly less accurate, possibly simpler kernels)

Accuracy is measured on real conditions from the dataset, against the fp32 model (see _evaluate.py for the columns). The policy
is one forward pass, so the numbers are deterministic. A quantization error can change a mixture weight and with it which
component is the most likely one, which is why the share of conditions that keep their argmax is reported.
"""
# --- repo root on sys.path (this file lives in a sub-package) ---
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[3]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))
# ---
import argparse
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                         # scripts/
MODELS = HERE.parent                           # planners/mdn_onnx
p = argparse.ArgumentParser()
p.add_argument("--name", default="allrows_MDN_450")
p.add_argument("--dir", type=Path, default=MODELS)
p.add_argument("--n", type=int, default=1024)
args = p.parse_args()

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

from planners.mdn_onnx.export import _evaluate as ev
from training.mdn import MDN_periodic_eval_headingremoved as m

fp32 = args.dir / f"{args.name}_fp32.onnx"
VARIANTS = {
    "int8": lambda o: quantize_dynamic(fp32, o, weight_type=QuantType.QUInt8, per_channel=True),
    "int8_per_tensor": lambda o: quantize_dynamic(fp32, o, weight_type=QuantType.QUInt8),
}
out = {}
t0 = time.time()
for label, fn in VARIANTS.items():
    path = args.dir / f"{args.name}_{label}.onnx"
    fn(str(path))
    ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])        # must load and be runnable
    out[label] = path
    print(f"built {label}: {path.stat().st_size / 1e6:.2f} MB", flush=True)
print(f"quantization took {time.time() - t0:.0f} s")

# ---------------- evaluation on real conditions ----------------
idx = np.random.default_rng(0).permutation(len(m.meanvarmarkermaps))[:args.n]
feed = ev.feed_for(m, idx)
target = m.trajectories[idx].numpy()                                           # the expert's waypoints, normalized [B,3,8]
span = ev.span_for(m)
ref = ev.predict(fp32, feed, len(idx))
print(f"\n{len(idx)} real conditions, against the fp32 model\n")
print(ev.HEADER)
results = {}
for label, path in [("fp32", fp32)] + list(out.items()):
    pred = ref if label == "fp32" else ev.predict(path, feed, len(idx))
    results[label] = ev.compare(ref, pred, target, span)
    print(ev.row(label, path, feed, results[label]), flush=True)
print("* single-thread x86 laptop timing of one network call, batch 1; NOT representative of a Raspberry Pi")
np.savez(args.dir / f"{args.name}_quant_report.npz", labels=list(results),
         **{f"{k}_{name}": v for k, r in results.items() for name, v in r.items()})
