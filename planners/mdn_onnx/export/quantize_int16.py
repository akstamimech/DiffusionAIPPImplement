"""
Quantize the exported fp32 ONNX MDN policy to 16 bit and measure what it costs in accuracy.

    python planners/mdn_onnx/export/quantize_int16.py     ->  allrows_MDN_450_int16.onnx

16-bit quantization is static (QDQ format): weights are int16 (per channel), activations uint16, and the activation
ranges are calibrated on real belief states, so unlike the dynamic INT8 files this needs the dataset. It uses the
com.microsoft Quantize/DequantizeLinear operators (16-bit is not in the standard opset used here).

The calibration set must be large (the imitation network's ranges, measured on 256 conditions, saturated on ~3% of unseen ones;
with 2048 the worst case was 0.2 m). Calibration and evaluation use disjoint conditions.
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
p.add_argument("--n-calib", type=int, default=2048)
p.add_argument("--n-eval", type=int, default=1024)
args = p.parse_args()

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

from planners.mdn_onnx.export import _evaluate as ev
from training.mdn import MDN_periodic_eval_headingremoved as m

fp32 = args.dir / f"{args.name}_fp32.onnx"
int16 = args.dir / f"{args.name}_int16.onnx"
perm = np.random.default_rng(0).permutation(len(m.meanvarmarkermaps))
calib_idx, eval_idx = perm[:args.n_calib], perm[-args.n_eval:]


class Reader(CalibrationDataReader):
    def __init__(self, chunks=64):
        self.items = iter([ev.feed_for(m, calib_idx[i::chunks]) for i in range(chunks)])

    def get_next(self):
        return next(self.items, None)


t0 = time.time()
quantize_static(str(fp32), str(int16), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt16, weight_type=QuantType.QInt16,
                calibrate_method=CalibrationMethod.MinMax,
                extra_options={"UseQDQContribOps": True, "ActivationSymmetric": False})
ort.InferenceSession(str(int16), providers=["CPUExecutionProvider"])           # must load and be runnable
print(f"built {int16.name}: {int16.stat().st_size / 1e6:.2f} MB in {time.time() - t0:.0f} s (calibrated on {args.n_calib} conditions)")

# ---------------- evaluation on held-out real conditions ----------------
feed = ev.feed_for(m, eval_idx)
target = m.trajectories[eval_idx].numpy()
span = ev.span_for(m)
ref = ev.predict(fp32, feed, len(eval_idx))
print(f"\n{len(eval_idx)} held-out real conditions, against the fp32 model\n")
print(ev.HEADER)
rows = [("fp32", fp32), ("int16", int16)]
int8 = args.dir / f"{args.name}_int8.onnx"
if int8.exists():
    rows.append(("int8", int8))
for label, path in rows:
    pred = ref if label == "fp32" else ev.predict(path, feed, len(eval_idx))
    print(ev.row(label, path, feed, ev.compare(ref, pred, target, span)), flush=True)
print("* single-thread x86 laptop timing of one network call, batch 1; NOT representative of a Raspberry Pi")
