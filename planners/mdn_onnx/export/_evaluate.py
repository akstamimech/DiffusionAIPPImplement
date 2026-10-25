"""
Accuracy and speed measurements shared by the two quantization scripts. The policy is one forward pass, so every number is
deterministic. What is measured, against the fp32 model, on real belief states from the training dataset:

  weight err   largest difference between the mixture weights pi (probabilities, 0..1)
  argmax kept  share of conditions where the most likely component is the same one as in fp32
  wp err       distance in meters between a component's waypoint and the fp32 one, over the components that carry weight
               (fp32 pi > MIN_PI), so near-dead components do not count
  nearest      mean distance (m, per waypoint) from the expert's trajectory to the closest component: how well the mixture
               covers the data (lower is better; the expert is one of several modes, so it never reaches 0)
"""
import time

import numpy as np
import onnxruntime as ort

MIN_PI = 0.05
FEED_KEYS = ("meanvarmarker_map", "current_position", "total_variance_condition")


def feed_for(m, idx):
    return {"meanvarmarker_map": m.meanvarmarkermaps[idx].numpy(), "current_position": m.conditions[idx].numpy(),
            "total_variance_condition": m.total_variance_conditions[idx].numpy()}


def span_for(m):
    return np.array([m.XY_SCALE / 2, m.XY_SCALE / 2, (m.Z_MAX - m.Z_MIN) / 2]).reshape(1, 1, 3, 1)       # normalized units -> meters


def predict(path, feed, n, chunk=128):
    """(pi [n, K] float64, components [n, K, 3, 8])."""
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = [s.run(None, {k: v[i:i + chunk] for k, v in feed.items()}) for i in range(0, n, chunk)]
    logits = np.concatenate([o[0] for o in out]).astype(np.float64)
    pi = np.exp(logits - logits.max(axis=1, keepdims=True))
    return pi / pi.sum(axis=1, keepdims=True), np.concatenate([o[1] for o in out])


def latency(path, feed, threads=1, reps=200):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    one = {k: v[:1] for k, v in feed.items()}
    for _ in range(20):
        s.run(None, one)
    ts = []
    for _ in range(reps):
        a = time.perf_counter(); s.run(None, one); ts.append(time.perf_counter() - a)
    return 1000 * float(np.median(ts))


def compare(ref, pred, target, span):
    """ref, pred: (pi, components) from predict(); target: expert waypoints [n, 3, 8] normalized."""
    pi_ref, c_ref = ref
    pi, c = pred
    weighted = pi_ref > MIN_PI                                                           # [n, K]
    err = np.linalg.norm((c - c_ref) * span, axis=2)                                     # [n, K, 8] meters
    err = err[weighted]                                                                  # components that carry weight, all 8 waypoints
    nearest = np.linalg.norm((c - target[:, None]) * span, axis=2).mean(axis=2).min(axis=1)     # [n] meters
    return {"weight_err": float(np.abs(pi - pi_ref).max()), "argmax_kept": float((pi.argmax(1) == pi_ref.argmax(1)).mean()),
            "wp_mean": float(err.mean()), "wp_p95": float(np.percentile(err, 95)), "wp_max": float(err.max()), "nearest": float(nearest.mean())}


HEADER = f"{'variant':<17}{'size MB':>8}{'ms/call*':>9}{'nearest m':>10}{'wp mean m':>10}{'wp p95 m':>9}{'wp max m':>9}{'pi err':>8}{'argmax kept':>12}"


def row(label, path, feed, r):
    return (f"{label:<17}{path.stat().st_size / 1e6:>8.2f}{latency(path, feed):>9.1f}{r['nearest']:>10.2f}{r['wp_mean']:>10.3f}"
            f"{r['wp_p95']:>9.3f}{r['wp_max']:>9.2f}{r['weight_err']:>8.4f}{100 * r['argmax_kept']:>11.1f}%")
