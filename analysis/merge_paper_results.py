"""
Builds results/paper: the flights the paper figures use.

    python analysis/merge_paper_results.py

CMA-ES with 200 iterations comes from results/vast (rented AMD Ryzen 9 9900X, one flight per physical core),
every other planner from results/overnight (laptop, Intel i7-1255U efficiency cores).
  B  150 s mission on the 12 held-out maps
  G  300 s flights on held-out map 51 (heatmaps)
  D  four-corner map (heatmaps use its first 300 s)
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src, vast, dst = ROOT / "results" / "overnight", ROOT / "results" / "vast", ROOT / "results" / "paper"
KEEP = {"diffusion", "imitatetrans", "mdn", "mdn_argmax", "greedy", "lawnmower"}


def label(d):
    m = re.match(r".*_viz_(.+)_m\d+_s\d+$", d.name)
    return m.group(1) if m else None


def main():
    if dst.exists():
        shutil.rmtree(dst)
    n = 0

    def cp(d, stage):
        nonlocal n
        t = dst / stage / d.name
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(d, t)
        n += 1

    for stage in ("B", "D"):
        for d in sorted((src / stage).glob("*_map_NAIP_*_viz_*")):
            if label(d) in KEEP:
                cp(d, stage)
    for d in sorted((src / "G").glob("*_map_NAIP_51_viz_*")):
        if label(d) in KEEP:
            cp(d, "G")
    for d in sorted((vast / "B").glob("*_viz_cmaes_200_*")):
        cp(d, "B")
    cp(next((vast / "J").glob("*_NAIP_51_viz_cmaes_200_*")), "G")
    cp(next((vast / "J").glob("*_NAIP_200_viz_cmaes_200_*")), "D")
    shutil.copy(src / "chosen_settings.json", dst / "chosen_settings.json")
    (dst / "README.txt").write_text(__doc__)
    print("copied", n, "flight folders into", dst)


if __name__ == "__main__":
    main()
