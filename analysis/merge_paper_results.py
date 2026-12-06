"""
Builds results/paper2: the flights the paper uses.

    python analysis/merge_paper_results.py

  B      main comparison, 150 s, 12 held-out maps
           MAD-AIPP, ImitateTrans, MDN, greedy   results/vast_main  (AMD Ryzen 9 5900X, 3 noise seeds)
           CMA-ES with 200 iterations             results/vast       (AMD Ryzen 9 9900X, 1 noise seed)
           CMA-ES with 10 iterations              results/vast10     (AMD Ryzen 9 7900X, 3 noise seeds)
           lawnmower                              results/overnight  (laptop; it does no planning, so its flight does not depend on the CPU)
  B5900  CMA-ES with 200 iterations on the 5900X (results/vast_main), for a same-machine check of the main comparison
  G      heatmap section, 300 s, 12 held-out maps, CMA-ES (200 it.), MAD-AIPP, ImitateTrans, MDN, noise seed 1   results/vast300 (9900X)
  K      MAD-AIPP on map 51, 300 s, sampling seeds 2 to 4 with the noise of seed 1                                 results/vast300 (9900X)
  D      four-corner map from the centre, 300 s, the same four planners, 3 noise seeds                             results/vast300 (9900X)
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
dst = R / "paper2"


def label(d):
    m = re.match(r".*_viz_(.+)_m\d+_s\d+$", d.name)
    return m.group(1) if m else None


def main():
    if dst.exists():
        shutil.rmtree(dst)
    n = 0

    def take(src_stage, keep, out_stage):
        nonlocal n
        for d in sorted(src_stage.glob("*_map_NAIP_*_viz_*")):
            if label(d) in keep and any(d.glob("map_*_summary.json")):
                shutil.copytree(d, dst / out_stage / d.name)
                n += 1

    take(R / "vast_main" / "B", {"diffusion", "imitatetrans", "mdn", "greedy"}, "B")
    take(R / "vast" / "B", {"cmaes_200"}, "B")
    if (R / "vast10" / "B").exists():
        take(R / "vast10" / "B", {"cmaes_expert"}, "B")
    take(R / "overnight" / "B", {"lawnmower"}, "B")
    take(R / "vast_main" / "B", {"cmaes_200"}, "B5900")
    for st in ("G", "K", "D"):
        take(R / "vast300" / st, {"cmaes_200", "diffusion", "imitatetrans", "mdn"}, st)
    shutil.copy(R / "overnight" / "chosen_settings.json", dst / "chosen_settings.json")
    for f, name in ((R / "vast_main" / "machine.txt", "machine_5900X.txt"), (R / "vast" / "machine.txt", "machine_9900X.txt"),
                    (R / "vast10" / "machine.txt", "machine_7900X.txt")):
        if f.exists():
            shutil.copy(f, dst / name)
    (dst / "README.txt").write_text(__doc__)
    print("copied", n, "flight folders into", dst)


if __name__ == "__main__":
    main()
