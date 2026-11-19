"""Draw the training charts that docs/lessons/ teaches you to read, from a run's metrics.jsonl.

    .venvs/teacher/bin/python scripts/plot_metrics.py --metrics work/release/runs/v1/metrics.jsonl \
        --output docs/lessons/img --gan-start 8000

One PNG per chart. Train curves are smoothed (rolling median over --smooth logged rows) because a single
batch is noisy; validation points are drawn as dots because they are logged only at each save. Needs matplotlib
(the teacher virtualenv has it; the base miniconda environment does not).
"""

import argparse
import json
from pathlib import Path

import numpy as np


def rolling_median(values, window):
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < window:
        return values
    pad = window // 2
    padded = np.pad(values, (pad, window - 1 - pad), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)


def series(rows, key):
    points = [(r["step"], r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    return (np.array([p[0] for p in points]), np.array([p[1] for p in points])) if points else (np.array([]), np.array([]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gan-start", type=int, default=8000)
    parser.add_argument("--smooth", type=int, default=51)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in args.metrics.read_text().splitlines() if line.strip()]
    args.output.mkdir(parents=True, exist_ok=True)

    def figure(name, title, panels, log_y=(), ylabel=None):
        fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.2 * len(panels)), sharex=True, squeeze=False)
        for axis, (label, lines) in zip(axes[:, 0], panels):
            for key, style in lines:
                steps, values = series(rows, key)
                if not len(steps):
                    continue
                if key.startswith("validation_"):
                    axis.plot(steps, values, "o-", markersize=2.5, linewidth=0.8, label=key, **style)
                else:
                    axis.plot(steps, values, linewidth=0.4, alpha=0.25, **style)
                    axis.plot(steps, rolling_median(values, args.smooth), linewidth=1.3, label=key + " (smoothed)", **style)
            axis.axvline(args.gan_start, color="0.4", linestyle="--", linewidth=0.8)
            axis.text(args.gan_start, axis.get_ylim()[1], " GAN starts", va="top", fontsize=8, color="0.3")
            if label in log_y:
                axis.set_yscale("log")
            axis.set_ylabel(ylabel or label)
            axis.set_title(label, fontsize=10, loc="left")
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8, loc="best")
        axes[-1, 0].set_xlabel("step")
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(args.output / name, dpi=100)
        plt.close(fig)

    figure("01-total-loss.png", "Total training loss: it jumps when the GAN starts, then falls again",
           [("loss", [("loss", {"color": "tab:blue"})])], log_y=("loss",))
    figure("02-mel-train-vs-validation.png", "Mel distance: train against held-out validation",
           [("mel", [("mel", {"color": "tab:blue"}), ("validation_predicted_mel", {"color": "tab:red"}),
                     ("validation_teacher_forced_mel", {"color": "tab:green"})])])
    figure("03-schedules.png", "What the recipe changes on purpose: learning rate and teacher forcing",
           [("learning_rate", [("learning_rate", {"color": "tab:purple"})]),
            ("teacher_fraction", [("teacher_fraction", {"color": "tab:orange"})])])
    figure("04-gan-health.png", "Adversarial phase: critic loss, generator loss, and the automatic GAN scale",
           [("discriminator / adversarial", [("discriminator", {"color": "tab:red"}), ("adversarial", {"color": "tab:blue"})]),
            ("gan_scale", [("gan_scale", {"color": "tab:brown"})])], log_y=("gan_scale",))
    figure("05-grad-norm.png", "Gradient norm before clipping (clip = 10)",
           [("grad_norm", [("grad_norm", {"color": "tab:gray"})])], log_y=("grad_norm",))
    figure("06-pause-overfit.png", "Pauses: train loss keeps falling, validation accuracy falls too",
           [("pause (train loss)", [("pause", {"color": "tab:blue"})]),
            ("pause accuracy", [("pause_accuracy", {"color": "tab:blue"}), ("validation_pause_accuracy", {"color": "tab:red"})])],
           log_y=("pause (train loss)",))
    figure("07-pitch.png", "Pitch: how much the predicted contour moves, against the recording (1.0 = same)",
           [("pitch_spread_ratio", [("pitch_spread_ratio", {"color": "tab:blue"}), ("validation_pitch_spread_ratio", {"color": "tab:red"})]),
            ("pitch error (semitones)", [("pitch_error_semitones", {"color": "tab:blue"}),
                                         ("validation_pitch_error_semitones", {"color": "tab:red"})])])
    figure("08-speed.png", "Training speed: steps per second",
           [("steps_per_second", [("steps_per_second", {"color": "tab:green"})])])
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
