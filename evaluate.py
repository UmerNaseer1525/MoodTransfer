"""Held-out numbers and contact sheets for the report."""

import argparse
import json
import os
import random

import torch

from moodtransfer.data import load_tensor, prepare_dataset, tensor_to_pil
from moodtransfer.gatys import gatys_transfer
from moodtransfer.metrics import mean_scores, score_pair
from moodtransfer.model import MoodTransferNet
from moodtransfer.ops import sample_params, apply_mood
from moodtransfer.paths import RESULTS_DIR, WEIGHTS_PATH
from moodtransfer.reinhard import reinhard
from moodtransfer.vis import montage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--gatys-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    if not os.path.exists(WEIGHTS_PATH):
        raise SystemExit(f"Missing weights at {WEIGHTS_PATH}. Run train.py first.")

    _train_paths, test_paths = prepare_dataset()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = MoodTransferNet().to(device)
    net.load_head(WEIGHTS_PATH, map_location=device)
    net.eval()

    rng = random.Random(args.seed)
    ours_rows, rein_rows, identity_rows = [], [], []
    sheet_rows = []
    gatys_rows = []
    gatys_scores_ours = []
    gatys_scores = []

    for index in range(args.pairs):
        content_path, other_path = rng.sample(test_paths, 2)
        content = load_tensor(content_path, args.image_size, crop=False, flip=False).unsqueeze(0).to(device)
        other = load_tensor(other_path, args.image_size, crop=False, flip=False).unsqueeze(0).to(device)
        params = sample_params(rng)
        target = apply_mood(content[0], params).unsqueeze(0)
        reference = apply_mood(other[0], params).unsqueeze(0)
        with torch.no_grad():
            ours, _lab, _g, _b, sigma = net(content, reference, alpha=1.0)
            baseline = reinhard(content, reference)
        ours_rows.append(score_pair(ours, target, content, sigma))
        rein_rows.append(score_pair(baseline, target, content, sigma))
        identity_rows.append(score_pair(content, target, content, sigma))
        if index < 4:
            sheet_rows.append([content[0], reference[0], target[0], baseline[0], ours[0]])
        if index < 2 and args.gatys_steps > 0:
            print(f"Gatys pair {index + 1} ({args.gatys_steps} steps)...")
            painted = gatys_transfer(
                content, reference, net.encoder, net.mean, net.std, steps=args.gatys_steps
            )
            gatys_rows.append([content[0], reference[0], painted[0], ours[0]])
            gatys_scores.append(score_pair(painted, target, content, sigma))
            gatys_scores_ours.append(score_pair(ours, target, content, sigma))

    montage(
        sheet_rows,
        ["Content", "Reference", "Target", "Reinhard", "SVM-T"],
        os.path.join(RESULTS_DIR, "montage_synthetic.png"),
    )
    if gatys_rows:
        montage(
            gatys_rows,
            ["Content", "Reference", "Gatys", "SVM-T"],
            os.path.join(RESULTS_DIR, "montage_gatys.png"),
        )

    from moodtransfer.ops import PRESETS
    from moodtransfer.data import SAMPLE_DIR

    preset_rows = []
    manifest_path = os.path.join(SAMPLE_DIR, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    from PIL import Image
    from moodtransfer.data import pil_to_tensor, fit_for_model

    for item in manifest[:4]:
        content_im = fit_for_model(Image.open(os.path.join(SAMPLE_DIR, item["content"])), max_side=384)
        ref_im = fit_for_model(Image.open(os.path.join(SAMPLE_DIR, item["reference"])), max_side=384)
        content = pil_to_tensor(content_im).unsqueeze(0).to(device)
        reference = pil_to_tensor(ref_im).unsqueeze(0).to(device)
        with torch.no_grad():
            ours, *_ = net(content, reference, alpha=1.0)
            baseline = reinhard(content, reference)
        preset_rows.append([content[0], reference[0], baseline[0], ours[0]])
        tensor_to_pil(ours[0]).save(
            os.path.join(RESULTS_DIR, os.path.splitext(os.path.basename(item["content"]))[0] + "_ours.png")
        )
    montage(
        preset_rows,
        ["Content", "Reference", "Reinhard", "SVM-T"],
        os.path.join(RESULTS_DIR, "montage_presets.png"),
        tile=200,
    )

    metrics = {
        "n_pairs": args.pairs,
        "image_size": args.image_size,
        "ours": mean_scores(ours_rows),
        "reinhard": mean_scores(rein_rows),
        "identity": mean_scores(identity_rows),
    }
    if gatys_scores:
        metrics["gatys_pairs"] = len(gatys_scores)
        metrics["gatys"] = mean_scores(gatys_scores)
        metrics["ours_on_gatys_pairs"] = mean_scores(gatys_scores_ours)
    out_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
