"""Train the mood head. VGG-19 stays frozen."""

import argparse
import os
import random
import time

import torch

from moodtransfer.data import load_tensor, prepare_dataset
from moodtransfer.detail import blur
from moodtransfer.lab import rgb_to_lab
from moodtransfer.model import MoodTransferNet
from moodtransfer.ops import sample_params, apply_mood
from moodtransfer.paths import RESULTS_DIR, WEIGHTS_PATH
from moodtransfer.selfcheck import run_checks
from moodtransfer.vis import plot_loss


def sample_batch(paths, size, batch_size, rng):
    contents, references, targets = [], [], []
    for _ in range(batch_size):
        content_path, other_path = rng.sample(paths, 2)
        content = load_tensor(content_path, size, crop=True, flip=True, rng=rng)
        other = load_tensor(other_path, size, crop=True, flip=True, rng=rng)
        params = sample_params(rng)
        target = apply_mood(content, params)
        reference = apply_mood(other, params)
        contents.append(content)
        references.append(reference)
        targets.append(target)
    return torch.stack(contents), torch.stack(references), torch.stack(targets)


def mood_loss(lab_out, lab_target, lab_content, delta_gain, delta_bias, sigma):
    def norm(lab):
        return torch.cat(
            [lab[:, 0:1] / 100.0, lab[:, 1:2] / 128.0, lab[:, 2:3] / 128.0], dim=1
        )

    low = (blur(norm(lab_out), sigma) - blur(norm(lab_target), sigma)).abs().mean()
    color = (norm(lab_out).mean(dim=(2, 3)) - norm(lab_target).mean(dim=(2, 3))).abs().mean()
    hp_out = lab_out[:, 0:1] - blur(lab_out[:, 0:1], sigma)
    hp_content = lab_content[:, 0:1] - blur(lab_content[:, 0:1], sigma)
    edges = (hp_out - hp_content).abs().mean() / 100.0
    smooth = (delta_gain[:, :, :, 1:] - delta_gain[:, :, :, :-1]).abs().mean()
    smooth = smooth + (delta_gain[:, :, 1:, :] - delta_gain[:, :, :-1, :]).abs().mean()
    smooth = smooth + (delta_bias[:, :, :, 1:] - delta_bias[:, :, :, :-1]).abs().mean()
    smooth = smooth + (delta_bias[:, :, 1:, :] - delta_bias[:, :, :-1, :]).abs().mean()
    total = low + 0.75 * color + 0.15 * edges + 0.02 * smooth
    return total, float(low.detach()), float(edges.detach()), float(smooth.detach())


def save_checkpoint(net, steps, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "head": net.head_state_dict(),
            "steps": steps,
            "sigma": net.sigma,
            "sigma_base_size": net.sigma_base_size,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    run_checks()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train_paths, test_paths = prepare_dataset()
    print(f"train images: {len(train_paths)}   test images: {len(test_paths)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    net = MoodTransferNet().to(device)
    if args.resume and os.path.exists(WEIGHTS_PATH):
        net.load_head(WEIGHTS_PATH, map_location=device)
        print(f"resumed {WEIGHTS_PATH}")

    content, reference, target = sample_batch(train_paths, args.image_size, 1, random.Random(1))
    content, reference = content.to(device), reference.to(device)
    with torch.no_grad():
        _preview, _lab, gain, bias, _sigma = net(content, reference, alpha=1.0)
    gain_mag = gain.abs().mean().item()
    bias_mag = bias.abs().mean().item()
    print(f"fresh residual gain {gain_mag:.5f}  bias {bias_mag:.5f}")
    if (gain_mag > 0.02 or bias_mag > 0.5) and not args.resume:
        raise RuntimeError("A fresh residual should start at zero so the closed-form match is unchanged.")

    optimizer = torch.optim.Adam(net.trainable_parameters(), lr=args.lr)
    losses = []
    hold_c = load_tensor(test_paths[0], args.image_size, crop=False, flip=False, rng=random.Random(0)).unsqueeze(0)
    hold_o = load_tensor(test_paths[1 % len(test_paths)], args.image_size, crop=False, flip=False, rng=random.Random(1)).unsqueeze(0)
    hold_params = sample_params(random.Random(3))
    hold_target = apply_mood(hold_c[0], hold_params).unsqueeze(0).to(device)
    hold_ref = apply_mood(hold_o[0], hold_params).unsqueeze(0).to(device)
    hold_c = hold_c.to(device)
    started = time.time()
    net.train()
    for step in range(1, args.steps + 1):
        content, reference, target = sample_batch(
            train_paths, args.image_size, args.batch_size, rng
        )
        content = content.to(device)
        reference = reference.to(device)
        target = target.to(device)
        optimizer.zero_grad(set_to_none=True)
        _rgb, lab_out, delta_gain, delta_bias, sigma = net(content, reference, alpha=1.0)
        with torch.no_grad():
            lab_target = rgb_to_lab(target)
            lab_content = rgb_to_lab(content)
        total, low, edges, smooth = mood_loss(
            lab_out, lab_target, lab_content, delta_gain, delta_bias, sigma
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(list(net.trainable_parameters()), 1.0)
        optimizer.step()
        losses.append(float(total.detach()))
        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed = time.time() - started
            with torch.no_grad():
                held, *_rest = net(hold_c, hold_ref, alpha=1.0)
                held_err = (held - hold_target).abs().mean().item()
            print(
                f"step {step:4d}/{args.steps}  loss {total.item():.4f}  "
                f"low {low:.4f}  held {held_err:.4f}  {elapsed:.0f}s",
                flush=True,
            )
        if step % 50 == 0 or step == args.steps:
            save_checkpoint(net, step, WEIGHTS_PATH)
    plot_loss(losses, os.path.join(RESULTS_DIR, "training_loss.png"))
    with open(os.path.join(RESULTS_DIR, "training_loss.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(f"{value:.6f}" for value in losses))
    print(f"saved {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
