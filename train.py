"""
Supervised SatMVSNet training on WHU-TLC.

    python train.py --root ./Open --epochs 30 --crop-size 256
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import SatMVSNetConfig
from loss import multi_stage_loss
from self_refinement import SatMVSNet, _prepare_block
from whu_tlc import WHUTLCDataset, TrainSample

logger = logging.getLogger(__name__)


# cost-volume builder is per-sample so no real batching across samples
def _identity_collate(batch: List[TrainSample]) -> List[TrainSample]:
    return batch


def _step(model: SatMVSNet, sample: TrainSample,
          cfg: SatMVSNetConfig, device: torch.device,
          ) -> torch.Tensor:
    cv_cfg = copy.copy(cfg.cost_volume)
    cv_cfg.height_min = sample.height_min
    cv_cfg.height_max = sample.height_max
    imgs, builder, h_s1, o_s2, o_s3 = _prepare_block(
        sample.block, sample.ref_id, cv_cfg, device,
    )
    preds = model(imgs, builder, h_s1, o_s2, o_s3)
    gt = torch.from_numpy(sample.gt_height).unsqueeze(0).to(device)
    mask = torch.from_numpy(
        sample.valid_mask.astype(np.float32)).unsqueeze(0).to(device)
    return multi_stage_loss(preds, gt, mask, cfg.loss)


@torch.no_grad()
def evaluate(model: SatMVSNet, loader: DataLoader, cfg: SatMVSNetConfig,
             device: torch.device, max_samples: int = 20) -> float:
    # MAE on finest stage, valid pixels only
    model.eval()
    total_abs = 0.0
    total_n = 0
    seen = 0
    for batch in loader:
        sample = batch[0]
        cv_cfg = copy.copy(cfg.cost_volume)
        cv_cfg.height_min = sample.height_min
        cv_cfg.height_max = sample.height_max
        imgs, builder, h_s1, o_s2, o_s3 = _prepare_block(
            sample.block, sample.ref_id, cv_cfg, device,
        )
        preds = model(imgs, builder, h_s1, o_s2, o_s3)
        pred = preds[-1][0]
        gt = torch.from_numpy(sample.gt_height).to(device)
        mask = torch.from_numpy(sample.valid_mask).to(device)
        if mask.any():
            err = (pred - gt).abs()[mask]
            total_abs += err.sum().item()
            total_n += mask.sum().item()
        seen += 1
        if seen >= max_samples:
            break
    model.train()
    return total_abs / max(total_n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./Open")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--accum-steps", type=int, default=4,
                    help="Gradient accumulation (effective batch size).")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="./checkpoints")
    ap.add_argument("--resume", default=None,
                    help="Path to checkpoint to resume from.")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=1,
                    help="Evaluate every N epochs.")
    ap.add_argument("--limit-train", type=int, default=None,
                    help="Limit number of training samples per epoch (debug).")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = SatMVSNetConfig()
    model = SatMVSNet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model: %.2fM params", n_params / 1e6)

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr,
                                  weight_decay=args.weight_decay)

    start_epoch = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        weights = ck.get("model_state_dict", ck.get("model"))
        if weights is None:
            raise SystemExit(f"No model weights in {args.resume}")
        model.load_state_dict(weights)
        # don't restore optimizer/scheduler. an exhausted cosine can decay
        # lr to 0 and silently kill learning. fresh schedule on loaded weights
        start_epoch = ck.get("epoch", -1) + 1
        logger.info("Resumed weights from %s; "
                    "starting fresh optimizer/scheduler at epoch %d",
                    args.resume, start_epoch)

    # cosine over remaining epochs so --epochs N always means N total
    remaining = max(args.epochs - start_epoch, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=remaining)
    logger.info("Cosine LR schedule over %d remaining epochs "
                "(start lr=%.2e -> 0)", remaining, args.lr)

    train_ds = WHUTLCDataset(args.root, split="train",
                             crop_size=args.crop_size,
                             rotate_reference=True,
                             ensure_cache=False)
    test_ds = WHUTLCDataset(args.root, split="test",
                            crop_size=args.crop_size,
                            rotate_reference=False,
                            ensure_cache=False)
    logger.info("Train scenes: %d, test scenes: %d",
                len(train_ds), len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              num_workers=args.num_workers,
                              collate_fn=_identity_collate,
                              persistent_workers=args.num_workers > 0)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             num_workers=0,
                             collate_fn=_identity_collate)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_t0 = time.time()
        running = 0.0
        running_n = 0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            if args.limit_train is not None and step >= args.limit_train:
                break
            sample = batch[0]
            loss = _step(model, sample, cfg, device)
            (loss / args.accum_steps).backward()
            if (step + 1) % args.accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            running += loss.item()
            running_n += 1
            if (step + 1) % args.log_every == 0:
                avg = running / running_n
                logger.info("epoch %d step %d/%d  loss=%.4f  lr=%.2e",
                            epoch, step + 1, len(train_loader),
                            avg, scheduler.get_last_lr()[0])
                running = 0.0
                running_n = 0

        # flush leftover grad
        if running_n > 0:
            optimizer.step()
            optimizer.zero_grad()

        scheduler.step()
        epoch_dt = time.time() - epoch_t0

        ckpt_path = out_dir / f"epoch{epoch:03d}.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }, ckpt_path)

        if (epoch + 1) % args.eval_every == 0:
            mae = evaluate(model, test_loader, cfg, device)
            logger.info("[epoch %d] %.1fs  test MAE=%.3f m  ckpt=%s",
                        epoch, epoch_dt, mae, ckpt_path.name)
        else:
            logger.info("[epoch %d] %.1fs  ckpt=%s",
                        epoch, epoch_dt, ckpt_path.name)


if __name__ == "__main__":
    main()
