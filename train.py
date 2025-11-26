import argparse, os, time
import torch
import torch.utils.data
import torchvision.transforms as T
from torch.optim import lr_scheduler
from torch.cuda.amp import GradScaler, autocast

from src.models import create_model
from src.loss_functions.losses import AsymmetricLoss
from src.helper_functions.helper_functions import (
    mAP, CocoDetection, CutoutPIL, ModelEma, add_weight_decay
)
from src.helper_functions.vg_dataloader import get_train_test_set

# -------------------------
# Dataset registry + loaders
# -------------------------
def build_loaders(args):
    tf_train_common = [
        T.Resize((args.image_size, args.image_size)),
        CutoutPIL(cutout_factor=0.5) if args.dataset == "coco" else T.Lambda(lambda x: x),
        # RandAugment used in both original trainers; keep it optional via flag
        T.ToTensor(),
    ]
    tf_val = [
        T.Resize((args.image_size, args.image_size)),
        T.ToTensor(),
    ]
    if args.dataset == "coco":
        # mirrors train_COCO.py logic for paths & transforms
        instances_path_train = os.path.join(args.data, "annotations/instances_train2014.json")
        instances_path_val = os.path.join(args.data, "annotations/instances_val2014.json")
        train_ds = CocoDetection(args.data, instances_path_train, T.Compose(tf_train_common))
        val_ds = CocoDetection(args.data, instances_path_val, T.Compose(tf_val))
        num_classes = 80
    elif args.dataset == "vg":
        # mirrors train_VG.py usage of get_train_test_set
        train_list = "./data/vg/train_list_500.txt"
        test_list = "./data/vg/test_list_500.txt"
        label_json = "./data/vg/vg_category_500_labels_index.json"
        train_loader, val_loader = get_train_test_set(
            args.data, args.data, train_list, test_list, label_json, label_json, args
        )
        # We return ready-made loaders for VG (its helper already does so)
        return train_loader, val_loader, 500
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # For COCO we build loaders here (VG already provided loaders)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=False, persistent_workers=args.workers > 0
    )
    return train_loader, val_loader, num_classes

# -------------------------
# Target normalization
# -------------------------
def standardize_targets(dataset_name, target):
    """Return (batch, num_classes) float tensor in [0,1]."""
    if dataset_name == "coco":
        # COCO provides (B, 3, C) in your current setup -> take max over dim=1
        # (matches train/val code in train_COCO.py & validate_COCO.py)
        target = target.max(dim=1)[0]  # (B, C)
    elif dataset_name == "vg":
        # VG already (B, C)
        pass
    else:
        raise ValueError(dataset_name)
    return target

# -------------------------
# Checkpoint loading (robust)
# -------------------------
def load_weights_flex(model, ckpt_path):
    if not ckpt_path:
        return model
    state = torch.load(ckpt_path, map_location="cpu")
    # Try common keys first
    candidates = []
    if isinstance(state, dict):
        if "state_dict" in state: candidates.append(state["state_dict"])
        if "model" in state: candidates.append(state["model"])
    candidates.append(state)

    msd = model.state_dict()
    for cand in candidates:
        matched = {k: v for k, v in cand.items() if k in msd and msd[k].shape == v.shape}
        if matched:
            msd.update(matched)
            model.load_state_dict(msd, strict=False)
            print(f"Loaded {len(matched)} layers from {ckpt_path}")
            return model
    print(f"WARNING: no matching keys found in {ckpt_path}")
    return model

# -------------------------
# Validation (dataset-agnostic)
# -------------------------
@torch.no_grad()
def evaluate(model, ema, loader, dataset_name, use_amp=True):
    Sig = torch.nn.Sigmoid()
    preds_regular, preds_ema, targets = [], [], []
    model.eval()
    for inp, tgt in loader:
        tgt = standardize_targets(dataset_name, tgt).cpu()
        with autocast(enabled=use_amp):
            out_regular = Sig(model(inp.cuda())).cpu()
            out_ema = Sig(ema.module(inp.cuda())).cpu() if ema is not None else out_regular
        preds_regular.append(out_regular)
        preds_ema.append(out_ema)
        targets.append(tgt)
    y_true = torch.cat(targets).numpy()
    y_pred_reg = torch.cat(preds_regular).numpy()
    y_pred_ema = torch.cat(preds_ema).numpy()
    return mAP(y_true, y_pred_reg), mAP(y_true, y_pred_ema)

# -------------------------
# Train loop
# -------------------------
def train(args):
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Data
    train_loader, val_loader, inferred_num_classes = build_loaders(args)
    if args.num_classes is None:
        args.num_classes = inferred_num_classes

    # Model
    model = create_model(args).to(device)
    if args.model_path:
        model = load_weights_flex(model, args.model_path)

    # Loss / Optim
    ema = ModelEma(model, 0.9997)
    criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05, disable_torch_grad_focal_loss=True)
    parameters = add_weight_decay(model, args.weight_decay)
    optimizer = torch.optim.Adam(params=parameters, lr=args.lr, weight_decay=0)
    steps_per_epoch = len(train_loader)
    if args.lr_method == "one_cycle":
        scheduler = lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, steps_per_epoch=steps_per_epoch, epochs=args.epochs, pct_start=0.2
        )
    else:
        scheduler = lr_scheduler.MultiStepLR(
            optimizer, milestones=[20, 30, 40, 50], gamma=0.1
        )

    scaler = GradScaler(enabled=not args.no_amp)
    best = 0.0
    os.makedirs(args.save_path, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        for step, (inp, tgt) in enumerate(train_loader):
            inp = inp.to(device, non_blocking=True)
            tgt = standardize_targets(args.dataset, tgt).to(device, non_blocking=True)

            with autocast(enabled=not args.no_amp):
                logits = model(inp).float()
                loss = criterion(logits, tgt)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if args.lr_method == "one_cycle":
                scheduler.step()

            ema.update(model)

            if step % args.print_freq == 0 and step != 0:
                lr_show = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else optimizer.param_groups[0]["lr"]
                print(f"Epoch [{epoch}/{args.epochs}] Step [{step}/{steps_per_epoch}] LR {lr_show:.2e} Loss {loss.item():.3f}")

        if args.lr_method != "one_cycle":
            scheduler.step()

        # Validation
        map_reg, map_ema = evaluate(model, ema, val_loader, args.dataset, use_amp=not args.no_amp)
        cur = max(map_reg, map_ema)
        print(f"Val mAP regular {map_reg:.2f}, EMA {map_ema:.2f}  |  Best so far {best:.2f}")

        # Save best
        if cur > best:
            best = cur
            to_save = ema.module.state_dict() if map_ema >= map_reg else model.state_dict()
            tag = "ema" if map_ema >= map_reg else "model"
            ckpt = os.path.join(args.save_path, f"{args.dataset}-{tag}-epoch{epoch+1}-{cur:.2f}.ckpt")
            torch.save(to_save, ckpt)
            print("Saved:", ckpt)

# -------------------------
# CLI
# -------------------------
def build_args():
    p = argparse.ArgumentParser("Unified trainer for COCO/VG")
    p.add_argument("data", help="dataset root")
    p.add_argument("--dataset", choices=["coco", "vg"], required=True)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--image-size", type=int, default=448)
    p.add_argument("--model-name", default="tresnet_m_2agcn")
    p.add_argument("--model-path", default="", type=str)
    p.add_argument("--save-path", default="./models", type=str)
    p.add_argument("--num-classes", type=int, default=None)
    p.add_argument("--print-freq", type=int, default=100)
    p.add_argument("--lr-method", choices=["multi", "one_cycle"], default="multi")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument('--graph-path', default='data/coco/coco_adj.pkl', type=str, help='path to adjacency matrix')
    p.add_argument('--feature-path', default='data/coco/node_features_COCO_PCA.pkl', type=str, help='path to feature matrix')
    p.add_argument('--t', default=0.1, type=float, help='threshold for the adjacency matrix (graph)')
    p.add_argument('--dropout', type=float, default=0, help='Dropout rate (1 - keep probability).')
    p.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')
    
    return p.parse_args()

if __name__ == "__main__":
    args = build_args()
    train(args)
