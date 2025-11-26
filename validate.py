import argparse, torch, torchvision.transforms as T, os
from torch.cuda.amp import autocast
from src.models import create_model
from src.helper_functions.helper_functions import mAP, CocoDetection
from src.helper_functions.vg_dataloader import get_train_test_set

def standardize_targets(dataset_name, target):
    return target.max(dim=1)[0] if dataset_name == "coco" else target

@torch.no_grad()
def evaluate(model, loader, dataset_name, use_amp=True):
    Sig = torch.nn.Sigmoid()
    preds, targets = [], []
    model.eval()
    for inp, tgt in loader:
        tgt = standardize_targets(dataset_name, tgt).cpu()
        with autocast(enabled=use_amp):
            out = Sig(model(inp.cuda())).cpu()
        preds.append(out)
        targets.append(tgt)
    y_true = torch.cat(targets).numpy()
    y_pred = torch.cat(preds).numpy()
    return mAP(y_true, y_pred)

def build_loader(args):
    if args.dataset == "coco":
        instances_path = os.path.join(args.data, "annotations/instances_val2014.json")
        ds = CocoDetection(args.data, instances_path, T.Compose([
            T.Resize((args.image_size, args.image_size)), T.ToTensor()
        ]))
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                             num_workers=args.workers, pin_memory=False)
    else:  # vg
        # Use the same lists/labels as training
        lst = "./data/vg/test_list_500.txt"
        label_json = "./data/vg/vg_category_500_labels_index.json"
        _, loader = get_train_test_set(args.data, args.data,
                                       "./data/vg/train_list_500.txt", lst,
                                       label_json, label_json, args)
    return loader

def main():
    p = argparse.ArgumentParser("Unified validator for COCO/VG")
    p.add_argument("data")
    p.add_argument("--dataset", choices=["coco","vg"], required=True)
    p.add_argument("--model-name", default="tresnet_m_2agcn")
    p.add_argument("--model-path", required=True)
    p.add_argument("--num-classes", type=int, default=None)
    p.add_argument("--image-size", type=int, default=448)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument('--graph-path', default='data/coco/coco_adj.pkl', type=str, help='path to adjacency matrix')
    p.add_argument('--feature-path', default='data/coco/node_features_COCO_PCA.pkl', type=str, help='path to feature matrix')
    p.add_argument('--t', default=0.1, type=float, help='threshold for the adjacency matrix (graph)')
    p.add_argument('--dropout', type=float, default=0, help='Dropout rate (1 - keep probability).')
    p.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')

    args = p.parse_args()

    model = create_model(args).cuda()
    state = torch.load(args.model_path, map_location="cpu")
    sd = state.get("state_dict", state.get("model", state))
    model.load_state_dict(sd, strict=False)

    loader = build_loader(args)
    score = evaluate(model, loader, args.dataset, use_amp=not args.no_amp)
    print(f"mAP score: {score:.4f}")

if __name__ == "__main__":
    main()
