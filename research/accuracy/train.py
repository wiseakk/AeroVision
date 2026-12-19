"""Fine tune CompactOCR on disjoint synthetic training scenes. Never reads test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from research.ocr_training.encoding import ALPHABET, ENCODE
from research.ocr_training.network import CompactOCR

ROOT = Path("dist/accuracy")
INITIAL = Path("exports/ocr-training/full-gru/best.pt")
SEED = 691040


def load(*splits):
    parts = [np.load(ROOT/f"{split}-{layout}.npz") for split in splits for layout in ("1","1A")]
    images = torch.from_numpy(np.concatenate([p["images"] for p in parts])).cuda()
    texts = np.concatenate([p["texts"] for p in parts])
    ids = torch.zeros(len(texts),9,dtype=torch.long)
    for i, text in enumerate(texts):
        ids[i,:len(text)] = torch.tensor([ENCODE.get(a,len(ALPHABET)) for a in text])
    return images, ids.cuda(), torch.tensor([len(t) for t in texts]), texts


@torch.inference_mode()
def measure(model, val, boundary):
    model.eval()
    images, _, _, truth = val
    ids = torch.cat([model(x.float()/127.5-1).argmax(-1) for x in images.split(128)]).cpu().numpy()
    readings = ["".join((*ALPHABET,"?")[int(n)] for i,n in enumerate(row) if n and (not i or n!=row[i-1])) for row in ids]
    return [int(x.sum()) for x in np.split(np.array(readings)==truth,[boundary])]


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(path)


def network(invalid):
    model = CompactOCR("gru")
    if invalid:
        model.classifier = torch.nn.Linear(128,len(ALPHABET)+1)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aug", action="store_true")
    parser.add_argument("--invalid", action="store_true")
    parser.add_argument("--motion", action="store_true")
    args = parser.parse_args()
    if args.motion:
        args.invalid = True
    if args.invalid:
        args.aug = True
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    device = torch.cuda.get_device_name()
    assert "4070" in device, device
    folder = ROOT/("gru-motion" if args.motion else "gru-invalid" if args.invalid else "gru-aug" if args.aug else "gru")
    folder.mkdir(exist_ok=True)
    training = (load("motion","aug","invalid") if args.motion else load("train","aug","invalid") if args.invalid else
                load("train","aug") if args.aug else load("train"))
    split = "actual" if args.aug else "validation"
    val = load(split)
    boundary = len(np.load(ROOT/f"{split}-1.npz")["texts"])
    model = network(args.invalid).cuda()
    if sha256(INITIAL.read_bytes()).hexdigest() != "a76ce5790d282525611bd2f6fb8ddf3be48ae3748ce64d37cd2340e8fe18f424":
        raise RuntimeError("Unexpected initial checkpoint")
    base = ROOT/"gru/best.pt" if args.aug else INITIAL
    if args.invalid:
        base = ROOT/"gru-aug/best.pt"
    if args.motion:
        base = ROOT/"gru-invalid/last.pt"
        if sha256(base.read_bytes()).hexdigest() != "6f4b1f16a9b3354d51d651a51836e13fd6f1b4735e5dba8ae7365459d2021cb5":
            raise ValueError("Unexpected Alpha 4 checkpoint")
    path = folder/"last.pt" if args.resume else base
    state = torch.load(path, map_location="cpu", weights_only=True)
    if args.invalid and not args.motion and not args.resume:
        for key in ("classifier.weight","classifier.bias"):
            state["model"][key] = torch.cat([state["model"][key],model.state_dict()[key][-1:].cpu()])
    model.load_state_dict(state["model"])
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    if args.resume:
        opt.load_state_dict(state["optimizer"])
    elif (folder/"last.pt").exists():
        raise FileExistsError("Use --resume or a new output directory")
    best = state["best_score"] if args.resume else -1
    start = state.get("epoch",0) if args.resume else 0
    images, targets, lengths, _ = training
    for epoch in range(start, args.epochs+1):
        if epoch==start and args.resume:
            continue
        if epoch:
            model.train()
            opt.param_groups[0]["lr"] = .0015 if epoch <= 6 else .0005 if epoch <= 12 else .0002
            if args.aug:
                opt.param_groups[0]["lr"] = .0007 if epoch <= 4 else .00025
            if args.motion:
                opt.param_groups[0]["lr"] = .00025
            order = torch.randperm(len(images),generator=torch.Generator().manual_seed(SEED+epoch))
            for batch in order.split(128):
                ids = batch.cuda()
                inputs = images[ids].float()/127.5-1
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    logits = model(inputs)
                paths = logits.float().log_softmax(-1).transpose(0,1).contiguous()
                loss = F.ctc_loss(paths,targets[ids],torch.full((len(batch),),paths.size(0)),lengths[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                opt.step()
        exact = measure(model,val,boundary)
        row = dict(epoch=epoch,validation_raw_exact=exact,per_layout=[boundary,len(val[3])-boundary],seed=SEED,
                   device=device,lr=opt.param_groups[0]["lr"],batch_size=128)
        score = sum(exact)
        state = dict(**row,model=model.state_dict(),optimizer=opt.state_dict(),best_score=max(best,score))
        if score > best:
            save(folder/"best.pt",state)
            best = score
        save(folder/"last.pt",state)
        with (folder/"metrics.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
        print(epoch,exact,flush=True)


if __name__=="__main__":
    main()
