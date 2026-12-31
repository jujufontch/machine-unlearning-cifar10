import os
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from data import get_datasets, get_eval_train_set, split_forget_retain
from model import get_model
from train import evaluate

MODELS = ["original", "retrain", "finetune", "gradient_ascent"]


def load_model(name, device):
     model = get_model()
     model.load_state_dict(torch.load(f"checkpoints/{name}.pt", map_location=device))
     return model.to(device)
    


@torch.no_grad()
def get_probs(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
     # Loop through data loader data batches
    for (X, y) in loader:
        # Send data to target device
        X, y = X.to(device), y.to(device)
        logits = model(X)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu())
        all_labels.append(y.cpu())
        
    return torch.cat(all_probs), torch.cat(all_labels)
    
    


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    forget_class = 0

    _, test_set = get_datasets()
    eval_train = get_eval_train_set()
    forget_eval, retain_eval = split_forget_retain(eval_train, forget_class)

    loaders = {
        "forget": DataLoader(forget_eval, batch_size=256, shuffle=False),
        "retain": DataLoader(retain_eval, batch_size=256, shuffle=False),
        "test": DataLoader(test_set, batch_size=256, shuffle=False),
    }

    p_true = {}   # name → tensor of p(true class) on forget set

    for name in MODELS:
        model = load_model(name, device)
        
        f= evaluate(model,loaders["forget"],device)
        r= evaluate(model,loaders["retain"],device)
        t= evaluate(model,loaders["test"],device)
        probs, labels = get_probs(model, loaders["forget"], device)
        p_true[name] = probs[torch.arange(len(labels)), labels]
        print(f"{name:16s} forget {f:.3f} retain {r:.3f} test {t:.3f} mean p_true {p_true[name].mean():.3f}")

        

    os.makedirs("results", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    
    for ax, name in zip(axes.flat, MODELS):
        ax.hist(p_true[name].numpy(), bins=20, range=(0, 1))
        ax.set_title(f"{name} (mean {p_true[name].mean():.2f})")
        

    fig.supxlabel("p(true class = airplane)")
    fig.supylabel("number of forget images")
    fig.suptitle("Confidence on the forget set")
    plt.tight_layout()
    plt.savefig("results/confidence_forget.png", dpi=150)
    print("Saved results/confidence_forget.png") 


if __name__ == "__main__":
    main()