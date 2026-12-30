import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import get_datasets, get_eval_train_set, split_forget_retain
from model import get_model
from train import train_one_epoch, evaluate      # wiederverwenden!


def load_original(device):
    model = get_model()
    model.load_state_dict(torch.load("checkpoints/original.pt", map_location=device))
    return model.to(device)
    


def report(model, loaders, device, tag):
    f= evaluate(model,loaders["forget"],device)
    r= evaluate(model,loaders["retain"],device)
    t= evaluate(model,loaders["test"],device)
    print(f"{tag}: forget {f:.3f}, retain {r:.3f}, test {t:.3f}")
    

def gradient_ascent_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
        
    train_loss, correct, total = 0, 0, 0
       
    for  (X, y) in (loader):
            # Send data to target device
            X, y = X.to(device), y.to(device)
    
            # 1. Forward pass
            y_pred = model(X)
    
            # 2. Calculate  and accumulate loss
            ce = loss_fn(y_pred, y)     # der normale, positive Loss
            loss = -ce                  # das, was optimiert wird
            train_loss += ce.item()     # für die Ausgabe den positiven Wert speichern
                
            # 3. Optimizer zero grad
            optimizer.zero_grad()
    
            # 4. Loss backward
            loss.backward()
    
            # 5. Optimizer step
            optimizer.step()
    
        
            correct += (y_pred.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    
        # Adjust metrics to get average loss and accuracy per batch 
    train_loss = train_loss / len(loader)
    train_acc = correct / total  
        
    return train_loss ,train_acc
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["finetune", "gradient_ascent"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--forget_class", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # Training data (with augmentation) – for the unlearning itself
    train_set, test_set = get_datasets()
    forget_train, retain_train = split_forget_retain(train_set, args.forget_class)

    # Evaluation data (no augmentation) – for measuring
    eval_train = get_eval_train_set()
    forget_eval, retain_eval = split_forget_retain(eval_train, args.forget_class)

    loaders = {
    "forget": DataLoader(forget_eval, batch_size=256, shuffle=False),
    "retain": DataLoader(retain_eval, batch_size=256, shuffle=False),
    "test": DataLoader(test_set, batch_size=256, shuffle=False),
}

    model = load_original(device)
    report(model, loaders, device, "before")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

    if  args.method == "finetune" :
        loader = DataLoader(retain_train, batch_size=128, shuffle=True, num_workers=4)
    if args.method == "gradient_ascent" :
        loader = DataLoader(forget_train,  batch_size=128, shuffle=True, num_workers=4)

    for epoch in range(args.epochs):
       if args.method == "finetune" :
           train_one_epoch(model,loader,loss_fn,optimizer, device)
       if args.method == "gradient_ascent" :
           gradient_ascent_epoch(model,loader,loss_fn,optimizer,device)
       report(model, loaders, device, f"epoch {epoch+1}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), f"checkpoints/{args.method}.pt")
   

if __name__ == "__main__":
    main()