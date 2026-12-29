import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data import DataLoader, Subset
from data import get_datasets, split_forget_retain
from model import get_model

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    
    train_loss, correct, total = 0, 0, 0
   
    for  (X, y) in (loader):
        # Send data to target device
        X, y = X.to(device), y.to(device)

        # 1. Forward pass
        y_pred = model(X)

        # 2. Calculate  and accumulate loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item() 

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

@torch.no_grad()
def evaluate(model, loader, device):
   
    
    # Put model in eval mode
    model.eval() 
    
    correct, total = 0, 0
    
    # Turn on inference context manager
    with torch.no_grad():
        # Loop through DataLoader batches
        for  (X, y) in (loader):
            # Send data to target device
            X, y = X.to(device), y.to(device)
    
            # 1. Forward pass
            test_pred_logits = model(X)

            
            
            correct += (test_pred_logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
            
    # Adjust metrics to get average  accuracy per batch 
    
    test_acc = correct / total
    return  test_acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["original", "retrain"], default="original")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--forget_class", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    train_set, test_set = get_datasets()
    # if mode == "retrain": use the retain set instead of train_set
    if args.mode == "retrain":
        _, train_set = split_forget_retain(train_set, args.forget_class)
            # TEMPORARY: small subset for quick local test – remove before Kaggle!
    train_set = Subset(train_set, range(500))
    test_set = Subset(test_set, range(200))

    #  DataLoaders (batch_size=128, shuffle=True for train, False for test)
    train_loader =DataLoader(train_set, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False)
    
    model = get_model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    os.makedirs("checkpoints", exist_ok=True)
    for epoch in range(args.epochs):
        loss,acc= train_one_epoch(model,train_loader,loss_fn,optimizer,device)
        test_acc=evaluate(model,test_loader,device)
        scheduler.step() 
        print(f"Epoch {epoch+1}: loss {loss:.3f}, train acc {acc:.3f}, test acc {test_acc:.3f}")
        torch.save(model.state_dict(), f"checkpoints/{args.mode}.pt")

if __name__ == "__main__":
    main()