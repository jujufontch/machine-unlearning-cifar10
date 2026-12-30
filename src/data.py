import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def get_eval_train_set(root="./data"):
    train_data = datasets.CIFAR10(
    root=root, # where to download data to?
    train=True,# get training data
    download=True, # download data if it doesn't exist on disk
    transform=get_transforms(train=False), # images come as PIL format, we want to turn into Torch tensors
    target_transform=None # you can transform labels as well
    )
    
    # Setup testing data
    test_data = datasets.CIFAR10(
    root=root,
    train=False, # get test data
    download=True,
    transform=get_transforms(train=False)
     )
    
    return train_data, test_data 
    


def get_datasets(root="./data"):
    # TODO: train_set = datasets.CIFAR10(root, train=True, download=True, transform=...)
    # TODO: test_set  = same with train=False
    
    train_data = datasets.CIFAR10(
    root=root, # where to download data to?
    train=True,# get training data
    download=True, # download data if it doesn't exist on disk
    transform=get_transforms(train=True), # images come as PIL format, we want to turn into Torch tensors
    target_transform=None # you can transform labels as well
)

# Setup testing data
    test_data = datasets.CIFAR10(
    root=root,
    train=False, # get test data
    download=True,
    transform=get_transforms(train=False)
 )

    return train_data, test_data 

def split_forget_retain(train_set, forget_class: int):
    labels = torch.tensor(train_set.targets)
    mask = labels == forget_class 
    forget_idx = torch.where(mask)[0] 
    retain_idx = torch.where(~mask)[0] 
    return Subset(train_set, forget_idx.tolist()), Subset(train_set, retain_idx.tolist())

def get_transforms(train: bool):
    
    if train:
        return transforms.Compose([ transforms.RandomCrop(32, padding=4), 
                                   transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(),
                                   transforms.Normalize(MEAN, STD)])
    return transforms.Compose([  transforms.ToTensor(),
                                 transforms.Normalize(MEAN, STD) ])
    
     
if __name__ == "__main__":
    train_set, test_set = get_datasets()
    print(len(train_set), len(test_set))
    img, label = train_set[0]
    print(img.shape, label, train_set.classes[label])
    forget, retain = split_forget_retain(train_set, forget_class=0)
    print(len(forget), len(retain))
    print(img.min(), img.max())