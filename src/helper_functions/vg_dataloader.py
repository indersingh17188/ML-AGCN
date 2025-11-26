from src.helper_functions.vgdataset import VGDataset
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.transforms import RandAugment
from src.helper_functions.helper_functions import CutoutPIL

def get_train_test_set(train_dir, test_dir, train_anno, test_anno, train_label=None, test_label=None,args = None):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_data_transform = transforms.Compose([
                                      transforms.Resize((args.image_size, args.image_size)),
                                      CutoutPIL(cutout_factor=0.5),
                                      RandAugment(),
                                      transforms.ToTensor(),
                                      normalize,
                                  ])
    
    test_data_transform = transforms.Compose([
                                    transforms.Resize((args.image_size, args.image_size)),
                                    transforms.ToTensor(),
                                    normalize, # no need, toTensor does normalization
                                ])
    
    train_set = VGDataset(train_dir, train_anno, train_data_transform, train_label)
    test_set = VGDataset(test_dir, test_anno, test_data_transform, test_label)
    train_loader = DataLoader(dataset=train_set,
                              num_workers=args.workers,
                              batch_size=args.batch_size,
                              shuffle = True)
    test_loader = DataLoader(dataset=test_set,
                              num_workers=args.workers,
                              batch_size=args.batch_size,
                              shuffle = False)
    return train_loader, test_loader
