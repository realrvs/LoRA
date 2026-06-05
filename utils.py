import torch
import random
import numpy as np
from config import Config


def set_seed(seed: int = 42):
    """Фиксация seed для воспроизводимости"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_model_size(model):
    """Вывод размера модели в MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    print(f"Размер модели: {size_all_mb:.2f} MB")
    return size_all_mb


def get_device():
    """Определение доступного устройства"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Используется GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Используется MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print("Используется CPU")
    
    return device


# Установка seed при импорте
set_seed(Config.SEED)