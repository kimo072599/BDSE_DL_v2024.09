import os

import numpy as np
import torch
from loguru import logger

if __name__ == "__main__":
    logger.info(f"PyTorch Version={torch.__version__}")
    logger.info(torch.cuda.is_available())

    a = np.arange(9)
    # a = torch.Tensor(a)
    # print(a.device)
    # a = a.to(device="cuda:0")
    # print(a.device)

    a = torch.tensor(a, device="cuda:0")
    b = torch.tensor([5] * 9, device="cuda:0")

    print(a, b, a + b)

    logger.info(f"tensor a={a}")
    logger.info(f"tensor a={b}")
    logger.info(f"tensor a+b={a+b}")

    # print(torch.Tensor(a).numpy())
