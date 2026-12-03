"""Print the exact runtime environment used by the standalone package."""

import json
import platform
import sys

import numpy as np
import torch
import transformers

print(json.dumps({
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    "transformers": transformers.__version__,
    "numpy": np.__version__,
}, indent=2))
