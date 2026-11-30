from numpy import dtype
import torch, torch.nn as nn, torch.nn.functional as F

print(torch.device("cuda" if torch.cuda.is_available() else "cpu"));

dtypes = [
    torch.float64, torch.float32, torch.float16, torch.bfloat16,
    torch.float8_e4m3fn, torch.float8_e5m2,
    torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8,
    torch.bool
]
# common types : fp32, fp16, bf16, int64, bool
for dtype in dtypes:
    print(f"{str(dtype):25} {torch.empty((), dtype=dtype).element_size()} bytes")

print(torch.tensor([2, 52, 9], dtype=torch.float32))

print(torch.ones([2,2,2]))