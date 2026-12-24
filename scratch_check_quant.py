import sys
import torch
print("Python:", sys.version, flush=True)

try:
    import quanto
    print("Quanto available:", quanto.__version__, flush=True)
except Exception as e:
    print("Quanto error:", e, flush=True)

try:
    import bitsandbytes as bnb
    print("bitsandbytes available:", bnb.__version__, flush=True)
except Exception as e:
    print("bitsandbytes error:", e, flush=True)
