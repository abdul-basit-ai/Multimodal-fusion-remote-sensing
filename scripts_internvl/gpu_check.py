import torch, sys

print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
n = torch.cuda.device_count()
print(f"GPU count: {n}")
total_vram = 0
for i in range(n):
    props = torch.cuda.get_device_properties(i)
    vram_gb = props.total_mem / 1e9
    total_vram += vram_gb
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)} -- {vram_gb:.1f} GB VRAM")
print(f"Total VRAM: {total_vram:.1f} GB")
if n == 0:
    print("ERROR: No GPUs detected! Aborting.")
    sys.exit(1)
