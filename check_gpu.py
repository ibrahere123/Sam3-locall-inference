"""
Check GPU memory usage and clear it
"""
import torch
import gc

print("=" * 70)
print("GPU MEMORY CHECK")
print("=" * 70)

if torch.cuda.is_available():
    # Get GPU info
    gpu_name = torch.cuda.get_device_name(0)
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    free = total_memory - allocated
    
    print(f"GPU: {gpu_name}")
    print(f"Total Memory: {total_memory:.2f} GB")
    print(f"Allocated: {allocated:.2f} GB")
    print(f"Reserved: {reserved:.2f} GB")
    print(f"Free: {free:.2f} GB")
    
    if allocated > 0.1:
        print(f"\n⚠ WARNING: {allocated:.2f} GB already allocated!")
        print("Something is using GPU memory.")
        print("\nTrying to clear...")
        
        # Clear cache
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()
        
        # Check again
        allocated_after = torch.cuda.memory_allocated(0) / 1024**3
        reserved_after = torch.cuda.memory_reserved(0) / 1024**3
        
        print(f"\nAfter clearing:")
        print(f"Allocated: {allocated_after:.2f} GB")
        print(f"Reserved: {reserved_after:.2f} GB")
        
        if allocated_after > 0.1:
            print("\n⚠ Still allocated! You may need to:")
            print("1. Close this Python session and start fresh")
            print("2. Close other applications using GPU")
            print("3. Restart your computer if needed")
    else:
        print("\n✓ GPU is clean and ready!")
else:
    print("CUDA not available")

print("=" * 70)
