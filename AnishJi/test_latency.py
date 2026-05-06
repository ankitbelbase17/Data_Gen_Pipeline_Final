import os
import time
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image
import argparse

# Enable TF32 for faster matmuls on Ampere+
torch.backends.cuda.matmul.allow_tf32 = True

def benchmark(batch_size=4, num_steps=4, num_it=5, dry_run=False, use_fa2=False):
    model_name = "black-forest-labs/FLUX.2-klein-9B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"--- Benchmarking {model_name} ---")
    print(f"Batch Size: {batch_size}")
    print(f"Steps     : {num_steps}")
    print(f"Dry Run   : {dry_run} (no disk IO)")
    print(f"Use FA2   : {use_fa2}")
    
    # Check if flash attention is available if requested
    if use_fa2:
        try:
            import flash_attn
            print(f"Flash Attention version: {flash_attn.__version__}")
        except ImportError:
            print("WARNING: flash_attn package not found. Flash Attention 2 will not be active.")

    print("Loading pipeline...")
    pipe_kwargs = {
        "torch_dtype": torch.bfloat16,
    }
    if use_fa2:
        pipe_kwargs["attn_implementation"] = "flash_attention_2"
    
    pipe = Flux2KleinPipeline.from_pretrained(model_name, **pipe_kwargs)
    
    # Use channels_last for potential speedup
    pipe.to(device, memory_format=torch.channels_last)
    
    # Check what implementation is actually being used
    if hasattr(pipe, "transformer"):
        actual_attn = getattr(pipe.transformer.config, "_attn_implementation", "unknown")
        print(f"Actual Attention Implementation: {actual_attn}")

    # Dummy inputs - pre-convert to tensors on GPU to avoid CPU-GPU bottleneck
    print("Preparing GPU tensors...")
    # Normalize images to [-1, 1] as expected by Flux/Stable Diffusion
    image_tensors = torch.zeros((batch_size, 3, 1024, 1024), dtype=torch.bfloat16, device=device).to(memory_format=torch.channels_last)
    prompts = ["make the image sunset"] * batch_size
    
    # Warmup
    print("Warming up...")
    _ = pipe(prompt=prompts[:1], image=image_tensors[:1], num_inference_steps=num_steps)
    torch.cuda.synchronize()
    
    latencies = []
    save_times = []
    
    print(f"Starting {num_it} iterations...")
    for i in range(num_it):
        t0 = time.time()
        # Note: newer diffusers might need image as tensor or Image
        # We pass tensor directly to test raw speed
        results = pipe(prompt=prompts, image=image_tensors, num_inference_steps=num_steps).images
        torch.cuda.synchronize()
        inf_time = time.time() - t0
        latencies.append(inf_time)
        
        if not dry_run:
            t_s0 = time.time()
            for idx, img in enumerate(results):
                img.save(f"test_bench_{idx}.png")
            save_time = time.time() - t_s0
            save_times.append(save_time)
            # cleanup
            for idx in range(batch_size):
                if os.path.exists(f"test_bench_{idx}.png"):
                    os.remove(f"test_bench_{idx}.png")
        
        print(f"Iteration {i+1}: Inf={inf_time:.2f}s (avg/img: {inf_time/batch_size:.3f}s)" + (f", Save={save_time:.2f}s" if not dry_run else ""))

    avg_inf = sum(latencies) / len(latencies)
    throughput = (batch_size * num_it) / sum(latencies)
    
    print("\n--- Results ---")
    print(f"Avg Inference Latency : {avg_inf:.2f}s")
    print(f"Throughput (GPU only) : {throughput:.2f} images/s")
    print(f"Latency per Image     : {avg_inf/batch_size:.3f}s")
    if not dry_run:
        avg_save = sum(save_times) / len(save_times)
        total_avg = avg_inf + avg_save
        print(f"Avg Save Latency      : {avg_save:.2f}s")
        print(f"Total Avg Latency     : {total_avg:.2f}s")
        print(f"Overall Throughput    : {(batch_size * num_it) / (sum(latencies) + sum(save_times)):.2f} images/s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--use_fa2", action="store_true", help="Attempt to use Flash Attention 2")
    args = parser.parse_args()
    
    benchmark(
        batch_size=args.batch_size, 
        num_steps=args.steps, 
        num_it=args.iters, 
        dry_run=args.dry_run,
        use_fa2=args.use_fa2
    )
