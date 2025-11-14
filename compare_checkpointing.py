import torch
import torch.nn.functional as F
import wandb
import yaml
import time
import json
from tokenizer import prepare_data_pipeline
from model_architecture import DecoderOnlyTransformer
import numpy as np


def reset_cuda_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def get_peak_memory_gb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 3)
    return 0.0


def train_with_checkpointing(
    model,
    processor,
    optimizer,
    train_file,
    device,
    gradient_accumulation_steps,
    use_checkpointing,
    num_epochs=1,
    batch_size=1024
):
    model.train()
    
    reset_cuda_memory()
    
    epoch_times = []
    total_loss = 0
    num_batches = 0
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        data_generator = processor.prepare_training_data(
            train_file, batch_size=batch_size, use_tqdm=False
        )
        
        accumulated_loss = 0
        optimizer.zero_grad()
        
        for batch_idx, (X_batch, y_batch) in enumerate(data_generator):
            X_batch = torch.from_numpy(X_batch).long().to(device, non_blocking=True)
            y_batch = torch.from_numpy(y_batch).long().to(device, non_blocking=True)
            
            logits = model(X_batch, use_gradient_checkpointing=use_checkpointing)
            
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y_batch.reshape(-1),
                ignore_index=processor.special_tokens["<pad>"]
            )
            
            scaled_loss = loss / gradient_accumulation_steps
            scaled_loss.backward()
            
            accumulated_loss += loss.item()
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                accumulated_loss = 0
        
        if num_batches % gradient_accumulation_steps != 0:
            remaining_steps = num_batches % gradient_accumulation_steps
            for param in model.parameters():
                if param.grad is not None:
                    param.grad *= (gradient_accumulation_steps / remaining_steps)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"Epoch {epoch+1}/{num_epochs} - Time: {epoch_time:.2f}s, Loss: {avg_loss:.4f}")
    
    peak_memory_gb = get_peak_memory_gb()
    avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
    
    return {
        'peak_memory_gb': peak_memory_gb,
        'epoch_times': epoch_times,
        'avg_epoch_time': avg_epoch_time,
        'total_epochs': num_epochs
    }


def main():
    with open("configs/hyperparams.yaml", "r") as f:
        config = yaml.safe_load(f)
        context_length = config.get("context_length", 64)
        num_of_layers = config.get("num_of_layers", 3)
        num_of_heads = config.get("num_of_heads", 8)
        gradient_accumulation_steps = config.get("gradient_accumulation_steps", 4)
    
    train_file = "data/tinystories_train.txt"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available. Memory tracking will be 0.")
    
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    print("\n" + "="*60)
    print("Preparing data pipeline...")
    print("="*60)
    processor, X_batch, y_batch, embeddings = prepare_data_pipeline(
        stories_file=train_file,
        cache_dir="cache",
        batch_size=32,
        use_fasttext=False,
        fasttext_path="cc.en.300.vec",
        device=str(device)
    )
    print(f"Vocab size: {processor.vocab_size}")
    
    results = {}
    
    configs = [
        {"name": "without_checkpointing", "use_checkpointing": False},
        {"name": "with_checkpointing", "use_checkpointing": True}
    ]
    
    for cfg in configs:
        print("\n" + "="*60)
        print(f"Training {cfg['name'].replace('_', ' ').title()}")
        print("="*60)
        
        model = DecoderOnlyTransformer(
            vocab_size=processor.vocab_size,
            d_model=256,
            num_layers=num_of_layers,
            num_heads=num_of_heads,
            d_ff=512,
            max_seq_len=context_length,
            dropout=0.1,
            fasttext_embeddings=embeddings,
            freeze_embeddings=False,
            pad_idx=processor.special_tokens['<pad>']
        )
        model = model.to(device)
        
        optimizer = model.configure_optimizers(learning_rate=3e-4)
        
        metrics = train_with_checkpointing(
            model=model,
            processor=processor,
            optimizer=optimizer,
            train_file=train_file,
            device=device,
            gradient_accumulation_steps=gradient_accumulation_steps,
            use_checkpointing=cfg['use_checkpointing'],
            num_epochs=1,
            batch_size=1024
        )
        
        results[cfg['name']] = metrics
        
        del model
        del optimizer
        torch.cuda.empty_cache()
        time.sleep(2)
    
    print("\n" + "="*60)
    print("COMPARISON RESULTS")
    print("="*60)
    
    without = results['without_checkpointing']
    with_cp = results['with_checkpointing']
    
    print(f"\n{'Metric':<30} {'Without Checkpointing':<25} {'With Checkpointing':<25} {'Difference':<20}")
    print("-" * 100)
    
    mem_diff = with_cp['peak_memory_gb'] - without['peak_memory_gb']
    mem_diff_pct = (mem_diff / without['peak_memory_gb'] * 100) if without['peak_memory_gb'] > 0 else 0
    print(f"{'Peak GPU Memory (GB)':<30} {without['peak_memory_gb']:<25.4f} {with_cp['peak_memory_gb']:<25.4f} {mem_diff:+.4f} ({mem_diff_pct:+.2f}%)")
    
    time_diff = with_cp['avg_epoch_time'] - without['avg_epoch_time']
    time_diff_pct = (time_diff / without['avg_epoch_time'] * 100) if without['avg_epoch_time'] > 0 else 0
    print(f"{'Avg Epoch Time (seconds)':<30} {without['avg_epoch_time']:<25.2f} {with_cp['avg_epoch_time']:<25.2f} {time_diff:+.2f} ({time_diff_pct:+.2f}%)")
    
    if mem_diff < 0:
        print(f"\n✓ Memory saved: {abs(mem_diff):.4f} GB ({abs(mem_diff_pct):.2f}% reduction)")
    else:
        print(f"\n✗ Memory increased: {mem_diff:.4f} GB ({mem_diff_pct:.2f}% increase)")
    
    if time_diff > 0:
        print(f"✗ Training slower: {time_diff:.2f}s per epoch ({time_diff_pct:.2f}% slower)")
    else:
        print(f"✓ Training faster: {abs(time_diff):.2f}s per epoch ({abs(time_diff_pct):.2f}% faster)")
    
    output_file = "checkpointing_comparison.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
    
    try:
        wandb.log({
            "checkpointing_comparison": {
                "without_checkpointing": without,
                "with_checkpointing": with_cp,
                "memory_savings_gb": abs(mem_diff) if mem_diff < 0 else 0,
                "memory_savings_pct": abs(mem_diff_pct) if mem_diff < 0 else 0,
                "speed_overhead_seconds": time_diff if time_diff > 0 else 0,
                "speed_overhead_pct": time_diff_pct if time_diff > 0 else 0,
            }
        })
    except:
        pass


if __name__ == "__main__":
    main()

