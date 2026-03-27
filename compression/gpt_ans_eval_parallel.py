#!/usr/bin/env python3
"""
Parallel GPT + ANS compression eval — batches multiple segments through the
model simultaneously for ~B× throughput on a single GPU.

Each segment is independent, so we can run B of them in one forward pass
per frame position instead of B sequential passes.

Usage:
  # single file (same as original, batch_size=1):
  python3 compression/gpt_ans_eval_parallel.py examples/tokens.npy

  # multiple files, batch_size auto-selected:
  python3 compression/gpt_ans_eval_parallel.py seg0.npy seg1.npy seg2.npy ...

  # explicit batch size:
  python3 compression/gpt_ans_eval_parallel.py --batch-size 16 seg*.npy

  conda run -n sharp python3 compression/gpt_ans_eval_parallel.py examples/tokens.npy
"""
import sys, math, os, argparse
sys.path.append('.')

import numpy as np
import torch
import constriction

from utils.gpt import GPT, GPTConfig

# ── defaults ─────────────────────────────────────────────────────────────────
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
TEMPERATURE = 1.0
# How many GPU GB to reserve for activations / headroom (tune if OOM)
HEADROOM_GB = 10.0
# Model size in bfloat16, roughly
MODEL_GB    = 2.6
# KV cache per segment per layer: 2 * n_heads * max_seq * head_dim * 2 bytes
# For default config: 2 * 16 * 2580 * 64 * 2 ≈ 10 MB → 24 layers ≈ 240 MB ≈ 0.24 GB
KV_PER_SEG_GB = 0.25
# ─────────────────────────────────────────────────────────────────────────────


def auto_batch_size(device):
    if device == "cpu":
        return 1
    total_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
    available = total_gb - MODEL_GB - HEADROOM_GB
    bs = max(1, int(available / KV_PER_SEG_GB))
    print(f"  GPU: {total_gb:.0f} GB total → auto batch_size = {bs}")
    return bs


def load_model(device):
    config = GPTConfig()
    with torch.device("meta"):
        model = GPT(config)
    model.load_state_dict_from_url(assign=True)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return model.eval().to(device=device, dtype=dtype), config


def setup_kv_cache(model, config, device, batch_size):
    model.setup_caches(max_batch_size=batch_size, max_seq_length=config.block_size)
    model.causal_mask = model.causal_mask.to(device)
    model_dtype = next(model.parameters()).dtype
    for layer in model.transformer.h:
        layer.attn.kv_cache.k_cache = layer.attn.kv_cache.k_cache.to(device=device, dtype=model_dtype)
        layer.attn.kv_cache.v_cache = layer.attn.kv_cache.v_cache.to(device=device, dtype=model_dtype)


def get_frame_probs_batched(tokens_batch, f, model, config, device):
    """
    tokens_batch : list of B arrays, each shape (n_frames, 128), int32
    f            : frame index to get probabilities for
    Returns      : list of B arrays, each shape (128, vocab), float32

    Runs a single batched GPU forward pass for the context prefill, then
    one batched forward pass per token position (128 total) — B× fewer
    kernel launches vs processing segments one at a time.
    """
    B   = len(tokens_batch)
    bos = config.bos_token
    ctx_frames = config.block_size // config.tokens_per_frame - 1
    ctx_start  = max(0, f - ctx_frames)

    # Build the context token sequence for each segment.
    # All segments share the same positional structure; only the token
    # values differ — so input_pos is identical for every element in the batch.
    ctx_lists = []
    for b in range(B):
        ctx = []
        for ff in range(ctx_start, f):
            ctx.append(bos)
            ctx.extend(tokens_batch[b][ff].tolist())
        ctx.append(bos)   # BOS for frame f
        ctx_lists.append(ctx)

    ctx_len    = len(ctx_lists[0])
    ctx_tensor = torch.tensor(ctx_lists, dtype=torch.long, device=device)   # (B, ctx_len)
    input_pos  = torch.arange(0, ctx_len, device=device)

    # Batched prefill — one forward pass for all B segments
    logits     = model(ctx_tensor, input_pos)   # (B, ctx_len, vocab)
    last_logits = logits[:, -1, :]               # (B, vocab)

    all_frame_probs = [[] for _ in range(B)]

    for j in range(128):
        probs    = torch.softmax(last_logits.float() / TEMPERATURE, dim=-1)  # (B, vocab)
        probs_np = probs.cpu().numpy().astype(np.float32)
        probs_np = np.clip(probs_np, 1e-9, None)
        probs_np /= probs_np.sum(axis=-1, keepdims=True)

        for b in range(B):
            all_frame_probs[b].append(probs_np[b])

        if j < 127:
            # Feed the j-th token of frame f for all B segments in one call
            toks = torch.tensor(
                [[int(tokens_batch[b][f][j])] for b in range(B)],
                dtype=torch.long, device=device,
            )  # (B, 1)
            input_pos_j = torch.tensor([ctx_len + j], device=device)
            last_logits  = model(toks, input_pos_j)[:, 0, :]   # (B, vocab)

    return [np.array(p, dtype=np.float32) for p in all_frame_probs]  # list of B (128, vocab)


def ans_encode_segments(tokens_list, model, config, device, batch_size):
    """
    Encode all segments in tokens_list using batched GPT inference.

    tokens_list : list of N arrays, each (n_frames, 128) int32
    Returns     : list of N compressed uint32 arrays
    """
    N       = len(tokens_list)
    n_frames = tokens_list[0].shape[0]

    # Collect probabilities for every (segment, frame) pair.
    # We iterate over frames (outer) and batch over segments (inner).
    all_symbols = [[] for _ in range(N)]
    all_probs   = [[] for _ in range(N)]

    setup_kv_cache(model, config, device, batch_size=min(batch_size, N))

    with torch.no_grad():
        for f in range(n_frames):
            # Process segments in chunks of batch_size
            for batch_start in range(0, N, batch_size):
                batch_end   = min(batch_start + batch_size, N)
                actual_bs   = batch_end - batch_start
                batch       = tokens_list[batch_start:batch_end]

                if actual_bs != model.max_batch_size:
                    setup_kv_cache(model, config, device, batch_size=actual_bs)

                probs_batch = get_frame_probs_batched(batch, f, model, config, device)

                for i, b in enumerate(range(batch_start, batch_end)):
                    all_probs[b].append(probs_batch[i])           # (128, vocab)
                    all_symbols[b].extend(tokens_list[b][f].tolist())

            if f % 100 == 0:
                print(f"  frame {f}/{n_frames}", flush=True)

    # ANS encode each segment independently (segments are not arithmetically linked)
    model_family = constriction.stream.model.Categorical(perfect=False)
    compressed_list = []
    for b in range(N):
        symbols_arr = np.array(all_symbols[b], dtype=np.int32)
        probs_mat   = np.vstack(all_probs[b]).astype(np.float32)
        coder = constriction.stream.stack.AnsCoder()
        coder.encode_reverse(symbols_arr, model_family, probs_mat)
        compressed_list.append(coder.get_compressed())

    return compressed_list, all_probs


def ans_decode_segment(compressed, tokens_2d_reference, model, config, device):
    """Decode one segment and verify it matches the reference."""
    coder        = constriction.stream.stack.AnsCoder(compressed)
    model_family = constriction.stream.model.Categorical(perfect=False)
    n_frames     = len(tokens_2d_reference)
    decoded_frames = []

    with torch.no_grad():
        for f in range(n_frames):
            bos        = config.bos_token
            ctx_frames = config.block_size // config.tokens_per_frame - 1
            ctx_start  = max(0, f - ctx_frames)

            ctx = []
            for ff in range(ctx_start, f):
                ctx.append(bos)
                ctx.extend(decoded_frames[ff].tolist())
            ctx.append(bos)
            ctx_len = len(ctx)

            ctx_tensor  = torch.tensor([ctx], dtype=torch.long, device=device)
            input_pos   = torch.arange(0, ctx_len, device=device)
            logits      = model(ctx_tensor, input_pos)
            last_logits = logits[0, -1]

            frame_tokens = []
            for j in range(128):
                probs    = torch.softmax(last_logits.float() / TEMPERATURE, dim=-1)
                probs_np = probs.cpu().numpy().astype(np.float32)
                probs_np = np.clip(probs_np, 1e-9, None)
                probs_np /= probs_np.sum()

                tj = int(coder.decode(model_family, probs_np[np.newaxis])[0])
                frame_tokens.append(tj)

                if j < 127:
                    cur_token   = torch.tensor([[tj]], dtype=torch.long, device=device)
                    input_pos_j = torch.tensor([ctx_len + j], device=device)
                    last_logits = model(cur_token, input_pos_j)[0, 0]

            decoded_frames.append(np.array(frame_tokens, dtype=np.int32))

    decoded = np.array(decoded_frames, dtype=np.int32).reshape(-1)
    original = tokens_2d_reference.reshape(-1)
    assert np.all(decoded == original), "MISMATCH – decode failed!"
    return decoded


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Parallel GPT+ANS compression eval")
    parser.add_argument("files", nargs="+", help="Token .npy files to compress")
    parser.add_argument("--batch-size", type=int, default=0,
                        help="Segments to process in parallel (0 = auto based on GPU memory)")
    parser.add_argument("--skip-decode", action="store_true",
                        help="Skip lossless decode verification (faster)")
    args = parser.parse_args()

    tokens_list = []
    for path in args.files:
        raw = np.load(path)
        tokens_list.append(raw.astype(np.int32).reshape(len(raw), 128))
    N        = len(tokens_list)
    n_frames = tokens_list[0].shape[0]
    n_tokens_per_seg = n_frames * 128
    raw_bits_per_seg = n_tokens_per_seg * 10
    raw_bytes_per_seg = raw_bits_per_seg / 8

    print(f"Segments: {N}  |  frames/seg: {n_frames}  |  tokens/seg: {n_tokens_per_seg}")
    print(f"Raw size/seg: {raw_bytes_per_seg/1024:.1f} KB\n")

    print("Loading GPT model...")
    model, config = load_model(DEVICE)
    print(f"  block_size={config.block_size}, tokens_per_frame={config.tokens_per_frame}\n")

    batch_size = args.batch_size if args.batch_size > 0 else auto_batch_size(DEVICE)
    batch_size = min(batch_size, N)
    print(f"Batch size: {batch_size} segments\n")

    print("=== Encoding ===")
    import time
    t0 = time.time()
    compressed_list, _ = ans_encode_segments(tokens_list, model, config, DEVICE, batch_size)
    elapsed = time.time() - t0
    print(f"\nEncoded {N} segment(s) in {elapsed:.1f}s  ({elapsed/N:.1f}s/seg)\n")

    for i, compressed in enumerate(compressed_list):
        ans_bytes = compressed.nbytes
        ans_ratio = raw_bytes_per_seg / ans_bytes
        print(f"  seg {i}: {ans_bytes/1024:.1f} KB  →  {ans_ratio:.2f}× compression")

    total_ans_bytes  = sum(c.nbytes for c in compressed_list)
    total_raw_bytes  = N * raw_bytes_per_seg
    overall_ratio    = total_raw_bytes / total_ans_bytes
    print(f"\n  Overall: {total_ans_bytes/1024:.1f} KB compressed  →  {overall_ratio:.2f}× (lzma baseline: ~1.6×)\n")

    if not args.skip_decode:
        print("=== Verifying lossless decode (first segment) ===")
        # Re-setup cache for single-segment decode
        setup_kv_cache(model, config, DEVICE, batch_size=1)
        with torch.no_grad():
            ans_decode_segment(compressed_list[0], tokens_list[0], model, config, DEVICE)
        print("✓ First segment decoded losslessly.\n")


if __name__ == "__main__":
    main()
