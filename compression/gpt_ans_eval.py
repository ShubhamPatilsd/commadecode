#!/usr/bin/env python3
"""
Evaluate GPT + ANS (tANS via constriction) compression on the example tokens file.

Two things are measured:
  1. Theoretical bits  – GPT cross-entropy gives the Shannon lower-bound.
  2. Actual ANS bytes  – constriction encodes/decodes and verifies losslessness.

Run:
  conda run -n sharp python3 compression/gpt_ans_eval.py
"""
import sys, math, os
sys.path.append('.')

import numpy as np
import torch
import constriction

from utils.gpt import GPT, GPTConfig

# ── config ──────────────────────────────────────────────────────────────────
TOKENS_PATH       = "examples/tokens.npy"
DEVICE            = "cuda" if torch.cuda.is_available() else "cpu"
TOP_P             = 0.99
TEMPERATURE       = 1.0
SKIP_THEORETICAL  = True     # set False to re-run cross-entropy section
DRY_RUN           = "--dry-run" in sys.argv
COMPRESSED_CACHE  = "compressed_cache.npy"  # set to None to always re-encode
# ─────────────────────────────────────────────────────────────────────────────


def load_model(device):
    config = GPTConfig()
    with torch.device("meta"):
        model = GPT(config)
    model.load_state_dict_from_url(assign=True)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return model.eval().to(device=device, dtype=dtype), config


def get_probs(logits_1d: torch.Tensor, temperature=1.0) -> np.ndarray:
    """Convert raw logits (vocab,) → float32 probability array."""
    probs = torch.softmax(logits_1d.float() / temperature, dim=-1)
    return probs.cpu().numpy().astype(np.float32)


def build_frame_input(tokens_2d, frame_idx, config, bos):
    """
    Build the input token sequence for predicting frame `frame_idx`.

    tokens_2d : (n_frames, 128) int32
    Returns   : 1-D LongTensor of shape (context_len + 129,)
                  where the last 129 = [BOS, t0..t127] is the current frame.
    """
    ctx_frames = config.block_size // config.tokens_per_frame - 1  # = 19
    ctx_start  = max(0, frame_idx - ctx_frames)

    seq = []
    for ff in range(ctx_start, frame_idx):
        seq.append(bos)
        seq.extend(tokens_2d[ff].tolist())
    seq.append(bos)                        # BOS for current frame
    seq.extend(tokens_2d[frame_idx].tolist())
    return torch.tensor(seq, dtype=torch.long)


# ── theoretical bits (cross-entropy) ────────────────────────────────────────

def compute_theoretical_bits(tokens_2d, model, config, device):
    bos = config.bos_token
    total_bits = 0.0

    with torch.no_grad():
        for f in range(len(tokens_2d)):
            inp = build_frame_input(tokens_2d, f, config, bos).to(device)
            # inp[-128:] are the 128 actual tokens of frame f
            # logits[i] predicts inp[i+1]
            # so logits at positions [-129:-1] predict the 128 actual tokens
            logits = model(inp.unsqueeze(0))[0]          # (L, vocab)
            frame_logits = logits[-129:-1]               # (128, vocab)
            log_probs    = torch.log_softmax(frame_logits.float() / TEMPERATURE, dim=-1)
            targets      = inp[-128:]                    # actual tokens
            bits = -log_probs[torch.arange(128), targets] / math.log(2)
            total_bits += bits.sum().item()

            if f % 100 == 0:
                print(f"  frame {f}/{len(tokens_2d)}  cumulative avg bits/tok "
                      f"= {total_bits / ((f+1)*128):.3f}", flush=True)

    return total_bits


# ── ANS encode / decode ──────────────────────────────────────────────────────

def probs_to_quantized(probs: np.ndarray, precision: int = 16):
    """
    Quantize a probability array to integers summing to 2^precision,
    as required by constriction's Categorical model.
    Returns quantized probability array (float32, sums to 1.0).
    constriction accepts float probs directly; it quantises internally.
    """
    # Clip very small probs to avoid numerical issues
    probs = np.clip(probs, 1e-9, None)
    probs /= probs.sum()
    return probs


def setup_kv_cache(model, config, device):
    """Set up KV cache and move all buffers to the correct device+dtype."""
    model.setup_caches(max_batch_size=1, max_seq_length=config.block_size)
    model.causal_mask = model.causal_mask.to(device)
    model_dtype = next(model.parameters()).dtype
    for layer in model.transformer.h:
        layer.attn.kv_cache.k_cache = layer.attn.kv_cache.k_cache.to(device=device, dtype=model_dtype)
        layer.attn.kv_cache.v_cache = layer.attn.kv_cache.v_cache.to(device=device, dtype=model_dtype)


def get_frame_probs_kv(tokens_2d, f, model, config, device, known_tokens=None):
    """
    Get probability arrays for frame f using KV cache.
    known_tokens: if provided, only compute probs for those tokens (decode uses None to get all).
    Returns probs_batch (128, vocab) and last_logits for continuing the KV chain.

    Uses identical computation path for both encode and decode.
    known_tokens: list of already-known tokens for this frame (for encode), or None (for decode).
    """
    bos        = config.bos_token
    ctx_frames = config.block_size // config.tokens_per_frame - 1
    ctx_start  = max(0, f - ctx_frames)

    ctx = []
    for ff in range(ctx_start, f):
        ctx.append(bos)
        ctx.extend(tokens_2d[ff].tolist())
    ctx.append(bos)
    ctx_len = len(ctx)

    ctx_tensor = torch.tensor(ctx, dtype=torch.long, device=device)
    input_pos  = torch.arange(0, ctx_len, device=device)
    logits     = model(ctx_tensor.unsqueeze(0), input_pos)
    last_logits = logits[0, -1]

    frame_probs = []
    frame_tokens = known_tokens if known_tokens is not None else []

    for j in range(128):
        probs    = torch.softmax(last_logits.float() / TEMPERATURE, dim=-1)
        probs_np = probs.cpu().numpy().astype(np.float32)
        probs_np = np.clip(probs_np, 1e-9, None)
        probs_np /= probs_np.sum()
        frame_probs.append(probs_np)

        if j < 127:
            # use known token (encode) or just-decoded token (decode)
            tok         = int(frame_tokens[j]) if known_tokens is not None else 0  # placeholder for encode
            cur_token   = torch.tensor([[tok]], dtype=torch.long, device=device)
            input_pos_j = torch.tensor([ctx_len + j], device=device)
            last_logits = model(cur_token, input_pos_j)[0, 0]

    return np.array(frame_probs, dtype=np.float32)  # (128, vocab)


def ans_encode(tokens_2d, model, config, device):
    """
    Encode all tokens with ANS using GPT probabilities via KV cache.
    Uses identical computation path to ans_decode for numerical consistency.
    """
    bos = config.bos_token
    setup_kv_cache(model, config, device)

    print("  Collecting GPT probabilities (KV cache)...")
    all_symbols = []
    all_probs   = []

    with torch.no_grad():
        for f in range(len(tokens_2d)):
            frame_tokens = tokens_2d[f].tolist()
            probs_batch  = get_frame_probs_kv(tokens_2d, f, model, config, device, known_tokens=frame_tokens)
            all_probs.append(probs_batch)
            all_symbols.extend(frame_tokens)
            if f % 100 == 0:
                print(f"  frame {f}/{len(tokens_2d)}", flush=True)

    symbols_arr = np.array(all_symbols, dtype=np.int32)
    probs_mat   = np.vstack(all_probs).astype(np.float32)

    print(f"  Encoding {len(symbols_arr)} symbols (ANS batch)...")
    coder        = constriction.stream.stack.AnsCoder()
    model_family = constriction.stream.model.Categorical(perfect=False)
    coder.encode_reverse(symbols_arr, model_family, probs_mat)

    compressed = coder.get_compressed()
    return compressed, probs_mat


def ans_decode(compressed, model, config, device, n_frames):
    """
    Decode ANS-compressed data back to token sequence.
    Uses identical KV cache computation path as ans_encode.
    """
    coder        = constriction.stream.stack.AnsCoder(compressed)
    model_family = constriction.stream.model.Categorical(perfect=False)
    decoded_frames = []

    # KV cache already set up by ans_encode — just reuse it
    print("  Decoding frame by frame...")
    with torch.no_grad():
        for f in range(n_frames):
            decoded_2d  = np.array(decoded_frames, dtype=np.int32) if decoded_frames else np.empty((0, 128), dtype=np.int32)
            frame_tokens = []

            # get probs one token at a time, decoding as we go
            bos        = config.bos_token
            ctx_frames = config.block_size // config.tokens_per_frame - 1
            ctx_start  = max(0, f - ctx_frames)
            ctx = []
            for ff in range(ctx_start, f):
                ctx.append(bos)
                ctx.extend(decoded_frames[ff].tolist())
            ctx.append(bos)
            ctx_len = len(ctx)

            ctx_tensor  = torch.tensor(ctx, dtype=torch.long, device=device)
            input_pos   = torch.arange(0, ctx_len, device=device)
            logits      = model(ctx_tensor.unsqueeze(0), input_pos)
            last_logits = logits[0, -1]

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
            if f % 100 == 0:
                print(f"  frame {f}/{n_frames}", flush=True)

    return np.array(decoded_frames, dtype=np.int32).reshape(-1)


# ── main ─────────────────────────────────────────────────────────────────────

def dry_run():
    """Test ANS encode/decode API on dummy data — no model or GPU needed."""
    print("=== Dry run: testing ANS API ===")
    vocab = 1025
    n     = 10
    rng   = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(vocab), size=n).astype(np.float32)
    syms  = rng.integers(0, vocab, size=n, dtype=np.int32)

    coder        = constriction.stream.stack.AnsCoder()
    model_family = constriction.stream.model.Categorical(perfect=False)
    coder.encode_reverse(syms, model_family, probs)
    compressed = coder.get_compressed()

    coder2   = constriction.stream.stack.AnsCoder(compressed)
    decoded  = coder2.decode(model_family, probs).astype(np.int32)
    assert np.all(decoded == syms), f"MISMATCH\n  original: {syms}\n  decoded:  {decoded}"
    print(f"✓ ANS API works. {n} symbols → {compressed.nbytes} bytes → recovered exactly.\n")


def main():
    if DRY_RUN:
        dry_run()
        return

    tokens_raw = np.load(TOKENS_PATH)                    # (1200, 8, 16)
    tokens_2d  = tokens_raw.astype(np.int32).reshape(len(tokens_raw), 128)
    n_frames   = len(tokens_2d)
    n_tokens   = n_frames * 128
    raw_bits   = n_tokens * 10   # 10 bits per token (vocab size 1024)
    raw_bytes  = raw_bits / 8

    print(f"Tokens: {tokens_2d.shape}  →  {n_tokens} tokens  ({raw_bytes/1024:.1f} KB raw @ 10 bits/tok)\n")

    print("Loading GPT model...")
    model, config = load_model(DEVICE)
    print(f"  block_size={config.block_size}, tokens_per_frame={config.tokens_per_frame}, "
          f"vocab_size={config.vocab_size}\n")

    # ── 1. theoretical bits ──
    if not SKIP_THEORETICAL:
        print("=== Theoretical compression (cross-entropy) ===")
        theory_bits = compute_theoretical_bits(tokens_2d, model, config, DEVICE)
        theory_ratio = raw_bits / theory_bits
        avg_bpt = theory_bits / n_tokens
        print(f"\nTheoretical avg bits/token : {avg_bpt:.3f}  (raw: 10.0)")
        print(f"Theoretical compression ratio: {theory_ratio:.2f}×\n")

    # ── 2. actual ANS ──
    print("=== Actual ANS encoding ===")
    if COMPRESSED_CACHE and os.path.exists(COMPRESSED_CACHE):
        print(f"  Loading cached compressed data from {COMPRESSED_CACHE}")
        compressed = np.load(COMPRESSED_CACHE)
    else:
        compressed, _ = ans_encode(tokens_2d, model, config, DEVICE)
        if COMPRESSED_CACHE:
            np.save(COMPRESSED_CACHE, compressed)
            print(f"  Saved compressed data to {COMPRESSED_CACHE}")
    ans_bytes = compressed.nbytes
    ans_ratio = raw_bytes / ans_bytes
    print(f"\nCompressed size : {ans_bytes/1024:.1f} KB")
    print(f"ANS compression ratio: {ans_ratio:.2f}×  (lzma baseline: ~1.6×)\n")

    # ── 3. verify lossless ──
    print("=== Verifying lossless decode ===")
    decoded = ans_decode(compressed, model, config, DEVICE, n_frames)
    original_flat = tokens_2d.reshape(-1)
    assert np.all(decoded == original_flat), "MISMATCH – decode failed!"
    print("✓ All tokens recovered exactly.\n")

    print("=== Summary ===")
    if not SKIP_THEORETICAL:
        print(f"  Theoretical (GPT entropy)  : {theory_ratio:.2f}×")
    print(f"  Actual ANS                 : {ans_ratio:.2f}×")
    print(f"  lzma baseline              : ~1.6×")


if __name__ == "__main__":
    main()
