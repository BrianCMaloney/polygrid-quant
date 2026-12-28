#!/usr/bin/env python3
"""Capture real FP16 K/V cache activations from a live Gemma-4 E4B prompt pass."""
import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

DEFAULT_MODEL = os.environ.get("POLYGRID_GGUF_PATH", "")
DEFAULT_OUT = str(Path(__file__).resolve().parent.parent / "data" / "gemma4_kv_real.bin")
DEFAULT_LLAMA_DIR = os.environ.get("LLAMA_CPP_DIR", "")
PROMPT = (
    "Explain in technical detail how an Alternating Isotropic Vector Matrix (A-IVM) "
    "partitions 4D integer space into even regular tetrahedra and odd regular octahedra, "
    "why Walsh-Hadamard pre-rotation spreads channel outliers across coordinates before "
    "branchless Conway-Sloane E8 lattice quantization, and write concise C++17 integer "
    "butterfly code for an orthonormal 64-point transform without trigonometric calls. "
    "Include exact fixed-point rounding analysis, warp-shuffle synchronization across "
    "32-thread CUDA warps on Ampere sm_87, ARMv8.2 vdotq_s32 accumulation bounds, and "
    "trade-offs between 32-element scalar Q4_0 blocks and 64-element WHT lattice groups "
    "under persistent attention key outliers versus smoother value tensors."
)


def summarize(name: str, raw: bytes, ch_dim: int) -> dict:
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}e", raw)
    if any(not math.isfinite(x) for x in vals):
        raise ValueError(f"{name}: non-finite FP16 activation detected")
    mean = sum(vals) / n
    sq_sum = m2 = m4 = peak = 0.0
    ch_sq = [0.0] * ch_dim
    ch_pk = [0.0] * ch_dim
    for i, x in enumerate(vals):
        ax = abs(x)
        if ax > peak:
            peak = ax
        sq_sum += x * x
        d = x - mean
        d2 = d * d
        m2 += d2
        m4 += d2 * d2
        c = i % ch_dim
        ch_sq[c] += x * x
        if ax > ch_pk[c]:
            ch_pk[c] = ax
    rms = math.sqrt(sq_sum / n)
    var = m2 / n
    rows = n // ch_dim
    ch_rms = [math.sqrt(s / rows) for s in ch_sq]
    return {
        "n": n, "rms": rms,
        "kurtosis": (m4 / n) / (var * var) if var > 0.0 else 0.0,
        "max_rms": peak / rms if rms else 0.0,
        "ch_rms_ratio": max(ch_rms) / (sum(ch_rms) / ch_dim),
        "max_ch_peak_rms": max(ch_pk) / rms if rms else 0.0,
    }


def transpose_f16(raw: bytes, cols: int, rows: int) -> bytes:
    arr = struct.unpack(f"<{cols * rows}H", raw)
    out = [arr[r * rows + c] for c in range(rows) for r in range(cols)]
    return struct.pack(f"<{len(out)}H", *out)


def parse_slot(buf: bytes) -> list[dict]:
    off = 8
    n_tok = struct.unpack_from("<I", buf, off)[0]; off += 4 + 4 * struct.unpack_from("<I", buf, off)[0]

    def parse_sec(p: int, has_ns: bool) -> tuple[dict, int]:
        if has_ns:
            p += 4
        cells = struct.unpack_from("<I", buf, p)[0]; p += 4
        if not (1 <= cells <= 2048):
            raise ValueError("cells")
        for _ in range(cells):
            _pos, n_seq = struct.unpack_from("<iI", buf, p); p += 8 + 4 * n_seq
        v_trans, n_layer = struct.unpack_from("<II", buf, p); p += 8
        if v_trans not in (0, 1) or not (1 <= n_layer <= 128):
            raise ValueError("v_trans")
        ks, vs, dim = [], [], 0
        for _ in range(n_layer):
            kt, krow = struct.unpack_from("<iQ", buf, p); p += 12
            if kt != 1 or krow % 2:
                raise ValueError("kt")
            dim = krow // 2
            nb = cells * krow
            ks.append(buf[p:p + nb]); p += nb
        for _ in range(n_layer):
            vt = struct.unpack_from("<i", buf, p)[0]; p += 4
            if vt != 1:
                raise ValueError("vt")
            if v_trans == 0:
                vrow = struct.unpack_from("<Q", buf, p)[0]; p += 8
                nb = cells * vrow
                vs.append(buf[p:p + nb]); p += nb
            else:
                el, embd = struct.unpack_from("<II", buf, p); p += 8
                nb = embd * cells * el
                vs.append(transpose_f16(buf[p:p + nb], embd, cells)); p += nb
        return {"cells": cells, "layers": n_layer, "dim": dim, "k": b"".join(ks), "v": b"".join(vs)}, p

    for has_ns in (False, True):
        try:
            p, secs = off, []
            while p < len(buf):
                sec, p = parse_sec(p, has_ns); secs.append(sec)
            if p == len(buf):
                return secs
        except Exception:
            continue
    raise RuntimeError(f"Unsupported slot schema (n_tok={n_tok}, size={len(buf)})")


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 90.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            err = proc.stderr.read().decode(errors="replace")[-800:] if proc.stderr else ""
            raise RuntimeError(f"llama-server exited ({proc.returncode}): {err}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("Timed out waiting for llama-server /health")


def post_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to local GGUF model (or set POLYGRID_GGUF_PATH)")
    ap.add_argument("--llama-dir", default=DEFAULT_LLAMA_DIR, help="Directory with llama-server (or set LLAMA_CPP_DIR / PATH)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--max-elems", type=int, default=524288)
    args = ap.parse_args()
    if not args.model or not os.path.isfile(args.model):
        raise SystemExit("Pass --model <path/to/model.gguf> or set POLYGRID_GGUF_PATH")
    llama_bin = os.path.join(args.llama_dir, "llama-server") if args.llama_dir else (shutil.which("llama-server") or "")
    if not llama_bin or not os.path.isfile(llama_bin):
        raise SystemExit("llama-server not found on PATH; pass --llama-dir or set LLAMA_CPP_DIR")

    tmp = tempfile.mkdtemp(prefix="pgkv_")
    env = os.environ.copy()
    if args.llama_dir:
        env["LD_LIBRARY_PATH"] = f"{args.llama_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        llama_bin, "--model", args.model, "--host", "127.0.0.1",
        "--port", str(args.port), "--ctx-size", "512", "-b", "512", "-ub", "256",
        "--parallel", "1", "--cache-type-k", "f16", "--cache-type-v", "f16",
        "-ngl", "0", "--threads", "4", "-lv", "0", "--slot-save-path", tmp,
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
    try:
        wait_health(args.port, proc)
        comp = post_json(f"http://127.0.0.1:{args.port}/completion",
                         {"prompt": PROMPT, "n_predict": 16, "cache_prompt": True, "temperature": 0.0})
        toks = comp.get("timings", {}).get("prompt_n", "?")
        post_json(f"http://127.0.0.1:{args.port}/slots/0?action=save", {"filename": "slot0.bin"})
        slot_bytes = open(os.path.join(tmp, "slot0.bin"), "rb").read()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)

    secs = parse_slot(slot_bytes)
    print(f"Prompt tokens={toks} | Slot bytes={len(slot_bytes)}")
    for s in secs:
        ks, vs = summarize("K", s["k"], s["dim"]), summarize("V", s["v"], s["dim"])
        print(f"  Section(layers={s['layers']}, dim={s['dim']}, cells={s['cells']}): "
              f"K[rms={ks['rms']:.5f} kurt={ks['kurtosis']:.2f} max/rms={ks['max_rms']:.2f} ch={ks['ch_rms_ratio']:.2f}x] | "
              f"V[rms={vs['rms']:.5f} kurt={vs['kurtosis']:.2f} max/rms={vs['max_rms']:.2f} ch={vs['ch_rms_ratio']:.2f}x]")

    swa = max(secs, key=lambda s: len(s["k"]))  # 12 SWA layers @ dim=256 (aligned to TOKEN_DIM=256)
    cap_bytes = (min(len(swa["k"]), len(swa["v"]), args.max_elems * 2) // 512) * 512
    k_raw, v_raw = swa["k"][:cap_bytes], swa["v"][:cap_bytes]
    k_cnt, v_cnt = len(k_raw) // 2, len(v_raw) // 2
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(struct.pack("<8sIIQQ", b"PGKVF16\0", 1, 256, k_cnt, v_cnt))
        f.write(k_raw); f.write(v_raw)
    print(f"Saved {args.out}: k={k_cnt}, v={v_cnt} (dim={swa['dim']}, {os.path.getsize(args.out)} B)")


if __name__ == "__main__":
    main()
