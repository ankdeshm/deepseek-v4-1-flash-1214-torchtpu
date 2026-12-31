#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214 PyTorch/TPU benchmark suite runner.

Covers cold short-context, cold long-context (>= 32K up to 128K), and prefix-caching
sweeps (varying hit rate and prefix length) across vllm-torchtpu and sglang-torchtpu.
Every cold point flushes server caches (when enabled) and uses a distinct prompt seed.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def flush_cache(base_url: str, engine: str, admin_key: str) -> None:
    if engine == "vllm-torchtpu":
        urls = [f"{base_url}/reset_prefix_cache"]
        headers = {"Content-Type": "application/json"}
    else:
        urls = [f"{base_url}/flush_cache"]
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {admin_key}",
        }
    for url in urls:
        for attempt in range(5):
            req = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(1.5)


SUITES = {
    "short_cold": [
        # (name, isl, osl, conc, nreq, pfx_len, hr, groups)
        ("isl512_osl256_c1", 512, 256, 1, 8, 0, 0.0, 1),
        ("isl512_osl256_c16", 512, 256, 16, 48, 0, 0.0, 1),
        ("isl512_osl256_c64", 512, 256, 64, 192, 0, 0.0, 1),
        ("isl512_osl256_c256", 512, 256, 256, 512, 0, 0.0, 1),
        ("isl1k_osl256_c1", 1024, 256, 1, 8, 0, 0.0, 1),
        ("isl1k_osl256_c64", 1024, 256, 64, 192, 0, 0.0, 1),
        ("isl1k_osl256_c256", 1024, 256, 256, 512, 0, 0.0, 1),
        ("isl1k_osl960_c64", 1024, 960, 64, 192, 0, 0.0, 1),
        ("isl1k_osl960_c256", 1024, 960, 256, 512, 0, 0.0, 1),
        ("isl1k_osl960_c512", 1024, 960, 512, 512, 0, 0.0, 1),
    ],
    "long_cold": [
        ("isl32k_osl256_c1", 32768, 256, 1, 8, 0, 0.0, 1),
        ("isl32k_osl256_c16", 32768, 256, 16, 32, 0, 0.0, 1),
        ("isl32k_osl256_c32", 32768, 256, 32, 64, 0, 0.0, 1),
        ("isl64k_osl256_c1", 65536, 256, 1, 4, 0, 0.0, 1),
        ("isl64k_osl256_c16", 65536, 256, 16, 32, 0, 0.0, 1),
        ("isl128k_osl256_c1", 130560, 256, 1, 4, 0, 0.0, 1),
        ("isl128k_osl256_c8", 130560, 256, 8, 16, 0, 0.0, 1),
    ],
    "prefix_sweep": [
        ("pc_isl1536_p0_hr0_c64", 1536, 256, 64, 128, 0, 0.0, 1),
        ("pc_isl1536_p768_hr100_c64", 1536, 256, 64, 128, 768, 1.0, 1),
        ("pc_isl1536_p1280_hr50_c64", 1536, 256, 64, 128, 1280, 0.5, 1),
        ("pc_isl1536_p1280_hr80_c64", 1536, 256, 64, 128, 1280, 0.8, 1),
        ("pc_isl1536_p1280_hr100_c64", 1536, 256, 64, 128, 1280, 1.0, 1),
        ("pc_isl32k_p0_hr0_c32", 32768, 256, 32, 64, 0, 0.0, 1),
        ("pc_isl32k_p16k_hr100_c32", 32768, 256, 32, 64, 16384, 1.0, 1),
        ("pc_isl32k_p25k6_hr50_c32", 32768, 256, 32, 64, 26214, 0.5, 1),
        ("pc_isl32k_p25k6_hr80_c32", 32768, 256, 32, 64, 26214, 0.8, 1),
        ("pc_isl32k_p25k6_hr100_c32", 32768, 256, 32, 64, 26214, 1.0, 1),
        ("pc_isl32k_p30k4_hr100_c32", 32768, 256, 32, 64, 31130, 1.0, 1),
        ("pc_isl64k_p51k2_hr100_c16", 65536, 256, 16, 32, 52428, 1.0, 1),
    ],
    "scale_16chip": [
        ("isl512_osl256_c1024", 512, 256, 1024, 2048, 0, 0.0, 1),
        ("isl1k_osl960_c1024", 1024, 960, 1024, 2048, 0, 0.0, 1),
        ("isl1k_osl960_c2048", 1024, 960, 2048, 2048, 0, 0.0, 1),
        ("isl32k_osl256_c64", 32768, 256, 64, 128, 0, 0.0, 1),
        ("isl64k_osl256_c32", 65536, 256, 32, 64, 0, 0.0, 1),
        ("isl128k_osl256_c16", 130560, 256, 16, 32, 0, 0.0, 1),
        ("pc_isl32k_p30k4_hr100_c64", 32768, 256, 64, 128, 31130, 1.0, 1),
    ],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, choices=list(SUITES.keys()) + ["all"])
    p.add_argument("--base-url", required=True)
    p.add_argument("--engine", required=True, choices=["vllm-torchtpu", "sglang-torchtpu"])
    p.add_argument("--label", required=True)
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--tokenizer", default="/models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--num-chips", type=int, default=16)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--flush", action="store_true")
    p.add_argument("--admin-key", default="sglang-bench-admin")
    p.add_argument("--seed-base", type=int, default=4100)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cases = (
        [c for k in ("short_cold", "long_cold", "prefix_sweep") for c in SUITES[k]]
        if args.suite == "all"
        else SUITES[args.suite]
    )
    bench_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_serving.py")
    summary = []
    for idx, (name, isl, osl, conc, nreq, pfx, hr, groups) in enumerate(cases):
        if args.flush:
            flush_cache(args.base_url, args.engine, args.admin_key)
            time.sleep(1.0)
        out_json = os.path.join(args.out_dir, f"{name}.json")
        seed = args.seed_base + idx * 97
        warmup_n = (32 if args.num_chips >= 16 else 16) if (pfx > 0 and hr > 0.0) else 0
        cmd = [
            sys.executable,
            bench_py,
            "--base-url", args.base_url,
            "--engine", args.engine,
            "--model", args.model,
            "--tokenizer", args.tokenizer,
            "--label", f"{args.label}:{name}",
            "--num-chips", str(args.num_chips),
            "--input-tokens", str(isl),
            "--output-tokens", str(osl),
            "--concurrency", str(conc),
            "--num-requests", str(nreq),
            "--prefix-tokens", str(pfx),
            "--hit-request-rate", str(hr),
            "--num-prefix-groups", str(groups),
            "--warmup-requests", str(warmup_n),
            "--fast-warmup",
            "--ignore-eos",
            "--timeout-s", "600",
            "--seed", str(seed),
            "--output", out_json,
        ]
        print(f"=== [{idx+1}/{len(cases)}] {name} (isl={isl}, osl={osl}, c={conc}, n={nreq}, pfx={pfx}, hr={hr}, warmup={warmup_n}) ===", flush=True)
        res = subprocess.run(cmd)
        if res.returncode != 0 or not os.path.exists(out_json):
            print(f"FAILED: {name} (rc={res.returncode})", flush=True)
            continue
        d = json.load(open(out_json))
        summary.append(d)
        tps = d.get("output_tok_s") or d.get("output_tokens_per_s") or 0.0
        ttft = d.get("ttft_ms", {}).get("p50", 0.0)
        tpot = d.get("tpot_ms", {}).get("p50", 0.0)
        failed = d.get("failed_requests", 0)
        print(f"  -> {tps:.2f} tok/s | TTFT={ttft:.1f}ms | TPOT={tpot:.2f}ms | failed={failed}", flush=True)

    with open(os.path.join(args.out_dir, "suite_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"SUITE_DONE: {len(summary)}/{len(cases)} succeeded -> {args.out_dir}")


if __name__ == "__main__":
    main()
