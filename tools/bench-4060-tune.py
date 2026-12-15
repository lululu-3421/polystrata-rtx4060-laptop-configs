#!/usr/bin/env python3
"""A/B speed test for the RTX 4060 Laptop (8 GB) PolyStrata Unbound config.

Each arm is the tuned config (strata-qwen4-unbound-iq3xxs-tuned.json) with a few
extra/overridden engine flags or environment variables.  For every arm the server
is started fresh, warmed up, and asked the same prompts; decode/prefill tok/s,
VRAM expert count and cache hit rate are recorded.

Hard rule: --ple-direct stays in every arm and the PLE table is never mapped or
loaded into host RAM / VRAM (no --ple-mmap, no STRATA_PLE_DIRECT=0, no
STRATA_PLE_COMPACT, no STRATA_PLE_CACHE_ROWS change).

Usage:
    runtime\\python\\python.exe bench-4060-tune.py [--arms a,b,...] [--rounds 1]
                                                   [--short-new 128] [--long-words 1200]
                                                   [--out bench-4060-results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_CFG = ROOT / "strata-qwen4-unbound-iq3xxs-tuned.json"
SERVER = ROOT / "repo" / "terminal" / "serve" / "server.py"
PORT = 8095

SHORT_PROMPTS = (
    ("chat1", "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests."),
    ("chat2", "Explain in two paragraphs how a refrigerator moves heat from inside to outside."),
    ("chat3", "List ten practical tips for learning a new language as an adult, one sentence each."),
)


def long_prompt(words: int) -> str:
    rng = random.Random(7)
    vocab = ("river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember "
             "ledger quartz meadow anchor violet thunder").split()
    body = " ".join(rng.choice(vocab) for _ in range(words))
    return f"Here is a list of words:\n{body}\n\nSummarize what kinds of words appear in the list, in five sentences."


# flag -> how many value tokens it takes (0 = boolean flag)
FLAG_ARITY = {
    "--threads": 1, "--expert-swaps": 1, "--prompt-batch": 1, "--cache-bias": 1,
    "--cache-bias-from-rank": 1, "--tail-skip": 1, "--defer-rank": 1, "--dense-requant": 1,
    "--vram-reserve-mib": 1, "--window": 1, "--mtp-window": 1, "--lookup": 1,
    "--stage-mib": 1, "--stage-read-mib": 1, "--kv-block-stage-above": 1,
    "--route-top": 1, "--gpu-route-top": 1, "--gpu-skip-weight": 1, "--gpu-skip-min": 1,
    "--prefill-cache-bias": 1, "--prefill-cache-bias-max": 1, "--skip-weight": 1,
    "--prefill-skip-weight": 1, "--consensus-bias": 1,
    "--vram-physical": 0, "--hc-fp8": 0, "--kv-block-cache": 0, "--draft-screen": 0,
    "--no-draft": 0, "--ple-direct": 0,
}


def set_args(args: list[str], flag: str, value: str | None = None) -> list[str]:
    """Remove every occurrence of flag (and its values) and append flag [value]."""
    arity = FLAG_ARITY.get(flag, 0)
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 1 + arity
            continue
        if args[i].startswith(flag + "="):
            i += 1
            continue
        out.append(args[i])
        i += 1
    out.append(flag)
    if arity:
        out.append(value if value is not None else "0")
    return out


def add_args(args: list[str], extra: list[str]) -> list[str]:
    """Append flags that are not already present (boolean or flag+value pair)."""
    out = list(args)
    i = 0
    while i < len(extra):
        flag = extra[i]
        arity = FLAG_ARITY.get(flag, 0)
        vals = extra[i + 1:i + 1 + arity]
        if flag not in out and not any(x.startswith(flag + "=") for x in out):
            out.append(flag)
            out.extend(vals)
        i += 1 + arity
    return out


# name -> (add_args, overrides {flag: value}, env {k: v})
ARMS: dict[str, dict] = {
    "base": {},
    "vram_phys": {"add": ["--vram-physical"]},
    "dense_q4_0": {"add": ["--dense-requant", "q4_0"]},
    "vram_phys+dense_q4_0": {"add": ["--vram-physical", "--dense-requant", "q4_0"]},
    "hc_fp8": {"add": ["--hc-fp8"]},
    "kv_block_cache": {"add": ["--kv-block-cache"]},
    "threads_14": {"set": {"--threads": "14"}},
    "threads_16": {"set": {"--threads": "16"}},
    "ple_threads_8": {"env": {"STRATA_PLE_THREADS": "8"}},
    "ple_threads_16": {"env": {"STRATA_PLE_THREADS": "16"}},
    "ple_batch": {"env": {"STRATA_PLE_BATCH": "1"}},
    "cache_bias_05": {"add": ["--cache-bias", "0.5", "--cache-bias-from-rank", "2"]},
    "tail_skip_4": {"add": ["--tail-skip", "4"]},
    "defer_rank_0": {"add": ["--defer-rank", "0"]},
    "adapt_fetch_2": {"env": {"STRATA_ADAPT_FETCH": "2"}},
    "expert_swaps_32": {"set": {"--expert-swaps": "32"}},
    "draft_screen": {"set": {"--draft-head-q4": None}, "add": ["--draft-screen"]},
    # combinations / value sweeps (round 2)
    "vram_phys_pool": {"add": ["--vram-physical", "--vram-pool"]},
    "vram_phys+tail_skip_2": {"add": ["--vram-physical", "--tail-skip", "2"]},
    "vram_phys+tail_skip_4": {"add": ["--vram-physical", "--tail-skip", "4"]},
    "vram_phys+tail_skip_6": {"add": ["--vram-physical", "--tail-skip", "6"]},
    "vram_phys+defer_rank_0": {"add": ["--vram-physical", "--defer-rank", "0"]},
    "vram_phys+defer_rank_1": {"add": ["--vram-physical", "--defer-rank", "1"]},
    "vram_phys+cache_bias_025": {"add": ["--vram-physical", "--cache-bias", "0.25", "--cache-bias-from-rank", "2"]},
    "vram_phys+cache_bias_05": {"add": ["--vram-physical", "--cache-bias", "0.5", "--cache-bias-from-rank", "2"]},
    "vram_phys+cache_bias_10": {"add": ["--vram-physical", "--cache-bias", "1.0", "--cache-bias-from-rank", "2"]},
    "vram_phys+tail4+defer0": {"add": ["--vram-physical", "--tail-skip", "4", "--defer-rank", "0"]},
    "vram_phys+cache05+tail4": {"add": ["--vram-physical", "--cache-bias", "0.5", "--cache-bias-from-rank", "2",
                                        "--tail-skip", "4"]},
    "vram_phys+cache05+defer0": {"add": ["--vram-physical", "--cache-bias", "0.5", "--cache-bias-from-rank", "2",
                                         "--defer-rank", "0"]},
    "vram_phys+cache05+tail4+defer0": {"add": ["--vram-physical", "--cache-bias", "0.5", "--cache-bias-from-rank", "2",
                                               "--tail-skip", "4", "--defer-rank", "0"]},
    "vram_phys+dense_q4_0+cache05+tail4": {"add": ["--vram-physical", "--dense-requant", "q4_0",
                                                   "--cache-bias", "0.5", "--cache-bias-from-rank", "2",
                                                   "--tail-skip", "4"]},
    "vram_phys+tail2+defer1": {"add": ["--vram-physical", "--tail-skip", "2", "--defer-rank", "1"]},
    "vram_phys+tail4+defer1": {"add": ["--vram-physical", "--tail-skip", "4", "--defer-rank", "1"]},
    "vram_phys+kv_block_cache": {"add": ["--vram-physical", "--kv-block-cache"]},
    "vram_phys+tail2+kv_block_cache": {"add": ["--vram-physical", "--tail-skip", "2", "--kv-block-cache"]},
    # most aggressive combinations
    "agg_tail1_defer0_bias10": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                        "--cache-bias", "1.0", "--cache-bias-from-rank", "2"]},
    "agg_tail1_defer0_bias20": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                        "--cache-bias", "2.0", "--cache-bias-from-rank", "2"]},
    "agg_tail1_defer0_bias20_r1": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                           "--cache-bias", "2.0", "--cache-bias-from-rank", "1"]},
    "agg_route_top4": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0", "--route-top", "4"]},
    "agg_gpu_route_top4": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                   "--gpu-route-top", "4"]},
    "agg_prefill_bias": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                 "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "256"]},
    "agg_tail1_defer0_bias20_route4": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                               "--cache-bias", "2.0", "--cache-bias-from-rank", "2",
                                               "--route-top", "4"]},
    "agg_pb2_max0": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                             "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0"]},
    "agg_pb4_max256": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                               "--prefill-cache-bias", "4.0", "--prefill-cache-bias-max", "256"]},
    "agg_pb8_max256": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                               "--prefill-cache-bias", "8.0", "--prefill-cache-bias-max", "256"]},
    "agg_pb2_max0_bias2": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                   "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0",
                                   "--cache-bias", "2.0", "--cache-bias-from-rank", "2"]},
    "agg_pb2_max0_route4": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                    "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0",
                                    "--route-top", "4"]},
    "agg_pb2_max0_bias2_route4": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                          "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0",
                                          "--cache-bias", "2.0", "--cache-bias-from-rank", "2",
                                          "--route-top", "4"]},
    "agg_pb2_max0_prefetch": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                      "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0",
                                      "--prefill-prefetch"]},
    "agg_pb2_max0_win16": {"set": {"--window": "16", "--mtp-window": "16"},
                           "add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                   "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0"]},
    "final_agg": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                          "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch",
                          "--cache-bias", "2.0", "--cache-bias-from-rank", "2", "--route-top", "4"]},
    "final_agg_noroute": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                  "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch",
                                  "--cache-bias", "2.0", "--cache-bias-from-rank", "2"]},
    "final_agg_pb4": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                              "--prefill-cache-bias", "4.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch",
                              "--cache-bias", "2.0", "--cache-bias-from-rank", "2", "--route-top", "4"]},
    "final_agg_pskip": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch",
                                "--cache-bias", "2.0", "--cache-bias-from-rank", "2", "--route-top", "4",
                                "--prefill-skip-weight", "0.05"]},
    "final_agg_lookup1": {"set": {"--lookup": "1"},
                          "add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                  "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch",
                                  "--cache-bias", "2.0", "--cache-bias-from-rank", "2", "--route-top", "4"]},
    "final_agg_nodefer": {"add": ["--vram-physical", "--tail-skip", "1",
                                  "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch",
                                  "--cache-bias", "2.0", "--cache-bias-from-rank", "2", "--route-top", "4"]},
    "final_noroute_nodefer": {"add": ["--vram-physical", "--tail-skip", "1",
                                      "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch"]},
    "final_noroute_noprefetch": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                         "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0"]},
    "final_noroute_pskip": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                    "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch",
                                    "--prefill-skip-weight", "0.05"]},
    "final_noroute_lookup1": {"set": {"--lookup": "1"},
                              "add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                      "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch"]},
    "final_noroute_pb4": {"add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                  "--prefill-cache-bias", "4.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch"]},
    "most_aggressive": {"set": {"--lookup": "1"},
                        "add": ["--vram-physical", "--tail-skip", "1", "--defer-rank", "0",
                                "--prefill-cache-bias", "2.0", "--prefill-cache-bias-max", "0", "--prefill-prefetch",
                                "--prefill-skip-weight", "0.05"]},
    "vram_phys+tail2+cache025": {"add": ["--vram-physical", "--tail-skip", "2", "--cache-bias", "0.25",
                                         "--cache-bias-from-rank", "2"]},
    "vram_phys+tail2+cache05": {"add": ["--vram-physical", "--tail-skip", "2", "--cache-bias", "0.5",
                                        "--cache-bias-from-rank", "2"]},
    "vram_phys+tail2+cache05+defer1": {"add": ["--vram-physical", "--tail-skip", "2", "--cache-bias", "0.5",
                                               "--cache-bias-from-rank", "2", "--defer-rank", "1"]},
}


def build_arm_args(base_args: list[str], spec: dict) -> list[str]:
    args = list(base_args)
    for flag, value in (spec.get("set") or {}).items():
        if value is None:
            arity = FLAG_ARITY.get(flag, 0)
            out: list[str] = []
            i = 0
            while i < len(args):
                if args[i] == flag:
                    i += 1 + arity
                    continue
                if args[i].startswith(flag + "="):
                    i += 1
                    continue
                out.append(args[i])
                i += 1
            args = out
        else:
            args = set_args(args, flag, value)
    if spec.get("add"):
        args = add_args(args, spec["add"])
    return args


def post(prompt: str, max_tokens: int) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    data["_wall_s"] = time.time() - t0
    return data


def wait_ready(proc: subprocess.Popen, timeout: float = 600.0) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                if r.status == 200:
                    post("Say hi.", 8)
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("server not ready")


def kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.terminate()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(4)


def parse_logs(engine_log: Path, server_log: Path) -> dict:
    info: dict = {}
    text = ""
    for p in (engine_log, server_log):
        try:
            text += "\n" + p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    m = re.search(r"loaded in ([0-9.]+) s; (\d+) of (\d+) routed experts in VRAM", text)
    if m:
        info["load_s"] = float(m.group(1))
        info["vram_experts"] = int(m.group(2))
        info["total_experts"] = int(m.group(3))
    m = re.search(r"post-cache VRAM audit: ([+-]\d+ MiB).*?effective reserve (\d+) MiB", text)
    if m:
        info["vram_audit"] = m.group(1)
        info["effective_reserve_mib"] = int(m.group(2))
    m = re.search(r"a token's experts the card lacks: ([0-9.]+ MiB).*?([0-9.]+) ms", text)
    if m:
        info["miss_mib"] = m.group(1)
        info["miss_ms"] = float(m.group(2))
    m = re.search(r"Qwen4 PLE gather pool: (\d+) threads", text)
    if m:
        info["ple_threads"] = int(m.group(1))
    info["ple_direct"] = "PLE table read through the direct row reader" in text
    hits = [float(x) for x in re.findall(r"expert cache ([0-9.]+)% hit", text)]
    if hits:
        info["cache_hit_last"] = hits[-1]
        info["cache_hit_mean"] = round(statistics.mean(hits), 1)
    return info


def run_arm(name: str, spec: dict, base_cfg: dict, rounds: int, short_new: int,
            long_words: int, out_dir: Path) -> dict:
    cfg = json.loads(json.dumps(base_cfg))
    args = build_arm_args(cfg["args"], spec)
    if "--ple-direct" not in args:
        raise RuntimeError("refusing to run without --ple-direct")
    cfg["args"] = args
    env_extra = spec.get("env") or {}
    cfg_env = dict(cfg.get("env") or {})
    cfg_env.update(env_extra)
    cfg["env"] = cfg_env
    cfg["port"] = PORT

    engine_log = out_dir / f"{name.replace('+', '_')}.engine.log"
    server_log = out_dir / f"{name.replace('+', '_')}.server.log"
    cfg["log"] = str(engine_log)
    engine_log.write_text("", encoding="utf-8")
    cpath = out_dir / f"{name.replace('+', '_')}.json"
    cpath.write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    penv = dict(os.environ)
    penv.update({k: str(v) for k, v in env_extra.items()})
    # make sure no inherited override defeats the hard rule
    for k in ("STRATA_PLE_DIRECT", "STRATA_PLE_AUTO_MMAP", "STRATA_PLE_COMPACT", "STRATA_PLE_CACHE_ROWS"):
        penv.pop(k, None)

    srv = open(server_log, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(SERVER), "--engine", "strata", "--config", str(cpath),
         "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(ROOT / "repo" / "terminal"), env=penv, stdout=srv, stderr=subprocess.STDOUT,
    )
    result: dict = {"arm": name, "args": args, "env": env_extra, "rows": []}
    try:
        ready_s = wait_ready(proc)
        result["ready_s"] = round(ready_s, 1)
        reqs = [(tag, p, short_new) for tag, p in SHORT_PROMPTS]
        reqs.append(("long", long_prompt(long_words), max(64, short_new // 2)))
        for rnd in range(rounds):
            for tag, prompt, max_new in reqs:
                r = post(prompt, max_new)
                t = r.get("timings") or {}
                row = {
                    "round": rnd, "req": tag,
                    "decode": t.get("predicted_per_second"),
                    "prompt": t.get("prompt_per_second"),
                    "prompt_n": t.get("prompt_n"),
                    "n": (r.get("usage") or {}).get("completion_tokens"),
                    "wall_s": round(r["_wall_s"], 2),
                    "finish": r["choices"][0].get("finish_reason"),
                    "head": (r["choices"][0]["message"].get("content") or "")[:60].replace("\n", " "),
                }
                result["rows"].append(row)
                print(f"  [{name}] r{rnd} {tag:5s} decode {row['decode']} tok/s  "
                      f"prompt {row['prompt']} tok/s ({row['prompt_n']})  n {row['n']}  "
                      f"wall {row['wall_s']}s", flush=True)
        result.update(parse_logs(engine_log, server_log))
    except Exception as e:
        result["error"] = repr(e)
        print(f"  [{name}] ERROR: {e!r}", flush=True)
    finally:
        kill_tree(proc)
        srv.close()
    return result


def summarize(results: list[dict]) -> None:
    print("\n=== summary (median tok/s, all rounds) ===")
    hdr = f"{'arm':30s} {'short_dec':>9s} {'long_dec':>9s} {'prompt':>8s} {'VRAM_exp':>8s} {'hit%':>6s} {'reserve':>7s} {'load_s':>6s}"
    print(hdr)
    grouped: dict[str, list[dict]] = {}
    for r in results:
        grouped.setdefault(r["arm"], []).append(r)
    for name, runs in grouped.items():
        errs = [r["error"] for r in runs if r.get("error")]
        if errs:
            print(f"{name:30s} ERROR {errs[0]}")
            continue
        rows = [x for r in runs for x in r["rows"]]
        def med_vals(vals: list[float]) -> float | None:
            return statistics.median(vals) if vals else None
        short_vals = [x["decode"] for x in rows if x["req"].startswith("chat") and x["decode"]]
        long_vals = [x["decode"] for x in rows if x["req"] == "long" and x["decode"]]
        prompt_vals = [x["prompt"] for x in rows if x["req"] == "long" and x["prompt"]]
        short_d = med_vals(short_vals)
        long_d = med_vals(long_vals)
        prompt = med_vals(prompt_vals)
        exp = [r.get("vram_experts") for r in runs if r.get("vram_experts")]
        hit = [r.get("cache_hit_mean") for r in runs if r.get("cache_hit_mean") is not None]
        res = [r.get("effective_reserve_mib") for r in runs if r.get("effective_reserve_mib")]
        load = [r.get("load_s") for r in runs if r.get("load_s")]
        print(f"{name:30s} {short_d if short_d else float('nan'):9.1f} "
              f"{str(round(long_d,1) if long_d else '-'):>9s} "
              f"{str(round(prompt,1) if prompt else '-'):>8s} "
              f"{str(int(statistics.median(exp)) if exp else '-'):>8s} "
              f"{str(round(statistics.mean(hit),1) if hit else '-'):>6s} "
              f"{str(int(statistics.median(res)) if res else '-'):>7s} "
              f"{str(round(statistics.mean(load),1) if load else '-'):>6s}")
        if not all(r.get("ple_direct") for r in runs):
            print(f"  WARNING: {name} log does not confirm the direct PLE reader")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="", help="comma-separated subset of arm names")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--short-new", type=int, default=128)
    ap.add_argument("--long-words", type=int, default=1200)
    ap.add_argument("--out", default=str(ROOT / "bench-4060-results.json"))
    a = ap.parse_args()

    base_cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    if "--ple-direct" not in base_cfg["args"]:
        raise SystemExit("base config lost --ple-direct")
    names = [x.strip() for x in a.arms.split(",") if x.strip()] or list(ARMS)
    for n in names:
        if n not in ARMS:
            raise SystemExit(f"unknown arm {n!r}; known: {', '.join(ARMS)}")

    out_dir = Path(tempfile.mkdtemp(prefix="bench4060_"))
    print(f"work dir: {out_dir}")
    results: list[dict] = []
    t0 = time.time()
    for rnd in range(a.rounds):
        order = names if rnd % 2 == 0 else names[::-1]
        for name in order:
            print(f"\n== round {rnd} arm {name} ==", flush=True)
            r = run_arm(name, ARMS[name], base_cfg, 1, a.short_new, a.long_words, out_dir)
            r["round"] = rnd
            results.append(r)
    summarize(results)
    payload = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
               "config": str(BASE_CFG), "arms": results}
    Path(a.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
