#!/usr/bin/env python3
import json
import os
import signal
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load_env():
    env = os.environ.copy()
    for rel in [".env", "../.env", "../../.env"]:
        path = ROOT / rel
        if not path.exists():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            for env_key, env_value in {**env, **os.environ}.items():
                value = value.replace("${" + env_key + "}", env_value)
            env[key] = value
        break
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("CRAWL4AI_CHROME_CHANNEL", "msedge")
    return env


def expand_indices(spec: str):
    indices = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            indices.extend(range(int(start), int(end) + 1))
        else:
            indices.append(int(part))
    return indices


def completed_ids(outfile: Path):
    done = set()
    if not outfile.exists():
        return done
    for line in outfile.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("task_id") is not None:
            done.add(str(row["task_id"]))
    return done


def append_failure(outfile: Path, task_id: int, provider: str, status: str, message: str):
    row = {
        "score": 0,
        "extracted_answer": "",
        "task_id": str(task_id),
        "status": status,
        "memory_provider": provider,
        "error": message,
        "agent_result": None,
        "agent_trajectory": [],
        "metrics": {"elapsed_time": None, "total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "api_calls": 0},
    }
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with outfile.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def reset_provider_storage(provider: str):
    paths = {
        "agent_kb": ["storage/agent_kb"],
        "dynamic_cheatsheet": ["storage/dynamic_cheatsheet"],
        "lightweight_memory": ["storage/lightweight_memory"],
        "cerebra_fusion_memory": ["storage/cerebra_fusion_memory"],
        "sample_routed_hybrid_memory": ["storage/sample_routed_hybrid_memory"],
        "contrastive_memory_evolution": ["storage/contrastive_memory_evolution"],
    }
    for rel in paths.get(provider, []):
        shutil.rmtree(ROOT / rel, ignore_errors=True)


def summarize(outfile: Path):
    rows = []
    if outfile.exists():
        rows = [json.loads(line) for line in outfile.read_text(encoding="utf-8").splitlines() if line.strip()]
    score = sum(int(row.get("score") or 0) for row in rows)
    errors = sum(1 for row in rows if row.get("status") not in ("success", None))
    return len(rows), score, errors


def main():
    env = load_env()
    required = ["OPENAI_API_KEY", "OPENAI_API_BASE", "DEFAULT_MODEL", "SERPER_API_KEY"]
    missing = [key for key in required if not env.get(key)]
    if missing:
        raise SystemExit(f"Missing required env vars: {', '.join(missing)}")

    providers = os.getenv("PROVIDERS", "agent_kb,dynamic_cheatsheet,lightweight_memory").split(",")
    providers = [provider.strip() for provider in providers if provider.strip()]
    task_spec = os.getenv("TASK_INDICES", "1-20")
    indices = expand_indices(task_spec)
    max_steps = os.getenv("MAX_STEPS", "8")
    timeout = int(os.getenv("TASK_TIMEOUT", "420"))
    judge_model = env.get("DEFAULT_JUDGE_MODEL") or env.get("DEFAULT_MODEL")
    output_dir = Path(os.getenv("OUTPUT_DIR", "xbench_output"))
    runs_dir = Path(os.getenv("RUNS_DIR", "runs/xbench"))
    output_suffix = os.getenv("OUTPUT_SUFFIX", "")
    logs_dir = Path(os.getenv("LOGS_DIR", str(runs_dir / "logs")))
    reset_storage_on_empty = os.getenv("RESET_STORAGE_ON_EMPTY", "true").lower() not in ("0", "false", "no")

    python_cmd = shlex.split(os.getenv("PYTHON_CMD", "conda run -n mini-swe-agent python"))
    (ROOT / output_dir).mkdir(parents=True, exist_ok=True)
    (ROOT / logs_dir).mkdir(parents=True, exist_ok=True)

    for provider in providers:
        outfile = ROOT / output_dir / f"{provider}_tasks_{task_spec}{output_suffix}.jsonl"
        run_dir = ROOT / runs_dir / f"{provider}_tasks_{task_spec}{output_suffix}"
        done = completed_ids(outfile)
        if not done and reset_storage_on_empty:
            reset_provider_storage(provider)
            shutil.rmtree(run_dir, ignore_errors=True)
            outfile.unlink(missing_ok=True)

        print(f"=== Provider {provider}: {len(done)}/{len(indices)} already complete ===", flush=True)
        for task_id in indices:
            if str(task_id) in completed_ids(outfile):
                continue

            log_path = ROOT / logs_dir / f"{provider}_{task_id}{output_suffix}.log"
            cmd = [
                *python_cmd,
                "run_flash_searcher_mm_xbench.py",
                "--infile", "./xbench-evals-main/data/DeepSearch.csv",
                "--outfile", str(outfile),
                "--direct_output_dir", str(run_dir),
                "--memory_provider", provider,
                "--task_indices", str(task_id),
                "--max_steps", str(max_steps),
                "--concurrency", "1",
                "--judge_model", judge_model,
            ]
            print(f"[{provider}] task {task_id}: start", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                proc = None
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    exit_code = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    if proc is not None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                    exit_code = 124

            if str(task_id) not in completed_ids(outfile):
                if exit_code == 124:
                    append_failure(outfile, task_id, provider, "timeout", f"Task exceeded {timeout}s timeout")
                elif exit_code != 0:
                    append_failure(outfile, task_id, provider, "error", f"Runner exited with code {exit_code}; see {log_path}")

            rows, score, errors = summarize(outfile)
            print(f"[{provider}] task {task_id}: exit={exit_code}, progress={rows}/{len(indices)}, score={score}, errors={errors}", flush=True)

    print("All resumable xBench runs finished.", flush=True)


if __name__ == "__main__":
    main()
