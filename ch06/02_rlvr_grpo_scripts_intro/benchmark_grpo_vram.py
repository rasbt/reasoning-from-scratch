# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt)
# Source for "Build a Reasoning Model (From Scratch)": https://mng.bz/lZ5B
# Code repository: https://github.com/rasbt/reasoning-from-scratch

"""Measure peak CUDA memory of complete chapter 6 GRPO training steps."""

import argparse
import ast
import contextlib
import csv
import ctypes
import gc
import hashlib
import importlib.util
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

GIB = 1024 ** 3
SCRIPT_DIR = "ch06/02_rlvr_grpo_scripts_intro"


@dataclass(frozen=True)
class Case:
    id: str
    implementation: str = "script"
    model: str = "base"
    precision: str = "bfloat16"
    num_rollouts: int = 2
    max_new_tokens: int = 128
    batch_size: int = 1
    extra_prompt_tokens: int = 0
    optimization: str = "none"


# batch_size: number of rollouts generated together.
# -1: batched script default (generate all rollouts in one batch).
BASE_CASES = [
    Case("nb-2x128", "notebook", num_rollouts=2, max_new_tokens=128),
    Case("nb-2x192", "notebook", num_rollouts=2, max_new_tokens=192),
    Case("nb-2x256", "notebook", num_rollouts=2, max_new_tokens=256),
    Case("script-2x64", num_rollouts=2, max_new_tokens=64),
    Case("script-4x256", num_rollouts=4, max_new_tokens=256),
    Case("script-4x512", num_rollouts=4, max_new_tokens=512),
    Case("script-8x512", num_rollouts=8, max_new_tokens=512),
    Case("reasoning-2x256", model="reasoning", num_rollouts=2, max_new_tokens=256),
    Case("long-prompt-2x128", num_rollouts=2, max_new_tokens=128, extra_prompt_tokens=128),
    Case("batched-4x256-b2", "batched", num_rollouts=4, max_new_tokens=256, batch_size=2),
    Case("batched-4x256-b4", "batched", num_rollouts=4, max_new_tokens=256, batch_size=-1),
    Case("fp32-2x128", precision="float32", num_rollouts=2, max_new_tokens=128),
    Case("checkpoint-4x256", num_rollouts=4, max_new_tokens=256, optimization="checkpointing"),
    Case("separate-backward-4x256", num_rollouts=4, max_new_tokens=256,
         optimization="separate-backward"),
]

FULL_EXTRA_CASES = [
    Case("nb-4x512", "notebook", num_rollouts=4, max_new_tokens=512),
    Case("script-2x128", num_rollouts=2, max_new_tokens=128),
    Case("script-2x256", num_rollouts=2, max_new_tokens=256),
    Case("script-8x256", num_rollouts=8, max_new_tokens=256),
    Case("script-4x1024", num_rollouts=4, max_new_tokens=1024),
    Case("script-8x1024", num_rollouts=8, max_new_tokens=1024),
    Case("checkpoint-8x512", num_rollouts=8, max_new_tokens=512, optimization="checkpointing"),
    Case("separate-backward-8x512", num_rollouts=8, max_new_tokens=512,
         optimization="separate-backward"),
]

QUICK_IDS = {
    "nb-2x128", "script-2x64", "script-4x256", "batched-4x256-b2",
    "checkpoint-4x256", "separate-backward-4x256",
}

# Windows WDDM also lists desktop applications as GPU processes.
WINDOWS_DESKTOP_APPS = {
    "explorer.exe", "dwm.exe", "csrss.exe", "svchost.exe", "winlogon.exe",
    "systemsettings.exe", "startmenuexperiencehost.exe", "searchhost.exe",
    "shellexperiencehost.exe", "shellhost.exe", "textinputhost.exe",
    "applicationframehost.exe", "lockapp.exe", "linkedin.exe", "taskmgr.exe", "taskhostw.exe",
    "crossdeviceresume.exe", "winstore.app.exe", "msedgewebview2.exe",
    "msedge.exe", "chrome.exe", "firefox.exe", "discord.exe", "telegram.exe",
    "igcc.exe", "nvidia overlay.exe", "nvidia app.exe", "nvcontainer.exe",
    "phoneexperiencehost.exe", "wechatappex.exe", "weixin.exe", "wechat.exe",
    "wps.exe", "wpscloudsvr.exe", "grok bot.exe", "titan.exe",
    "workbuddyai.exe", "doubao.exe", "msedgewebview.exe", "copilot.exe",
    "mscopilot.exe", "widgets.exe", "widgetservice.exe", "snippingtool.exe",
    "steamwebhelper.exe", "steam.exe", "lghub.exe", "logioptionsplus_agent.exe",
    "armourycrate.exe", "sunloginclient.exe", "awesun.exe",
}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_command(args):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    return subprocess.run(
        args, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=20, check=True, creationflags=flags,
    ).stdout


def number(value):
    try:
        return float(value.strip())
    except (ValueError, AttributeError):
        return None


def nvidia_query(kind, fields):
    output = run_command([
        "nvidia-smi", f"--query-{kind}={','.join(fields)}", "--format=csv,noheader,nounits"
    ])
    rows = []
    for row in csv.reader(io.StringIO(output), skipinitialspace=True):
        if row and any(x.strip() for x in row):
            if len(row) > len(fields) and "process_name" in fields:
                i = fields.index("process_name")
                extra = len(row) - len(fields)
                row = row[:i] + [",".join(row[i:i + extra + 1])] + row[i + extra + 1:]
            if len(row) != len(fields):
                raise RuntimeError("Unexpected nvidia-smi output; stopping without using the GPU.")
            rows.append(dict(zip(fields, [x.strip() for x in row])))
    return rows


def gpu_inventory():
    try:
        gpus = nvidia_query("gpu", [
            "index", "uuid", "name", "memory.total", "memory.used",
            "memory.free", "utilization.gpu", "driver_version",
        ])
        processes = nvidia_query("compute-apps", [
            "gpu_uuid", "pid", "process_name", "used_memory",
        ])
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "Cannot read GPU status with nvidia-smi; stopping to avoid disturbing other jobs."
        ) from exc

    result = []
    for g in gpus:
        item = {
            "index": int(g["index"]),
            "uuid": g["uuid"],
            "name": g["name"],
            "total_mib": number(g["memory.total"]),
            "used_mib": number(g["memory.used"]),
            "free_mib": number(g["memory.free"]),
            "utilization": number(g["utilization.gpu"]),
            "driver": g["driver_version"],
            "processes": [],
        }
        for p in processes:
            if p["gpu_uuid"] == item["uuid"]:
                item["processes"].append({
                    "pid": int(p["pid"]) if p["pid"].isdigit() else -1,
                    "name": p["process_name"],
                    "memory_mib": number(p["used_memory"]),
                })
        result.append(item)
    return result


def executable_name(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1].lower()


def relevant_processes(gpu, args, own_pids=()):
    allowed = {x.lower() for x in args.allow_process}
    if os.name == "nt":
        allowed |= WINDOWS_DESKTOP_APPS
    return [
        p for p in gpu["processes"]
        if p["pid"] not in own_pids and executable_name(p["name"]) not in allowed
    ]


def idle_problem(gpu, args):
    if any(gpu[k] is None for k in ("total_mib", "free_mib", "utilization")):
        return "GPU status is incomplete"
    processes = relevant_processes(gpu, args)
    if processes:
        names = ", ".join(f'{executable_name(p["name"])} (PID {p["pid"]})' for p in processes)
        return f"existing GPU processes: {names}"
    if gpu["utilization"] > args.max_utilization:
        return f'GPU utilization is {gpu["utilization"]:.0f}%'
    if gpu["free_mib"] < args.min_free_mib:
        return (
            f'only {gpu["free_mib"]:.0f} MiB free; '
            f'required free memory at startup is {args.min_free_mib:.0f} MiB'
        )
    if os.name != "nt" and gpu["used_mib"] is not None and gpu["used_mib"] > 1024:
        return f'{gpu["used_mib"]:.0f} MiB already in use'
    return None


def visible_gpus(gpus):
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return gpus
    selected = []
    by_index = {str(g["index"]): g for g in gpus}
    for token in mask.split(","):
        token = token.strip()
        if not token or token == "-1":
            break
        matches = []
        if token.startswith("GPU-"):
            matches = [g for g in gpus if g["uuid"].startswith(token)]
        elif token in by_index:
            if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" or len(gpus) == 1:
                matches = [by_index[token]]
            else:
                raise RuntimeError(
                    "CUDA_VISIBLE_DEVICES uses numeric indices with ambiguous ordering. "
                    "Use a GPU UUID or set CUDA_DEVICE_ORDER=PCI_BUS_ID."
                )
        selected.extend(matches)
    return selected


def choose_gpu(args):
    first = gpu_inventory()
    if not first:
        raise RuntimeError("No NVIDIA GPU found.")
    candidates = visible_gpus(first)
    if args.gpu is not None:
        candidates = [
            g for g in candidates
            if str(g["index"]) == args.gpu or g["uuid"] == args.gpu
        ]
        if not candidates:
            raise RuntimeError(f"GPU {args.gpu} was not found among the visible NVIDIA GPUs.")

    idle = []
    reasons = []
    for g in candidates:
        problem = idle_problem(g, args)
        if problem:
            reasons.append(f'GPU {g["index"]} ({g["name"]}): {problem}')
        else:
            idle.append(g)
    if idle:
        time.sleep(1)
        second = {g["uuid"]: g for g in gpu_inventory()}
        confirmed = []
        for g in idle:
            current = second.get(g["uuid"])
            problem = idle_problem(current, args) if current else "GPU disappeared"
            if problem:
                reasons.append(f'GPU {g["index"]} ({g["name"]}): {problem}')
            else:
                confirmed.append(current)
        idle = confirmed
    if not idle:
        raise RuntimeError(
            "No idle GPU is available. Nothing was started.\n" + "\n".join(reasons)
        )
    return max(idle, key=lambda g: (g["free_mib"], g["total_mib"]))


@contextlib.contextmanager
def gpu_lock(uuid):
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", uuid)
    path = Path(tempfile.gettempdir()) / f"rasbt-grpo-vram-{safe}.lock"
    handle = path.open("a+b")
    acquired = False
    try:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as exc:
            raise RuntimeError("Another instance of this benchmark is using this GPU.") from exc
        yield
    finally:
        if acquired:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def lower_priority():
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
    else:
        with contextlib.suppress(OSError):
            current = os.nice(0)
            if current < 10:
                os.nice(10 - current)


def is_repo(path):
    return (
        (path / "reasoning_from_scratch" / "ch06.py").is_file()
        and (path / SCRIPT_DIR / "rlvr_grpo_original_no_kl.py").is_file()
    )


def find_repo(explicit=None):
    here = Path(__file__).resolve().parent
    candidates = [Path(explicit)] if explicit else [
        here, here / "repo", *here.parents, Path.cwd(), Path.cwd() / "repo"
    ]
    for path in candidates:
        if is_repo(path):
            return path.resolve()
    raise RuntimeError("Cannot find reasoning-from-scratch. Pass --repo PATH.")


def fingerprint(repo):
    paths = [
        repo / "reasoning_from_scratch" / name
        for name in ("ch02.py", "ch03.py", "ch04.py", "ch06.py", "qwen3.py", "utils.py")
    ]
    paths += [
        repo / SCRIPT_DIR / "rlvr_grpo_original_no_kl.py",
        repo / SCRIPT_DIR / "rlvr_grpo_original_no_kl_batched.py",
        repo / "ch06" / "01_main-chapter-code" / "ch06_main.ipynb",
    ]
    hashes = {
        p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }
    hashes["benchmark"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return hashes


def git_commit(repo):
    try:
        commit = run_command(["git", "-C", str(repo), "rev-parse", "HEAD"]).strip()
        dirty = run_command([
            "git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"
        ]).strip()
        return commit + (" (modified)" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_implementation(repo, implementation):
    sys.path.insert(0, str(repo))
    if implementation == "notebook":
        # Load only the definitions used by section 6.10, without running the notebook.
        import torch
        from types import ModuleType
        from reasoning_from_scratch.qwen3 import KVCache
        from reasoning_from_scratch.ch03 import extract_final_candidate, grade_answer, render_prompt
        from reasoning_from_scratch.ch04 import top_p_filter

        notebook = read_json(repo / "ch06" / "01_main-chapter-code" / "ch06_main.ipynb")
        wanted = {"sample_response", "reward_rlvr", "sequence_logprob", "compute_grpo_loss"}
        definitions = {}
        for cell in notebook["cells"]:
            if cell.get("cell_type") != "code":
                continue
            try:
                tree = ast.parse("".join(cell.get("source", [])))
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in wanted:
                    definitions[node.name] = node
        missing = wanted - definitions.keys()
        if missing:
            raise RuntimeError(f"Notebook definitions not found: {sorted(missing)}")
        module = ModuleType("chapter6_notebook")
        module.__dict__.update({
            "torch": torch, "KVCache": KVCache, "extract_final_candidate": extract_final_candidate,
            "grade_answer": grade_answer, "render_prompt": render_prompt, "top_p_filter": top_p_filter,
        })
        tree = ast.Module(body=list(definitions.values()), type_ignores=[])
        exec(compile(ast.fix_missing_locations(tree), "ch06_main.ipynb", "exec"), module.__dict__)
        return module

    filename = (
        "rlvr_grpo_original_no_kl_batched.py"
        if implementation == "batched" else "rlvr_grpo_original_no_kl.py"
    )
    spec = importlib.util.spec_from_file_location(
        f"chapter6_{implementation}", repo / SCRIPT_DIR / filename
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prepare_assets(repo, cases, cache_dir, model_dir, example_index):
    sys.path.insert(0, str(repo))
    from reasoning_from_scratch.qwen3 import download_qwen3_small
    from reasoning_from_scratch.ch06 import load_math_train

    cache_dir.mkdir(parents=True, exist_ok=True)
    model_cache = cache_dir / "qwen3"
    model_cache.mkdir(parents=True, exist_ok=True)
    search_dirs = [Path(model_dir).expanduser().resolve()] if model_dir else [
        model_cache, repo / "qwen3", repo / SCRIPT_DIR / "qwen3",
        repo / "ch06" / "01_main-chapter-code" / "qwen3",
    ]
    assets = {}
    for kind in sorted({c.model for c in cases}):
        files = [f"qwen3-0.6B-{kind}.pth", f"tokenizer-{kind}.json"]
        found = next(
            (d for d in search_dirs if all((d / f).is_file() for f in files)), None
        )
        if found is None:
            if model_dir:
                raise RuntimeError(f"Missing {kind} model or tokenizer in {model_dir}.")
            staging = cache_dir / f"download-{kind}"
            staging.mkdir(parents=True, exist_ok=True)
            download_qwen3_small(kind=kind, out_dir=staging)
            for f in files:
                os.replace(staging / f, model_cache / f)
            found = model_cache
        assets[kind] = {
            "model": str((found / files[0]).resolve()),
            "tokenizer": str((found / files[1]).resolve()),
        }

    example_path = cache_dir / f"math-example-{example_index}.json"
    if example_path.is_file():
        example = read_json(example_path)
    else:
        local = next((
            p for p in [
                repo / "math_train.json", repo / SCRIPT_DIR / "math_train.json",
                repo / "ch06" / "01_main-chapter-code" / "math_train.json",
            ] if p.is_file()
        ), cache_dir / "math_train.json")
        data = load_math_train(local_path=local, save_copy=False)
        example = data[example_index]
        write_json(example_path, example)
    return assets, example


class FullLengthTokenizer:
    """Generate up to max_new_tokens while delegating tokenization unchanged."""

    def __init__(self, tokenizer, batched=False):
        self.tokenizer = tokenizer
        # The batched sampler requires an integer EOS value; -1 is not a valid token.
        self.eos_token_id = -1 if batched else None

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def extend_prompt(tokenizer, example, extra_tokens, render_prompt):
    result = dict(example)
    if not extra_tokens:
        return result
    original = example["problem"]
    target = len(tokenizer.encode(render_prompt(original))) + extra_tokens

    def candidate(n):
        return "one " * n + "\n\n" + original

    def length(n):
        return len(tokenizer.encode(render_prompt(candidate(n))))

    low, high = 0, max(1, extra_tokens * 2)
    while length(high) < target:
        high *= 2
    while low < high:
        mid = (low + high) // 2
        if length(mid) < target:
            low = mid + 1
        else:
            high = mid
    result["problem"] = candidate(low)
    return result


def enable_checkpointing(model):
    import torch
    from torch.utils.checkpoint import checkpoint
    from reasoning_from_scratch.qwen3 import TransformerBlock

    class CheckpointedTransformerBlock(TransformerBlock):
        def forward(self, x, mask, cos, sin, start_pos=0, cache=None):
            if cache is None and torch.is_grad_enabled():
                return checkpoint(
                    super().forward, x, mask, cos, sin, start_pos, cache,
                    use_reentrant=False,
                )
            return super().forward(x, mask, cos, sin, start_pos=start_pos, cache=cache)

    for block in model.trf_blocks:
        block.__class__ = CheckpointedTransformerBlock


def train_separate_backward(module, model, tokenizer, example, optimizer, device, case):
    """Per-rollout backward suggested in issue #235; computes the same mean gradient."""
    import torch
    from reasoning_from_scratch.ch03 import render_prompt

    model.eval()
    prompt = render_prompt(example["problem"])
    rollouts, rewards, samples = [], [], []
    for _ in range(case.num_rollouts):
        ids, prompt_len, text = module.sample_response(
            model=model, tokenizer=tokenizer, prompt=prompt, device=device,
            max_new_tokens=case.max_new_tokens, temperature=0.8, top_p=0.9,
        )
        rollouts.append((ids, prompt_len))
        rewards.append(module.reward_rlvr(text, example["answer"]))
        samples.append({"gen_len": ids.numel() - prompt_len})
    model.train()
    reward_tensor = torch.tensor(rewards, device=device)
    advantages = (reward_tensor - reward_tensor.mean()) / (reward_tensor.std() + 1e-4)
    optimizer.zero_grad()
    total_loss = 0.0
    for i, (ids, prompt_len) in enumerate(rollouts):
        logp = module.sequence_logprob(model, ids, prompt_len)
        loss = -(advantages[i].detach() * logp) / case.num_rollouts
        loss.backward()
        total_loss += loss.item()
    return {"loss": total_loss, "rewards": rewards, "samples": samples, "loss_tensor": None}


def train(module, model, tokenizer, example, device, case, steps, sync=lambda: None):
    import torch

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model.train()
    records = []
    stats = None
    for step in range(steps):
        start = time.perf_counter()
        if case.implementation == "notebook":
            optimizer.zero_grad()

        if case.optimization == "separate-backward":
            stats = train_separate_backward(
                module, model, tokenizer, example, optimizer, device, case
            )
        else:
            kwargs = dict(
                model=model, tokenizer=tokenizer, example=example, device=device,
                num_rollouts=case.num_rollouts, max_new_tokens=case.max_new_tokens,
                temperature=0.8, top_p=0.9,
            )
            if case.implementation == "batched":
                kwargs["batch_size"] = None if case.batch_size == -1 else case.batch_size
            if case.implementation != "notebook":
                kwargs["skip_zero_adv"] = False
            stats = module.compute_grpo_loss(**kwargs)
            if case.implementation != "notebook":
                optimizer.zero_grad()
            stats["loss_tensor"].backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sync()
        records.append({
            "step": step + 1,
            "loss": float(stats["loss"]),
            "rewards": [float(r) for r in stats["rewards"]],
            "generated_tokens": [int(s["gen_len"]) for s in stats["samples"]],
            "seconds": time.perf_counter() - start,
        })
        peak = ""
        if device.type == "cuda":
            peak = (
                f", peak allocated {torch.cuda.max_memory_allocated(device) / GIB:.2f} GiB"
                f", peak reserved {torch.cuda.max_memory_reserved(device) / GIB:.2f} GiB"
            )
        print(f"  step {step + 1}/{steps}: {records[-1]['seconds']:.1f} s{peak}", flush=True)
    return records


def memory_stats(torch, device):
    return {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def worker(spec_path):
    spec = read_json(spec_path)
    result_path = Path(spec["result_path"])
    case = Case(**spec["case"])
    repo = Path(spec["repo"])
    result = {"case": asdict(case), "status": "error"}
    write_json(spec["pid_path"], {"pid": os.getpid()})
    lower_priority()
    torch = None
    device = None
    phase = "initialization"
    try:
        import tokenizers
        import torch as torch_module
        torch = torch_module
        torch.set_num_threads(2)
        sys.path.insert(0, str(repo))
        from reasoning_from_scratch.qwen3 import Qwen3Model, QWEN_CONFIG_06_B, Qwen3Tokenizer
        from reasoning_from_scratch.ch03 import render_prompt

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this PyTorch environment.")
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        if case.precision == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bfloat16.")
        props = torch.cuda.get_device_properties(device)
        torch.manual_seed(spec["seed"])
        torch.cuda.manual_seed_all(spec["seed"])

        free, total = torch.cuda.mem_get_info(device)
        limit = free - int(spec["headroom_mib"] * 1024 ** 2)
        if limit <= 0:
            raise RuntimeError("Not enough free CUDA memory to begin.")
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), device)
        result["environment"] = {
            "gpu": props.name,
            "gpu_total_bytes": int(props.total_memory),
            "compute_capability": f"{props.major}.{props.minor}",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "python": platform.python_version(),
            "tokenizers": tokenizers.__version__,
            "platform": platform.platform(),
            "allocator_limit_bytes": int(limit),
            "allocator_config": os.environ.get(
                "PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF", "")
            ),
        }
        module = load_implementation(repo, case.implementation)
        assets = spec["assets"][case.model]
        tokenizer = Qwen3Tokenizer(
            tokenizer_file_path=assets["tokenizer"],
            apply_chat_template=case.model == "reasoning",
            add_generation_prompt=case.model == "reasoning",
            add_thinking=case.model == "reasoning",
        )
        example = extend_prompt(
            tokenizer, spec["example"], case.extra_prompt_tokens, render_prompt
        )
        result["prompt_tokens"] = len(tokenizer.encode(render_prompt(example["problem"])))
        if result["prompt_tokens"] + case.max_new_tokens > QWEN_CONFIG_06_B["context_length"]:
            raise RuntimeError("Prompt and generated tokens exceed the model context length.")

        cfg = dict(QWEN_CONFIG_06_B)
        cfg["dtype"] = getattr(torch, case.precision)
        # Fill parameters from pretrained weights immediately, avoiding an unnecessary copy.
        model = Qwen3Model(cfg)
        state = torch.load(assets["model"], map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state)
        del state
        gc.collect()
        if case.optimization == "checkpointing":
            enable_checkpointing(model)
        result["parameters"] = sum(p.numel() for p in model.parameters())

        phase = "model transfer"
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        model.to(device)
        torch.cuda.synchronize(device)

        if not spec["natural_eos"]:
            tokenizer = FullLengthTokenizer(tokenizer, batched=case.implementation == "batched")
        phase = "training"
        start = time.perf_counter()
        result["steps"] = train(
            module, model, tokenizer, example, device, case, spec["steps"],
            sync=lambda: torch.cuda.synchronize(device),
        )
        result["seconds"] = time.perf_counter() - start
        result.update(memory_stats(torch, device))
        result["status"] = "ok"
    except Exception as exc:
        is_oom = (
            torch is not None and isinstance(exc, torch.OutOfMemoryError)
        ) or (
            device is not None and isinstance(exc, RuntimeError)
            and "out of memory" in str(exc).lower()
        )
        result["status"] = "oom" if is_oom else "error"
        result["error"] = str(exc)
        result["phase"] = phase
        if device is not None and torch is not None:
            with contextlib.suppress(Exception):
                result.update(memory_stats(torch, device))
        traceback.print_exc()
    write_json(result_path, result)


def gib(value):
    return f"{value / GIB:.2f}"


def aligned_table(headers, rows):
    rows = [
        [str(v).replace("|", "/").replace("\n", " ") for v in row]
        for row in rows
    ]
    widths = [
        max([3, len(h)] + [len(row[i]) for row in rows])
        for i, h in enumerate(headers)
    ]

    def line(row):
        return "| " + " | ".join(v.ljust(w) for v, w in zip(row, widths)) + " |"

    separator = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([line(headers), separator] + [line(row) for row in rows])


def render_report(runs):
    sections = []
    for run in runs:
        env = run.get("environment")
        if not env:
            raise RuntimeError("Cannot render a report without CUDA environment metadata.")
        settings = run["settings"]
        mode = (
            "Natural stopping at EOS."
            if settings["natural_eos"] else
            "Every rollout generated the full max_new_tokens (EOS stopping disabled)."
        )
        limits = [
            r["environment"]["allocator_limit_bytes"]
            for r in run["results"] if "environment" in r
        ] or [env["allocator_limit_bytes"]]
        low, high = gib(min(limits)), gib(max(limits))
        limit_text = f"{low} GiB" if low == high else f"{low}-{high} GiB"
        text = [
            f'Measured on **{env["gpu"]}** ({gib(env["gpu_total_bytes"])} GiB), '
            f'with PyTorch {env["torch"]}, CUDA {env["cuda"]}, Python {env["python"]}, '
            f'NVIDIA driver {run["gpu"]["driver"]}.',
            "",
            f'{settings["steps"]} training steps per configuration, seed {settings["seed"]}, '
            f'MATH training example {settings["example_index"]}. {mode} '
            f'AdamW learning rate: 1e-5; temperature: 0.8; top-p: 0.9; no torch.compile. '
            f'The PyTorch allocator was limited to {limit_text} '
            f'to leave headroom for other processes.',
            "",
            "1 GiB = 1024^3 bytes. Memory includes model weights, gradients, activations, "
            "and AdamW states. OOM means that the configuration exceeded the allocator limit "
            "on this run. Not run means that a smaller comparable configuration ran out of memory.",
        ]
        for is_extra in (False, True):
            results = [
                r for r in run["results"]
                if (r["case"]["optimization"] != "none") == is_extra
            ]
            if not results:
                continue
            headers = [
                "Implementation", "Model", "Precision", "Rollouts", "Generation batch",
                "Prompt tokens", "max_new_tokens",
            ]
            if is_extra:
                headers.insert(1, "Memory-saving variant")
            headers += ["Peak allocated (GiB)", "Peak reserved (GiB)", "Status"]
            rows = []
            for r in results:
                c = r["case"]
                implementation = {
                    "notebook": "6.10 notebook",
                    "script": "Chapter 6 script",
                    "batched": "Chapter 6 batched",
                }[c["implementation"]]
                batch = c["num_rollouts"] if c["batch_size"] == -1 else c["batch_size"]
                row = [
                    implementation, "Qwen3-0.6B " + c["model"],
                    "BF16" if c["precision"] == "bfloat16" else "FP32",
                    c["num_rollouts"], batch,
                    r.get("prompt_tokens", "-"), c["max_new_tokens"],
                ]
                if is_extra:
                    row.insert(1, {
                        "checkpointing": "Gradient checkpointing",
                        "separate-backward": "Per-rollout backward",
                    }[c["optimization"]])
                status = r["status"]
                if status == "ok":
                    row += [gib(r["peak_allocated_bytes"]), gib(r["peak_reserved_bytes"]), "OK"]
                else:
                    label = {"oom": "OOM", "skipped": "Not run"}.get(status, "Error")
                    row += ["-", "-", label]
                rows.append(row)
            text += [
                "",
                (
                    "Optional memory-saving variants (not part of the original training scripts):"
                    if is_extra else "Original implementations:"
                ),
                "",
                aligned_table(headers, rows),
            ]
        sections.append("\n".join(text))
    return "\n\n".join(sections) + "\n"


def comparable_larger(previous, current):
    same = ("implementation", "model", "precision", "batch_size", "optimization")
    if any(getattr(previous, k) != getattr(current, k) for k in same):
        return False
    return (
        current.num_rollouts >= previous.num_rollouts
        and current.max_new_tokens >= previous.max_new_tokens
        and current.extra_prompt_tokens >= previous.extra_prompt_tokens
    )


def stop_child(proc):
    if proc.poll() is not None:
        return
    # Windows virtual environments may use a launcher and a child Python process.
    if os.name == "nt":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            run_command(["taskkill", "/PID", str(proc.pid), "/T", "/F"])
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def runtime_problem(gpu, baseline, args, own_pids):
    for p in relevant_processes(gpu, args, own_pids):
        return f'another GPU process is running: {executable_name(p["name"])} (PID {p["pid"]})'
    if gpu["free_mib"] is None:
        return "cannot determine remaining GPU memory"
    # The worker enforces its own memory limit with set_per_process_memory_fraction.
    # Low free memory caused by the worker itself does not require stopping it.
    return None


def select_cases(args, parser):
    all_cases = BASE_CASES + FULL_EXTRA_CASES
    if args.custom:
        if args.cases:
            parser.error("Use either --cases or --custom, not both.")
        c = Case(
            id="custom",
            implementation=args.implementation,
            model=args.model,
            precision=args.precision,
            num_rollouts=args.num_rollouts,
            max_new_tokens=args.max_new_tokens,
            batch_size=(-1 if args.batch_size is None else args.batch_size)
            if args.implementation == "batched" else 1,
            extra_prompt_tokens=args.extra_prompt_tokens,
            optimization=args.optimization,
        )
        if c.num_rollouts < 2 or c.max_new_tokens < 1 or c.extra_prompt_tokens < 0:
            parser.error("Rollouts must be >= 2, max_new_tokens >= 1, extra prompt tokens >= 0.")
        if c.batch_size == 0 or c.batch_size < -1:
            parser.error("--batch-size must be positive.")
        if c.optimization == "separate-backward" and c.implementation != "script":
            parser.error("separate-backward requires --implementation script.")
        return [c]
    if args.cases:
        lookup = {c.id: c for c in all_cases}
        unknown = [x for x in args.cases if x not in lookup]
        if unknown:
            parser.error(f"Unknown case IDs: {', '.join(unknown)}. Use --list.")
        return [lookup[x] for x in dict.fromkeys(args.cases)]
    if args.suite == "quick":
        return [c for c in BASE_CASES if c.id in QUICK_IDS]
    if args.suite == "full":
        return all_cases
    return list(BASE_CASES)


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--repo", help="Path to the reasoning-from-scratch checkout.")
    p.add_argument("--suite", choices=["quick", "default", "full"], default="default")
    p.add_argument("--list", action="store_true", help="List configurations without using a GPU.")
    p.add_argument("--cases", nargs="+", help="Run only the selected case IDs.")
    p.add_argument("--gpu", help="nvidia-smi GPU index or UUID; default: idle GPU with most free memory.")
    p.add_argument("--check-gpu", action="store_true", help="Show which GPU would be selected and exit.")
    p.add_argument("--steps", type=int, default=2, help="Training steps per configuration (minimum 2).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--example-index", type=int, default=4, help="MATH training example index.")
    p.add_argument("--natural-eos", action="store_true", help="Stop generation at EOS, as in normal training.")
    p.add_argument("--continue-after-oom", action="store_true",
                   help="Run larger configurations even after a comparable smaller one runs out of memory.")
    p.add_argument("--cache-dir", default=str(Path.home() / "grpo-vram-results" / "cache"))
    p.add_argument("--model-dir", help="Directory containing existing Qwen3 model and tokenizer files.")
    p.add_argument("--output-dir", help="Results directory; default: a new timestamped directory.")
    p.add_argument("--resume", action="store_true", help="Resume an existing --output-dir.")
    p.add_argument("--report", nargs="+", metavar="RESULTS_JSON",
                   help="Combine saved results from one or more GPUs into Markdown.")
    p.add_argument("--output-md", help="Destination for --report.")
    p.add_argument("--timeout", type=int, default=1800, help="Maximum seconds per configuration.")
    p.add_argument("--headroom-mib", type=int, default=768,
                   help="GPU memory left outside the PyTorch allocator limit when starting a case.")
    p.add_argument("--min-free-mib", type=int, default=6144,
                   help="Do not start unless this much GPU memory is free.")
    p.add_argument("--max-utilization", type=float, default=30,
                   help="Do not start if GPU utilization exceeds this percentage.")
    p.add_argument("--allow-process", action="append", default=[], metavar="NAME",
                   help="Allow a named lightweight desktop process (repeatable).")
    custom = p.add_argument_group("custom configuration")
    custom.add_argument("--custom", action="store_true")
    custom.add_argument("--implementation", choices=["notebook", "script", "batched"], default="script")
    custom.add_argument("--model", choices=["base", "reasoning"], default="base")
    custom.add_argument("--precision", choices=["bfloat16", "float32"], default="bfloat16")
    custom.add_argument("--num-rollouts", type=int, default=2)
    custom.add_argument("--max-new-tokens", type=int, default=128)
    custom.add_argument("--batch-size", type=int, default=None)
    custom.add_argument("--extra-prompt-tokens", type=int, default=0)
    custom.add_argument("--optimization", choices=["none", "checkpointing", "separate-backward"],
                        default="none")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    return p


def save_run(output, run):
    write_json(output / "results.json", run)
    if run.get("environment"):
        (output / "results.md").write_text(render_report([run]), encoding="utf-8")


def run_benchmark(args, cases, repo):
    gpu = choose_gpu(args)
    with gpu_lock(gpu["uuid"]):
        gpu = choose_gpu(argparse.Namespace(**{**vars(args), "gpu": gpu["uuid"]}))
        print(f'Selected GPU {gpu["index"]}: {gpu["name"]} '
              f'({gpu["free_mib"]:.0f} MiB free)', flush=True)
        root = Path.home() / "grpo-vram-results"
        if args.output_dir:
            output = Path(args.output_dir).expanduser().resolve()
        else:
            slug = re.sub(r"[^A-Za-z0-9]+", "-", gpu["name"]).strip("-")
            output = root / f'{datetime.now().strftime("%Y%m%d-%H%M%S")}-{slug}'
        output.mkdir(parents=True, exist_ok=True)
        settings = {
            "steps": args.steps,
            "seed": args.seed,
            "example_index": args.example_index,
            "natural_eos": args.natural_eos,
            "headroom_mib": args.headroom_mib,
        }
        hashes = fingerprint(repo)
        results_path = output / "results.json"
        if results_path.exists() and not args.resume:
            raise RuntimeError(
                f"{results_path} already exists. Use --resume or another output directory."
            )
        if args.resume and not results_path.exists():
            raise RuntimeError(f"No previous results to resume in {output}.")

        assets, example = prepare_assets(
            repo, cases, Path(args.cache_dir).expanduser().resolve(),
            args.model_dir, args.example_index,
        )
        if args.resume:
            run = read_json(results_path)
            if (
                run["settings"] != settings or run["source_hashes"] != hashes
                or run["gpu"]["uuid"] != gpu["uuid"] or run["example"] != example
            ):
                raise RuntimeError("Cannot resume: GPU, settings, source code, or input data changed.")
            run["results"] = [
                r for r in run["results"] if r["status"] in ("ok", "oom", "skipped")
            ]
        else:
            # Store no process names or PIDs from unrelated applications.
            run = {
                "commit": git_commit(repo),
                "source_hashes": hashes,
                "gpu": {k: v for k, v in gpu.items() if k != "processes"},
                "settings": settings,
                "example": example,
                "results": [],
            }
        write_json(results_path, run)
        print(f"Results directory: {output}", flush=True)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TOKENIZERS_PARALLELISM"] = "false"

        completed = {r["case"]["id"] for r in run["results"]}
        try:
            for index, case in enumerate(cases, 1):
                if case.id in completed:
                    print(f"[{index}/{len(cases)}] {case.id}: already completed", flush=True)
                    continue
                if not args.continue_after_oom:
                    smaller = next((
                        r for r in run["results"]
                        if r["status"] == "oom"
                        and comparable_larger(Case(**r["case"]), case)
                    ), None)
                    if smaller:
                        run["results"].append({
                            "case": asdict(case), "status": "skipped",
                            "reason": f'Smaller configuration {smaller["case"]["id"]} ran out of memory.',
                        })
                        save_run(output, run)
                        print(f"[{index}/{len(cases)}] {case.id}: skipped after smaller OOM",
                              flush=True)
                        continue

                time.sleep(1)
                baseline = next(
                    (g for g in gpu_inventory() if g["uuid"] == gpu["uuid"]), None
                )
                problem = idle_problem(baseline, args) if baseline else "GPU disappeared"
                if problem:
                    raise RuntimeError(
                        f"Stopping before {case.id}: {problem}. Completed results are saved."
                    )

                case_dir = output / "cases"
                case_dir.mkdir(exist_ok=True)
                result_path = case_dir / f"{case.id}.json"
                pid_path = case_dir / f"{case.id}.pid.json"
                spec_path = case_dir / f"{case.id}.spec.json"
                log_path = case_dir / f"{case.id}.log"
                result_path.unlink(missing_ok=True)
                pid_path.unlink(missing_ok=True)
                write_json(spec_path, {
                    **settings, "case": asdict(case), "repo": str(repo),
                    "assets": assets, "example": example,
                    "result_path": str(result_path), "pid_path": str(pid_path),
                })
                print(f"[{index}/{len(cases)}] {case.id}", flush=True)
                abort = None
                with log_path.open("w", encoding="utf-8") as log:
                    proc = subprocess.Popen(
                        [
                            sys.executable, "-B", str(Path(__file__).resolve()),
                            "--worker", str(spec_path),
                        ],
                        cwd=str(output), env=env, stdout=log, stderr=subprocess.STDOUT,
                    )
                    start = time.monotonic()
                    try:
                        while proc.poll() is None:
                            try:
                                proc.wait(timeout=3)
                            except subprocess.TimeoutExpired:
                                pass
                            if proc.poll() is not None:
                                break
                            if time.monotonic() - start > args.timeout:
                                abort = f"timeout after {args.timeout} seconds"
                                break
                            own = {os.getpid(), proc.pid}
                            if pid_path.exists():
                                with contextlib.suppress(OSError, ValueError, KeyError):
                                    own.add(int(read_json(pid_path)["pid"]))
                            try:
                                current = next(
                                    (g for g in gpu_inventory() if g["uuid"] == gpu["uuid"]), None
                                )
                                abort = (
                                    runtime_problem(current, baseline, args, own)
                                    if current else "GPU disappeared"
                                )
                            except RuntimeError as exc:
                                abort = str(exc)
                            if abort:
                                break
                    finally:
                        stop_child(proc)

                if abort:
                    raise RuntimeError(
                        f"Stopped {case.id}: {abort}. Only this benchmark was stopped. "
                        "Previous completed results are saved."
                    )
                if result_path.exists():
                    result = read_json(result_path)
                else:
                    result = {
                        "case": asdict(case), "status": "error",
                        "error": f"Worker exited with code {proc.returncode}; see {log_path}",
                    }
                if "environment" in result and "environment" not in run:
                    run["environment"] = result["environment"]
                run["results"].append(result)
                save_run(output, run)
                if result["status"] == "ok":
                    print(
                        f'  OK: allocated {gib(result["peak_allocated_bytes"])} GiB, '
                        f'reserved {gib(result["peak_reserved_bytes"])} GiB', flush=True,
                    )
                else:
                    print(f'  {result["status"].upper()}: see {log_path}', flush=True)
                if result["status"] == "error":
                    raise RuntimeError(f'{case.id} failed: {result.get("error", "unknown error")}')
        finally:
            save_run(output, run)
            print(f"Saved results in {output}", flush=True)

        if (output / "results.md").exists():
            print("\n" + (output / "results.md").read_text(encoding="utf-8"))


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return 0
    if args.steps < 2:
        parser.error("--steps must be at least 2 to include existing AdamW states and gradients.")
    if args.example_index < 0:
        parser.error("--example-index must be >= 0.")
    if args.headroom_mib < 128 or args.timeout < 1:
        parser.error("--headroom-mib must be >= 128 and --timeout must be >= 1.")

    sys.dont_write_bytecode = True
    try:
        if args.list:
            for c in BASE_CASES + FULL_EXTRA_CASES:
                suites = []
                if c.id in QUICK_IDS:
                    suites.append("quick")
                if c in BASE_CASES:
                    suites.append("default")
                suites.append("full")
                batch = c.num_rollouts if c.batch_size == -1 else c.batch_size
                print(
                    f"{c.id:26} {c.implementation:9} {c.model:9} {c.precision:8} "
                    f"rollouts={c.num_rollouts} tokens={c.max_new_tokens} batch={batch} "
                    f"extra_prompt={c.extra_prompt_tokens} optimization={c.optimization} "
                    f"[{','.join(suites)}]"
                )
            return 0
        if args.report:
            report = render_report([read_json(p) for p in args.report])
            if args.output_md:
                Path(args.output_md).write_text(report, encoding="utf-8")
            else:
                print(report, end="")
            return 0
        if args.check_gpu:
            g = choose_gpu(args)
            print(f'Idle GPU {g["index"]}: {g["name"]}, {g["free_mib"]:.0f} MiB free')
            return 0
        if args.resume and not args.output_dir:
            parser.error("--resume requires --output-dir.")
        cases = select_cases(args, parser)
        repo = find_repo(args.repo)
        # The parent process does not need CUDA for downloading model assets.
        os.environ["OMP_NUM_THREADS"] = "2"
        os.environ["MKL_NUM_THREADS"] = "2"
        lower_priority()
        run_benchmark(args, cases, repo)
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted. Only this benchmark was stopped.", file=sys.stderr)
        return 130
    except (RuntimeError, OSError, ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
