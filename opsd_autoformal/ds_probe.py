"""Minimal 2-way DeepSpeed probe: does importing vLLM before DeepSpeed init segfault?
  PROBE_VLLM=1 -> import vllm first;  PROBE_VLLM=0 -> skip it. Run under accelerate launch."""
import os, sys
print(f"[worker LR={os.environ.get('LOCAL_RANK')}] START", flush=True)
if os.environ.get("PROBE_VLLM") == "1":
    import vllm  # noqa: F401
    print("imported vllm", flush=True)
import torch
print(f"[LR={os.environ.get('LOCAL_RANK')}] torch {torch.__version__} imported", flush=True)
torch.cuda.init(); torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
print(f"[LR={os.environ.get('LOCAL_RANK')}] cuda init + set_device OK, dev_count={torch.cuda.device_count()}", flush=True)
import torch.distributed as dist
dist.init_process_group(backend="nccl")
print(f"[LR={os.environ.get('LOCAL_RANK')}] init_process_group(nccl) OK, rank={dist.get_rank()}/{dist.get_world_size()}", flush=True)
import torch.nn as nn
from accelerate import Accelerator

acc = Accelerator()
print(f"rank {acc.process_index}: Accelerator up (vllm={os.environ.get('PROBE_VLLM')})", flush=True)
m = nn.Sequential(nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 2048))
opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
m, opt = acc.prepare(m, opt)
print(f"rank {acc.process_index}: DeepSpeed prepare OK", flush=True)
x = torch.randn(4, 2048, device=acc.device)
loss = m(x).square().mean()
acc.backward(loss); opt.step()
acc.wait_for_everyone()
print(f"rank {acc.process_index}: step OK loss={loss.item():.3f} -- SUCCESS", flush=True)
