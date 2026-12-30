import sys
from pathlib import Path
import math
import torch


H = 256
I = 512
R = 16
N = 2
LAYER = 1
LENS = [3, 1, 5, 2, 4]
DIMS = {'gate': (H, I), 'up': (H, I), 'down': (I, H)}


def _data(seed):
    g = torch.Generator(device='cpu').manual_seed(int(seed))

    def weight(shape, fan_in):
        t = torch.rand(shape, generator=g, dtype=torch.float64, device='cpu')
        return ((2.0 * t - 1.0) / math.sqrt(fan_in)).half()

    x = (torch.randn((sum(LENS), H), generator=g, dtype=torch.float64, device='cpu') * 0.5).half()
    ids = torch.randperm(3, generator=g, device='cpu').tolist()
    routes = [ids[i] for i in (0, 1, 0, 2, 1)]
    base = {}
    for name, (din, dout) in DIMS.items():
        base[name] = weight((dout, din), din)
    adapters = []
    for _ in range(3):
        params = {}
        for name, (din, dout) in DIMS.items():
            a = weight((N, R, din), din)
            b = weight((N, dout, R), R)
            params[name] = (a, b)
        adapters.append(params)
    return x, base, adapters, routes


@torch.no_grad()
def reference(seed):
    x, base, adapters, routes = _data(seed)
    merged = []
    for adapter in adapters:
        projections = {}
        for name, (a, b) in adapter.items():
            projections[name] = base[name].double() + b[LAYER].double() @ a[LAYER].double()
        merged.append(projections)

    outputs = []
    start = 0
    for length, adapter_id in zip(LENS, routes):
        rows = x[start:start + length].double()
        w = merged[adapter_id]
        gate = rows @ w['gate'].T
        up = rows @ w['up'].T
        activated = gate / (1.0 + torch.exp(-gate))
        outputs.append((activated * up) @ w['down'].T)
        start += length
    return torch.cat(outputs, dim=0).contiguous()


def _upstream():
    root = Path('src').resolve()
    for source_root in (root / 'src', root):
        target = source_root / 'punica' / 'models' / 'llama_lora.py'
        if target.is_file():
            sys.path.insert(0, str(source_root))
            from punica.models import llama_lora
            if Path(llama_lora.__file__).resolve() != target.resolve():
                raise RuntimeError('Loaded Punica outside the supplied source tree')
            return llama_lora
    raise FileNotFoundError('Missing upstream punica/models/llama_lora.py')


@torch.no_grad()
def candidate(seed):
    upstream = _upstream()
    x, base, adapters, routes = _data(seed)
    device = torch.device('cuda', torch.cuda.current_device())
    dtype = torch.float16
    config = upstream.LlamaConfig(
        vocab_size=128,
        hidden_size=H,
        intermediate_size=I,
        num_hidden_layers=N,
        num_attention_heads=4,
        num_key_value_heads=4,
        hidden_act='silu',
    )
    mlp = upstream.LlamaMlpWithLora(config, LAYER).to(device=device, dtype=dtype).eval()
    for name, value in base.items():
        getattr(mlp, name + '_proj').weight.copy_(value)

    owners = []
    for params in adapters:
        adapter = upstream.LlamaLoraWeight(config, R, dtype, device)
        for name, (a, b) in params.items():
            getattr(adapter, name).copy_from_tensor(a, b)
        owners.append(adapter)

    batch = upstream.BatchedLlamaLoraWeight([owners[i] for i in routes], list(LENS))
    result = mlp(x.to(device=device, dtype=dtype), batch)
    torch.cuda.synchronize(device)
    if result.shape != (sum(LENS), H) or not result.is_cuda:
        raise RuntimeError('Unexpected upstream output shape or device')
    if not torch.isfinite(result).all().item():
        raise FloatingPointError('Non-finite upstream MLP output')
    return result.double().contiguous()
