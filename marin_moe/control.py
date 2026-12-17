"""Keep router buffers and the vocabulary projection in FP32."""

import torch
import torch.distributed as dist


class FP32Control:
    """Pin precision before applying device/dtype conversions (no BF16 round trip)."""

    _fp32_names = ()

    def _apply(self, fn, recurse=True):
        names = self._fp32_names
        pinned = {
            n: getattr(self, n) for n in names if getattr(self, n, None) is not None
        }

        pinned_tensors = list(pinned.values()) + [
            p.grad
            for p in pinned.values()
            if isinstance(p, torch.nn.Parameter) and p.grad is not None
        ]

        # Infer destination from a dummy, preserve original values in FP32.
        def convert(t):
            if any(t is p for p in pinned_tensors):
                if t.is_meta:
                    return fn(t).to(dtype=torch.float32)
                dest = fn(t.new_empty(0))
                return t.to(device=dest.device, dtype=torch.float32)
            return fn(t)

        return super()._apply(convert, recurse=recurse)


def gather_rows(rows, process_group):
    size = torch.tensor([len(rows)], device=rows.device, dtype=torch.int64)
    sizes = [torch.empty_like(size) for _ in range(dist.get_world_size(process_group))]
    dist.all_gather(sizes, size, group=process_group)
    lengths = [int(v) for v in sizes]
    longest = max(lengths)
    if not longest:
        return rows[:0]
    padded = torch.cat((rows, rows.new_zeros((longest - len(rows), rows.shape[1]))))
    gathered = [torch.empty_like(padded) for _ in sizes]
    dist.all_gather(gathered, padded, group=process_group)
    return torch.cat([part[:length] for part, length in zip(gathered, lengths)])
