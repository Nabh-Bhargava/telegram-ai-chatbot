import psutil

GB = 1024**3
MIN_CTX = 2048
FALLBACK_CTX = 4096


def get_total_ram() -> int:
    return psutil.virtual_memory().total


def kv_bytes_per_token(model_size: int) -> float:
    """Rough memory used per context token. It scales with model size.

    This overestimates for small models, which is the safe direction.
    """
    return max(model_size / 18_000, 16_384)


def choose_num_ctx(total_ram: int, model_size: int, override: int | None = None) -> int:
    if override:
        return override
    ceiling = 4096 if total_ram < 12 * GB else 8192
    free_for_context = total_ram * 0.5 - model_size
    if free_for_context <= 0:
        return MIN_CTX  # model barely fits, so use the smallest window
    tokens = int(free_for_context * 0.5 / kv_bytes_per_token(model_size))
    tokens = tokens // 512 * 512
    return max(MIN_CTX, min(tokens, ceiling))