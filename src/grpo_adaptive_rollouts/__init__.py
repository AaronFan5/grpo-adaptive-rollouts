from .allocators import Allocator, UniformAllocator, VigorAllocator
from .trainer import AllocGRPOTrainer

ALLOCATORS = {"uniform": UniformAllocator, "vigor": VigorAllocator}


def make_allocator(name: str, **kwargs) -> Allocator:
    """`make_allocator("vigor")` or `make_allocator("uniform", n=8)`."""
    try:
        return ALLOCATORS[name](**kwargs)
    except KeyError:
        raise ValueError(f"Unknown allocator {name!r}. Choose from {sorted(ALLOCATORS)}.") from None


__all__ = ["AllocGRPOTrainer", "Allocator", "UniformAllocator", "VigorAllocator", "make_allocator"]
