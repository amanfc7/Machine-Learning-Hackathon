"""Central device configuration for the microscopy project."""

import torch


def get_device():
    """Return CUDA GPU when available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()


def print_device_info():
    print("=" * 50)
    print("COMPUTING DEVICE")
    print("=" * 50)
    print("Selected device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2
            ),
            "GB"
        )
    else:
        print("CUDA GPU unavailable. Using CPU.")

    print("=" * 50)


def to_device(data):
    """Move a PyTorch tensor or model to the selected device."""
    return data.to(DEVICE)


if __name__ == "__main__":
    print_device_info()
