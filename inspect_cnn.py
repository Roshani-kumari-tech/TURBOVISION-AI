
import torch

checkpoint = torch.load(
    "models/best_cnn.pth",
    map_location="cpu",
    weights_only=False
)

print("CHECKPOINT KEYS:", list(checkpoint.keys()))

state = checkpoint.get("model_state_dict", checkpoint)

print("\nCNN LAYERS:")
for key, value in state.items():
    if hasattr(value, "shape"):
        print(key, tuple(value.shape))
