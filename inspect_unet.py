
import torch

path = "models/best_unet.pth"

checkpoint = torch.load(
    path,
    map_location="cpu",
    weights_only=False
)

state = checkpoint.get("model_state_dict", checkpoint)

print("\n========== UNET CHECKPOINT ==========")
print("Checkpoint type:", type(checkpoint))

if isinstance(checkpoint, dict):
    print("Checkpoint keys:", list(checkpoint.keys()))

print("\n========== MODEL LAYERS ==========")

for key, value in state.items():
    if isinstance(value, torch.Tensor):
        print(key, tuple(value.shape))

print("\n========== INSPECTION COMPLETE ==========")
