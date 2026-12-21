import torch
checkpoint = torch.load(
    r"graph\graph_TRANSFORMER_DECODER_seq2seqCROSS_model.pt",
    map_location="cpu",
    weights_only=True
)

total_params = sum(
    tensor.numel()
    for tensor in checkpoint["state_dict"].values()
)

print(f"Total parameters: {total_params:,}")
print(f"Parameters in Millions: {total_params / 1e6:.2f} M")