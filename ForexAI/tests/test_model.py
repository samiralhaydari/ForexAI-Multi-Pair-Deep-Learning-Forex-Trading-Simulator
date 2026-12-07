import torch
from src.model.architecture import CNNBiGRUAttention

def test_model_forward_shape():
    config={"feature_dim":33,"num_pairs":7,"cnn_channels":8,"hidden_dim":16,"pair_embedding_dim":8,"attention_heads":4,"dropout":0.1,"num_classes":3}
    model=CNNBiGRUAttention(config).eval()
    with torch.inference_mode():
        output=model(torch.randn(2,7,128,33))
    assert tuple(output.shape)==(2,7,3)
