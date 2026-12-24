"""Fetch only the tokenizer, model and pooling files used in local inference."""
from huggingface_hub import snapshot_download

from app.config import Settings


if __name__ == '__main__':
    settings = Settings(_env_file=None)
    for model in (settings.embedding_model, settings.nli_model, settings.reranker_model):
        snapshot_download(model, allow_patterns=['*.json', '*.safetensors', 'vocab.txt', 'spm.model'],
                          ignore_patterns=['onnx/*', 'openvino/*'])
