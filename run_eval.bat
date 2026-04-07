@echo off
echo Setting environment variables...
set "HF_TOKEN=hf_YOUR_TOKEN_HIDDEN"
set "API_BASE_URL=https://router.huggingface.co/v1"
set "MODEL_NAME=meta-llama/Meta-Llama-3-8B-Instruct"

echo Running inference...
python inference.py
