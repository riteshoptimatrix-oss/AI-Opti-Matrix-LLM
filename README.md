# Local LLM Setup (llama.cpp)

## Model
- **File:** `Qwen_Qwen3-1.7B-Q4_K_M.gguf`
- **Source:** `bartowski/Qwen_Qwen3-1.7B-GGUF` (Hugging Face)

## Start Command
Run from this folder in PowerShell:
```powershell
.\llama-server.exe -m ".\Qwen_Qwen3-1.7B-Q4_K_M.gguf" -c 2048 --port 8080
```

## API URL
- **OpenAI-compatible base URL:** `http://localhost:8080/v1`
- **Models endpoint:** `http://localhost:8080/v1/models`
- **Chat completions endpoint:** `http://localhost:8080/v1/chat/completions`
