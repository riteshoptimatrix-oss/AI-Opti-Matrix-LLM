# Opti Matrix LLM

Private, offline-capable AI Assistant for **Opti Matrix Solutions**, powered by `llama.cpp` (`Qwen3-1.7B`) and a local Python RAG backend over `ChatUI/company_data/`.

## Model
- **File:** `Qwen_Qwen3-1.7B-Q4_K_M.gguf`
- **Source:** `bartowski/Qwen_Qwen3-1.7B-GGUF` (Hugging Face)

## Quick Start

### Windows
Double-click `start.bat` (or run from PowerShell):
```powershell
.\start.bat
```
Or start services manually:
```powershell
.\llama-server.exe -m ".\Qwen_Qwen3-1.7B-Q4_K_M.gguf" -c 2048 -np 1 -t 4 --port 1510
python .\backend\server.py
```

### Linux
Place the Linux `llama-server` binary in this folder (or in `PATH`), then run:
```bash
chmod +x linux_run.sh
./linux_run.sh
```

Then open `ChatUI/index.html` in your browser.

## API URLs
- **RAG Backend (used by `ChatUI`):** `http://localhost:2004/v1`
- **Health Check:** `http://localhost:2004/health`
- **Raw `llama-server` OpenAI-compatible API:** `http://localhost:1510/v1`
