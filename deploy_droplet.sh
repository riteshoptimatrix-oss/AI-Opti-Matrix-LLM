#!/usr/bin/env bash
set -euo pipefail

# One-shot DigitalOcean Droplet setup for Opti Matrix LLM
# Ports: llama-server=1510, RAG backend=2004, Nginx ChatUI=15100

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(dirname "$PROJECT_DIR")"
MODEL_FILE="$PROJECT_DIR/Qwen_Qwen3-1.7B-Q4_K_M.gguf"
MODEL_URL="https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF/resolve/main/Qwen_Qwen3-1.7B-Q4_K_M.gguf"

echo "=== 1. Installing system packages & firewall ==="
apt update && apt upgrade -y
apt install -y git curl python3 python3-pip build-essential cmake libcurl4-openssl-dev nginx ufw
pip3 install -r "$PROJECT_DIR/backend/requirements.txt" || pip3 install --break-system-packages -r "$PROJECT_DIR/backend/requirements.txt"
ufw allow OpenSSH
ufw allow 15100/tcp
ufw --force enable

echo "=== 2. Downloading Qwen3-1.7B Q4_K_M model ==="
if [[ ! -f "$MODEL_FILE" ]]; then
    curl -L -o "$MODEL_FILE" "$MODEL_URL"
fi
ls -lh "$MODEL_FILE"

echo "=== 3. Building llama-server for Linux ==="
if [[ ! -x "$PROJECT_DIR/llama-server" ]]; then
    if [[ ! -d "$PARENT_DIR/llama.cpp" ]]; then
        git clone https://github.com/ggml-org/llama.cpp.git "$PARENT_DIR/llama.cpp"
    fi
    cd "$PARENT_DIR/llama.cpp"
    cmake -B build -DLLAMA_CURL=OFF
    cmake --build build --target llama-server -j"$(nproc)"
    cp "$PARENT_DIR/llama.cpp/build/bin/llama-server" "$PROJECT_DIR/llama-server"
    chmod +x "$PROJECT_DIR/llama-server"
    cp -n "$PARENT_DIR/llama.cpp/build/bin/"*.so* /usr/local/lib/ 2>/dev/null || true
    ldconfig
    cd "$PROJECT_DIR"
fi

echo "=== 4. Setting permissions for Nginx ==="
chmod o+x /root "$PARENT_DIR" "$PROJECT_DIR" 2>/dev/null || true
chmod -R a+rX "$PROJECT_DIR/ChatUI"

echo "=== 5. Creating systemd services (Option 1 speed tuning) ==="
cat <<EOF > /etc/systemd/system/optimatrix-llm.service
[Unit]
Description=Opti Matrix llama.cpp Server (Qwen3-1.7B)
After=network.target

[Service]
Type=simple
WorkingDirectory=$PROJECT_DIR
ExecStart=$PROJECT_DIR/llama-server -m $MODEL_FILE -c 1536 -np 1 -t $(nproc) --port 1510
Nice=10
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

cat <<EOF > /etc/systemd/system/optimatrix-rag.service
[Unit]
Description=Opti Matrix Python RAG Backend
After=network.target optimatrix-llm.service
Requires=optimatrix-llm.service

[Service]
Type=simple
WorkingDirectory=$PROJECT_DIR
Environment="LLAMA_CHAT_URL=http://127.0.0.1:1510/v1/chat/completions"
Environment="RAG_PORT=2004"
Environment="TOP_K=2"
Environment="MAX_CONTEXT_CHARS=1200"
Environment="MAX_TOKENS_CAP=250"
Environment="ENABLE_FAQ_FAST_PATH=false"
Environment="ENABLE_PROJECT_FAST_PATH=false"
Environment="ENABLE_MEMORY_FAST_PATH=false"
Environment="ENABLE_DENSE_EMBEDDINGS=true"
Environment="EMBEDDING_MODEL=all-MiniLM-L6-v2"
Environment="LLM_MAX_CONCURRENCY=1"
Environment="RATE_LIMIT_PER_MIN=30"
ExecStart=/usr/bin/python3 $PROJECT_DIR/backend/server.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now optimatrix-llm
systemctl enable --now optimatrix-rag

echo "=== 6. Configuring Nginx on port 15100 ==="
cat <<EOF > /etc/nginx/sites-available/optimatrix-ai
server {
    listen 15100;
    server_name _;

    root $PROJECT_DIR/ChatUI;
    index index.html;

    location / {
        try_files \$uri \$uri/ /index.html;
    }

    location /v1/ {
        proxy_pass http://127.0.0.1:2004;
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;

        # Required for real-time SSE streaming
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding on;
        proxy_read_timeout 300s;
    }

    location /health {
        proxy_pass http://127.0.0.1:2004/health;
    }
}
EOF

ln -sf /etc/nginx/sites-available/optimatrix-ai /etc/nginx/sites-enabled/optimatrix-ai
rm -f /etc/nginx/sites-enabled/default
nginx -t && systemctl reload nginx

echo "=== 7. Verifying services ==="
sleep 4
curl -s http://127.0.0.1:1510/v1/models | head -c 300
echo ""
curl -s http://127.0.0.1:2004/health
echo ""
echo "=== DONE! Open http://YOUR_DROPLET_IP:15100/ ==="
