#!/bin/bash
# Voice Search 執行腳本 - 自動載入 HF_TOKEN

# 取得腳本所在目錄
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 啟動虛擬環境
source "$SCRIPT_DIR/venv/bin/activate"

# 設定 HF_TOKEN (請設定你自己的 token)
export HF_TOKEN="your_huggingface_token_here"

# 執行 main.py 並傳遞所有參數
cd "$SCRIPT_DIR"
python3 main.py "$@"
