# Voice Search Pipeline

快速從大量音訊/視訊檔案中找出特定說話者的語音片段。

## 快速開始

### 1. 環境設定

```bash
# 安裝依賴
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 設定 HuggingFace Token

1. 前往 [HuggingFace Settings](https://huggingface.co/settings/tokens)
2. 建立 token (需要 "Read access to contents of all public gated repos" 權限)
3. 接受以下模型的使用條款:
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - [pyannote/embedding](https://huggingface.co/pyannote/embedding)

```bash
# 設定環境變數
export HF_TOKEN="your_token_here"
```

### 3. 準備檔案

```
VoiceSearch/
├── Reference/          # 放置參考音訊 (包含目標說話者)
└── Input/             # 放置要搜尋的音訊/視訊檔案
```

### 4. 執行搜尋

```bash
# 基本用法: 先提取主要說話者，再進行搜尋
python3 main.py \
  --reference Reference/sample.mp3 \
  --target Input/ \
  --auto-extract-speaker \
  --threshold 0.53 \
  --output output/results

# 進階用法: 使用已提取的說話者音訊
python3 main.py \
  --reference output/dominant_speaker.mp3 \
  --target Input/ \
  --threshold 0.53 \
  --output output/results
```

### 5. 查看結果

```
output/results/
├── matched_segments/          # 匹配的音訊片段
│   ├── file1_segment_1_10.0s-15.0s.wav
│   └── file2_segment_2_30.0s-35.0s.wav
└── reports/                   # JSON 報告
    └── voice_search_report_YYYYMMDD_HHMMSS.json
```

## 參數說明

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--reference` | 參考音訊檔案路徑 | (必填) |
| `--target` | 目標音訊檔案或資料夾 | (必填) |
| `--threshold` | 相似度閾值 (0.0-1.0) | 0.5 |
| `--output` | 輸出資料夾路徑 | `./output` |
| `--auto-extract-speaker` | 自動提取參考音訊中的主要說話者 | False |
| `--window-size` | 比對視窗大小 (秒) | 3.0 |
| `--hop-size` | 視窗移動步長 (秒) | 0.5 |
| `--verbose` | 顯示詳細日誌 | False |

## Threshold 選擇建議

- **0.5**: 找出所有可能匹配 (會包含較多雜訊)
- **0.53**: 平衡品質與數量 (建議值)
- **0.55+**: 只保留高品質匹配 (數量較少)

## 常見問題

### Q: 為什麼找不到匹配?
A:
1. 確認 threshold 不要設太高 (建議從 0.5 開始)
2. 確認參考音訊包含清晰的目標說話者聲音
3. 使用 `--auto-extract-speaker` 提取主要說話者

### Q: 匹配結果有雜訊或不是目標聲音?
A: 提高 threshold 至 0.53-0.55

### Q: HuggingFace 403 Forbidden 錯誤?
A: 確認已接受所有模型的使用條款

## 技術細節

詳見 [TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md)

## 專案結構

```
VoiceSearch/
├── main.py                          # 主程式入口
├── voice_embedder.py                # 聲音嵌入提取
├── voice_matcher.py                 # 聲音比對引擎
├── dominant_speaker_extractor.py    # 主要說話者提取
├── segment_extractor.py             # 音訊片段提取
├── audio_extractor.py               # 音訊格式轉換
└── requirements.txt                 # Python 依賴套件
```

## 系統需求

- Python 3.8+
- 建議使用 GPU (CUDA) 加速
- 8GB+ RAM
- 足夠的硬碟空間存放輸出檔案
