# 實驗重現與系統操作說明

## 1. 原研究環境

原研究在 Windows、Python 3.12.10 及 NVIDIA GeForce RTX 4050 Laptop GPU 環境執行。以下為原環境中查得的主要套件版本，重現實驗應優先採用相同版本與相容的 GPU 驅動。

| 套件 | 原環境版本 |
| --- | --- |
| Ultralytics | 8.4.215 |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| OpenCV Python | 5.1.0.95 |
| NumPy | 2.5.4 |
| pandas | 3.1.1 |
| matplotlib | 3.11.2 |
| SciPy | 1.18.1 |
| scikit-image | 0.26.0 |
| scikit-learn | 1.9.1 |
| statsmodels | 0.15.0 |
| Streamlit | 1.67.0 |
| Pillow | 13.0.0 |
| OpenAI Python SDK | 3.57.0 |
| python-dotenv | 1.2.4 |
| PyYAML | 6.0.3 |
| ReportLab | 5.1.0 |

以 `requirements.txt` 安裝研究和系統依賴。PyTorch 的 CUDA 版本依個人硬體與驅動選擇，不能假設一般 pip 安裝一定具備 CUDA。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

這份公開整理版保留原程式與主要結果，兩份原本固定使用本機 D 槽的腳本已改為以腳本所在資料夾為根目錄。其餘研究參數與計算方式未改動。部分繪圖腳本優先使用 Windows 標楷體，其他作業系統可能需要適當的中文字型。

## 2. 資料集

原始來源：[Roboflow PCB Defect, PCB_Baseline_V1](https://universe.roboflow.com/learn-t7kq5/pcb-defect-vagef-bav4z/dataset/1)。原研究依疑似共同來源或相似性的群組重新配置 train/valid/test，不應隨意改成隨機切分後比較報告中的數字。

預期的最終資料結構：

```text
dataset_final/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

將 `config/data.example.yaml` 複製至 `dataset_final/data.yaml`，並把 `path` 改為實際的絕對路徑。七個類別之名稱、拼寫及順序須完全保留。

原研究的切分對照與索引位於：

- `evidence/Dataset_Final/image_index_final.csv`
- `evidence/Dataset_Final/final_image_manifest.csv`
- `evidence/Dataset_Final/split_distribution_final.csv`
- `evidence/Dataset_Verification_Final/overlap_summary_v3.csv`

上述索引提供重建參考，不等同於完整建置好的影像及標註。請依原始資料、`07b` 至 `07e6` 系列腳本和資料檢核規則重新配置，保留真實人工複核紀錄。原研究仍有 880 組中風險候選，不能為了通過檢核自行修改或忽略這些紀錄。

## 3. 訓練與模型權重

專案不附完整資料與模型權重。訓練前應合法取得原始 YOLO26s 預訓練權重 `yolo26s.pt` 並放在專案根目錄，完成資料重新配置及驗證後，使用：

```powershell
python 07e6_verify_final.py
python 08_retrain_final.py --exploratory
```

訓練程式會核對資料索引、影像和標註數量、資料切分群組及相似性檢核摘要，並要求 CUDA GPU。`07e6_verify_final.py` 需存在原資料建置流程產生的索引 `results/Dataset_Final/image_index_final.csv`。若已有與公開佐證完全一致的資料集，可將已核實的索引檔放至該路徑，再重新執行資料驗證。

有原始基準訓練設定時應放置 `results/PCB_YOLO26s_Baseline/args.yaml`，以保留相同訓練選項；公開的 `config/baseline_training_options.yaml` 僅包含可分享的設定項目。訓練時程式會建立 `results/PCB_YOLO26s_Final_Exploratory/weights/best.pt`。勿在含原始結果的路徑上重新執行覆寫實驗。

報告當時的 `best.pt` 參考資訊：

```text
大小：100316856 bytes
SHA-256：dfa1c2dbe8c2ccc81fc441d91b5ec68a20bd7206959df598a9a8eb57ac816524
```

此雜湊只供版本識別，不是權重檔案。若取得該檔，須放在原預期路徑並先確認來源及使用權限。原始權重不應直接由瀏覽器上傳至公開儲存庫，因其體積與授權需要獨立處理。

## 4. 最終實驗流程

模型與資料集已準備後，四組固定權重實驗的主要流程如下。`09_evaluate_final.py` 使用同一測試集建立 `experiments_final/` 並產生整體評估結果，因此不需先執行初版的 `04_prepare_experiment.py`。

```powershell
python 09_evaluate_final.py
python 10b_error_analysis_final.py
python 15_texture_analysis.py
python 16_detection_analysis.py
python 17_statistical_analysis.py
python 18_case_analysis.py
python 19_threshold_analysis.py
python 20_background_texture.py
python 21_feature_map_analysis.py
python 22_multivariate_analysis.py
```

背景驗證與人工稽核另由 `20b_background_validation.py`、`20c_background_sampling_audit.py` 執行；依腳本 `--help` 或程式內部說明選擇階段，完成需要的人工核對資料後再進行分析。外部測試 `11_external_test.py` 需另備獨立影像及可靠標註，不屬於已完成的正式外部驗證結果。

實驗腳本會在專案根目錄下建立 `results/` 及各階段輸出；`evidence/` 則是公開版保存的研究表格，不會被上述程式直接覆寫。可先以公開表格對照報告數字，再於獨立資料夾重新執行實驗，避免將公開靜態佐證和新產生結果混為一談。

## 5. 啟動檢測系統

依上節配置模型權重後，使用 Streamlit 啟動 V2：

```powershell
python -m streamlit run 14_app_v2.py --server.address 127.0.0.1 --server.port 8501
```

在本機瀏覽器開啟 `http://127.0.0.1:8501` 即可使用上傳、瑕疵檢測、人工複檢及歷史紀錄功能。可選擇自行提供合法影像；原研究的示範影像預期位於 `dataset_final/test/images/`。

若要啟用 AI 文字分析，將 `.env.example` 複製為本機 `.env`，填入自己的 `OPENAI_API_KEY`。不要把 `.env` 或金鑰放上 GitHub。V2 的 AI 助理只使用檢測結構化資訊，應用的候選結果與人工確認狀態分開保存。

## 6. 本公開版本的範圍

完整研究程式、主要成果圖與統計表已有納入，原始訓練影像、權重、私人資料庫、API 金鑰、虛擬環境及完整本機結果未隨附。因此這份專案可直接閱讀研究及程式，實際重跑或啟動推論需先補齊指定資料及權重。
