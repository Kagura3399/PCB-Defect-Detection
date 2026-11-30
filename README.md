# PCB 電路板缺陷辨識與智慧品質檢測系統

**PCB Defect Detection and Intelligent Quality Inspection System**

本專案以深度學習為基礎，探討影像前處理對印刷電路板（PCB）瑕疵辨識效能的影響。研究從資料集品質檢核、YOLO26s 模型訓練、四組影像前處理比較，逐步深入至瑕疵尺度、影像紋理、模型深度特徵與統計分析，最後將研究結果整合為具備人工複檢功能的智慧品質檢測原型。

本專案為逢甲大學精密系統設計學士學位學程「智慧城市與環境模擬」課程之個人期末研究專題。

- **研究方向：** 電腦視覺、深度學習、影像處理、工業瑕疵檢測、統計分析
- **主要技術：** Python、YOLO26s、OpenCV、PyTorch、Streamlit、SQLite、GEE
- **成果定位：** 固定模型的探索性研究與品質檢測系統原型

![研究架構](figures/01_research_framework.png)

## 一、研究背景與動機

隨著電路板元件與線路逐漸密集，短路、缺件、焊接異常等瑕疵可能因尺度較小、影像背景複雜或局部對比不足而難以辨識。傳統影像處理常利用濾波與對比增強改善影像品質，然而人眼認為較清楚的影像，不一定能保留深度學習模型所需的辨識特徵。

因此，本研究希望在相同模型權重、相同測試影像與相同瑕疵標註的條件下，比較不同前處理方式的辨識結果，並在效能出現差異時，進一步追蹤同一瑕疵的辨識狀態與模型內部特徵，以了解可能造成新增漏檢的因素。

## 二、研究流程與資料集

研究共分為六個主要階段：

1. 資料來源比對、標註格式轉換、相似性檢查與資料重新配置。
2. 訓練 YOLO26s 基準模型，選定最佳驗證權重。
3. 比較四組影像前處理的整體與各類別偵測效能。
4. 逐一配對瑕疵，分析新增漏檢、找回瑕疵與尺度差異。
5. 結合傳統影像特徵、深度特徵、閾值分析及 GEE 多變量統計。
6. 建立智慧品質檢測原型，提供候選瑕疵標記與人工複檢流程。

使用 Roboflow 的 PCB 瑕疵資料集，經來源及影像相似性檢查後進行保守式分群與重新配置，保留 4,400 張影像及 15,576 筆瑕疵標註。

| 資料集 | 影像數 | 瑕疵標註數 |
| --- | ---: | ---: |
| 訓練集 | 3,518 | 12,421 |
| 驗證集 | 442 | 1,586 |
| 測試集 | 440 | 1,569 |
| 合計 | **4,400** | **15,576** |

原始資料集包含七種瑕疵類別：短路、損壞、缺件、漏焊、多餘元件（依原資料集定義）、Slug 及溢料。類別名稱於訓練時保留原資料集的拼寫及順序，以維持權重與標註相容性。

![七類瑕疵範例](figures/03_defect_examples.png)

> 資料來源：[Roboflow PCB Defect — PCB_Baseline_V1](https://universe.roboflow.com/learn-t7kq5/pcb-defect-vagef-bav4z/dataset/1)，CC BY 4.0（依原資料頁及報告記載）。本專案保留資料索引和分配統計，但不重新發布完整影像資料集。最後檢查未發現同名來源、相同檔案、相同像素或高風險跨切分配對，仍有 880 組中度相似候選待確認，因此不宣稱資料切分完全獨立。

詳細資料：[分配統計](evidence/Dataset_Final/split_distribution_final.csv)、[類別分布](evidence/Dataset_Final/class_distribution_final.csv)、[相似性檢核摘要](evidence/Dataset_Verification_Final/overlap_summary_v3.csv)。

## 三、模型訓練與影像前處理實驗

本研究採用 YOLO26s 進行瑕疵定位與分類，模型輸入尺寸為 640 × 640 pixels，最大訓練輪數設定為 100，實際訓練 88 輪，Batch Size 為 8，Early Stopping Patience 為 20，訓練使用 NVIDIA GeForce RTX 4050 Laptop GPU。

![模型訓練曲線](figures/04_training_curves.png)

模型選定後固定權重，以相同的 440 張測試影像與 1,569 個標註瑕疵進行四組比較：

| 組別 | 前處理方法 | 實驗參數 |
| --- | --- | --- |
| A | Original | 原始影像 |
| B | Gaussian Blur | 5 × 5 濾波核心，Sigma 自動設定 |
| C | CLAHE | LAB 亮度通道、Clip Limit 2.0、Grid 8 × 8 |
| D | Gaussian + CLAHE | 先高斯模糊，再進行 CLAHE |

![四組實驗流程](figures/02_experiment_flow.png)

![同一影像四組前處理](figures/05_preprocessing_examples.jpg)

## 四、實驗結果與分析

### 4.1 整體辨識效能

| 組別 | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| Original | **77.68%** | 78.01% | **77.07%** | **45.50%** |
| Gaussian | 77.42% | 76.72% | 73.67% | 42.85% |
| CLAHE | 71.68% | 73.90% | 71.46% | 42.97% |
| Combined | 69.63% | **80.22%** | 72.48% | 41.99% |

![四組整體辨識效能](figures/06_overall_metrics.png)

原始影像在 mAP@50 與 mAP@50-95 均為四組最高。組合處理雖提高整體評估中的召回率，卻伴隨精確率下降，顯示影像前處理並未帶來一致的辨識提升。

上述數字為 Ultralytics 整體驗證程序的評估指標，與下節固定信心閾值的逐瑕疵配對指標不同，不宜直接混用。

原始結果：[整體效能 CSV](evidence/Evaluation_Final/overall_results.csv)、[各類別 AP@50](evidence/Evaluation_Final/class_AP50_comparison.csv)。

### 4.2 漏檢與辨識轉移

使用固定信心閾值 0.25、IoU 0.50 及類別一致的一對一配對，追蹤同一瑕疵在四組條件下的辨識結果。

| 前處理方法 | 維持正確 | 新增漏檢 | 找回瑕疵 | 維持漏檢 |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 1,413 | 36 | 23 | 97 |
| CLAHE | 1,391 | 58 | 23 | 97 |
| Combined | 1,382 | 67 | 38 | 82 |

三種前處理皆找回部分原先漏檢的目標，但新增漏檢數均較多。小型瑕疵在 CLAHE 與組合處理後的召回率下降較明顯，然而仍存在大型瑕疵漏檢案例，因此不能只依尺寸解釋效能變化。

![瑕疵由成功轉漏檢與漏檢轉成功的案例](figures/09_detection_transitions.png)

原始結果：[配對轉移表](evidence/research_analysis/02_Detection/transition_summary.csv)、[尺度召回率](evidence/research_analysis/02_Detection/size_recall_summary.csv)。

### 4.3 影像紋理、背景與深度特徵

為進一步探討效能變化，本研究從 GLCM 紋理、Sobel 與 Laplacian 邊緣、瑕疵 ROI 與背景區分度，以及不同信心閾值下的辨識表現進行分析。高斯模糊造成局部對比及邊緣變化降低；CLAHE 雖提升對比，部分原先可辨識的瑕疵卻失去辨識。

進一步擷取 YOLO26s 六個特徵層的 ROI 表徵，比較原始影像與其他組別的正規化 L2 特徵距離，結果顯示 Layer 19 在三種前處理中，失去辨識者的平均特徵距離皆高於維持辨識者，因而被選為後續探索性統計模型的特徵指標。

![模型特徵距離分析](figures/12_deep_feature_distance.png)

### 4.4 GEE 多變量統計分析

以原始組已成功辨識的 1,449 個瑕疵為對象，針對另外三組前處理建立 4,347 筆觀測，使用影像群聚的廣義估計方程式（GEE），逐步加入瑕疵類別、尺寸、原始信心及深度特徵距離。

| 主要變數（每增加一個標準差） | 勝算比 OR | 95% 信賴區間 |
| --- | ---: | --- |
| Layer 19 特徵距離 | **3.10** | 2.49–3.86 |
| 原始信心分數 | **0.47** | 0.40–0.55 |

![GEE 多變量分析結果](figures/13_gee_odds_ratios.png)

結果支持模型內部特徵變化較大、原始信心較低的瑕疵，較可能在影像前處理後失去辨識。加入 Layer 19 特徵的 Model 4 在影像分組五折交叉驗證中達 ROC-AUC 0.9384、Average Precision 0.4551，Brier Score 0.0269。

這些數字反映統計關聯及本資料中的預測表現，而非證明因果關係。由於特徵層由同一批資料探索選出，仍需獨立資料進一步驗證。

原始結果：[GEE 係數與信賴區間](evidence/research_analysis/08_Multivariate/model_coefficients.csv)、[交叉驗證摘要](evidence/research_analysis/08_Multivariate/cv_summary.csv)。

## 五、智慧品質檢測系統

根據實驗結果，系統以原始影像作為固定模型的主要辨識輸入，並將前處理保留為供使用者主動比較的功能，以降低額外運算與辨識不確定性。

![智慧品質檢測系統架構](figures/14_system_architecture.png)

系統以 Streamlit 實現主要操作介面，利用 YOLO26s 推論、OpenCV 影像處理及 SQLite 本機儲存，提供下列功能：

- **檢測工作台：** 上傳影像、候選瑕疵定位、類別與信心分數呈現。
- **人工複檢：** 逐一檢視候選框，記錄待確認、確認異常或誤報。
- **前處理比較：** 顯示四組影像，並可主動執行四組模型推論。
- **AI 品質分析助理：** 依結構化檢測資訊提供文字解讀及複檢方向（需自行設定 API Key）。
- **歷史紀錄與匯出：** 保存本機檢測、人工複檢紀錄，匯出標記影像、JSON 及 PDF 報告。

![系統實際示範影像與結果](figures/15_system_demo.png)

實際示範中，模型標記 6 個損壞候選框，其中 4 個原始信心分數達 0.80，其餘仍保留供人工確認。系統並不將模型輸出直接視為產品合格或不合格的最終判定。

## 六、程式架構

原始研究腳本依編號保留在專案根目錄，以維持既有相對路徑及跨腳本依賴。下列為主要入口：

| 功能 | 程式 |
| --- | --- |
| 資料集檢核、分群及重建 | [`07b_dataset_overlap_check.py`](07b_dataset_overlap_check.py)、[`07d_rebuild_dataset.py`](07d_rebuild_dataset.py) |
| 最終資料分配與驗證 | [`07e5_finalize_dataset.py`](07e5_finalize_dataset.py)、[`07e6_verify_final.py`](07e6_verify_final.py) |
| YOLO26s 訓練 | [`08_retrain_final.py`](08_retrain_final.py) |
| 四組前處理與整體評估 | [`09_evaluate_final.py`](09_evaluate_final.py) |
| 最終瑕疵配對分析 | [`10b_error_analysis_final.py`](10b_error_analysis_final.py)、[`16_detection_analysis.py`](16_detection_analysis.py) |
| 紋理、統計及案例分析 | [`15_texture_analysis.py`](15_texture_analysis.py)、[`17_statistical_analysis.py`](17_statistical_analysis.py)、[`18_case_analysis.py`](18_case_analysis.py) |
| 閾值與背景研究 | [`19_threshold_analysis.py`](19_threshold_analysis.py)、[`20_background_texture.py`](20_background_texture.py)、[`20b_background_validation.py`](20b_background_validation.py)、[`20c_background_sampling_audit.py`](20c_background_sampling_audit.py) |
| 模型深度特徵及 GEE | [`21_feature_map_analysis.py`](21_feature_map_analysis.py)、[`22_multivariate_analysis.py`](22_multivariate_analysis.py) |
| 智慧品質檢測系統 | [`14_app_v2.py`](14_app_v2.py)、[`pcb_v2_core.py`](pcb_v2_core.py) |

- [`docs/SCRIPT_INDEX.md`](docs/SCRIPT_INDEX.md)：完整腳本清單與用途。
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)：資料集配置、訓練、評估及系統啟動方式。
- [`evidence/`](evidence/)：研究原始統計表（路徑欄位已移除）。
- [`figures/`](figures/)：正式報告中的研究與系統成果圖。

## 七、安裝及使用

建議使用 Python 3.12、獨立虛擬環境。模型訓練需要可用的 NVIDIA GPU 與相容 CUDA 版 PyTorch；系統推論則依硬體及安裝環境而定。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

系統 V2 使用以下路徑中的已訓練權重：

```text
results/PCB_YOLO26s_Final_Exploratory/weights/best.pt
```

本公開版本未附模型權重與完整資料集，須自行依重現說明準備合法取得的資料及相應權重。準備完成後可啟動本機系統：

```powershell
python -m streamlit run 14_app_v2.py --server.address 127.0.0.1 --server.port 8501
```

AI 文字分析功能為選用項目，使用者可複製 `.env.example` 成為本機 `.env` 並填入自己的金鑰；基本模型推論與人工複檢不需要此金鑰。V2 的 AI 問答設計使用結構化檢測資訊，原始影像與本機資料庫不公開上傳。

完整操作與限制參見：[實驗重現說明](docs/REPRODUCIBILITY.md)。

## 八、研究限制與未來方向

本研究所使用的資料仍有待確認的影像相似候選，部分瑕疵類別數量也明顯較少，因此目前結果應視為探索性證據。模型尚未完成獨立外部資料、實際製程條件與工業驗收規範的完整驗證，智慧品質檢測系統定位為研究原型，並非可直接取代產線 AOI 的正式產品。

後續將以不同 PCB 板型與製程條件的獨立標註影像進行驗證，並預先設定分析方法、檢核資料切分、評估不同閾值的漏檢與誤報代價，以及量測包含影像取得與資料寫入的端到端耗時。

## 九、資料來源與參考文獻

- Roboflow Universe. [PCB Defect, PCB_Baseline_V1, Version 1](https://universe.roboflow.com/learn-t7kq5/pcb-defect-vagef-bav4z/dataset/1). 資料集授權依來源頁記載（CC BY 4.0）。
- Ultralytics. [YOLO 官方文件](https://docs.ultralytics.com/)。
- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). [Textural Features for Image Classification](https://doi.org/10.1109/TSMC.1973.4309314).
- Liang, K. Y., & Zeger, S. L. (1986). [Longitudinal Data Analysis Using Generalized Linear Models](https://doi.org/10.1093/biomet/73.1.13).
- Zuiderveld, K. (1994). [Contrast Limited Adaptive Histogram Equalization](https://doi.org/10.1016/B978-0-12-336156-1.50061-6).

圖片與數據來自本專題正式研究報告及研究程式結果。模型、資料集及第三方套件各自遵循其原始授權；本專案不包含原始完整資料集、私人設定或模型權重。
