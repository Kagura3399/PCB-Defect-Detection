# 研究程式索引

各研究腳本原有編號及所在層級皆保留，以便與報告中的研究流程及生成檔案對照。早期基準實驗與最後的探索性固定模型研究分開列示；執行後者不必逐一重跑全部早期腳本。

## 資料集與基準實驗

| 程式 | 功能 |
| --- | --- |
| `01_train.py` | 初版 YOLO26s 基準模型訓練。 |
| `02_predict.py` | 初版模型推論示範。 |
| `03_preprocess.py` | 影像前處理預覽。 |
| `04_prepare_experiment.py` | 建立初版四組前處理實驗資料。 |
| `04_evaluate.py` | 初版模型效能評估。 |
| `05_dataset_analysis.py` | 資料數量、類別分布及標註統計。 |
| `06_plot_experiment.py` | 初版實驗結果繪圖。 |
| `07_error_analysis.py` | 初版錯誤及漏檢分析。 |
| `07b_dataset_overlap_check.py` | 跨資料切分的來源、檔案和影像相似性檢查。 |
| `07d_rebuild_dataset.py` | 疑似相關影像分群、資料切分重新配置及格式轉換。 |
| `07e_verify_dataset.py` | 重新配置資料的相似性和標註驗證。 |
| `07e2_refine_dataset.py` | 根據前次檢核結果調整資料配置。 |
| `07e3_verify_dataset.py` | 修訂資料集的跨切分檢核與標註驗證。 |
| `07e4_manual_review.py` | 產生人工複查所需的候選及檢視素材。 |
| `07e5_finalize_dataset.py` | 根據資料檢核與複查安排最終切分。 |
| `07e6_verify_final.py` | 對最後 `dataset_final` 重新進行資料集驗證。 |

## 最後模型與主要研究分析

| 程式 | 功能 |
| --- | --- |
| `08_retrain_final.py` | 固定最後資料切分、驗證輸入條件並重新訓練 YOLO26s。 |
| `09_evaluate_final.py` | 同權重及測試標註下的四種前處理整體評估。 |
| `10_compare_models.py` | 初版與最終模型效能對照。 |
| `10b_error_analysis_final.py` | 最終模型固定閾值瑕疵配對及錯誤分析。 |
| `11_external_test.py` | 外部影像研究用評估腳本；不代表已完成獨立外部驗證。 |
| `15_texture_analysis.py` | 全圖與 ROI 的 GLCM、Sobel、Laplacian 等影像特徵。 |
| `16_detection_analysis.py` | 個別瑕疵配對、尺度分組、辨識轉移及特徵整合。 |
| `17_statistical_analysis.py` | 配對統計、影像群聚 Bootstrap、置換檢定及效果量。 |
| `18_case_analysis.py` | 依研究規則抽取代表性辨識轉移案例。 |
| `19_threshold_analysis.py` | 信心閾值掃描、F1-score 與召回率變化。 |
| `20_background_texture.py` | 瑕疵與未標註背景的區域採樣、特徵及距離。 |
| `20b_background_validation.py` | 灰階讀取一致性、背景採樣及特徵計算驗證。 |
| `20c_background_sampling_audit.py` | 分層抽樣及背景區域人工稽核分析。 |
| `21_feature_map_analysis.py` | YOLO26s 六個模型層的 ROI 深度特徵擷取與距離。 |
| `22_multivariate_analysis.py` | GEE 多變量模型、敏感度分析及影像分組交叉驗證。 |
| `23_export_research_package.py` | 整理本機研究輸出及分卷壓縮。 |
| `plot_training.py` | 訓練曲線整理。 |
| `fix_fig03.py` | 修正估計處理時間等既有報告圖表。 |

## 智慧檢測系統

| 程式 | 功能 |
| --- | --- |
| `12_quality_inspection.py` | 單次或批次瑕疵候選檢測、報表輸出。 |
| `13_ai_report.py` | 早期 AI 文字報告功能，需自行設定金鑰；部分選項可選擇傳送影像，使用前須確認資料權限。 |
| `14_app.py` | 早期 Streamlit 檢測介面，保留作為開發歷史。 |
| `14_app_v2.py` | 目前主要應用程式：檢測、人工複檢、比較、AI 助理、歷史資訊。 |
| `pcb_v2_core.py` | V2 本機推論輔助、候選判定、SQLite 資料及 PDF 匯出核心。 |
| `test_api_setup.py` | 檢查本機環境變數是否設定，不回傳 API Key 內容。 |

## 研究佐證

`evidence/` 提供原實驗中的結構化統計結果，`figures/` 提供報告圖表。為了適合公開展示，僅保留研究相關資訊，未納入本機應用程式的資料庫、私人檢測歷史、對話紀錄、虛擬環境及完整訓練資料。
