# -*- coding: utf-8 -*-
"""14 | PCB 電路板缺陷辨識與智慧品質檢測系統 — Streamlit UI.

Place next to 12_quality_inspection.py, 13_ai_report.py and .env:
    python -m pip install streamlit
    python -m streamlit run 14_app.py

All inference runs locally with the frozen Final YOLO26s weights. GPT API is
called ONLY after the user explicitly clicks the report-generation button.
This is a decision-support DEMO, not certified product inspection.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'results' / 'PCB_YOLO26s_Final_Exploratory' / 'weights' / 'best.pt'
DEMO_IMAGES = ROOT / 'dataset_final' / 'test' / 'images'
OUTPUT_ROOT = ROOT / 'results' / 'Streamlit_Inspection'
LOW_CONF = 0.25
HIGH_CONF = 0.80
NMS_IOU = 0.70
IMGSZ = 640
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 20_000_000
MAX_DETECTIONS_FOR_API = 50
CLASS_NAMES = ['Short_circuit', 'damged', 'lack_of_part', 'miss_welding',
               'redundant', 'slug', 'spillover']
RARE_CLASSES = {'redundant', 'slug', 'spillover'}
CLASS_ZH = {
    'Short_circuit': '短路',
    'damged': '損壞',  # Follow original dataset label verbatim.
    'lack_of_part': '缺件',
    'miss_welding': '漏焊',
    'redundant': '多餘元件／異物（依原始標註定義複核）',
    'slug': 'slug（依資料集標註定義複核）',
    'spillover': '溢出',
}
STATUS_ZH = {
    'Suspected_NG': '高信心疑似 NG（待人工確認）',
    'Manual_Review_Rare_Class': '少樣本類別，需人工複檢',
    'Manual_Review_Low_Confidence': '候選信心度不足，需人工複檢',
    'No_Defect_Detected_Review': '未偵測到瑕疵，仍需人工確認',
}

st.set_page_config(page_title='PCB 智慧品質檢測系統', page_icon='🔬', layout='wide')


def safe_stem(filename: str) -> str:
    value = re.sub(r'[^a-zA-Z0-9_-]+', '_', Path(filename).stem)
    return (value.strip('_') or 'pcb')[:65]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_bgr(data: bytes) -> np.ndarray:
    if not data:
        raise ValueError('沒有影像資料。')
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError('圖片大於 15 MB，請縮小後再上傳。')
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('圖片無法解碼，請確認格式為 JPG、PNG、BMP 或 WEBP。')
    h, w = image.shape[:2]
    if w * h > MAX_PIXELS:
        raise ValueError('圖片像素超過 2,000 萬，請先縮小解析度。')
    return image


def check_model_classes(model) -> None:
    names = model.names
    for cid, expected in enumerate(CLASS_NAMES):
        value = names.get(cid) if isinstance(names, dict) else names[cid]
        if str(value) != expected:
            raise ValueError(f'模型類別不一致：第 {cid} 類預期 {expected}，實際為 {value}。')


@st.cache_resource(show_spinner='正在載入 YOLO26s Final 權重…')
def load_model(weights_path: str, mtime_ns: int):
    from ultralytics import YOLO
    model = YOLO(weights_path)
    check_model_classes(model)
    return model, threading.Lock()


def classify(detections: list[dict]) -> tuple[str, str]:
    """Same ordering as 12_quality_inspection.py's decide() at 0.25/0.80."""
    if not detections:
        return ('No_Defect_Detected_Review',
                '沒有候選框達到 0.25；無偵測結果不代表產品合格。')
    strong_common = [d for d in detections
                     if d['confidence'] >= HIGH_CONF and d['class_name'] not in RARE_CLASSES]
    rare_present = any(d['class_name'] in RARE_CLASSES for d in detections)
    if strong_common:
        extra = '；少樣本類別也須人工確認' if rare_present else ''
        return ('Suspected_NG',
                f'{len(strong_common)} 個常見類別候選框信心度 ≥ 0.80，需人工確認後才能作出拒收判定{extra}。')
    if rare_present:
        return ('Manual_Review_Rare_Class',
                '偵測到 redundant／slug／spillover 類別；由於測試資料較少，需人工複檢。')
    return ('Manual_Review_Low_Confidence',
            '目前候選框的信心度均低於 0.80，需人工複檢。')


def box_color(det: dict) -> tuple[int, int, int]:
    # BGR for OpenCV.
    if det['class_name'] in RARE_CLASSES:
        return (170, 75, 170)
    if det['confidence'] >= HIGH_CONF:
        return (60, 60, 225)
    return (10, 175, 235)


def draw_bgr(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    result = image.copy()
    h, w = result.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = (int(round(det[key])) for key in ('x1', 'y1', 'x2', 'y2'))
        x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
        y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
        color = box_color(det)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        name = det['class_name']
        text = f'{name} {det["confidence"]:.2f}'
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.48
        (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
        label_y = max(th + 7, y1)
        right = min(w - 1, x1 + tw + 6)
        cv2.rectangle(result, (x1, label_y - th - 6), (right, min(h - 1, label_y + baseline)), color, -1)
        cv2.putText(result, text, (min(w - 1, x1 + 3), min(h - 1, label_y - 3)),
                    font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def encode_png(image: np.ndarray) -> bytes:
    okay, buffer = cv2.imencode('.png', image)
    if not okay:
        raise RuntimeError('無法輸出 PNG 標註圖。')
    return buffer.tobytes()


def infer(image: np.ndarray, model, lock: threading.Lock, device: str) -> dict:
    with lock:
        prediction = model.predict(source=image, imgsz=IMGSZ, conf=LOW_CONF,
                                   iou=NMS_IOU, device=device, verbose=False)[0]
    detections = []
    if prediction.boxes is not None:
        for box in prediction.boxes:
            cid = int(box.cls.item())
            if cid not in range(len(CLASS_NAMES)):
                raise ValueError(f'不支援的模型類別 ID: {cid}')
            conf = float(box.conf.item())
            coords = [float(x) for x in box.xyxy[0].tolist()]
            detections.append({
                'class_id': cid,
                'class_name': CLASS_NAMES[cid],
                'confidence': round(conf, 6),
                'x1': round(coords[0], 2), 'y1': round(coords[1], 2),
                'x2': round(coords[2], 2), 'y2': round(coords[3], 2),
            })
    detections.sort(key=lambda d: d['confidence'], reverse=True)
    status, reason = classify(detections)
    return {
        'status': status, 'reason': reason, 'detections': detections,
        'class_counts': dict(Counter(d['class_name'] for d in detections)),
        'speed': dict(prediction.speed or {}),
    }


def to_ai_payload(entry: dict) -> dict:
    """Use the same public_payload() used by the fixed 13_ai_report.py."""
    item = {
        'image': entry['filename'],
        'status': entry['status'],
        'reason': entry['reason'],
        'detections': entry['detections'],
        'class_counts': entry['class_counts'],
    }
    summary = {'demo': entry['demo']}
    payload = get_ai_module().public_payload(summary, item)
    # Enforce 0.80 review flags even if an older 13_ai_report.py remains.
    for det in payload['detections']:
        det['requires_extra_review'] = (
            det['class'] in RARE_CLASSES or float(det['confidence']) < HIGH_CONF
        )
    return payload


@st.cache_resource(show_spinner=False)
def get_ai_module():
    # Exactly one code path for review flags and the GPT safety instructions.
    # Prefer the verified fixed variant if the user has not renamed it yet.
    fixed = ROOT / '13_ai_report_fixed.py'
    path = fixed if fixed.is_file() else ROOT / '13_ai_report.py'
    if not path.is_file():
        raise FileNotFoundError('找不到 13_ai_report.py 或 13_ai_report_fixed.py；請先將第 13 支程式放進專案根目錄。')
    spec = importlib.util.spec_from_file_location('pcb_ai_report_13', str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError('無法匯入 13_ai_report.py。')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_unique_dir(filename: str, image_hash: str) -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    label = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory = OUTPUT_ROOT / f'{label}_{safe_stem(filename)}_{image_hash[:8]}'
    directory.mkdir(exist_ok=False)
    return directory


def save_inspection(entry: dict, png_bytes: bytes) -> str:
    dest = create_unique_dir(entry['filename'], entry['image_hash'])
    (dest / 'annotated.png').write_bytes(png_bytes)
    info = {
        'filename': entry['filename'],
        'image_sha256': entry['image_hash'],
        'source_type': 'dataset_demo' if entry['demo'] else 'uploaded_not_independently_verified',
        'model': str(WEIGHTS),
        'imgsz': IMGSZ,
        'low_conf': LOW_CONF,
        'high_conf': HIGH_CONF,
        'nms_iou': NMS_IOU,
        'quality_status': entry['status'],
        'reason': entry['reason'],
        'class_counts': entry['class_counts'],
        'detections': entry['detections'],
        'inference_speed_ms': entry['speed'],
        'disclaimer': 'Assistance only. No automatic OK or final reject. Human review required.',
    }
    (dest / 'inspection_result.json').write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    return str(dest)


def run_gpt(payload: dict, model_name: str) -> tuple[str, dict]:
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / '.env')
    api_key = os.getenv('OPENAI_API_KEY', '').strip()
    if not api_key or api_key.startswith('sk-請替換'):
        raise RuntimeError('找不到 OPENAI_API_KEY；請檢查專案根目錄 .env。')
    if payload['detection_count'] > MAX_DETECTIONS_FOR_API:
        raise ValueError(f'候選框超過 {MAX_DETECTIONS_FOR_API} 個，為避免請求過大，暫不產生 AI 報告。')
    module = get_ai_module()
    client = OpenAI(api_key=api_key, timeout=40.0, max_retries=0)
    user_text = ('請僅根據以下 JSON，生成單張 PCB 的繁體中文檢測決策輔助報告。'
                 '你沒有看到 PCB 圖片。不得將模型輸出當成已經人工驗證。\n'
                 + json.dumps(payload, ensure_ascii=False, separators=(',', ':')))
    response = client.responses.create(
        model=model_name, instructions=module.SYSTEM_INSTRUCTIONS,
        input=user_text, max_output_tokens=850, store=False,
    )
    report = (getattr(response, 'output_text', '') or '').strip()
    if not report:
        raise RuntimeError('API 已回應，但未回傳可讀報告。')
    usage = getattr(response, 'usage', None)
    meta = {
        'generated_local_time': datetime.now().isoformat(timespec='seconds'),
        'model': model_name,
        'api_response_id': getattr(response, 'id', None),
        'input_tokens': getattr(usage, 'input_tokens', None),
        'output_tokens': getattr(usage, 'output_tokens', None),
        'image_uploaded_to_api': False,
        'demo': bool(payload['is_dataset_demo']),
        'thresholds': payload['thresholds'],
    }
    notice = ('> 此報告為 YOLO26s + GPT 的決策輔助結果，不是產品最終品質認證；'
              '人工確認前不可自動放行或拒收。\n')
    if payload['is_dataset_demo']:
        notice += '> 資料集測試影像展示，不代表獨立外部驗證。\n'
    markdown = f'# PCB 智慧品質檢測報告｜{payload["image_filename"]}\n\n{notice}\n{report}\n'
    return markdown, meta


def hide_exception(exc: Exception) -> str:
    status = getattr(exc, 'status_code', None)
    if status == 401:
        return 'API 回覆 401：請檢查 API Key 與所屬 Project。'
    if status == 403:
        return 'API 回覆 403：模型或專案權限不足。'
    if status == 429:
        return 'API 回覆 429：額度不足或達到速率限制，請檢查 Billing 與 Usage。'
    if isinstance(exc, (ValueError, FileNotFoundError, RuntimeError)):
        return str(exc)
    return f'操作失敗：{type(exc).__name__}，請檢查套件、網路或本機模型。'


def render():
    st.title('PCB 電路板缺陷辨識與智慧品質檢測系統')
    st.caption('YOLO26s Final ＋ GPT API｜課程期末專題｜檢測決策輔助原型')
    st.info('所有影像先由本機 YOLO26s 推論；只有手動按下「生成 GPT 中文報告」才會呼叫付費 API，且只傳送結構化辨識資料。')

    with st.sidebar:
        st.header('模型與判定設定')
        st.write('**模型：** YOLO26s Final（固定權重）')
        st.write(f'**最低偵測門檻：** {LOW_CONF:.2f}')
        st.write(f'**高信心判定門檻：** {HIGH_CONF:.2f}')
        st.write(f'**NMS IoU：** {NMS_IOU:.2f}')
        st.caption('這些門檻為研究展示用，尚未依真實產線誤判／漏判成本校準。')
        demo = st.toggle('使用既有測試集示範', value=False,
                         help='僅提供系統功能展示，不能稱為獨立外部驗證。')
        use_cpu = st.checkbox('強制使用 CPU', value=False)
        st.divider()
        st.write('**類別說明**')
        for name in CLASS_NAMES:
            st.caption(f'{name} — {CLASS_ZH[name]}')
        st.caption('redundant、slug、spillover 為少樣本類別，需額外人工複檢。')

    filename = None
    data = None
    if demo:
        st.warning('資料集展示模式：示範照片可能與模型訓練資料具有來源相似性，不代表外部泛化能力。')
        if not DEMO_IMAGES.is_dir():
            st.error(f'找不到示範資料夾：{DEMO_IMAGES}')
            st.stop()
        choices = sorted(p.name for p in DEMO_IMAGES.iterdir()
                         if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
        if not choices:
            st.error('示範資料夾沒有可使用的圖片。')
            st.stop()
        filename = st.selectbox('選擇一張示範 PCB 影像', choices)
        data = (DEMO_IMAGES / filename).read_bytes()
    else:
        uploaded = st.file_uploader('上傳一張 PCB 影像', type=['jpg', 'jpeg', 'png', 'bmp', 'webp'],
                                    accept_multiple_files=False, help='單張最大 15 MB；不會自動上傳給 GPT。')
        if uploaded is not None:
            filename = uploaded.name
            data = uploaded.getvalue()

    if data is None:
        st.info('請先上傳一張 PCB 圖片，或在左側開啟既有測試集示範。')
        st.stop()

    try:
        image = load_bgr(data)
    except Exception as exc:
        st.error(hide_exception(exc))
        st.stop()

    model_stamp = WEIGHTS.stat().st_mtime_ns if WEIGHTS.is_file() else 0
    image_hash = sha256(data)
    active_key = f'{image_hash}|{int(demo)}|{model_stamp}|{int(use_cpu)}'
    if st.session_state.get('inspection_key') != active_key:
        st.session_state['inspection_key'] = active_key
        st.session_state.pop('inspection', None)
        st.session_state.pop('gpt_result', None)

    original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    col_left, col_right = st.columns(2, gap='large')
    with col_left:
        st.subheader('原始影像')
        st.image(original_rgb, use_container_width=True)
        st.caption(f'圖片：{filename}｜尺寸：{image.shape[1]} × {image.shape[0]}')
    with col_right:
        st.subheader('模型辨識結果')
        result = st.session_state.get('inspection')
        if result is None:
            st.info('按下「開始 YOLO26s 辨識」後，在這裡顯示偵測框。')
        else:
            st.image(result['annotated_png'], use_container_width=True)
            st.caption('紅色：常見類別且 ≥ 0.80；橘色：常見類別且 < 0.80；紫色：少樣本類別。')

    if st.button('開始 YOLO26s 辨識', type='primary', use_container_width=True):
        if not WEIGHTS.is_file():
            st.error(f'找不到模型權重：{WEIGHTS}')
            st.stop()
        try:
            import torch
            device = 'cpu' if use_cpu or not torch.cuda.is_available() else '0'
            with st.spinner('正在使用本機 YOLO26s 模型進行辨識…'):
                model, lock = load_model(str(WEIGHTS), model_stamp)
                outcome = infer(image, model, lock, device)
                annotated_png = encode_png(draw_bgr(image, outcome['detections']))
                entry = dict(outcome, filename=filename, demo=demo, image_hash=image_hash,
                             device=device, annotated_png=annotated_png)
                entry['saved_dir'] = save_inspection(entry, annotated_png)
                st.session_state['inspection'] = entry
                st.session_state.pop('gpt_result', None)
            st.rerun()
        except Exception as exc:
            st.error(hide_exception(exc))
            st.stop()

    result = st.session_state.get('inspection')
    if result is None:
        st.stop()

    st.divider()
    st.subheader('檢測摘要與品質判定')
    num_high = sum(d['confidence'] >= HIGH_CONF and d['class_name'] not in RARE_CLASSES
                   for d in result['detections'])
    num_review = sum(d['class_name'] in RARE_CLASSES or d['confidence'] < HIGH_CONF
                     for d in result['detections'])
    a, b, c, d = st.columns(4)
    a.metric('候選瑕疵', len(result['detections']))
    b.metric('高信心常見類別', num_high)
    c.metric('需額外複檢候選框', num_review)
    d.metric('模型推論時間', f'{float(result["speed"].get("inference", 0)):.1f} ms')
    if result['status'] == 'Suspected_NG':
        st.error(f'**{STATUS_ZH[result["status"]]}**｜{result["reason"]}')
    else:
        st.warning(f'**{STATUS_ZH[result["status"]]}**｜{result["reason"]}')
    st.caption('信心度不是檢測準確率，也不是瑕疵真實存在的機率。無偵測結果不得直接判定 OK。')

    detail_rows = [{
        '編號': index, '類別': det['class_name'], '中文': CLASS_ZH[det['class_name']],
        '信心度': round(det['confidence'], 4),
        '座標 x1,y1,x2,y2': ', '.join(str(round(det[k], 1)) for k in ('x1', 'y1', 'x2', 'y2')),
        '額外人工複檢': ('是' if det['class_name'] in RARE_CLASSES or det['confidence'] < HIGH_CONF else '否（仍須最終人工確認）'),
    } for index, det in enumerate(result['detections'], 1)]
    if detail_rows:
        st.dataframe(detail_rows, use_container_width=True, hide_index=True)
    else:
        st.info('目前沒有信心度 ≥ 0.25 的候選瑕疵；仍需人工確認是否符合要求。')

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button('下載瑕疵標註圖（PNG）', data=result['annotated_png'],
                           file_name=f'{safe_stem(filename)}_annotated.png', mime='image/png',
                           use_container_width=True)
    with dl2:
        payload_json = {
            'filename': filename, 'source_is_dataset_demo': demo,
            'low_conf': LOW_CONF, 'high_conf': HIGH_CONF, 'status': result['status'],
            'reason': result['reason'], 'detections': result['detections'],
            'class_counts': result['class_counts'],
        }
        st.download_button('下載檢測結果（JSON）',
                           data=json.dumps(payload_json, ensure_ascii=False, indent=2).encode('utf-8'),
                           file_name=f'{safe_stem(filename)}_inspection.json',
                           mime='application/json', use_container_width=True)
    st.caption(f'本機輸出：{result["saved_dir"]}')

    st.divider()
    st.subheader('GPT 智慧品質檢測報告')
    st.write('模型不會看到原始 PCB 圖片，只會收到**本張圖片的候選框、類別、信心度、位置與規則判定**。')
    st.caption('每次按下生成按鈕都可能產生 API 費用。若已生成，切換頁面元件不會自動再次呼叫 API。')
    try:
        payload = to_ai_payload(result)
    except Exception as exc:
        st.error(f'無法建立 GPT 輸入摘要：{hide_exception(exc)}')
        st.stop()
    if len(result['detections']) > MAX_DETECTIONS_FOR_API:
        st.warning(f'候選框超過 {MAX_DETECTIONS_FOR_API} 個，為控制 Token 與費用，無法直接送到 GPT。')
        st.stop()

    with st.expander('查看送給 GPT 的 JSON（不含圖片和 API Key）'):
        st.json(payload)
    acknowledge = st.checkbox('我知道這次會呼叫付費 API，並且報告不能取代人工確認。', value=False)
    if st.button('生成 GPT 中文報告（付費 API）', type='primary',
                 disabled=not acknowledge, use_container_width=True):
        try:
            with st.spinner('GPT 正在根據 YOLO26s 結果撰寫中文報告…'):
                markdown, meta = run_gpt(payload, 'gpt-4.1-mini')
                folder = Path(result['saved_dir'])
                (folder / 'AI_Quality_Report.md').write_text(markdown, encoding='utf-8')
                (folder / 'input_detection_summary.json').write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
                (folder / 'report_metadata.json').write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
                st.session_state['gpt_result'] = {
                    'markdown': markdown, 'metadata': meta, 'for_key': active_key,
                }
        except Exception as exc:
            st.error(hide_exception(exc))

    report_entry = st.session_state.get('gpt_result')
    if report_entry is not None and report_entry.get('for_key') == active_key:
        st.success('已成功生成 GPT 中文報告。')
        meta = report_entry['metadata']
        st.caption(f'模型：{meta["model"]}｜輸入：{meta["input_tokens"]} tokens｜輸出：{meta["output_tokens"]} tokens')
        with st.container(border=True):
            st.markdown(report_entry['markdown'])
        st.download_button('下載 AI 中文報告（Markdown）',
                           data=report_entry['markdown'].encode('utf-8'),
                           file_name=f'{safe_stem(filename)}_AI_Quality_Report.md',
                           mime='text/markdown', use_container_width=True)

    st.divider()
    st.caption('研究限制：固定 0.25／0.80 門檻尚未以產線風險校準；少樣本類別誤差較高；資料集跨切分仍有未完全排除的相似影像風險。此介面不計算 mAP、外部泛化率或正式產品良率。')


if __name__ == '__main__':
    render()
