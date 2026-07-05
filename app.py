from pathlib import Path
import os
import sys
import json
import time
from datetime import datetime
from functools import partial

import cv2
import numpy as np
import pandas as pd
import torch
import streamlit as st
from PIL import Image


# ============================================================
# НАСТРОЙКИ
# ============================================================

st.set_page_config(
    page_title="Контроль касок",
    page_icon="🪖",
    layout="wide"
)

PROJECT_DIR = str(Path(__file__).resolve().parent)
YOLOV5_REPO = "/content/yolov5_repo"

HISTORY_JSON = os.path.join(PROJECT_DIR, "demo_history.json")
HISTORY_IMG_DIR = os.path.join(PROJECT_DIR, "history_images")

os.makedirs(HISTORY_IMG_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = {
    0: "with_helmet",
    1: "without_helmet",
}

CLASS_COLORS = {
    0: (0, 200, 0),
    1: (220, 0, 0),
}

MODELS = {
    "YOLOv5m (лучшая)": {
        "type": "yolov5",
        "path": os.path.join(PROJECT_DIR, "yolov5_binary_best.pt"),
    },
    "YOLOv8n": {
        "type": "ultralytics",
        "path": os.path.join(PROJECT_DIR, "yolov8_binary_best.pt"),
    },
    "YOLOv10n": {
        "type": "ultralytics",
        "path": os.path.join(PROJECT_DIR, "yolov10_binary_best.pt"),
    },
    "Faster R-CNN": {
        "type": "faster_rcnn",
        "path": os.path.join(PROJECT_DIR, "faster_rcnn_binary_best.pt"),
    },
    "RetinaNet": {
        "type": "retinanet",
        "path": os.path.join(PROJECT_DIR, "retinanet_binary_best.pt"),
    },
}

ARCH_JSON_FILES = [
    "architecture_1_yolov8_binary.json",
    "architecture_2_yolov5_binary.json",
    "architecture_3_faster_rcnn_binary.json",
    "architecture_4_yolov10_binary.json",
    "architecture_5_retinanet_binary.json",
]


# ============================================================
# ЗАГРУЗКА МОДЕЛЕЙ
# ============================================================

def torch_load_state(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


@st.cache_resource(show_spinner="Загрузка модели...")
def load_model(model_name):
    info = MODELS[model_name]
    model_type = info["type"]
    model_path = info["path"]

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Не найден файл модели: {model_path}")

    if model_type == "ultralytics":
        from ultralytics import YOLO
        return YOLO(model_path)

    if model_type == "yolov5":
        if not os.path.exists(YOLOV5_REPO):
            raise FileNotFoundError(f"Не найден репозиторий YOLOv5: {YOLOV5_REPO}")

        if YOLOV5_REPO not in sys.path:
            sys.path.insert(0, YOLOV5_REPO)

        original_torch_load = torch.load

        def patched_torch_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return original_torch_load(*args, **kwargs)

        torch.load = patched_torch_load

        try:
            model = torch.hub.load(
                YOLOV5_REPO,
                "custom",
                path=model_path,
                source="local"
            )
        finally:
            torch.load = original_torch_load

        model.to(DEVICE).eval()
        return model

    if model_type == "faster_rcnn":
        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        model = fasterrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None
        )

        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)

        model.load_state_dict(torch_load_state(model_path))
        model.to(DEVICE).eval()

        return model

    if model_type == "retinanet":
        from torchvision.models.detection import retinanet_resnet50_fpn_v2
        from torchvision.models.detection.retinanet import RetinaNetClassificationHead

        model = retinanet_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None
        )

        num_anchors = model.head.classification_head.num_anchors
        in_channels = model.backbone.out_channels

        model.head.classification_head = RetinaNetClassificationHead(
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=3,
            norm_layer=partial(torch.nn.GroupNorm, 32),
        )

        model.load_state_dict(torch_load_state(model_path))
        model.to(DEVICE).eval()

        return model

    raise ValueError(f"Неизвестный тип модели: {model_type}")


# ============================================================
# ИНФЕРЕНС И ОТРИСОВКА
# ============================================================

def run_inference(model_name, image_rgb, conf_thr):
    model = load_model(model_name)
    model_type = MODELS[model_name]["type"]

    detections = []
    start = time.time()

    if model_type == "ultralytics":
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        result = model(image_bgr, conf=conf_thr, verbose=False)[0]

        if result.boxes is not None:
            for box in result.boxes:
                detections.append({
                    "box": box.xyxy[0].cpu().numpy().tolist(),
                    "cls": int(box.cls[0]),
                    "conf": float(box.conf[0]),
                })

    elif model_type == "yolov5":
        model.conf = conf_thr
        result = model(image_rgb, size=640)

        for det in result.xyxy[0].detach().cpu().numpy():
            x1, y1, x2, y2, conf, cls_id = det
            detections.append({
                "box": [float(x1), float(y1), float(x2), float(y2)],
                "cls": int(cls_id),
                "conf": float(conf),
            })

    else:
        import torchvision

        tensor = torchvision.transforms.functional.to_tensor(image_rgb).to(DEVICE)

        with torch.no_grad():
            pred = model([tensor])[0]

        keep = pred["scores"].detach().cpu() >= conf_thr

        boxes = pred["boxes"].detach().cpu()[keep].numpy()
        labels = pred["labels"].detach().cpu()[keep].numpy()
        scores = pred["scores"].detach().cpu()[keep].numpy()

        for box, label, score in zip(boxes, labels, scores):
            detections.append({
                "box": box.tolist(),
                "cls": int(label) - 1,
                "conf": float(score),
            })

    elapsed_ms = (time.time() - start) * 1000

    return detections, elapsed_ms


def draw_detections(image_rgb, detections):
    img = image_rgb.copy()
    h = img.shape[0]

    thickness = max(2, h // 400)
    font_scale = max(0.5, h / 1200)

    for det in detections:
        x1, y1, x2, y2 = map(int, det["box"])
        cls_id = det["cls"]

        color = CLASS_COLORS.get(cls_id, (255, 255, 0))
        label = f"{CLASS_NAMES.get(cls_id, '?')} {det['conf']:.2f}"

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            color,
            thickness
        )

        (text_w, text_h), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness
        )

        y_text_top = max(0, y1 - text_h - 8)

        cv2.rectangle(
            img,
            (x1, y_text_top),
            (x1 + text_w + 4, y1),
            color,
            -1
        )

        cv2.putText(
            img,
            label,
            (x1 + 2, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness
        )

    return img


# ============================================================
# ИСТОРИЯ
# ============================================================

def load_history():
    if not os.path.exists(HISTORY_JSON):
        return []

    try:
        with open(HISTORY_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_history_entry(entry):
    history = load_history()
    history.append(entry)

    with open(HISTORY_JSON, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)


# ============================================================
# ТАБЛИЦА СРАВНЕНИЯ
# ============================================================

@st.cache_data
def load_comparison_table():
    rows = []

    for filename in ARCH_JSON_FILES:
        path = os.path.join(PROJECT_DIR, filename)

        if not os.path.exists(path):
            continue

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        f1 = data.get("f1_score")

        if f1 is None:
            precision = data.get("precision", 0)
            recall = data.get("recall", 0)
            f1 = round(
                2 * precision * recall / (precision + recall + 1e-9),
                4
            )

        rows.append({
            "Архитектура": data.get("architecture", filename),
            "Подход": data.get("approach", ""),
            "mAP@0.5": data.get("mAP50", 0),
            "mAP@0.5:0.95": data.get("mAP50_95", 0),
            "Precision": data.get("precision", 0),
            "Recall": data.get("recall", 0),
            "F1": f1,
            "FP": data.get("false_positives", 0),
            "FN": data.get("false_negatives", 0),
            "FPS": data.get("fps", 0),
            "Размер (MB)": data.get("model_size_mb", 0),
        })

    return pd.DataFrame(rows)


# ============================================================
# PDF-ОТЧЁТ
# ============================================================

def find_unicode_font():
    candidates = [
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ),
        (
            "/usr/local/share/fonts/DejaVuSans.ttf",
            "/usr/local/share/fonts/DejaVuSans-Bold.ttf",
        ),
        (
            "/content/DejaVuSans.ttf",
            "/content/DejaVuSans-Bold.ttf",
        ),
    ]

    for regular, bold in candidates:
        if os.path.exists(regular):
            if not os.path.exists(bold):
                bold = regular
            return regular, bold

    import glob

    regular_matches = glob.glob(
        "/usr/share/fonts/**/DejaVuSans.ttf",
        recursive=True
    )
    bold_matches = glob.glob(
        "/usr/share/fonts/**/DejaVuSans-Bold.ttf",
        recursive=True
    )

    if regular_matches:
        regular = regular_matches[0]
        bold = bold_matches[0] if bold_matches else regular
        return regular, bold

    return None, None


def generate_pdf_report(df_cmp, history):
    from fpdf import FPDF

    regular_font, bold_font = find_unicode_font()

    if regular_font is None:
        raise RuntimeError(
            "Unicode-шрифт DejaVu не найден. "
            "Запусти в Colab: "
            "!apt-get update -qq && !apt-get install -y fonts-dejavu-core"
        )

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ВАЖНО: используем только Unicode-шрифт, не Helvetica
    pdf.add_font("DejaVu", "", regular_font)
    pdf.add_font("DejaVu", "B", bold_font)

    font_name = "DejaVu"

    pdf.add_page()

    pdf.set_font(font_name, "B", 16)
    pdf.cell(
        0,
        10,
        "Отчёт по учебной практике",
        new_x="LMARGIN",
        new_y="NEXT",
        align="C"
    )

    pdf.set_font(font_name, "", 12)
    pdf.cell(
        0,
        8,
        "Вариант 6: Контроль наличия каски на строительной площадке",
        new_x="LMARGIN",
        new_y="NEXT",
        align="C"
    )
    pdf.cell(
        0,
        8,
        f"Дата: {datetime.now().strftime('%d.%m.%Y %H:%M')}",
        new_x="LMARGIN",
        new_y="NEXT",
        align="C"
    )

    pdf.ln(6)

    pdf.set_font(font_name, "B", 12)
    pdf.cell(
        0,
        8,
        "Сравнение 5 архитектур",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    cols = [
        "Архитектура",
        "mAP@0.5",
        "Prec",
        "Rec",
        "F1",
        "FP",
        "FN",
        "FPS",
        "MB",
    ]

    widths = [58, 17, 15, 15, 15, 12, 12, 14, 16]

    pdf.set_font(font_name, "B", 8)

    for col, width in zip(cols, widths):
        pdf.cell(width, 7, str(col), border=1, align="C")

    pdf.ln()

    pdf.set_font(font_name, "", 8)

    for _, row in df_cmp.iterrows():
        vals = [
            str(row["Архитектура"])[:35],
            row["mAP@0.5"],
            row["Precision"],
            row["Recall"],
            row["F1"],
            row["FP"],
            row["FN"],
            row["FPS"],
            row["Размер (MB)"],
        ]

        for val, width in zip(vals, widths):
            pdf.cell(width, 7, str(val), border=1, align="C")

        pdf.ln()

    pdf.ln(4)

    pdf.set_font(font_name, "B", 12)
    pdf.cell(
        0,
        8,
        "Вывод о лучшей модели",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    pdf.set_font(font_name, "", 10)
    pdf.multi_cell(
        0,
        6,
        "По взвешенной оценке лучшей моделью признана YOLOv5m. "
        "Она сочетает высокое качество детекции и хорошую скорость инференса, "
        "что подходит для контроля СИЗ в реальном времени."
    )

    plot_path = os.path.join(PROJECT_DIR, "comparison_plots.png")

    if os.path.exists(plot_path):
        pdf.ln(4)
        pdf.set_font(font_name, "B", 12)
        pdf.cell(
            0,
            8,
            "Графики сравнения",
            new_x="LMARGIN",
            new_y="NEXT"
        )
        pdf.image(plot_path, w=180)

    if history:
        pdf.add_page()

        pdf.set_font(font_name, "B", 12)
        pdf.cell(
            0,
            8,
            "Статистика запусков демо-приложения",
            new_x="LMARGIN",
            new_y="NEXT"
        )

        pdf.set_font(font_name, "", 10)

        with_helmet = sum(h.get("with_helmet", 0) for h in history)
        without_helmet = sum(h.get("without_helmet", 0) for h in history)

        confidences = [
            h.get("avg_conf", 0)
            for h in history
            if h.get("avg_conf", 0) > 0
        ]

        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        pdf.multi_cell(
            0,
            6,
            f"Всего обработано изображений: {len(history)}\n"
            f"Людей в каске: {with_helmet}\n"
            f"Людей без каски: {without_helmet}\n"
            f"Средняя уверенность: {avg_conf:.3f}"
        )

        pdf.ln(4)

        pdf.set_font(font_name, "B", 12)
        pdf.cell(
            0,
            8,
            "Примеры обработанных изображений",
            new_x="LMARGIN",
            new_y="NEXT"
        )

        for item in history[-4:]:
            image_path = item.get("result_image", "")

            if image_path and os.path.exists(image_path):
                pdf.set_font(font_name, "", 9)

                caption = (
                    f"{item.get('filename', '')} | "
                    f"{item.get('architecture', '')} | "
                    f"в каске: {item.get('with_helmet', 0)}, "
                    f"без каски: {item.get('without_helmet', 0)}"
                )

                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(0, 6, caption)

                # Доступная ширина страницы между полями
                available_w = pdf.w - pdf.l_margin - pdf.r_margin

                # Безопасная ширина картинки
                img_w = min(120, available_w)

                # Выравнивание по левому полю
                img_x = pdf.l_margin

                # Считаем высоту картинки, чтобы она не вылезала за нижнюю границу
                try:
                    with Image.open(image_path) as im:
                        img_ratio = im.height / max(im.width, 1)
                        img_h = img_w * img_ratio
                except Exception:
                    img_h = 80

                # Если картинка не помещается по высоте — переносим на новую страницу
                if pdf.get_y() + img_h + 10 > pdf.h - pdf.b_margin:
                    pdf.add_page()
                    pdf.set_font(font_name, "", 9)
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(0, 6, caption)

                pdf.set_x(pdf.l_margin)
                pdf.image(
                    image_path,
                    x=img_x,
                    y=pdf.get_y(),
                    w=img_w
                )

                pdf.ln(img_h + 5)

    output = pdf.output(dest="S")

    if isinstance(output, bytearray):
        return bytes(output)

    if isinstance(output, bytes):
        return output

    return output.encode("latin-1")


# ============================================================
# ИНТЕРФЕЙС STREAMLIT
# ============================================================

st.title("🪖 Контроль наличия каски на строительной площадке")
st.caption(f"Устройство инференса: {DEVICE}")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Детекция",
    "📜 История запусков",
    "📊 Сравнение архитектур",
    "📄 Отчёт",
])


# ============================================================
# ВКЛАДКА 1 — ДЕТЕКЦИЯ
# ============================================================

with tab1:
    col_set1, col_set2 = st.columns(2)

    with col_set1:
        model_name = st.selectbox(
            "Архитектура",
            list(MODELS.keys()),
            index=0
        )

    with col_set2:
        conf_thr = st.slider(
            "Порог уверенности",
            0.1,
            0.95,
            0.5,
            0.05
        )

    missing_files = [
        name
        for name, info in MODELS.items()
        if not os.path.exists(info["path"])
    ]

    if missing_files:
        st.warning("Не найдены веса для: " + ", ".join(missing_files))

    uploaded = st.file_uploader(
        "Загрузите изображение",
        type=["jpg", "jpeg", "png"]
    )

    if "last_detection_result" not in st.session_state:
        st.session_state.last_detection_result = None

    if uploaded is not None:
        image_pil = Image.open(uploaded).convert("RGB")
        image_rgb = np.array(image_pil)

        st.subheader("Предпросмотр изображения")
        st.image(image_rgb, use_container_width=True)

        st.info(
            "Выберите модель и порог уверенности, затем нажмите кнопку "
            "«Запустить детекцию»."
        )

        run_button = st.button(
            "🚀 Запустить детекцию",
            type="primary",
            use_container_width=True
        )

        if run_button:
            try:
                with st.spinner("Обработка изображения..."):
                    detections, elapsed_ms = run_inference(
                        model_name,
                        image_rgb,
                        conf_thr
                    )
                    result_rgb = draw_detections(image_rgb, detections)

            except Exception as exc:
                st.exception(exc)
                st.stop()

            n_helmet = sum(1 for d in detections if d["cls"] == 0)
            n_no_helmet = sum(1 for d in detections if d["cls"] == 1)

            avg_conf = (
                float(np.mean([d["conf"] for d in detections]))
                if detections
                else 0.0
            )

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = uploaded.name.replace("/", "_").replace("\\", "_")

            result_path = os.path.join(
                HISTORY_IMG_DIR,
                f"{timestamp}_{safe_name}"
            )

            thumb_h = int(400 * result_rgb.shape[0] / max(result_rgb.shape[1], 1))
            thumb = cv2.resize(result_rgb, (400, max(1, thumb_h)))

            Image.fromarray(thumb).save(result_path)

            history_entry = {
                "timestamp": datetime.now().isoformat(),
                "filename": uploaded.name,
                "architecture": model_name,
                "conf_threshold": conf_thr,
                "total_detections": len(detections),
                "with_helmet": n_helmet,
                "without_helmet": n_no_helmet,
                "avg_conf": round(avg_conf, 4),
                "inference_ms": round(elapsed_ms, 2),
                "result_image": result_path,
            }

            save_history_entry(history_entry)

            st.session_state.last_detection_result = {
                "filename": uploaded.name,
                "model_name": model_name,
                "conf_thr": conf_thr,
                "image_rgb": image_rgb,
                "result_rgb": result_rgb,
                "detections": detections,
                "elapsed_ms": elapsed_ms,
                "n_helmet": n_helmet,
                "n_no_helmet": n_no_helmet,
                "avg_conf": avg_conf,
            }

        result = st.session_state.last_detection_result

        if (
            result is not None
            and result["filename"] == uploaded.name
            and result["model_name"] == model_name
            and result["conf_thr"] == conf_thr
        ):
            st.divider()
            st.subheader("Результат последнего запуска")

            c1, c2 = st.columns(2)

            with c1:
                st.markdown("**Исходное изображение**")
                st.image(result["image_rgb"], use_container_width=True)

            with c2:
                st.markdown("**Результат детекции**")
                st.image(result["result_rgb"], use_container_width=True)

            m1, m2, m3, m4, m5 = st.columns(5)

            m1.metric("Всего детекций", len(result["detections"]))
            m2.metric("🟢 В каске", result["n_helmet"])
            m3.metric("🔴 Без каски", result["n_no_helmet"])
            m4.metric("Ср. уверенность", f"{result['avg_conf']:.3f}")
            m5.metric("Время, мс", f"{result['elapsed_ms']:.1f}")

            if result["n_no_helmet"] > 0:
                st.error(
                    f"⚠️ Нарушение: обнаружено людей без каски — "
                    f"{result['n_no_helmet']}"
                )
            elif result["n_helmet"] > 0:
                st.success("✅ Нарушений не обнаружено — все в касках")
            else:
                st.info("Люди на изображении не обнаружены")

        elif st.session_state.last_detection_result is not None:
            st.warning(
                "Параметры изменились. Нажмите «Запустить детекцию» ещё раз, "
                "чтобы получить результат для текущей модели и порога."
            )

    else:
        st.info("Сначала загрузите изображение.")


# ============================================================
# ВКЛАДКА 2 — ИСТОРИЯ
# ============================================================

with tab2:
    st.subheader("История обработанных изображений")

    history = load_history()

    if not history:
        st.info(
            "История пуста — обработайте первое изображение "
            "во вкладке «Детекция»"
        )
    else:
        st.metric("Всего запусков", len(history))

        for item in reversed(history):
            with st.container(border=True):
                hc1, hc2 = st.columns([1, 2])

                with hc1:
                    image_path = item.get("result_image", "")

                    if image_path and os.path.exists(image_path):
                        st.image(image_path, use_container_width=True)

                with hc2:
                    st.markdown(
                        f"**{item.get('filename', '')}** — "
                        f"{item.get('timestamp', '')[:19].replace('T', ' ')}"
                    )

                    st.markdown(
                        f"Модель: `{item.get('architecture', '')}` | "
                        f"Порог: `{item.get('conf_threshold', '')}`\n\n"
                        f"Детекций: **{item.get('total_detections', 0)}** "
                        f"(🟢 в каске: {item.get('with_helmet', 0)}, "
                        f"🔴 без каски: {item.get('without_helmet', 0)})\n\n"
                        f"Ср. уверенность: {item.get('avg_conf', 0):.3f} | "
                        f"Время: {item.get('inference_ms', 0):.1f} мс"
                    )


# ============================================================
# ВКЛАДКА 3 — СРАВНЕНИЕ АРХИТЕКТУР
# ============================================================

with tab3:
    st.subheader("Сравнение 5 обученных архитектур")

    df_cmp = load_comparison_table()

    if df_cmp.empty:
        st.warning("JSON-файлы архитектур не найдены на Drive")
    else:
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

        plot_path = os.path.join(PROJECT_DIR, "comparison_plots.png")

        if os.path.exists(plot_path):
            st.image(plot_path, use_container_width=True)

        st.markdown(
            "**🏆 Лучшая модель: YOLOv5m** — по сводной оценке качества, "
            "скорости и размера модели.\n\n"
            "Формула: `0.4·mAP50 + 0.3·F1 + 0.2·норм.FPS + "
            "0.1·(1 − норм.размер)`."
        )


# ============================================================
# ВКЛАДКА 4 — ОТЧЁТ
# ============================================================

with tab4:
    st.subheader("Генерация PDF-отчёта")

    st.markdown(
        "Отчёт содержит таблицу сравнения 5 архитектур, вывод о лучшей модели, "
        "графики, статистику запусков и примеры обработанных изображений."
    )

    if st.button("📄 Сгенерировать PDF-отчёт", type="primary"):
        with st.spinner("Формирование PDF..."):
            df_cmp = load_comparison_table()
            history = load_history()

            pdf_bytes = generate_pdf_report(df_cmp, history)

            pdf_path = os.path.join(PROJECT_DIR, "demo_report.pdf")

            with open(pdf_path, "wb") as f:
                f.write(pdf_bytes)

        st.success(f"✅ Отчёт сохранён на Drive: {pdf_path}")

        st.download_button(
            "⬇️ Скачать PDF",
            data=pdf_bytes,
            file_name="helmet_detection_report.pdf",
            mime="application/pdf",
        )
