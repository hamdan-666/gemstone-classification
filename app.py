import base64
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st

import konten as K
from fitur import segment_roi, extract_features


# --------------------------- Konfigurasi ---------------------------
st.set_page_config(
    page_title="Gemstone Classification",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "svm_batu_akik.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
CLASSES_PATH = MODEL_DIR / "classes.pkl"
CSS_PATH = BASE_DIR / "style.css"

IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
MAX_DISPLAY_SIDE = 1024      # hanya untuk tampilan, tidak untuk segmentasi
HIGH_CONFIDENCE = 0.80       # keyakinan tinggi
LOW_CONFIDENCE = 0.60        # di bawah ini, hasil diberi peringatan
TABLE_FONT_SIZE = "14px"     # ukuran font tabel "Metrik per kelas"
PLOT_CONFIG = {"displayModeBar": False}  # sembunyikan toolbar plotly (lebih rapi di layar kecil)

# Hasil evaluasi dari notebook penelitian (dataset tidak diperlukan).
EVALUATION = {
    "train_accuracy": 0.9022,
    "cv_accuracy": 0.8491,
    "test_accuracy": 0.8666666666666667,
    "test_count": 90,
    "classes": ["Bacan", "Garut", "Sungai Dareh"],
    "confusion_matrix": [
        [26, 3, 1],
        [3, 23, 4],
        [0, 1, 29],
    ],
    "report": {
        "Bacan": {"precision": 0.90, "recall": 0.87, "f1-score": 0.88, "support": 30},
        "Garut": {"precision": 0.85, "recall": 0.77, "f1-score": 0.81, "support": 30},
        "Sungai Dareh": {"precision": 0.85, "recall": 0.97, "f1-score": 0.91, "support": 30},
    },
}

PIPELINE_STEPS = [
    ("01", "Segmentasi ROI", "Membentuk area objek batu akik."),
    ("02", "Ekstraksi fitur", "Menghitung histogram HSV dan tekstur GLCM."),
    ("03", "Standardisasi", "Menggunakan StandardScaler yang sudah dilatih."),
    ("04", "Klasifikasi SVM", "Memprediksi kelas citra batu akik."),
]


# --------------------------- Utilitas tampilan ---------------------------
def pct(x, digits=2):
    """0.8667 -> '86,67%' (format Indonesia)."""
    return f"{x * 100:.{digits}f}%".replace(".", ",")


def num(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def load_css():
    try:
        css = CSS_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        st.warning("File style.css tidak ditemukan, tampilan memakai gaya bawaan.")
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def hero(title, subtitle, eyebrow="GEMSTONE CLASSIFICATION PLATFORM"):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="muted">{note}</div></div>',
        unsafe_allow_html=True,
    )


def tips_html():
    cards = "".join(
        f'<div class="tip-card"><div class="tip-title">{t}</div><p>{d}</p></div>'
        for t, d in K.PHOTO_TIPS
    )
    return f'<div class="tip-grid">{cards}</div>'


@st.cache_data(show_spinner=False)
def image_data_uri(path_str: str, max_side: int = 640):
    """Gambar contoh -> data URI kecil, agar bisa dimasukkan ke dalam satu blok HTML."""
    data = np.fromfile(path_str, dtype=np.uint8)      # aman untuk path non-ASCII (Windows)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    scale = max_side / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def profile_html(p):
    path = BASE_DIR / "img" / p["img"]
    uri = image_data_uri(str(path)) if path.exists() else None
    if uri:
        photo = f'<img class="profile-img" src="{uri}" alt="Contoh batu {p["name"]}">'
    else:
        photo = '<div class="profile-img profile-img-missing">Foto contoh belum tersedia</div>'
    note = f'<p class="muted profile-note">{p["note"]}</p>' if p["note"] else ""
    return (
        f'<div class="panel profile-card">{photo}<h3>{p["name"]}</h3>'
        f'<div class="kv"><span class="kv-key">Asal</span>{p["origin"]}</div>'
        f'<div class="kv"><span class="kv-key">Warna</span>{p["colors"]}</div>'
        f'<p>{p["desc"]}</p>{note}</div>'
    )


def card_grid(cards_html, cols):
    """Kartu dalam satu grid: semua kartu pada baris yang sama otomatis sama tinggi."""
    return f'<div class="card-grid cols-{cols}">{"".join(cards_html)}</div>'


load_css()


# --------------------------- Memuat model ---------------------------
@st.cache_resource
def load_artifacts():
    missing = [
        str(p.relative_to(BASE_DIR))
        for p in (MODEL_PATH, SCALER_PATH, CLASSES_PATH)
        if not p.exists()
    ]
    if missing:
        return None, missing

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    classes = [str(x) for x in np.asarray(joblib.load(CLASSES_PATH)).tolist()]
    return (model, scaler, classes), []


artifacts, missing_files = load_artifacts()


def n_features(scaler):
    return getattr(scaler, "n_features_in_", 48)


# --------------------------- Pemrosesan citra (di-cache) ---------------------------
@st.cache_data(show_spinner="Memproses citra...", max_entries=10)
def process_image(image_bytes: bytes):
    """Decode + segmentasi ROI. Hanya dijalankan sekali per gambar unik.

    Segmentasi memakai gambar ASLI agar hasilnya sama dengan saat pelatihan.
    Salinan yang lebih kecil dibuat hanya untuk ditampilkan (hemat memori cache).
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return None, None

    roi, _ = segment_roi(image)

    display = image
    scale = MAX_DISPLAY_SIDE / max(image.shape[:2])
    if scale < 1:
        display = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    return display, roi


# --------------------------- Prediksi + tingkat keyakinan ---------------------------
def class_labels(model, classes):
    raw = getattr(model, "classes_", None)
    if raw is None:
        return list(classes)
    raw = np.asarray(raw)
    if np.issubdtype(raw.dtype, np.integer) and len(classes) > int(raw.max()):
        return [classes[int(i)] for i in raw]
    return [str(c) for c in raw]


def predict_with_confidence(model, scaler, classes, feature):
    """Mengembalikan label, skor per kelas (urut menurun), jenis skor, dan keyakinan.

    - Jika SVM dilatih dengan probability=True: memakai predict_proba.
    - Jika tidak: memakai softmax dari decision_function (skor relatif, bukan
      probabilitas terkalibrasi).
    - Jika keduanya tidak tersedia: hanya label.
    """
    x = scaler.transform(feature)
    pred_raw = model.predict(x)[0]

    labels = class_labels(model, classes)
    model_classes = list(getattr(model, "classes_", []))
    idx = model_classes.index(pred_raw) if pred_raw in model_classes else None
    pred_label = labels[idx] if idx is not None else str(pred_raw)

    scores, kind = None, None
    if hasattr(model, "predict_proba"):
        try:
            scores, kind = model.predict_proba(x)[0], "Probabilitas"
        except Exception:
            scores = None

    if (
        scores is None
        and hasattr(model, "decision_function")
        and getattr(model, "decision_function_shape", "ovr") == "ovr"
    ):
        try:
            d = np.ravel(model.decision_function(x))
            if d.size == len(labels):
                e = np.exp(d - d.max())
                scores, kind = e / e.sum(), "Skor relatif"
        except Exception:
            scores = None

    ranked, confidence = None, None
    if scores is not None and len(scores) == len(labels):
        ranked = sorted(zip(labels, map(float, scores)), key=lambda t: t[1], reverse=True)
        confidence = float(scores[idx]) if idx is not None else ranked[0][1]

    return {"label": pred_label, "ranked": ranked, "kind": kind, "confidence": confidence}


def result_panel_html(result):
    parts = [
        '<div class="panel"><h3>Hasil klasifikasi</h3>',
        f'<div class="result-name">💎 {result["label"]}</div>',
    ]
    if result["confidence"] is not None:
        parts.append(
            f'<div class="result-confidence">{result["kind"]} kelas ini: '
            f'<strong>{pct(result["confidence"], 1)}</strong></div>'
        )
        for name, score in result["ranked"]:
            top = " top" if name == result["label"] else ""
            parts.append(
                f'<div class="prob-row"><div class="prob-name">{name}</div>'
                f'<div class="prob-track"><div class="prob-fill{top}" '
                f'style="width:{score * 100:.1f}%"></div></div>'
                f'<div class="prob-value">{pct(score, 1)}</div></div>'
            )
    parts.append("</div>")
    return "".join(parts)

# --------------------------- Interpretasi dari hasil evaluasi ---------------------------
def class_row_note(label):
    ev = EVALUATION
    if label not in ev["classes"]:
        return ""
    i = ev["classes"].index(label)
    row = np.asarray(ev["confusion_matrix"])[i]
    total, ok = int(row.sum()), int(row[i])
    errors = sorted(
        ((ev["classes"][j], int(v)) for j, v in enumerate(row) if j != i and v > 0),
        key=lambda t: -t[1],
    )

def top_confusions(n=3):
    ev = EVALUATION
    cm = np.asarray(ev["confusion_matrix"])
    pairs = [
        (ev["classes"][i], ev["classes"][j], int(cm[i, j]))
        for i in range(len(cm))
        for j in range(len(cm))
        if i != j and cm[i, j] > 0
    ]
    return sorted(pairs, key=lambda t: -t[2])[:n]


def show_confidence_guidance(result):
    if result["kind"] == "Skor relatif":
        st.info(
            "Persentase tersebut merupakan skor relatif dari SVM, bukan probabilitas sebenarnya. Nilai ini digunakan untuk membandingkan antar kelas, di mana semakin besar selisih antara skor kelas tertinggi dan kelas lainnya, semakin kuat tingkat keyakinan hasil klasifikasi."
        )
        return

# --------------------------- Sidebar ---------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand-row"><div class="sidebar-logo">◆</div>'
            '<div><div class="sidebar-brand">GEMS CS</div>'
            '<div class="sidebar-subtitle">Stone Classification System</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-section">MENU UTAMA</div>', unsafe_allow_html=True)

        page_options = {
            ":material/home: Beranda": "Beranda",
            ":material/document_scanner: Klasifikasi": "Klasifikasi",
            ":material/monitoring: Evaluasi Model": "Evaluasi Model",
            ":material/info: Tentang Sistem": "Tentang Sistem",
        }
        choice = st.radio("Navigasi", list(page_options), label_visibility="collapsed")
    return page_options[choice]


# --------------------------- Halaman: Beranda ---------------------------
def page_beranda():
    hero(
        "Kenali Batu Akik dengan Kecerdasan Komputasi",
        "Analisis karakteristik warna dan tekstur citra batu akik menggunakan HSV, GLCM, "
        "dan Support Vector Machine.",
    )

    st.markdown(
        f'<div class="panel"><h3>Apa yang dilakukan sistem ini?</h3>'
        f"<p>{K.PURPOSE}</p><p class=\"muted\">{K.NOT_FOR}</p></div>",
        unsafe_allow_html=True,
    )

    if artifacts:
        _, scaler, classes = artifacts
        cols = st.columns(3)
        with cols[0]:
            metric_card("Jumlah kelas", str(len(classes)), ", ".join(classes))
        with cols[1]:
            metric_card("Jumlah fitur", str(n_features(scaler)), "32 HSV + 16 GLCM")
        with cols[2]:
            metric_card("Model", "SVM", "Support Vector Machine")
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    else:
        st.error("File model belum lengkap. Periksa kembali folder model/.")

    st.markdown("### Cara menggunakan")
    items = "".join(f"<li><b>{t}.</b> {d}</li>" for t, d in K.HOW_TO_USE)
    st.markdown(f'<div class="panel"><ol>{items}</ol></div>', unsafe_allow_html=True)

    st.markdown("### Alur analisis")
    for col, (num_, title, desc) in zip(st.columns(4, gap="small"), PIPELINE_STEPS):
        with col:
            st.markdown(
                f'<div class="process-card"><div class="eyebrow">{num_}</div>'
                f"<h3>{title}</h3><p>{desc}</p></div>",
                unsafe_allow_html=True,
            )
    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    st.markdown("### Mengenal tiga jenis batu")
    st.markdown(
        card_grid([profile_html(p) for p in K.CLASS_PROFILES], 3),
        unsafe_allow_html=True,
    )

    ev = EVALUATION
    st.info(
        f"Pada pengujian dengan {ev['test_count']} citra, sistem mencapai akurasi "
        f"**{pct(ev['test_accuracy'])}**. Lihat menu **Evaluasi Model** untuk rinciannya, "
        "atau pilih **Klasifikasi** untuk mencoba gambar baru."
    )


# --------------------------- Halaman: Klasifikasi ---------------------------
def page_klasifikasi():
    hero(
        "Klasifikasi Citra Batu Akik",
        "Unggah gambar untuk menjalankan segmentasi ROI, ekstraksi 48 fitur, standardisasi, "
        "dan prediksi SVM.",
    )
    if not artifacts:
        st.error("Model tidak dapat dimuat. Pastikan ketiga file .pkl tersedia di folder model/.")
        st.stop()

    model, scaler, classes = artifacts
    uploaded = st.file_uploader("Pilih gambar batu akik", type=IMAGE_EXTENSIONS)

    if not uploaded:
        st.markdown("### Panduan foto yang baik")
        st.markdown(tips_html(), unsafe_allow_html=True)
        st.info(
            "Setelah foto diunggah, sistem menampilkan hasil segmentasi terlebih dahulu. "
            "Klasifikasi baru dijalankan saat tombol diklik."
        )
        return

    with st.expander("Panduan foto yang baik"):
        st.markdown(tips_html(), unsafe_allow_html=True)

    image, roi = process_image(uploaded.getvalue())
    if image is None:
        st.error("File gambar tidak dapat dibaca. Pastikan formatnya JPG, PNG, BMP, atau TIFF.")
        st.stop()

    left, right = st.columns(2)
    with left:
        st.markdown("#### Gambar asli")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width="stretch")
    with right:
        st.markdown("#### Hasil segmentasi ROI")
        if roi is not None:
            st.image(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), width="stretch")
            st.caption(K.ROI_CAPTION)
        else:
            st.warning(K.SEGMENTATION_FAILED)

    if roi is None or not st.button("✦ Klasifikasikan gambar", width="stretch"):
        return

    try:
        feature = extract_features(roi).reshape(1, -1)
        expected = n_features(scaler)
        if feature.shape[1] != expected:
            st.error(
                f"Jumlah fitur tidak cocok: gambar menghasilkan {feature.shape[1]}, "
                f"sedangkan scaler mengharapkan {expected}."
            )
            return
        result = predict_with_confidence(model, scaler, classes, feature)
    except Exception as exc:
        st.error(f"Proses klasifikasi gagal: {exc}")
        return

    st.markdown(result_panel_html(result), unsafe_allow_html=True)
    show_confidence_guidance(result)

    note = class_row_note(result["label"])
    if note:
        st.markdown(f"**Rekam jejak kelas ini.** {note}")
    st.warning(K.DISCLAIMER)



# --------------------------- Halaman: Evaluasi ---------------------------
def page_evaluasi():
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    hero(
        "Evaluasi Performa Model",
        "Hasil pengujian model SVM pada data uji yang tidak dilihat model saat pelatihan"
    )
    ev = EVALUATION
    ds = K.DATASET
    gs = K.GRIDSEARCH
    classes = ev["classes"]
    cm = np.asarray(ev["confusion_matrix"])

    text_color = "#193D2D"
    base_font = dict(family="DM Sans", size=13, color=text_color)

    # --- Ringkasan
    m1, m2, m3 = st.columns(3)
    with m1:
        metric_card("Test accuracy", pct(ev["test_accuracy"]), f"Data uji · {ev['test_count']} citra")
    with m2:
        metric_card("Cross-validation", pct(ev["cv_accuracy"]), f"{gs['folds']}-fold CV setelah optimasi")
    with m3:
        metric_card("Train accuracy", pct(ev["train_accuracy"]), "Data latih")

    # --- Dataset
    st.markdown("### Dataset dan pembagian data")
    pc, tr = ds["per_class"], ds["train_per_class"]
    st.write(
        f"Sebanyak {ds['collected']} citra primer dikumpulkan (150 per kelas). "
        f"{ds['failed']} citra Garut gagal disegmentasi dan dikeluarkan, sehingga "
        f"{ds['total']} citra diproses: Bacan {pc['Bacan']}, Garut {pc['Garut']}, dan "
        f"Sungai Dareh {pc['Sungai Dareh']}. Data dibagi dengan perbandingan {ds['split']} "
        "menjadi data latih (untuk melatih model) dan data uji (untuk mengukur performa "
        "pada data baru)."
    )
    d1, d2, d3 = st.columns(3)
    with d1:
        metric_card(
            "Total citra diproses",
            str(ds["total"]),
            f"{ds['collected']} dikumpulkan · {ds['failed']} gagal segmentasi",
        )
    with d2:
        metric_card(
            "Data latih",
            str(ds["train"]),
            f"80% · Garut {tr['Garut']}, lainnya {tr['Bacan']}",
        )
    with d3:
        metric_card("Data uji", str(ds["test"]), f"20% · {ds['test_per_class']} per kelas")
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # --- Pemilihan kernel dan parameter
    st.markdown("### Pemilihan kernel dan parameter")
    best_kernel = max(K.KERNELS, key=lambda t: t[1])
    rbf_default = dict(K.KERNELS)["RBF"]
    st.write(
        "Empat kernel SVM dibandingkan dengan parameter bawaan (C = 1, gamma = scale) "
        f"memakai {gs['folds']}-fold cross-validation. Kernel **{best_kernel[0]}** menghasilkan "
        f"akurasi tertinggi ({pct(best_kernel[1])}), lalu parameternya dioptimasi dengan "
        "GridSearch."
    )
    colors = ["#16865E" if n == best_kernel[0] else "#A3D9B1" for n, _ in K.KERNELS]
    fig_k = go.Figure(
        go.Bar(
            x=[n for n, _ in K.KERNELS],
            y=[v * 100 for _, v in K.KERNELS],
            marker_color=colors,
            text=[pct(v) for _, v in K.KERNELS],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    fig_k.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=base_font,
        dragmode=False,
        yaxis=dict(title="CV accuracy (%)", range=[0, 100], gridcolor="#E5EEE8",
                   zeroline=False, fixedrange=True, automargin=True),
        xaxis=dict(showgrid=False, fixedrange=True, automargin=True),
        margin=dict(l=10, r=10, t=30, b=10),
        bargap=0.35,
        height=320,
    )
    st.plotly_chart(fig_k, width="stretch", config=PLOT_CONFIG)

    gamma_txt = str(gs["gamma"]).replace(".", ",")
    st.markdown(
        f'<div class="panel"><h3>Hasil GridSearch (kernel {gs["kernel"]})</h3>'
        '<div class="kv-rows">'
        '<div class="kv"><span class="kv-key">Parameter terbaik</span>'
        f'<span class="kv-val">C = {gs["C"]}, gamma = {gamma_txt}</span></div>'
        '<div class="kv"><span class="kv-key">Pencarian</span>'
        f'<span class="kv-val">{gs["candidates"]} kandidat × {gs["folds"]} fold = '
        f'{gs["fits"]} pelatihan</span></div>'
        '<div class="kv"><span class="kv-key">CV accuracy terbaik</span>'
        f'<span class="kv-val">{pct(gs["best_cv"])}</span></div>'
        "</div>"
        f"<p>Optimasi menaikkan CV accuracy dari {pct(rbf_default)} (parameter bawaan) menjadi "
        f"{pct(gs['best_cv'])}.</p></div>",
        unsafe_allow_html=True,
    )

    # --- Metrik per kelas
    st.markdown("### Metrik per kelas")
    df = pd.DataFrame(
        [
            {
                "Kelas": cls,
                "Precision": ev["report"][cls]["precision"],
                "Recall": ev["report"][cls]["recall"],
                "F1-score": ev["report"][cls]["f1-score"],
                "Support": ev["report"][cls]["support"],
            }
            for cls in classes
        ]
    )

    cell_pad = "8px 12px"
    styled_df = (
        df.style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1-score": "{:.2f}"})
        .set_properties(
            **{
                "background-color": "#FFFFFF",
                "color": text_color,
                "border": "1px solid #DCE9E0",
                "padding": cell_pad,
                "font-size": TABLE_FONT_SIZE,
                "text-align": "center",
            }
        )
        .set_table_styles(
            [
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#E8F4EC"),
                        ("color", text_color),
                        ("font-weight", "700"),
                        ("text-align", "center"),
                        ("padding", cell_pad),
                        ("font-size", TABLE_FONT_SIZE),
                        ("border", "1px solid #DCE9E0"),
                    ],
                },
                {"selector": "td:first-child", "props": [("text-align", "left"), ("font-weight", "600")]},
                {"selector": "table", "props": [("width", "100%"), ("border-collapse", "collapse")]},
            ]
        )
    )
    # Ukuran font dipaksa lewat CSS (!important) agar berlaku di semua versi Streamlit
    st.markdown(
        "<style>"
        "[data-testid='stTable'] table, [data-testid='stTable'] table *, "
        ".stTable table, .stTable table * "
        f"{{ font-size: {TABLE_FONT_SIZE} !important; }}"
        "</style>",
        unsafe_allow_html=True,
    )
    st.table(styled_df)

    with st.expander("Apa arti precision, recall, dan F1-score?"):
        for term, desc in K.METRIC_GLOSSARY:
            st.markdown(f"**{term}.** {desc}")

    chart_df = df.melt(
        id_vars="Kelas",
        value_vars=["Precision", "Recall", "F1-score"],
        var_name="Metrik",
        value_name="Skor",
    )
    fig = px.bar(
        chart_df,
        x="Kelas",
        y="Skor",
        color="Metrik",
        barmode="group",
        text="Skor",
        template="plotly_white",
        color_discrete_sequence=["#16865E", "#52B788", "#A3D9B1"],
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside",
                      cliponaxis=False, textfont_size=11)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=base_font,
        dragmode=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    title_text="", bgcolor="rgba(255,255,255,0)"),
        xaxis=dict(showgrid=False, zeroline=False, title_text="", fixedrange=True, automargin=True),
        yaxis=dict(title_text="Skor", range=[0, 1.12], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                   gridcolor="#E5EEE8", zeroline=False, fixedrange=True, automargin=True),
        margin=dict(l=10, r=10, t=50, b=10),
        bargap=0.25,
        bargroupgap=0.05,
        height=380,
    )
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

    # --- Confusion matrix
    st.markdown("### Confusion matrix")
    worst = min(classes, key=lambda c: ev["report"][c]["recall"])
    wi = classes.index(worst)
    row = cm[wi]
    others = " dan ".join(
        f"{int(row[j])} ditebak {classes[j]}" for j in range(len(classes)) if j != wi
    )
    st.write(
        "Baris menunjukkan kelas sebenarnya dan kolom menunjukkan tebakan model. Angka pada "
        f"diagonal adalah tebakan yang benar. Contoh, pada baris {worst}: {int(row[wi])} citra "
        f"ditebak benar, {others}."
    )
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=classes,
            y=classes,
            colorscale=[[0, "#EAF5EE"], [0.5, "#A3D9B1"], [1, "#16865E"]],
            showscale=False,          # angka sudah tertulis di setiap sel
            xgap=3,
            ygap=3,
            hovertemplate="Sebenarnya: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    # Angka per sel: putih pada sel gelap, gelap pada sel terang (agar selalu terbaca)
    threshold = cm.max() / 2
    for i, actual in enumerate(classes):
        for j, predicted in enumerate(classes):
            fig_cm.add_annotation(
                x=predicted, y=actual, text=str(int(cm[i, j])), showarrow=False,
                font=dict(size=14, family="DM Sans",
                          color="#FFFFFF" if cm[i, j] > threshold else text_color),
            )
    fig_cm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=base_font,
        dragmode=False,
        xaxis=dict(title=dict(text="Prediksi model"), side="bottom",
                   fixedrange=True, automargin=True, constrain="domain"),
        yaxis=dict(title=dict(text="Kelas sebenarnya"), autorange="reversed",
                   fixedrange=True, automargin=True, scaleanchor="x", constrain="domain"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=430,
    )
    st.plotly_chart(fig_cm, width="stretch", config=PLOT_CONFIG)

    # --- Interpretasi (dihitung dari angka di EVALUATION)
    st.markdown("### Rangkuman Hasil")
    rec = {c: ev["report"][c]["recall"] for c in classes}
    best = max(rec, key=rec.get)
    gap = (ev["train_accuracy"] - ev["test_accuracy"]) * 100
    conf = top_confusions(3)

    points = [
        f"**{best}** paling mudah dikenali (recall {pct(rec[best], 0)}), sedangkan "
        f"**{worst}** paling sulit (recall {pct(rec[worst], 0)}).",
        f"Akurasi latih ({pct(ev['train_accuracy'])}) dan akurasi uji ({pct(ev['test_accuracy'])}) "
        f"hanya berselisih {num(gap)} poin, sehingga model tidak menunjukkan overfitting yang berarti.",
        f"Akurasi uji dan cross-validation ({pct(ev['cv_accuracy'])}) berdekatan, yang "
        "menandakan performa cukup stabil.",
    ]
    if conf:
        points.append(
            "Kesalahan yang paling sering: "
            + "; ".join(f"{a} dikenali sebagai {b} ({n} citra)" for a, b, n in conf)
            + "."
        )
    for p in points:
        st.markdown(f"- {p}")

    if worst == "Garut":
        gi = classes.index("Garut")
        errors_total = int(cm.sum() - np.trace(cm))
        errors_garut = int(cm[gi].sum() + cm[:, gi].sum() - 2 * cm[gi, gi])
        st.info(
            f"**Mengapa Garut paling sulit?** Dari {errors_total} kesalahan pada data uji, "
            f"{errors_garut} melibatkan Garut. Berdasarkan analisis penelitian, histogram HSV "
            "Garut berada di antara karakteristik Bacan dan Sungai Dareh sehingga sebarannya "
            "saling tumpang tindih. Variasi warna Garut yang luas juga terlihat pada dua citra "
            "yang gagal disegmentasi: batunya didominasi cokelat, krem, dan kekuningan, dengan "
            "hijau kebiruan hanya di sebagian kecil tepi batu."
        )


# --------------------------- Halaman: Tentang ---------------------------
def page_tentang():
    hero(
        "Tentang Metode Penelitian",
        "Latar belakang, alasan pemilihan metode, alur kerja, dan keterbatasan sistem.",
    )

    st.markdown("### Latar belakang dan tujuan")
    st.write(K.BACKGROUND)

    st.markdown("### Mengapa warna dan tekstur?")
    hsv_panel = (
        '<div class="panel"><h3>HSV · 32 fitur</h3>'
        '<p class="muted">Histogram Hue 16 bin dan Saturation 16 bin.</p>'
        f"<p>{K.WHY_HSV}</p></div>"
    )
    glcm_panel = (
        '<div class="panel"><h3>GLCM · 16 fitur</h3>'
        '<p class="muted">Contrast, Correlation, Energy, Homogeneity pada 0°, 45°, 90°, 135°.</p>'
        f"<p>{K.WHY_GLCM}</p></div>"
    )
    st.markdown(card_grid([hsv_panel, glcm_panel], 2), unsafe_allow_html=True)

    st.markdown("### Alur kerja sistem")
    flow = '<span class="flow-arrow">→</span>'.join(
        f'<span class="flow-step">{s}</span>' for s in K.FLOW_STEPS
    )
    st.markdown(f'<div class="flow">{flow}</div>', unsafe_allow_html=True)
    with st.expander("Detail teknis"):
        for line in K.TECH_DETAILS:
            st.markdown(f"- {line}")

    st.markdown("### Keterbatasan sistem")
    for title, desc in K.LIMITATIONS:
        st.markdown(f"- **{title}.** {desc}")
    st.warning(
        "Hasil klasifikasi dipengaruhi oleh kualitas citra, pencahayaan, posisi objek, dan "
        "kesesuaian karakteristik gambar dengan dataset penelitian."
    )

    fa = K.FAILURE_ANALYSIS
    with st.expander("Analisis dua citra yang gagal disegmentasi"):
        st.write(fa["intro"])
        for i, step in enumerate(fa["steps"], start=1):
            st.markdown(f"{i}. {step}")
        st.markdown(fa["cause"])
        st.caption(fa["scope"])

    identity = {k: v for k, v in K.PENELITI.items() if v}
    if identity:
        st.markdown("### Identitas penelitian")
        st.markdown(
            '<div class="panel">'
            + "".join(f'<div class="kv"><span class="kv-key">{k}</span>{v}</div>' for k, v in identity.items())
            + "</div>",
            unsafe_allow_html=True,
        )


# --------------------------- Router ---------------------------
PAGES = {
    "Beranda": page_beranda,
    "Klasifikasi": page_klasifikasi,
    "Evaluasi Model": page_evaluasi,
    "Tentang Sistem": page_tentang,
}

PAGES[render_sidebar()]()