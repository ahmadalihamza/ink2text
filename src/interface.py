import base64
import hashlib
from html import escape
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from .config import MODELS, ROOT
from .dataset import load_manifest, statistics
from .evaluation import read_result
from .inference import Recognizer, discover_models
from .preprocessing import load_image, preprocess

CHECKPOINTS = ROOT / "checkpoints"
BUNDLED_CHECKPOINTS = ROOT / "assets/models"
SYNTHETIC_STATS = ROOT / "experiments/public/synthetic/data-statistics.json"
SAMPLES = ROOT / "assets/samples"


@st.cache_resource(show_spinner=False)
def loaded(folder, run):
    return Recognizer(folder)


@st.cache_data(show_spinner=False)
def dataset_view(path, version):
    manifest, splits = load_manifest(path)
    return statistics(manifest, splits), splits["test"][:4]


@st.cache_data(show_spinner=False)
def read_csv(path, version):
    return pd.read_csv(path, keep_default_na=False, dtype={
        "reference": str, "prediction": str, "writer": str, "id": str, "path": str,
    })


def heading(title, description):
    st.html(f'<div class="lab-heading"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')


def sorted_models(neural=False):
    installed = {}
    for directory in (BUNDLED_CHECKPOINTS, CHECKPOINTS):
        for folder, metadata in discover_models(directory):
            identity = (metadata["dataset"], metadata["profile"], metadata["model"])
            installed[identity] = (folder, metadata)
    entries = list(installed.values())
    if neural:
        entries = [(folder, meta) for folder, meta in entries if meta["model"] != "baseline"]
    profile_order = {"full": 0, "quick": 1, "development": 2, "smoke": 3}
    return sorted(entries, key=lambda item: (
        item[1]["dataset"] != "iam", profile_order.get(item[1]["profile"], 9),
        item[1]["model"] != "cnn_bilstm", item[1]["model"],
    ))


def label(metadata):
    return f"{MODELS[metadata['model']]} · {metadata['dataset'].upper()} / {metadata['profile']}"


def short_name(item):
    return MODELS[item["model"]]


def choose_model(entries, key):
    if not entries:
        st.info("No trained checkpoints are available. Open Training & Analytics for the training commands.")
        return None
    return st.selectbox("Recognition model", entries, format_func=lambda pair: label(pair[1]), key=key)


def results(folder, info):
    scope = "private" if info["dataset"] == "iam" else "public"
    return read_result(folder, info, ROOT / "experiments" / scope)


def support_notice(metadata):
    if metadata["dataset"] == "synthetic":
        st.warning("This checkpoint learned from font-rendered words. Its performance on real handwriting has yet to be measured.")


def put_chart(figure, height=310):
    figure.update_layout(template="plotly_dark", height=height, margin=dict(l=16, r=20, t=26, b=22),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#111e31",
                         font_color="#d7e5f7")
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def gallery_files():
    files = sorted(SAMPLES.glob("*.png"))
    if not files:
        files = sorted((ROOT / "data/synthetic/images/patrickhand").glob("*.png"))[:4]
    return files


def format_gallery(path):
    return path.stem.replace("_", " ").title() if path.parent == SAMPLES else path.stem


def dashboard(recognition_page):
    gallery = gallery_files()
    paper = ""
    if gallery:
        photo = base64.b64encode(gallery[0].read_bytes()).decode("ascii")
        paper = ('<figure class="lab-paper"><img alt="A sample word rendered in a handwriting font" '
                 f'src="data:image/png;base64,{photo}"><small>Synthetic sample</small></figure>')
    st.html('<div class="lab-hero"><div class="lab-hero-content">'
            '<div class="lab-kicker">ENGLISH WORD RECOGNITION</div>'
            '<h1>From handwriting<br>to <span>editable text</span></h1>'
            '<p>Recognize a cropped English word and explore how the models read it.</p>'
            f'</div>{paper}</div>')
    if st.button("Open recognition workspace", type="primary", icon=":material/arrow_forward:"):
        st.switch_page(recognition_page)
    models = sorted_models(neural=True)
    if models:
        folder, meta = models[0]
        _, report = results(folder, meta)
        st.markdown(f"**Active neural model** · {label(meta)}")
        support_notice(meta)
        row = st.columns(4)
        row[0].metric("Neural checkpoints", len(models))
        for column, title, key in zip(row[1:], ("Word accuracy", "Character error rate", "Word error rate"),
                                      ("accuracy", "cer", "wer")):
            column.metric(title, f"{report[key]:.1%}" if report else "Pending")
        if report:
            st.caption(f"Measured on {report['samples']:,} held-out {meta['dataset']} images.")
    else:
        st.info("Neural checkpoint pending. Prepare a dataset and train a model to enable recognition.")
    st.subheader("Recognition workflow")
    descriptions = (("Image", "Upload one word and crop the region if needed."),
                    ("Neural network", "A CNN extracts strokes and an LSTM models their order."),
                    ("Editable text", "CTC decodes the character sequence for review and export."))
    for column, (name, detail) in zip(st.columns(3), descriptions):
        column.html(f'<div class="lab-step"><strong>{name}</strong><span>{detail}</span></div>')
    st.subheader("Dataset inspection")
    dataset_inspection()


def dataset_inspection():
    manifests = {kind: ROOT / "data" / kind / "manifest.json" for kind in ("iam", "synthetic")}
    ready = [kind for kind, path in manifests.items()
             if path.is_file() or (kind == "synthetic" and SYNTHETIC_STATS.is_file())]
    if not ready:
        st.info("No prepared dataset is available. Run the dataset preparation command from the README.")
        return
    kind = st.selectbox("Dataset", ready, format_func=str.upper, key="inspect_dataset")
    manifest = manifests[kind]
    try:
        if manifest.is_file():
            overview, samples = dataset_view(manifest.parent, manifest.stat().st_mtime_ns)
            thumbnails = [(manifest.parent / sample.path, sample.label) for sample in samples]
        else:
            overview = json.loads(SYNTHETIC_STATS.read_text(encoding="utf-8"))
            thumbnails = [(file, file.stem) for file in gallery_files()[:4]]
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Dataset inspection failed. {exc}")
        return
    summary = st.columns(3)
    summary[0].metric("Usable samples", f"{overview['total']:,}")
    summary[1].metric("Writers" if kind == "iam" else "Font families", overview["writers"])
    summary[2].metric("Excluded records", sum(overview["invalid"].values()))
    st.dataframe(pd.DataFrame.from_dict(overview["splits"], orient="index"), width="stretch")
    with st.expander("Character counts, word lengths and sample images"):
        left, right = st.columns(2)
        for column, key, axis in ((left, "characters", "Character"), (right, "word_lengths", "Word length")):
            with column:
                values = overview[key]
                chart = px.bar(x=list(values), y=list(values.values()), labels={"x": axis, "y": "Count"})
                if key == "characters":
                    chart.update_xaxes(type="category")
                put_chart(chart)
        for column, (image, caption) in zip(st.columns(4), thumbnails):
            if image.is_file():
                column.image(str(image), caption=caption)
        if overview["invalid"]:
            st.json(overview["invalid"])


def input_image(key):
    gallery = gallery_files()
    modes = ["Upload image", "Synthetic sample"] if gallery else ["Upload image"]
    mode = st.radio("Image source", modes, horizontal=True, key=f"{key}_source")
    if mode == "Synthetic sample":
        file = st.selectbox("Sample word", gallery, format_func=format_gallery, key=f"{key}_gallery")
        return file.read_bytes()
    st.caption("The app server processes uploads in memory. On the hosted demo, use a sample or an image you can share.")
    version = st.session_state.get("workspace_version", 0) if key == "recognition" else 0
    upload = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"],
                              key=f"{key}_upload_{version}",
                              help="Use a single word in a PNG or JPEG image, up to 10 MB.")
    return upload.getvalue() if upload else None


def clear_recognition():
    for key in list(st.session_state.keys()):
        if key.startswith("recognition_"):
            del st.session_state[key]
    version = st.session_state.get("workspace_version", 0) + 1
    st.session_state["workspace_version"] = version
    st.session_state[f"recognition_text_{version}"] = ""


def crop_image(image):
    if not st.toggle("Crop to a word region", key="recognition_crop_enabled"):
        return image
    height, width = image.shape[:2]
    x0, x1 = st.slider("Left and right crop edges", 0, width, (0, width),
                       key=f"recognition_crop_x_{width}")
    y0, y1 = st.slider("Top and bottom crop edges", 0, height, (0, height),
                       key=f"recognition_crop_y_{height}")
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("The crop should be at least 2 × 2 pixels.")
    return image[y0:y1, x0:x1]


def reset_result_if_changed(source, model, text_key):
    signature = (hashlib.sha256(source.tobytes()).hexdigest(), source.shape, model)
    if st.session_state.get("recognition_signature") != signature:
        st.session_state["recognition_signature"] = signature
        st.session_state[text_key] = ""
        st.session_state.pop("recognition_latency", None)


def recognition():
    heading("Handwriting recognition", "Upload a cropped English word, run a model, and edit the transcription.")
    st.button("Clear workspace", icon=":material/restart_alt:", on_click=clear_recognition)
    version = st.session_state.get("workspace_version", 0)
    text_key = f"recognition_text_{version}"
    source_panel, target_panel = st.columns(2, gap="large")
    image = None
    with source_panel:
        st.subheader("Source image")
        raw = input_image("recognition")
        try:
            if raw:
                image = crop_image(load_image(raw))
                st.image(image, caption="Image submitted to the model")
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    with target_panel:
        st.subheader("Transcription")
        entry = choose_model(sorted_models(), "recognition_model")
        if entry:
            folder, meta = entry
            support_notice(meta)
            if image is not None:
                reset_result_if_changed(image, meta["run"], text_key)
            elif st.session_state.pop("recognition_signature", None) is not None:
                st.session_state[text_key] = ""
                st.session_state.pop("recognition_latency", None)
            if st.button("Recognize handwriting", type="primary",
                         disabled=image is None, icon=":material/bolt:"):
                try:
                    with st.spinner("Reading handwriting…"):
                        result = loaded(folder, meta["run"]).predict(image)
                    st.session_state[text_key] = result.text
                    st.session_state["recognition_latency"] = result.milliseconds
                except (ValueError, OSError, RuntimeError) as exc:
                    st.error(f"Recognition failed. {exc}")
        with st.container(key=f"recognition_editor_{version}"):
            text = st.text_area("Edit the transcription", key=text_key,
                                placeholder="The recognized text will appear here.", height=142,
                                help="Press Ctrl+Enter to apply edits before copying or downloading.")
        latency = st.session_state.get("recognition_latency")
        if latency is not None:
            st.caption(f"Model inference and preprocessing took {latency:.1f} ms. Check the text before reuse.")
            if not text:
                st.info("The transcription is empty. Try a clearer crop or another model.")
        if text:
            with st.expander("Copy text", expanded=True, icon=":material/content_copy:"):
                with st.container(key="transcription_copy"):
                    st.code(text, language=None, wrap_lines=True)
        st.download_button("Download TXT", data=text, file_name="ink2text.txt",
                           mime="text/plain; charset=utf-8", disabled=not text,
                           icon=":material/download:", on_click="ignore")


def matrix(title, data, x_label, y_label):
    st.markdown(f"**{title}**")
    figure = px.imshow(data, aspect="auto", labels={"x": x_label, "y": y_label},
                       color_continuous_scale="Tealgrn")
    put_chart(figure, 270)


def lab():
    heading("AI Processing Lab", "See the actual pixels, feature maps, recurrent states and CTC scores for one image.")
    left, right = st.columns(2, gap="large")
    with left:
        raw = input_image("lab")
    with right:
        entry = choose_model(sorted_models(neural=True), "lab_model")
        denoise = st.checkbox("Apply a light median filter to this preview")
    if not raw:
        st.info("Choose a synthetic sample or upload a handwriting image to start.")
        return
    try:
        if not entry:
            stages = preprocess(raw, denoise=denoise)
        else:
            folder, meta = entry
            stages, maps, sequence, states, probs, text = loaded(folder, meta["run"]).trace(raw, denoise)
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(str(exc))
        return
    st.subheader("Image preprocessing")
    instructions = [
        ("Original", stages.original, "Load and orient the uploaded image."),
        ("Grayscale", stages.grayscale, "Store one brightness value per pixel."),
        ("Resized ink", stages.resized, "Isolate strokes and preserve their proportions."),
        ("Padded", stages.padded, "Fit the resized ink into a fixed canvas."),
        ("Normalized", stages.normalized[..., 0], "Scale intensities to the range 0–1."),
    ]
    if denoise:
        instructions.insert(2, ("Median filter", stages.clean, "Reduce isolated pixel noise."))
    for column, (title, values, description) in zip(st.columns(len(instructions)), instructions):
        column.markdown(f"**{title}**")
        column.image(values, width="stretch")
        column.caption(description)
    if not entry:
        return
    support_notice(meta)
    st.subheader("CNN feature maps")
    st.caption("Each learned filter responds to a different local pattern. These six maps come from the first convolution block.")
    for i, column in enumerate(st.columns(min(6, maps.shape[-1]))):
        values = maps[..., i]
        column.image(values / max(values.max(), 1e-6), caption=f"Filter {i + 1}", width="stretch")
    a, b = st.columns(2)
    with a:
        matrix("Projected feature sequence", sequence.T, "Time step", "Projected feature")
    with b:
        matrix("LSTM state sequence", states.T, "Time step", "Hidden unit")
    st.caption("One time step corresponds to a band of image columns. A BiLSTM combines evidence from both directions.")
    st.subheader("CTC decoding")
    vocabulary = ("blank", *loaded(folder, meta["run"]).vocab.characters)
    figure = px.imshow(probs.T, y=vocabulary, aspect="auto",
                       labels=dict(x="Time step", y="Character class", color="Score"),
                       color_continuous_scale="Tealgrn")
    put_chart(figure, 400)
    top_ids = probs.argmax(axis=-1)
    st.code(" ".join(vocabulary[index] if index else "∅" for index in top_ids), language=None, wrap_lines=True)
    st.write(f"**Decoded text** · {text or '(empty)'}")
    st.caption("Greedy decoding collapses adjacent repeats and removes blank tokens. Scores describe time-step outputs.")


def comparison_page():
    heading("Model comparison", "Review the four experiment designs and compare results on matched test sets.")
    available = sorted_models()
    choices = list(dict.fromkeys((m["dataset"], m["profile"]) for _, m in available))
    selected = st.selectbox("Experiment", choices, format_func=lambda item: f"{item[0].upper()} / {item[1]}") if choices else None
    entries = {meta["model"]: (folder, meta) for folder, meta in available
               if (meta["dataset"], meta["profile"]) == selected}
    matched = {}
    signatures = set()
    for name, (path, meta) in entries.items():
        _, report = results(path, meta)
        if report:
            matched[name] = report
            signatures.add((report["dataset_signature"], report["test_signature"]))
    if len(signatures) > 1:
        st.error("Saved evaluations use different test sets. Re-evaluate the group before comparing results.")
        matched = {}
    rows = []
    for name, model_name in MODELS.items():
        row = {"Architecture": model_name, "Status": "Training pending"}
        if name in entries:
            _, meta = entries[name]
            row.update({"Status": "Checkpoint ready", "Parameters": meta["parameter_count"],
                        "Train (s)": round(meta["training_seconds"], 1)})
        if name in matched:
            metric = matched[name]
            row.update({"Status": "Evaluated", "Word accuracy": f"{metric['accuracy']:.1%}",
                        "CER": f"{metric['cer']:.1%}", "WER": f"{metric['wer']:.1%}",
                        "Latency (ms)": round(metric["mean_latency_ms"], 1)})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if selected and selected[0] == "synthetic":
        st.info("This development experiment uses held-out fonts. The IAM handwriting comparison is pending.")
    if matched:
        data = [{"Architecture": MODELS[name], "Metric": title, "Percent": report[key] * 100}
                for name, report in matched.items()
                for key, title in (("accuracy", "Accuracy"), ("cer", "CER"), ("wer", "WER"))]
        put_chart(px.bar(data, x="Architecture", y="Percent", color="Metric", barmode="group",
                          color_discrete_sequence=["#67dfec", "#3781d5", "#cf9cff"]), 360)
        st.caption(f"Each evaluated checkpoint used the same {next(iter(matched.values()))['samples']:,} test images.")
    if entries:
        st.subheader("Same-image predictions")
        raw = input_image("compare")
        if st.button("Compare predictions", disabled=not raw, type="primary"):
            try:
                image = load_image(raw)
                st.image(image, caption="Shared input")
                columns = st.columns(2)
                for i, (path, meta) in enumerate(entries.values()):
                    with columns[i % 2]:
                        with st.container(border=True):
                            prediction = loaded(path, meta["run"]).predict(image)
                            st.markdown(f"**{short_name(meta)}**")
                            st.write(prediction.text or "(empty)")
                            st.caption(f"{prediction.milliseconds:.1f} ms")
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(str(exc))


def analytics():
    heading("Training and analytics", "Inspect saved learning curves, checkpoints and character errors.")
    entry = choose_model(sorted_models(), "analytics_model")
    if entry:
        folder, meta = entry
        support_notice(meta)
        metrics = st.columns(3)
        metrics[0].metric("Parameters", f"{meta['parameter_count']:,}")
        metrics[1].metric("Checkpoint size", f"{meta['model_bytes'] / 1024:,.0f} KB")
        metrics[2].metric("Training time", f"{meta['training_seconds']:.1f} s")
        st.caption(f"{meta['checkpoint']} · {meta['device']}")
        formatted_splits = " · ".join(f"{name.title()} {count:,}"
                                      for name, count in meta["selected_counts"].items())
        st.caption(f"Samples selected for this run · {formatted_splits}")
        if meta.get("history"):
            data = pd.read_json(folder / meta["history"])
            st.subheader("Learning curves")
            put_chart(px.line(data, x="epoch", y=["loss", "val_loss"], markers=True,
                              labels={"value": "CTC loss", "variable": "Partition"}))
            if "learning_rate" in data:
                put_chart(px.line(data, x="epoch", y="learning_rate", markers=True,
                                  labels={"learning_rate": "Learning rate"}), 225)
            st.caption(f"Best validation checkpoint at epoch {meta['best_epoch']}. "
                       f"CTC exclusions: {meta['ctc_excluded']}.")
            with st.expander("Keras architecture"):
                st.code((folder / meta["architecture"]).read_text(encoding="utf-8"), language=None)
        else:
            st.caption(f"Baseline fit used {meta.get('isolated_glyphs', 0):,} isolated font glyphs.")
        destination, report = results(folder, meta)
        if report:
            errors(destination, report)
        else:
            st.info("Evaluation results for this checkpoint are pending.")
    with st.expander("Prepare data and train from the terminal", expanded=entry is None):
        st.code("python -m scripts.setup_dataset\n"
                "python -m scripts.train --model all --profile quick\n"
                "python -m scripts.evaluate --model all --profile quick", language="bash")
        st.caption("The README describes IAM registration, archive import and the separate synthetic workflow.")


def errors(destination, report):
    st.subheader("Aligned character errors")
    cells = st.columns(3)
    for column, kind in zip(cells, ("substitutions", "insertions", "deletions")):
        column.metric(kind.title(), f"{report[kind]:,}")
    pairs = pd.DataFrame(report["confusion"])
    if not pairs.empty:
        pairs = pairs.fillna("∅")
        grid = pairs.pivot_table(index="reference", columns="prediction", values="count",
                                 aggfunc="sum", fill_value=0)
        put_chart(px.imshow(grid, labels={"x": "Predicted", "y": "Reference", "color": "Count"},
                            aspect="auto", color_continuous_scale="Tealgrn"), 500)
        st.caption("∅ marks an insertion or deletion. The diagonal counts correct characters.")
        off_diagonal = pairs[(pairs["reference"] != pairs["prediction"])
                             & (pairs["reference"] != "∅") & (pairs["prediction"] != "∅")]
        if not off_diagonal.empty:
            st.markdown("**Most frequent substitutions**")
            st.dataframe(off_diagonal.head(8), hide_index=True, width="stretch")
    with st.expander("Per-character precision, recall and F1"):
        st.dataframe(pd.DataFrame.from_dict(report["per_character"], orient="index"), width="stretch")
    file = destination / "predictions.csv"
    if file.is_file():
        data = read_csv(file, file.stat().st_mtime_ns)
        matching = data["reference"] == data["prediction"]
        synthetic_root = ROOT / "data/synthetic"
        manifest = synthetic_root / "manifest.json"
        show_crop = (report["dataset"] == "synthetic" and manifest.is_file()
                     and json.loads(manifest.read_text(encoding="utf-8"))["signature"]
                     == report["dataset_signature"])
        for column, title, table in zip(st.columns(2), ("Correct examples", "Incorrect examples"),
                                        (data[matching], data[~matching])):
            with column:
                st.markdown(f"**{title}**")
                st.dataframe(table[["reference", "prediction", "writer"]].head(12),
                             hide_index=True, width="stretch")
                if show_crop and not table.empty:
                    example = table.iloc[0]
                    path = (synthetic_root / example["path"]).resolve()
                    if path.is_relative_to(synthetic_root) and path.is_file():
                        st.image(str(path), caption=f"Reference · {example['reference']}")
        counts = data.assign(exact=matching).groupby("writer")["exact"].agg(["count", "mean"])
        counts["mean"] = (counts["mean"] * 100).round(1)
        with st.expander("Performance by writer or font"):
            st.dataframe(counts.rename(columns={"count": "Words", "mean": "Word accuracy (%)"}),
                         width="stretch")


def about():
    heading("About Ink2Text AI", "Semester project for Artificial Neural Networks & Deep Learning.")
    credits = ROOT / "data/academic-credits.md"
    if credits.is_file():
        st.markdown(credits.read_text(encoding="utf-8"))
    st.markdown("""
**City University of Science & Information Technology, Peshawar**

Faculty of Computing and Numerical Sciences · CSC-342 · Fall 2026

### Problem and scope

Handwritten notes are difficult to search, edit and share. Ink2Text AI uses trained models to
transcribe one cropped English word at a time. The project compares a segmentation-based
HOG + SVM baseline with three TensorFlow/Keras CNN and LSTM models using CTC.

### Data and evaluation

IAM is the primary real-handwriting dataset. Each writer is kept in a single partition after
duplicate removal. The separate synthetic development experiment partitions images by font family.
The application reads benchmark results from saved evaluations tied to each checkpoint.

### Technology and privacy

The application uses Python, TensorFlow/Keras, OpenCV, scikit-learn, Streamlit and Plotly.
Inference runs where the app is hosted. A local run keeps processing on your computer.
The public demo receives uploads on the Streamlit server and processes them in memory.
Use synthetic samples or non-sensitive images in the public demo. Verify transcriptions before reuse.
Faint strokes, connected letters, poor lighting and unfamiliar writing styles can cause errors.

### References

- [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database)
- [Graves et al. on CTC](https://doi.org/10.1145/1143844.1143891)
- [Hochreiter and Schmidhuber on LSTM](https://doi.org/10.1162/neco.1997.9.8.1735)
- [Shi, Bai and Yao on CRNN](https://arxiv.org/abs/1507.05717)
""")
