"""Fashion-MNIST Clustering Explorer (Streamlit).

Needs results.npz (embeddings, cluster labels and the metrics table exported from
the project notebook) in the same folder, so nothing slow has to be recomputed.
"""
import gzip
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

SEED, N_SAMPLES = 42, 10_000          # same values as the notebook
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
RESULTS_FILE = Path(__file__).parent / "results.npz"

st.set_page_config(page_title="Fashion-MNIST Clustering Explorer", layout="wide")


# ---------------- Data loading (runs once, then cached) ----------------
def download_idx(filename, offset):
    with urllib.request.urlopen(BASE_URL + filename, timeout=60) as response:
        raw = response.read()
    return np.frombuffer(gzip.decompress(raw), dtype=np.uint8, offset=offset)


@st.cache_resource(show_spinner="Downloading Fashion-MNIST (first run only)...")
def load_data():
    """Rebuild exactly the same 10,000-image sample and scaling as the notebook."""
    X_full = np.vstack([download_idx(f"{p}-images-idx3-ubyte.gz", 16).reshape(-1, 784) for p in ("train", "t10k")])
    y_full = np.concatenate([download_idx(f"{p}-labels-idx1-ubyte.gz", 8) for p in ("train", "t10k")])

    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.where(y_full == c)[0], N_SAMPLES // 10, replace=False) for c in range(10)])
    rng.shuffle(idx)

    # Images from the official test set (index 60000+) that are NOT in our sample
    unseen = np.setdiff1d(np.arange(60_000, 70_000), idx)
    scale = lambda i: X_full[i].astype(np.float32) / 255.0
    return scale(idx), y_full[idx].astype(int), scale(unseen), y_full[unseen].astype(int)


@st.cache_resource
def load_results():
    with np.load(RESULTS_FILE) as f:
        return {key: f[key] for key in f.files}


# ---------------- Clustering and metrics ----------------
@st.cache_data(show_spinner="Clustering...")
def get_labels(space, algo, k):
    """Use the notebook's saved labels; only K-Means with k != 10 is computed live."""
    results = load_results()
    if algo == "K-Means" and k != 10:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED)
        return model.fit_predict(results[f"emb_{space}"])
    saved_name = "K-means++" if algo == "K-Means" else algo
    return results[f"lab_{space}_{saved_name}"].astype(int)


@st.cache_data(show_spinner="Computing metrics...")
def get_metrics(space, algo, k):
    Z = load_results()[f"emb_{space}"]
    y = load_data()[1]
    labels = get_labels(space, algo, k)
    keep = labels != -1                                   # DBSCAN noise is -1
    silhouette = np.nan
    if len(np.unique(labels[keep])) >= 2:
        silhouette = silhouette_score(Z[keep], labels[keep],
                                      sample_size=min(5000, int(keep.sum())), random_state=SEED)
    return {"Silhouette": silhouette,
            "ARI": adjusted_rand_score(y, labels),
            "NMI": normalized_mutual_info_score(y, labels),
            "Clusters": len(np.unique(labels[keep])),
            "Noise": 1 - keep.mean()}


def prepare_upload(file):
    """Turn any picture into the Fashion-MNIST format: 28x28, grey, light item on black."""
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")          # fill transparent areas
    img = Image.alpha_composite(white, img).convert("L")
    a = np.asarray(img)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if border.mean() > 127:                               # light background: invert
        img = ImageOps.invert(img)
    img = ImageOps.pad(img, (max(img.size),) * 2, color=0)
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32).ravel() / 255.0


def to_picture(vector):
    return Image.fromarray((vector.reshape(28, 28) * 255).astype(np.uint8)).resize((112, 112), Image.Resampling.NEAREST)


# ---------------- Page ----------------
st.title("Fashion-MNIST Clustering Explorer")
st.caption("10,000 images (1,000 per class), 784 pixel features. Pick a method in the sidebar.")

if not RESULTS_FILE.exists():
    st.error("results.npz is missing. Put it in the same folder as app.py (export it from the notebook).")
    st.stop()

X, y, X_unseen, y_unseen = load_data()
results = load_results()
if not np.array_equal(results["y"], y):
    st.error("results.npz does not match this 10,000-image sample. Export it again from the notebook.")
    st.stop()

# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
method = st.sidebar.selectbox("Dimensionality reduction", ["UMAP", "PCA", "t-SNE"])
key = "tSNE" if method == "t-SNE" else method
if method == "t-SNE":
    dims = 2
    st.sidebar.caption("t-SNE is available in 2D only.")
else:
    dims = st.sidebar.radio("Cluster in", [50, 2], format_func=lambda d: f"{d} dimensions")
algo = st.sidebar.selectbox("Clustering method", ["K-Means", "Hierarchical", "DBSCAN"])
k = st.sidebar.slider("Number of clusters (K-Means only)", 5, 15, 10, disabled=algo != "K-Means")
color_by = st.sidebar.radio("Colour the plot by", ["Cluster", "True class"])

space = f"{key}-{dims}"
labels = get_labels(space, algo, k)
m = get_metrics(space, algo, k)

# ---------------- Metrics ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Silhouette Score", "n/a" if np.isnan(m["Silhouette"]) else f"{m['Silhouette']:.3f}",
          help="Cluster separation, -1 to 1. Measured in the space used for clustering.")
c2.metric("ARI", f"{m['ARI']:.3f}", help="Agreement with true classes. 0 = random, 1 = perfect.")
c3.metric("NMI", f"{m['NMI']:.3f}", help="Shared information with true classes, 0 to 1.")
c4.metric("Clusters found", m["Clusters"],
          help="Hierarchical is fixed at 10. DBSCAN chooses the number itself.")
if algo == "DBSCAN":
    st.caption(f"DBSCAN marked {m['Noise']:.1%} of points as noise (grey). Silhouette ignores them.")

# ---------------- Interactive scatter plot ----------------
xy = results[f"emb_{key}-2"]
names = np.array(CLASS_NAMES)
if color_by == "Cluster":
    colour = np.where(labels == -1, "noise", labels.astype(str))
    order = [str(i) for i in np.unique(labels) if i != -1] + ["noise"]
else:
    colour, order = names[y], CLASS_NAMES
frame = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], color_by: colour,
                      "True class": names[y], "Cluster id": labels})
fig = px.scatter(frame, x="x", y="y", color=color_by, category_orders={color_by: order},
                 color_discrete_sequence=px.colors.qualitative.Alphabet,
                 color_discrete_map={"noise": "lightgrey"},
                 hover_data={"x": False, "y": False, "True class": True, "Cluster id": True},
                 render_mode="webgl", height=600)
fig.update_traces(marker_size=4)
fig.update_xaxes(visible=False)
fig.update_yaxes(visible=False)
st.plotly_chart(fig)
if dims == 50:
    st.caption(f"Clusters were computed in {method} 50D and are drawn on the {method} 2D map.")

# ---------------- Try an image ----------------
st.header("Which cluster does an image belong to?")
source = st.radio("Image source", ["Random test image", "Upload an image"], horizontal=True)
query, true_name = None, None

if source == "Random test image":
    if st.button("Pick another image") or "test_id" not in st.session_state:
        st.session_state.test_id = int(np.random.randint(len(X_unseen)))
    query = X_unseen[st.session_state.test_id]
    true_name = CLASS_NAMES[y_unseen[st.session_state.test_id]]
else:
    file = st.file_uploader("Upload one clothing item on a plain background", type=["png", "jpg", "jpeg"])
    if file is not None:
        try:
            query = prepare_upload(io.BytesIO(file.getvalue()))
        except Exception:
            st.error("This file could not be read as an image.")

if query is not None:
    # A new image is assigned by majority vote of its 15 nearest images in pixel space.
    # This works for every method (t-SNE cannot project new points).
    distance = np.linalg.norm(X - query, axis=1)
    nearest = np.argsort(distance)
    values, counts = np.unique(labels[nearest[:15]], return_counts=True)
    cluster = int(values[counts.argmax()])

    left, right = st.columns([1, 4])
    left.image(to_picture(query), caption=f"Input (true: {true_name})" if true_name else "Input, as the model sees it")
    if cluster == -1:
        right.warning("DBSCAN treats the region around this image as noise, so it has no cluster.")
    else:
        members = y[labels == cluster]
        main_class = np.bincount(members, minlength=10).argmax()
        right.success(f"Assigned to cluster {cluster} ({counts.max()} of 15 neighbours agree)")
        right.write(f"This cluster has {len(members):,} images. The most common class is "
                    f"**{CLASS_NAMES[main_class]}** ({np.mean(members == main_class):.0%}).")
        st.subheader("5 most similar images from the same cluster")
        similar = nearest[labels[nearest] == cluster][:5]
        for column, i in zip(st.columns(5), similar):
            column.image(to_picture(X[i]), caption=CLASS_NAMES[y[i]])

# ---------------- Comparison table ----------------
st.header("Comparison of all methods")
table = pd.DataFrame(json.loads(str(results["table"])))
st.dataframe(table.sort_values("ARI", ascending=False).round(3), hide_index=True)
st.caption("Fixed results from the notebook (K = 10, K-means++). 'Original' means raw 784D pixels. "
           "'Total (s)' is reduction plus clustering time on the machine that ran the notebook.")
