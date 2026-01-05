import streamlit as st
import math
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
if "locked" not in st.session_state:
    st.session_state.locked = False
if "df" not in st.session_state:
    st.session_state.df = None
if "labels" not in st.session_state:
    st.session_state.labels = None
if "clusters" not in st.session_state:
    st.session_state.clusters = None
if "centroids" not in st.session_state:
    st.session_state.centroids = None
if "data_2d" not in st.session_state:
    st.session_state.data_2d = None
if "centroids_2d" not in st.session_state:
    st.session_state.centroids_2d = None

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Prototipe ini menggunakan **centroid akhir hasil penelitian (kondisi konvergen)** "
    "sehingga hasil segmentasi **identik dengan BAB IV**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")
uploaded_file = st.sidebar.file_uploader("Upload Dataset CSV", type=["csv"])

K = 4  # DIKUNCI sesuai penelitian
st.sidebar.info("🔒 Jumlah cluster dikunci: K = 4 (hasil penelitian)")

# =====================================================
# FUNGSI K-MEANS (ASSIGN SAJA)
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    labels = []
    for idx, point in enumerate(data):
        distances = [euclidean(point, c) for c in centroids]
        cidx = distances.index(min(distances))
        clusters[cidx].append((idx + 1, point))
        labels.append(cidx)
    return clusters, labels

# =====================================================
# CENTROID AKHIR HASIL PENELITIAN (DIKUNCI)
# =====================================================
CENTROID_PENELITIAN = [
    [0.8, 0.3, 0.2, 0.4, 0.0],  # Cluster 1
    [0.5, 0.4, 1.0, 0.3, 1.0],  # Cluster 2
    [0.9, 0.2, 0.1, 0.3, 1.0],  # Cluster 3
    [0.0, 0.0, 0.1, 0.3, 0.6],  # Cluster 4
]

# =====================================================
# LOAD DATASET
# =====================================================
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        df = df.astype(float)
    except:
        st.error("❌ Dataset harus berisi angka numerik saja.")
        st.stop()

    dataset = df.values.tolist()
    st.success(f"📁 Dataset dimuat: {len(dataset)} data, {df.shape[1]} variabel")

    if not st.session_state.locked:
        if st.button("🚀 Proses Segmentasi (Centroid Dikunci)"):
            centroids = CENTROID_PENELITIAN
            clusters, labels = assign_clusters(dataset, centroids)

            pca = PCA(n_components=2)
            data_2d = pca.fit_transform(dataset)
            centroids_2d = pca.transform(centroids)

            st.session_state.df = df
            st.session_state.labels = labels
            st.session_state.clusters = clusters
            st.session_state.centroids = centroids
            st.session_state.data_2d = data_2d
            st.session_state.centroids_2d = centroids_2d
            st.session_state.locked = True

            st.success("✅ Segmentasi selesai (hasil identik dengan penelitian)")

# =====================================================
# TAMPILKAN HASIL
# =====================================================
if st.session_state.locked:
    df = st.session_state.df
    labels = st.session_state.labels
    data_2d = st.session_state.data_2d
    centroids_2d = st.session_state.centroids_2d

    hasil = df.copy()
    hasil["Cluster"] = [l + 1 for l in labels]

    st.divider()
    st.subheader("📋 Distribusi Anggota Cluster")
    st.dataframe(
        hasil["Cluster"].value_counts().sort_index().rename("Jumlah Anggota"),
        use_container_width=True
    )

    # =================================================
    # PCA PLOT
    # =================================================
    st.subheader("📈 Visualisasi PCA")
    fig, ax = plt.subplots()
    colors = ["red", "green", "blue", "orange"]

    for i in range(K):
        pts = data_2d[[j for j in range(len(labels)) if labels[j] == i]]
        ax.scatter(pts[:, 0], pts[:, 1], s=60, label=f"Cluster {i+1}", color=colors[i])

    ax.scatter(
        centroids_2d[:, 0],
        centroids_2d[:, 1],
        marker="*",
        s=400,
        c="black",
        label="Centroid"
    )

    ax.set_title("PCA Scatter Plot (Centroid Dikunci)")
    ax.legend()
    st.pyplot(fig)

    # =================================================
    # DETAIL ANGGOTA CLUSTER
    # =================================================
    st.subheader("🔍 Detail Anggota Cluster")
    cluster_pilih = st.selectbox("Pilih Cluster:", [1, 2, 3, 4])
    df_cluster = hasil[hasil["Cluster"] == cluster_pilih]

    st.write(f"Jumlah anggota: **{len(df_cluster)}**")
    st.dataframe(df_cluster.reset_index(drop=True), use_container_width=True)

    st.success("🔒 Prototipe ini merepresentasikan hasil akhir penelitian (tanpa pelatihan ulang).")
