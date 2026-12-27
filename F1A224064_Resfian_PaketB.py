# Ujian Praktikum Pengantar Sains Data 2026 - Paket B
# Nama: Resfian | NIM: F1A224064
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
# Alamat di soal tertulis "opendatasets"; repositori yang benar "open-datasets"
URL = "https://raw.githubusercontent.com/gakudo-ai/open-datasets/refs/heads/main/Mall_Customers.csv"
OUT = Path("output")
OUT.mkdir(exist_ok=True)
PREFIX = "Resfian_F1A224064_PaketB_"
FITUR = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]


def simpan_gambar(nama):
    plt.tight_layout()
    plt.savefig(OUT / f"{PREFIX}{nama}.png", dpi=150)
    plt.close()


# 1. Data collection dan EDA
df = pd.read_csv(URL)
print("Dimensi:", df.shape)
print("\nTipe data:\n", df.dtypes, sep="")
print("\nMissing value:\n", df.isna().sum(), sep="")
print("\nJumlah duplikasi:", df.duplicated().sum())
print("\nRingkasan statistik:\n", df.describe(include="all").T.to_string(), sep="")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, kolom in zip(ax, FITUR):
    sns.histplot(df[kolom], kde=True, ax=a)
    a.set_title(f"Distribusi {kolom}")
simpan_gambar("distribusi")

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, kolom in zip(ax, FITUR):
    sns.boxplot(y=df[kolom], ax=a)
    a.set_title(f"Boxplot {kolom}")
simpan_gambar("boxplot")

korelasi = df[FITUR].corr()
print("\nMatriks korelasi:\n", korelasi.round(3).to_string(), sep="")
plt.figure(figsize=(7, 5))
sns.heatmap(korelasi, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f")
plt.title("Matriks Korelasi")
simpan_gambar("korelasi")

# 2. Preprocessing dan feature selection (CustomerID tidak dipakai)
bersih = df.drop_duplicates().copy()
bersih[FITUR] = bersih[FITUR].fillna(bersih[FITUR].median())
bersih["Gender"] = bersih["Gender"].fillna(bersih["Gender"].mode()[0])
bersih.to_csv(OUT / f"{PREFIX}hasilcleaning.csv", index=False)
X = StandardScaler().fit_transform(bersih[FITUR])

# 3. K-Means: evaluasi k = 2..6
hasil = []
for k in range(2, 7):
    model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
    hasil.append({"k": k, "inertia": model.inertia_,
                  "silhouette": silhouette_score(X, model.labels_)})
evaluasi = pd.DataFrame(hasil)
print("\nEvaluasi jumlah cluster:\n", evaluasi.round(4).to_string(index=False), sep="")
evaluasi.to_csv(OUT / f"{PREFIX}evaluasi_k.csv", index=False)

# k dipilih dari silhouette tertinggi di antara k yang diuji
K = int(evaluasi.loc[evaluasi["silhouette"].idxmax(), "k"])
print("\nJumlah cluster terpilih:", K)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, kolom, judul in zip(ax, ["inertia", "silhouette"], ["Metode Elbow", "Silhouette Score"]):
    a.plot(evaluasi["k"], evaluasi[kolom], marker="o")
    a.axvline(K, color="red", linestyle="--", label=f"k terpilih = {K}")
    a.set(title=judul, xlabel="k", ylabel=kolom)
    a.legend()
simpan_gambar("evaluasi_cluster")

akhir = KMeans(n_clusters=K, n_init=20, random_state=SEED)
bersih["Cluster"] = akhir.fit_predict(X)
print("\nJumlah anggota tiap cluster:\n", bersih["Cluster"].value_counts().sort_index().to_string(), sep="")

# Pembanding: Hierarchical Clustering (Ward)
bersih["Cluster_Hierarchical"] = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X)
banding = pd.DataFrame({
    "metode": ["K-Means", "Hierarchical"],
    "silhouette": [silhouette_score(X, bersih["Cluster"]),
                   silhouette_score(X, bersih["Cluster_Hierarchical"])]})
print("\nPerbandingan metode:\n", banding.round(4).to_string(index=False), sep="")
banding.to_csv(OUT / f"{PREFIX}perbandingan_metode.csv", index=False)

plt.figure(figsize=(12, 5))
dendrogram(linkage(X, method="ward"), no_labels=True)
plt.title("Dendrogram (Ward)")
simpan_gambar("dendrogram")

# 4. Visualisasi dan ekspor
pasangan = [("Annual Income (k$)", "Spending Score (1-100)"),
            ("Age", "Spending Score (1-100)"),
            ("Age", "Annual Income (k$)")]
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a, (x, y) in zip(ax, pasangan):
    sns.scatterplot(data=bersih, x=x, y=y, hue="Cluster", palette="tab10", s=50, ax=a)
    a.set_title(f"{y} vs {x}")
simpan_gambar("scatter_cluster")

profil = bersih.groupby("Cluster")[FITUR].mean().round(2)
profil["Jumlah"] = bersih["Cluster"].value_counts().sort_index()
print("\nProfil cluster:\n", profil.to_string(), sep="")
profil.to_csv(OUT / f"{PREFIX}profil_cluster.csv")

# Nama file sesuai artefak yang diminta soal, plus salinan sesuai aturan penamaan
bersih.to_csv(OUT / "mall_customer_clustered.csv", index=False)
bersih.to_csv(OUT / f"{PREFIX}hasilclustering.csv", index=False)
print("\nSelesai. File tersimpan di folder:", OUT.resolve())
