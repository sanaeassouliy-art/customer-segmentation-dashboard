import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

# ==================================================
# CONFIGURATION DE LA PAGE
# ==================================================
st.set_page_config(
    page_title="Tableau de Bord de Segmentation des Clients",
    layout="wide"
)

# ==================================================
# INTRODUCTION
# ==================================================
st.markdown("""
<h1 style='color:#1f4e79;'>Tableau de Bord de Segmentation des Clients</h1>
<h3 style='color:#4f81bd;'>Analyse et compréhension du comportement client</h3>

<p>
Dans un contexte de <b>forte concurrence</b>, comprendre le comportement des clients
est devenu un <b>levier stratégique majeur</b> pour les entreprises.
</p>

<b>Objectif du projet :</b><br>
Segmenter les clients d’un centre commercial afin d’identifier des <b>groupes homogènes</b>
permettant d’optimiser les décisions marketing.

<b>Approche adoptée :</b>
<ul>
<li>Analyse exploratoire des données</li>
<li>Standardisation des variables</li>
<li>Clustering avec K-Means</li>
<li>Validation mathématique et interprétation business</li>
</ul>
""", unsafe_allow_html=True)

st.divider()

# ==================================================
# CHARGEMENT DES DONNÉES
# ==================================================
@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

df = load_data()

# ==================================================
# PARAMÈTRES
# ==================================================
st.sidebar.markdown("<h3 style='color:#1f4e79;'>Paramètres du Modèle</h3>", unsafe_allow_html=True)
k = st.sidebar.slider("Nombre de clusters (K)", 2, 6, 4)

# ==================================================
# DESCRIPTION DU DATASET
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Description du Dataset</h2>", unsafe_allow_html=True)

st.markdown("""
Le dataset contient 5 variables :

- **CustomerID** : identifiant unique du client  
- **Gender** : sexe du client  
- **Age** : âge du client  
- **Annual Income (k$)** : revenu annuel  
- **Spending Score (1–100)** : comportement d’achat  

Pour le clustering, seules les variables numériques
**Age**, **Annual Income** et **Spending Score** sont utilisées.
""")

# ==================================================
# APERÇU DES DONNÉES
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Aperçu du Dataset</h2>", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    st.write(df.head())
with col2:
    st.write(df.describe())

# ==================================================
# PRÉTRAITEMENT
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Prétraitement des Données</h2>", unsafe_allow_html=True)

st.markdown("""
Les variables sont **standardisées** (moyenne = 0, écart-type = 1)
afin d’éviter l’influence des différences d’échelle
dans le calcul des distances.
""")

X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==================================================
# MÉTHODE DU COUDE
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Méthode du Coude</h2>", unsafe_allow_html=True)

inertia = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

fig1, ax1 = plt.subplots()
ax1.plot(range(1, 11), inertia, marker='o')
ax1.set_xlabel("Nombre de clusters (K)")
ax1.set_ylabel("Inertie")
ax1.set_title("Détermination du nombre optimal de clusters")
st.pyplot(fig1)

# ==================================================
# MODÈLE K-MEANS
# ==================================================
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# ==================================================
# VALIDATION MATHÉMATIQUE
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Validation Mathématique</h2>", unsafe_allow_html=True)

sil_score = silhouette_score(X_scaled, df['Cluster'])
st.write(f"**Silhouette Score pour K = {k} : {sil_score:.3f}**")

# ==================================================
# DIAGRAMME DE SILHOUETTE
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Diagramme de Silhouette</h2>", unsafe_allow_html=True)

silhouette_vals = silhouette_samples(X_scaled, df['Cluster'])

fig_sil, ax_sil = plt.subplots(figsize=(10, 6))
y_lower = 10

for i in range(k):
    cluster_vals = silhouette_vals[df['Cluster'] == i]
    cluster_vals.sort()

    size_cluster = cluster_vals.shape[0]
    y_upper = y_lower + size_cluster

    ax_sil.fill_betweenx(
        range(y_lower, y_upper),
        0,
        cluster_vals,
        alpha=0.7
    )

    ax_sil.text(-0.05, y_lower + 0.5 * size_cluster, str(i))
    y_lower = y_upper + 10

ax_sil.axvline(sil_score, color="red", linestyle="--")
ax_sil.set_title("Diagramme de silhouette - Analyse de qualité")
ax_sil.set_xlabel("Coefficient de silhouette")
ax_sil.set_ylabel("Cluster")
ax_sil.set_yticks([])

st.pyplot(fig_sil)

# ==================================================
# VISUALISATION DES CLUSTERS
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Visualisation des Clusters</h2>", unsafe_allow_html=True)

col3, col4 = st.columns(2)

with col3:
    fig2, ax2 = plt.subplots()
    sns.scatterplot(
        x=df['Annual Income (k$)'],
        y=df['Spending Score (1-100)'],
        hue=df['Cluster'],
        palette='viridis',
        ax=ax2
    )
    ax2.set_title("Revenu Annuel vs Score de Dépense")
    st.pyplot(fig2)

with col4:
    fig3, ax3 = plt.subplots()
    sns.scatterplot(
        x=df['Age'],
        y=df['Spending Score (1-100)'],
        hue=df['Cluster'],
        palette='viridis',
        ax=ax3
    )
    ax3.set_title("Âge vs Score de Dépense")
    st.pyplot(fig3)

# ==================================================
# PROFIL MOYEN PAR CLUSTER
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Profil Moyen par Cluster</h2>", unsafe_allow_html=True)

cluster_profile = df.groupby('Cluster')[[
    'Age',
    'Annual Income (k$)',
    'Spending Score (1-100)'
]].mean()

st.dataframe(cluster_profile)

# ==================================================
# INTERPRÉTATION BUSINESS
# ==================================================
st.markdown("<h2 style='color:#2e75b6;'>Interprétation Business des Segments</h2>", unsafe_allow_html=True)

st.markdown("""
<b>Cluster 0 – Clients à faible valeur</b><br>
Revenu et dépenses faibles.  
Décision : marketing limité.

<br><br>

<b>Cluster 1 – Clients premium</b><br>
Revenu et dépenses élevés.  
Décision : fidélisation et offres exclusives.

<br><br>

<b>Cluster 2 – Clients à fort potentiel</b><br>
Revenu élevé mais dépenses modérées.  
Décision : actions marketing ciblées.

<br><br>

<b>Cluster 3 – Clients impulsifs</b><br>
Dépenses élevées malgré un revenu moyen.  
Décision : promotions et offres ponctuelles.
""", unsafe_allow_html=True)

# ==================================================
# CONCLUSION
# ==================================================
st.divider()

st.markdown("""
<b>Projet académique – Data Science & Machine Learning</b><br>
Python | Pandas | Scikit-learn | Streamlit | Matplotlib | Seaborn
""", unsafe_allow_html=True)
