from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Prédiction du choix contraceptif",
    page_icon="🩺",
    layout="wide",
)

DOSSIER = Path(__file__).parent
FICHIER_DONNEES = DOSSIER / "cmc_dataset.csv"

MODELES = {
    "Forêt aléatoire": RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42
    ),
    "Régression logistique": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "Arbre de décision": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Bayes naïf gaussien": GaussianNB(),
}

# Même ordre que les colonnes du CSV
COLONNES_FR = [
    "Âge de la femme",
    "Éducation de la femme",
    "Éducation du mari",
    "Nombre d'enfants",
    "Religion de la femme",
    "Femme active",
    "Profession du mari",
    "Niveau de vie",
    "Exposition aux médias",
    "Méthode contraceptive",
]
VARIABLES = COLONNES_FR[:-1]
CIBLE = COLONNES_FR[-1]

ETIQUETTES = {
    1: "Aucune utilisation",
    2: "Longue durée",
    3: "Courte durée",
}

COULEURS = ["#6C5CE7", "#00B894", "#FD79A8", "#FDCB6E", "#0984E3"]

STYLE = """
<style>
.banniere {
    background: linear-gradient(120deg, #6C5CE7, #0984E3);
    padding: 2rem;
    border-radius: 18px;
    margin-bottom: 1.5rem;
}
.banniere h1, .banniere p { color: white; margin: 0; padding: 0; }
.banniere p { margin-top: 0.5rem; opacity: 0.9; }
[data-testid="stMetric"] {
    background: rgba(108, 92, 231, 0.08);
    border: 1px solid rgba(108, 92, 231, 0.25);
    padding: 1rem;
    border-radius: 14px;
}
.resultat {
    background: linear-gradient(120deg, #00B894, #0984E3);
    color: white;
    padding: 1.5rem;
    border-radius: 16px;
    text-align: center;
    font-size: 1.5rem;
    font-weight: 700;
    margin: 1rem 0;
}
</style>
"""


# ---------------------------------------------------------
# Données et modèles
# ---------------------------------------------------------
@st.cache_data
def charger_donnees(chemin):
    df = pd.read_csv(chemin)
    # Supprime un éventuel index enregistré dans le CSV
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    if df.shape[1] != len(COLONNES_FR):
        raise ValueError(
            f"{len(COLONNES_FR)} colonnes attendues, {df.shape[1]} trouvées : "
            f"{df.columns.tolist()}"
        )
    df.columns = COLONNES_FR
    return df


@st.cache_resource(show_spinner="Entraînement du modèle...")
def entrainer_modele(nom, df):
    """Entraîne le modèle et retourne aussi sa précision sur le test."""
    donnees = df.dropna()
    X_train, X_test, y_train, y_test = train_test_split(
        donnees[VARIABLES],
        donnees[CIBLE],
        test_size=0.2,
        random_state=42,
        stratify=donnees[CIBLE],
    )
    modele = clone(MODELES[nom])
    modele.fit(X_train, y_train)
    return modele, modele.score(X_test, y_test)


def nom_classe(valeur):
    """Convertit le code d'une classe en texte lisible."""
    try:
        return ETIQUETTES.get(int(valeur), str(valeur))
    except (ValueError, TypeError):
        return str(valeur)


# ---------------------------------------------------------
# Page : données
# ---------------------------------------------------------
def page_donnees(df):
    st.header("📋 Exploration des données")

    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes", df.shape[0])
    c2.metric("Colonnes", df.shape[1])
    c3.metric("Valeurs manquantes", int(df.isna().sum().sum()))

    onglet_apercu, onglet_types, onglet_stats = st.tabs(
        ["Aperçu", "Types de données", "Statistiques"]
    )

    with onglet_apercu:
        colonnes = st.multiselect(
            "Colonnes à afficher",
            df.columns.tolist(),
            default=df.columns.tolist(),
        )
        nb_lignes = st.number_input(
            "Nombre de lignes à afficher",
            min_value=1,
            max_value=max(1, len(df)),
            value=max(1, min(10, len(df))),
            step=1,
        )
        if colonnes:
            st.dataframe(df[colonnes].head(nb_lignes))
        else:
            st.info("Sélectionnez au moins une colonne.")

    with onglet_types:
        st.dataframe(
            pd.DataFrame(
                {
                    "Colonne": df.columns,
                    "Type": df.dtypes.astype(str).values,
                    "Valeurs uniques": df.nunique().values,
                }
            )
        )

    with onglet_stats:
        statistiques = df.describe().rename(
            index={
                "count": "Effectif",
                "mean": "Moyenne",
                "std": "Écart-type",
                "min": "Minimum",
                "50%": "Médiane",
                "max": "Maximum",
            }
        )
        st.dataframe(statistiques)

    st.download_button(
        "⬇️ Télécharger les données en français",
        df.to_csv(index=False, sep=";").encode("utf-8-sig"),
        file_name="donnees_contraception_fr.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------
# Page : graphiques
# ---------------------------------------------------------
def page_graphiques(df):
    st.header("📊 Visualisation des données")

    classes = df[CIBLE].map(nom_classe)

    onglet_cible, onglet_colonne, onglet_corr = st.tabs(
        ["Répartition des choix", "Analyse par colonne", "Corrélations"]
    )

    with onglet_cible:
        effectifs = classes.value_counts().reset_index()
        effectifs.columns = ["Choix", "Effectif"]

        gauche, droite = st.columns(2)
        with gauche:
            fig = px.bar(
                effectifs,
                x="Choix",
                y="Effectif",
                color="Choix",
                text="Effectif",
                title="Effectif par choix",
                color_discrete_sequence=COULEURS,
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, key="barres_cible")

        with droite:
            fig = px.pie(
                effectifs,
                names="Choix",
                values="Effectif",
                hole=0.45,
                title="Répartition en pourcentage",
                color_discrete_sequence=COULEURS,
            )
            st.plotly_chart(fig, key="secteurs_cible")

    with onglet_colonne:
        colonne = st.selectbox("Colonne à analyser", VARIABLES)
        mode = st.radio(
            "Type d'affichage", ["Groupé", "Empilé"], horizontal=True
        )
        donnees = pd.DataFrame({"Valeur": df[colonne], "Choix": classes})
        fig = px.histogram(
            donnees,
            x="Valeur",
            color="Choix",
            barmode="group" if mode == "Groupé" else "stack",
            title=f"Choix contraceptif selon : {colonne}",
            color_discrete_sequence=COULEURS,
        )
        fig.update_layout(
            xaxis_title=colonne, yaxis_title="Effectif", bargap=0.1
        )
        st.plotly_chart(fig, key="histogramme")

    with onglet_corr:
        numeriques = df.select_dtypes(include="number")
        if numeriques.shape[1] < 2:
            st.warning("Il faut au moins deux colonnes numériques.")
        else:
            fig = px.imshow(
                numeriques.corr(),
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
                title="Matrice de corrélation",
            )
            fig.update_layout(height=650)
            st.plotly_chart(fig, key="correlation")


# ---------------------------------------------------------
# Page : prédiction
# ---------------------------------------------------------
def page_prediction(df):
    st.header("🔮 Prédiction")

    religion = {"Non religieuse": 0, "Religieuse": 1}
    travail = {"Oui": 0, "Non": 1}
    medias = {"Bonne": 0, "Pas bonne": 1}

    with st.form("formulaire"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("👩 Femme")
            age = st.slider("Âge", 16, 60, 30)
            education_femme = st.slider(
                "Niveau d'éducation (1 = faible, 4 = élevé)", 1, 4, 2
            )
            choix_religion = st.radio("Religion", list(religion))
            choix_travail = st.radio(
                "Travaille actuellement ?", list(travail), horizontal=True
            )

        with c2:
            st.subheader("👨 Mari")
            education_mari = st.slider(
                "Niveau d'éducation du mari (1 = faible, 4 = élevé)", 1, 4, 2
            )
            profession_mari = st.selectbox(
                "Catégorie de profession du mari", [1, 2, 3, 4]
            )

        with c3:
            st.subheader("🏠 Foyer")
            nb_enfants = st.number_input(
                "Nombre d'enfants", min_value=0, max_value=20, value=1, step=1
            )
            niveau_vie = st.slider(
                "Niveau de vie (1 = faible, 4 = élevé)", 1, 4, 2
            )
            choix_medias = st.radio("Exposition aux médias", list(medias))

        nom_modele = st.selectbox("Modèle de prédiction", list(MODELES))
        valider = st.form_submit_button("Lancer la prédiction", type="primary")

    if not valider:
        return

    # Même ordre que VARIABLES
    valeurs = [
        age,
        education_femme,
        education_mari,
        nb_enfants,
        religion[choix_religion],
        travail[choix_travail],
        profession_mari,
        niveau_vie,
        medias[choix_medias],
    ]
    echantillon = pd.DataFrame([valeurs], columns=VARIABLES)

    try:
        modele, precision = entrainer_modele(nom_modele, df)
        prediction = modele.predict(echantillon)[0]
        probabilites = modele.predict_proba(echantillon)[0]
    except Exception as erreur:
        st.error(f"Erreur du modèle : {erreur}")
        return

    st.markdown(
        f'<div class="resultat">Choix prédit : {nom_classe(prediction)}</div>',
        unsafe_allow_html=True,
    )
    st.metric("Précision du modèle (données de test)", f"{precision:.1%}")

    resultats = pd.DataFrame(
        {
            "Choix": [nom_classe(c) for c in modele.classes_],
            "Probabilité": probabilites * 100,
        }
    )
    fig = px.bar(
        resultats,
        x="Probabilité",
        y="Choix",
        orientation="h",
        color="Choix",
        text="Probabilité",
        title="Probabilité de chaque choix (%)",
        color_discrete_sequence=COULEURS,
    )
    fig.update_traces(texttemplate="%{text:.1f} %")
    fig.update_layout(showlegend=False, xaxis_range=[0, 100])
    st.plotly_chart(fig, key="probabilites")

    with st.expander("Résumé de vos réponses"):
        st.json(
            {
                "Âge": age,
                "Éducation de la femme": education_femme,
                "Éducation du mari": education_mari,
                "Nombre d'enfants": nb_enfants,
                "Religion": choix_religion,
                "Femme active": choix_travail,
                "Profession du mari": profession_mari,
                "Niveau de vie": niveau_vie,
                "Exposition aux médias": choix_medias,
            }
        )

    st.caption("Résultat statistique : ne remplace pas un avis médical.")


# ---------------------------------------------------------
# Application principale
# ---------------------------------------------------------
def main():
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="banniere">
            <h1>Prédiction du choix contraceptif</h1>
            <p>Exploration des données et apprentissage automatique</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("🩺 Menu")
        page = st.radio(
            "Navigation", ["📋 Données", "📊 Graphiques", "🔮 Prédiction"]
        )
        st.divider()
        st.subheader("À propos")
        st.info("Application de Machine Learning créée avec Streamlit.")
        st.caption("Auteur : Riadh Nsiri")

    if not FICHIER_DONNEES.exists():
        st.error(f"Fichier introuvable : {FICHIER_DONNEES.name}")
        return

    try:
        df = charger_donnees(str(FICHIER_DONNEES))
    except ValueError as erreur:
        st.error(f"Problème dans le CSV : {erreur}")
        return

    if page == "📋 Données":
        page_donnees(df)
    elif page == "📊 Graphiques":
        page_graphiques(df)
    else:
        page_prediction(df)


if __name__ == "__main__":
    main()