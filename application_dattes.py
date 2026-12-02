"""
PROJET : tri intelligent des dattes par Deep Learning (YOLOv8n-cls)
Categories : 1er choix, 2eme choix, 3eme choix, rejet  (+ "pas une datte" -> affichee comme rejet)

UN SEUL FICHIER, 4 UTILISATIONS :
  python projet_dattes.py fonds        (PC)     ajoute ~40 images de fond vide dans pas_une_datte (optionnel)
  python projet_dattes.py preparer     (PC)     separe les images en train/val/test et cree dates_grading.zip
  python projet_dattes.py entrainer    (Colab)  entraine le modele, l'evalue et cree best.pt
  streamlit run projet_dattes.py       (PC)     lance l'application (best.pt dans le meme dossier)
"""
import hashlib
import random
import shutil
import sys
import unicodedata
from pathlib import Path
# --- REGLAGES (a modifier si besoin)---
SRC = Path.home() / "Downloads" / "Datte_Catégorie"      # vos images triees (5 dossiers)
DST = Path.home() / "Downloads" / "dates_grading"        # dataset prepare (train/val/test)
EXT = {".jpg", ".jpeg", ".png", ".webp"}

LABELS = {
    "1er_choix": "1er choix",
    "2eme_choix": "2ème choix",
    "3eme_choix": "3ème choix",
    "rejet": "Rejet",
}
ORDRE = list(LABELS.values())
# ---- PARTIE 1 : PREPARATION DU DATASET (sur le PC)---
def nom_classe(nom):
    """'1er choix' -> 1er_choix ; '2éme choix' -> 2eme_choix ; 'pas_une_datte' -> pas_une_datte."""
    n = unicodedata.normalize("NFKD", nom).encode("ascii", "ignore").decode().lower()
    if n.startswith("1"):
        return "1er_choix"
    if n.startswith("2"):
        return "2eme_choix"
    if n.startswith("3"):
        return "3eme_choix"
    if n.startswith("rej"):
        return "rejet"
    if n.startswith("pas") or n.startswith("hors"):
        return "pas_une_datte"
    return None


def fonds():
    """Cree ~40 images de fond vide (coins sans datte de vos images) dans pas_une_datte."""
    from PIL import ImageStat, Image

    sortie = SRC / "pas_une_datte"
    sortie.mkdir(exist_ok=True)
    random.seed(1)
    images = [p for p in SRC.rglob("*") if p.suffix.lower() in EXT and p.parent != sortie]
    random.shuffle(images)
    n = 0
    for p in images:
        if n >= 40:
            break
        im = Image.open(p).convert("RGB")
        w, h = im.size
        c = int(0.2 * min(w, h))
        if c < 20:
            continue
        x, y = random.choice([(0, 0), (w - c, 0), (0, h - c), (w - c, h - c)])
        patch = im.crop((x, y, x + c, y + c))
        st = ImageStat.Stat(patch)
        if max(st.stddev) < 12 and min(st.mean) > 120:      # fond uni et clair
            patch.resize((224, 224)).save(sortie / f"fond_{n:03d}.jpg")
            n += 1
    print(n, "images de fond créées dans", sortie)


def preparer(src=None):
    """Lit les 5 dossiers, enleve les doublons, separe 70/15/15, equilibre le train, cree le zip."""
    src = Path(src) if src else SRC
    if not src.exists():
        sys.exit("Dossier introuvable : " + str(src))
    if DST.exists():
        shutil.rmtree(DST)
    random.seed(42)

    # 1. lire les images (sans les doublons exacts)
    images = {}
    for dossier in src.iterdir():
        classe = nom_classe(dossier.name) if dossier.is_dir() else None
        if classe is None:
            continue
        vus, liste = set(), []
        for p in sorted(dossier.rglob("*")):
            if p.suffix.lower() in EXT:
                h = hashlib.md5(p.read_bytes()).hexdigest()
                if h not in vus:
                    vus.add(h)
                    liste.append(p)
        images[classe] = liste

    # 2. separer : 70 % train, 15 % val, 15 % test
    parts = {}
    for classe, liste in images.items():
        random.shuffle(liste)
        k = max(2, round(0.15 * len(liste)))
        parts[classe] = {"test": liste[:k], "val": liste[k:2 * k], "train": liste[2 * k:]}

    def copier(p, split, classe, prefixe):
        sortie = DST / split / classe
        sortie.mkdir(parents=True, exist_ok=True)
        # le nom commence par la vraie categorie : l'application s'en sert pour calculer la precision
        nom = classe + "__" + prefixe + p.stem.replace(" ", "-") + p.suffix.lower()
        shutil.copy(p, sortie / nom)

    for classe, d in parts.items():
        for split, liste in d.items():
            for i, p in enumerate(liste):
                copier(p, split, classe, f"{i:04d}_")

    # 3. equilibrer le TRAIN seulement (on repete les petites categories)
    cible = int(0.5 * max(len(d["train"]) for d in parts.values()))
    for classe, d in parts.items():
        for k in range(max(0, cible - len(d["train"]))):
            copier(random.choice(d["train"]), "train", classe, f"copie{k:03d}_")

    print("\ncategorie       train  val  test   (images réelles)")
    for classe, d in parts.items():
        print(f"{classe:14s} {len(d['train']):5d} {len(d['val']):4d} {len(d['test']):5d}")
    if "pas_une_datte" not in parts:
        print("\nATTENTION : le dossier 'pas_une_datte' est introuvable dans", src)
    chemin = shutil.make_archive(str(DST), "zip", DST)
    print("\nTERMINE. Fichier créé :", chemin)

# PARTIE 2 : ENTRAINEMENT ET EVALUATION (sur Google Colab, avec GPU)
def entrainer(dossier=None):
    """Entraine YOLOv8n-cls, evalue sur le test, et sauvegarde best.pt."""
    from ultralytics import YOLO

    en_colab = Path("/content").exists()
    data = Path(dossier) if dossier else (Path("/content/dates_grading") if en_colab else DST)
    runs = (Path("/content/runs") if en_colab else Path("runs")).resolve()

    model = YOLO("yolov8n-cls.pt")          # modele de depart, deja pre-entraine (ImageNet)
    model.train(data=str(data), epochs=30, imgsz=224, batch=32, patience=10,
                project=str(runs), name="dates", exist_ok=True)

    best_pt = runs / "dates" / "weights" / "best.pt"
    best = YOLO(str(best_pt))
    m = best.val(data=str(data), split="test", project=str(runs), name="test_eval",
                 exist_ok=True, plots=True)
    print("\nAccuracy sur le test :", round(float(m.top1), 3))
    print("Matrice de confusion :", runs / "test_eval" / "confusion_matrix_normalized.png")

    shutil.copy(best_pt, Path("best.pt"))
    drive = Path("/content/drive/MyDrive")
    if drive.exists():
        shutil.copy(best_pt, drive / "best.pt")
        print("best.pt copié dans votre Google Drive (Mon Drive).")
    print("Modèle :", best_pt)


#----  PARTIE 3 : APPLICATION STREAMLIT (tableau de bord)----
def decider(classe, conf, seuil):
    """Decision finale. Renvoie (categorie, motif du rejet)."""
    if classe == "pas_une_datte":                       # image qui n'est pas une datte
        return "rejet", "pas une datte"
    if classe != "rejet" and conf < seuil:              # le modele hesite
        return "rejet", "confiance faible"
    return classe, ""


def categorie_reelle(nom):
    """Lit la vraie categorie au debut du nom du fichier (ex: rejet__0001_a.jpg)."""
    if "__" not in nom:
        return None
    cle = nom.split("__")[0]
    if cle == "pas_une_datte":
        cle = "rejet"
    return LABELS.get(cle)


def application():
    import pandas as pd
    import streamlit as st
    from PIL import Image

    st.set_page_config(page_title="Tri intelligent des dattes", page_icon="logo.png", layout="wide")
    st.title("🌴 Tri intelligent des dattes tunisiennes")
    st.caption("Classement automatique par Deep Learning : 1er choix, 2ème choix, 3ème choix, rejet")

    with st.sidebar:
        st.header("Gestion du modèle")
        chemin = st.text_input("Fichier du modèle", "best.pt")
        seuil = st.slider("Seuil de confiance (en dessous : rejet)", 0.30, 0.95, 0.60, 0.05)
        source = st.radio("Source des images", ["Images (lot)", "Webcam"])

    if not Path(chemin).exists():
        st.error(f"Modèle introuvable : {chemin}. Copiez best.pt dans le dossier de l'application.")
        st.stop()
    if st.session_state.get("chemin_modele") != chemin:          # charge le modele une seule fois
        from ultralytics import YOLO
        st.session_state["modele"] = YOLO(chemin)
        st.session_state["chemin_modele"] = chemin
    modele = st.session_state["modele"]

    # --- Entree ---
    fichiers = []
    if source == "Images (lot)":
        envoyes = st.file_uploader("Chargez une ou plusieurs images de dattes",
                                   type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
        fichiers = [(f.name, Image.open(f).convert("RGB")) for f in envoyes]
    else:
        photo = st.camera_input("Montrez une datte (ou une image sur votre téléphone)")
        if photo:
            fichiers = [("webcam.jpg", Image.open(photo).convert("RGB"))]
    if not fichiers:
        st.info("Chargez des images pour lancer le tri.")
        st.stop()

    # --- Analyse ---
    lignes = []
    for nom, img in fichiers:
        r = modele(img, verbose=False)[0]
        classe = r.names[int(r.probs.top1)]
        conf = float(r.probs.top1conf)
        final, motif = decider(classe, conf, seuil)
        decision = LABELS.get(final, final)
        reel = categorie_reelle(nom)
        lignes.append({
            "Fichier": nom,
            "Décision": decision,
            "Confiance": round(conf, 3),
            "Motif du rejet": motif,
            "Catégorie réelle": reel,
            "Correct": (decision == reel) if reel else None,
        })
    df = pd.DataFrame(lignes)

    # --- Compteurs ---
    st.subheader("Rapport de production du lot")
    total = len(df)
    for col, cat in zip(st.columns(4), ORDRE):
        n = int((df["Décision"] == cat).sum())
        col.metric(cat, n, f"{n / total:.0%}", delta_color="off")
    if df["Correct"].notna().any():
        ok = df["Correct"].dropna()
        st.success(f"Précision sur ce lot : {ok.mean():.0%} ({int(ok.sum())} / {len(ok)} bien classées)")

    # --- Graphique ---
    st.bar_chart(df["Décision"].value_counts().reindex(ORDRE, fill_value=0))

    # --- Apercu ---
    st.subheader("Résultat par image")
    colonnes = st.columns(6)
    for i, ((nom, img), ligne) in enumerate(zip(fichiers[:24], lignes[:24])):
        with colonnes[i % 6]:
            st.image(img, caption=f"{ligne['Décision']} ({ligne['Confiance']:.0%})")
    if total > 24:
        st.caption(f"Aperçu limité à 24 images sur {total}. Le tableau les contient toutes.")

    # --- Historique et export ---
    st.subheader("Historique")
    st.dataframe(df)
    st.download_button("Exporter en CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       "resultats_tri_dattes.csv", "text/csv")


#---- POINT D'ENTREE : "streamlit run" lance l'application, "python" lance les commandes---
def lance_par_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:
            return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if lance_par_streamlit():
        application()
    else:
        commande = sys.argv[1] if len(sys.argv) > 1 else ""
        argument = sys.argv[2] if len(sys.argv) > 2 else None
        if commande == "fonds":
            fonds()
        elif commande == "preparer":
            preparer(argument)
        elif commande == "entrainer":
            entrainer(argument)
        else:
            print(__doc__)