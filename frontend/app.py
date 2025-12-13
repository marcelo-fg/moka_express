from flask import Flask, request, render_template
import pandas as pd
import os

# Init Flask App
app = Flask(__name__, template_folder='../templates', static_folder='../static')

# --- CONFIGURATION (Chemins des fichiers) ---
# On se base sur le chemin absolu du dossier où se trouve app.py pour être robuste
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# On remonte d'un cran pour aller chercher les données dans le dossier principal du projet
# (Ajustez ce chemin si vos CSV sont ailleurs ! Ici je suppose qu'ils sont dans "Downloads/the-lazy-librarian...")
# Pour faire simple dans votre cas précis, je pointe vers le dossier Downloads spécifique que vous utilisez.
DATA_DIR = '/Users/luka/Downloads/the-lazy-librarian-build-an-ai-to-do-your-job (1)'

SUBMISSION_FILE = os.path.join(BASE_DIR, '../submissions/submission_stacking_ultimate.csv')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')

print("Chargement des données en mémoire... (Cela peut prendre quelques secondes)")

# 1. Chargement des Recommandations (Le "Cerveau")
# On lit le CSV de soumission
preds_df = pd.read_csv(SUBMISSION_FILE)
# On convertit la colonne 'recommendation' (string "12 45 78") en liste d'entiers [12, 45, 78]
# Cela permet de manipuler les IDs facilement
preds_df['recommendation'] = preds_df['recommendation'].astype(str).apply(lambda x: x.split())
# On crée un Dictionnaire géant : { User_ID : [List_Book_IDs] }
# C'est ultra-rapide pour chercher dedans.
recs_dict = dict(zip(preds_df['user_id'], preds_df['recommendation']))

# 2. Chargement des Métadonnées (Le "Catalogue")
items_df = pd.read_csv(ITEMS_FILE)
# On s'assure que l'ID est bien en string pour matcher facilement
items_df['i'] = items_df['i'].astype(str)
# On crée un dictionnaire de lookup : ID -> {Titre, Auteur}
# orient='index' crée { '0': {'Title': 'Titre', 'Author': 'Auteur'}, ... }
items_lookup = items_df.set_index('i')[['Title', 'Author']].to_dict('index')

print("Données chargées ! Le site est prêt.")

# --- ROUTE PRINCIPALE ---
@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    user_id = ""
    error = None
    
    # Si l'utilisateur a cliqué sur "Chercher" (Méthode POST)
    if request.method == 'POST':
        # On récupère ce qu'il a tapé dans le champ 'user_id'
        user_id = request.form.get('user_id', '').strip()
        
        # On essaie de convertir en Entier (nos IDs dans le CSV sont des entiers 0, 1, 2...)
        u_key = None
        try:
            u_key = int(user_id)
        except ValueError:
            # Si c'est pas un nombre, on garde la string (au cas où)
            u_key = user_id 
            
        # On regarde si cet utilisateur existe dans nos prédictions
        if u_key in recs_dict:
            # BINGO ! On a trouvé l'utilisateur.
            # On récupère sa liste de 10 livres recommandés
            item_ids = recs_dict[u_key]
            
            # Pour chaque ID de livre, on va chercher son Titre et Auteur dans le catalogue
            for iid in item_ids:
                meta = items_lookup.get(str(iid), {'Title': 'Titre Inconnu', 'Author': 'Auteur Inconnu'})
                
                # Génération de couleur déterministe (hash de l'ID)
                # On utilise des teintes pastel agréables
                colors = ['#FFCDD2', '#F8BBD0', '#E1BEE7', '#D1C4E9', '#C5CAE9', '#BBDEFB', '#B3E5FC', '#B2EBF2', '#B2DFDB', '#C8E6C9', '#DCEDC8', '#F0F4C3', '#FFF9C4', '#FFECB3', '#FFE0B2', '#FFCCBC', '#D7CCC8', '#CFD8DC']
                color_idx = int(iid) % len(colors)
                bg_color = colors[color_idx]
                
                # Initiales (1ère lettre du titre)
                initials = meta['Title'][0].upper() if meta['Title'] else "?"

                recommendations.append({
                    'id': iid,
                    'title': meta['Title'],
                    'author': meta['Author'],
                    'color': bg_color,
                    'initials': initials
                })
        else:
            # Pas trouvé :(
            error = f"Désolé, l'utilisateur n°{user_id} est introuvable."

    # On affiche la page HTML (index.html) en lui envoyant les données trouvées
    return render_template('index.html', recommendations=recommendations, user_id=user_id, error=error)

if __name__ == '__main__':
    # Lance le serveur web sur le port 5000
    # debug=True permet de voir les erreurs en direct si on code mal
    app.run(debug=True, port=5000)
