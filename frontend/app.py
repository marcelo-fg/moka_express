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
# --- ROUTES ---

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    recommendations = []
    user_input = ""
    error_message = None

    if request.method == 'POST':
        user_input = request.form.get('user_input')
        
        try:
            if not user_input:
                raise ValueError("Veuillez entrer un ID utilisateur.")
                
            if not user_input.isdigit():
                 raise ValueError("L'ID utilisateur doit être un nombre.")

            user_id = int(user_input)
            
            # 1. Look for pre-computed recommendations
            if user_id in recs_dict:
                 # Get list of book_ids
                book_ids = recs_dict[user_id]
                
                # Fetch details for each book_id
                for book_id in book_ids:
                    # Original logic for color and initials
                    meta = items_lookup.get(str(book_id), {'Title': 'Titre Inconnu', 'Author': 'Auteur Inconnu'})
                    
                    # Génération de couleur déterministe (hash de l'ID)
                    colors = ['#FFCDD2', '#F8BBD0', '#E1BEE7', '#D1C4E9', '#C5CAE9', '#BBDEFB', '#B3E5FC', '#B2EBF2', '#B2DFDB', '#C8E6C9', '#DCEDC8', '#F0F4C3', '#FFF9C4', '#FFECB3', '#FFE0B2', '#FFCCBC', '#D7CCC8', '#CFD8DC']
                    color_idx = int(book_id) % len(colors)
                    bg_color = colors[color_idx]
                    
                    # Initiales (1ère lettre du titre)
                    initials = meta['Title'][0].upper() if meta['Title'] else "?"

                    recommendations.append({
                        'id': book_id,
                        'title': meta['Title'],
                        'author': meta['Author'],
                        'color': bg_color,
                        'initials': initials
                    })
            else:
                error_message = f"Désolé, aucune recommandation trouvée pour l'utilisateur #{user_id}."
                
        except ValueError as e:
            error_message = str(e)
        except Exception as e:
            error_message = f"Une erreur s'est produite : {str(e)}"

    return render_template('index.html', 
                         recommendations=recommendations, 
                         user_input=user_input,
                         error_message=error_message)

if __name__ == '__main__':
    # Lance le serveur web sur le port 5000
    # debug=True permet de voir les erreurs en direct si on code mal
    app.run(debug=True, port=5000)
