# Système de Recommandation de Livres - Équipe Moka Express

## 1. INTRODUCTION

Nous participons à la compétition de cours « The Lazy Librarian. Build an AI to Do Your Job! », hébergée sur Kaggle dans le cadre d'un cours de Data Science et Machine Learning. L'objectif du projet est de construire un système de recommandation de livres qui prédit, pour chaque utilisateur d'une bibliothèque universitaire, les 10 livres qu'il est le plus susceptible d'emprunter ensuite, évalués avec la métrique MAP@10.

Notre équipe, **Moka Express**, est composée de **Noah Issah, Marcelo Gonçalves et Luka Mihajlovic**. Tout au long du projet, nous expérimentons plusieurs approches de recommandation (désignées génériquement comme modèles ALS, BM25, PM-MiniLM) et les comparons à des baselines simples, avec un accent particulier sur la compréhension de leur comportement sur ce jeu de données spécifique plutôt que sur la seule recherche du meilleur score possible au classement. Ce rapport présente notre analyse des données, les différents modèles que nous avons explorés, la justification de nos choix de conception finaux et les principales leçons tirées durant la compétition.

---

## 2. DONNÉES ET ANALYSE EXPLORATOIRE (EDA)

### 2.1 Description générale des données

Notre système de recommandation repose sur deux sources de données principales :
*   `interactions.csv` : historique des interactions entre utilisateurs et livres
*   `items.csv` : métadonnées décrivant les livres du catalogue

Le fichier `interactions.csv` contient une ligne par interaction, représentant le fait qu'un utilisateur (`user_id`) a emprunté un livre (`item_id`) à un instant donné (`timestamp`). Ces interactions constituent la base du signal collaboratif utilisé par nos modèles.

Le fichier `items.csv` contient une ligne par livre et regroupe différentes informations descriptives telles que :
*   le titre du livre,
*   le ou les auteurs,
*   les sujets (thématiques),
*   l'éditeur.

Ces métadonnées sont essentielles pour les approches *content-based*, *embedding-based* et hybrides, notamment pour gérer les situations de *cold start*.

**Couverture temporelle**
Les interactions s'étendent du 2 janvier 2023 au 14 octobre 2024, soit une période d'environ 651 jours (1,78 année).
Cette couverture temporelle relativement longue permet :
*   d'observer l'évolution des comportements de lecture,
*   d'exploiter la récence des interactions,
*   et de mettre en place des splits temporels *user-time* réalistes pour l'entraînement et l'évaluation des modèles.

Dans la suite du projet, cette dimension temporelle est explicitement utilisée lors des splits d'entraînement/test afin d'éviter toute fuite d'information (*data leakage*).

### 2.2 Vue d'ensemble du dataset

![Statistiques du Dataset](docs/images/dataset_stats.png)

Le dataset est constitué de :
*   87 047 interactions
*   7 838 utilisateurs uniques
*   15 291 livres dans le catalogue, dont 15 109 ont au moins une interaction

En moyenne, on observe :
*   11,11 interactions par utilisateur
*   5,76 interactions par livre

La quasi-totalité du catalogue est utilisée (98,81% des livres apparaissent au moins une fois dans les interactions), ce qui indique une bonne couverture globale, tout en laissant apparaître une longue traîne d'items peu empruntés.

### 2.3 Analyse des interactions côté utilisateurs

**Résultats descriptifs**
La distribution du nombre d'interactions par utilisateur est très hétérogène :
*   Moyenne : 11,1
*   Médiane : 6
*   Minimum : 3
*   Maximum : 385
*   90e percentile : 24
*   95e percentile : 38
*   99e percentile : 84

En termes de répartition :
*   47,7% des utilisateurs ont 5 interactions ou moins
*   71,7% des utilisateurs ont 10 interactions ou moins

À l'inverse, une petite fraction d'utilisateurs très actifs concentre une part importante des interactions :
*   Les 10% d'utilisateurs les plus actifs génèrent à eux seuls plus de 43% des interactions
*   Les 1% les plus actifs dépassent individuellement les 84 interactions

![Distribution Long Tail](docs/images/long_tail_distribution.png)

**Analyse**
Cette distribution illustre un phénomène classique de **long tail** côté utilisateurs.
La majorité des utilisateurs ont un historique très limité, tandis qu'une minorité de "heavy readers" génère un volume disproportionné d'interactions.

Cela a plusieurs implications :
1.  Les modèles de *collaborative filtering* pur sont fortement biaisés vers les utilisateurs très actifs.
2.  Une large part des utilisateurs se trouve en situation de *near cold start*, ce qui limite la qualité des recommandations basées uniquement sur l'historique.
3.  Des approches hybrides ou *content-based* sont nécessaires pour fournir des recommandations pertinentes aux utilisateurs peu actifs.

### 2.4 Analyse des interactions côté items (livres)

**Résultats descriptifs**
La distribution du nombre d'interactions par livre est également très déséquilibrée :
*   Moyenne : 5,76
*   Médiane : 4
*   Minimum : 1
*   Maximum : 380
*   90e percentile : 9 (10% des livrent dépassent 9 intéractions)
*   95e percentile : 12 (5% des livrent dépassent 12 intéractions)
*   99e percentile : 29 (1% des livrent dépassent 29 intéractions)

Concernant la popularité :
*   1,19% des livres n'ont aucune interaction
*   4,53% ont une seule interaction
*   30,1% ont trois interactions ou moins
*   68,3% ont cinq interactions ou moins

La concentration de la popularité est marquée :
*   23,6% des livres génèrent 50% des interactions
*   59,0% des livres génèrent 80% des interactions

**Analyse**
Cette distribution met en évidence une longue traîne d'items très prononcée.
La majorité des livres sont peu empruntés, tandis qu'un nombre limité d'ouvrages concentre l'essentiel de l'activité.

Conséquences directes :
*   De nombreux livres ne peuvent pas être correctement modélisés par des méthodes collaboratives.
*   Une partie du catalogue (≈ 5,7%) ne peut jamais être recommandée par un CF pur, faute de signal suffisant.
*   Les métadonnées (titres, sujets, auteur, etc..) jouent un rôle clé pour intégrer ces livres dans les recommandations.

### 2.5 Sparsité de la matrice utilisateur x item

![Matrice de Sparsité](docs/images/sparsity_matrix.png)

La matrice utilisateur–livre a une taille théorique de :
`7 838 × 15 291 ≈ 119,9 millions de cellules`

Or, seules 87 047 cellules sont observées.
Cela correspond à une **sparsité globale de 99,93%**, soit une densité effective de seulement **0,07%**.

La sparsité est élevée aussi bien :
*   côté utilisateurs (médiane ≈ 99,96%),
*   que côté items (médiane ≈ 99,95%).

**Analyse**
Cette sparsité extrême constitue un défi majeur :
*   Elle limite fortement la capacité des modèles collaboratifs à généraliser.
*   Elle favorise le sur-apprentissage sur les utilisateurs et items les plus actifs.
*   Elle justifie pleinement l'utilisation de modèles hybrides, combinant signaux collaboratifs, textuels et sémantiques.

### 2.6 Cold start

**Cold start utilisateurs**
*   Aucun utilisateur n'a une seule interaction strictement isolée.
*   En revanche, 31,2% des utilisateurs ont trois interactions ou moins.
*   Ces utilisateurs génèrent seulement 8,4% des interactions totales.

**Cold start items**
*   1,19% des livres n'ont aucune interaction
*   4,53% n'ont qu'une seule interaction
*   30,1% ont trois interactions ou moins

**Analyse**
Le *cold start* est donc, surtout du côté des items.
Une part importante du catalogue ne dispose pas de signal collaboratif exploitable, ce qui rend indispensables :
*   les approches *content-based* (PM-Mini, embeddings)
*   les stratégies hybrides

### 2.7 Qualité et complétude des métadonnées

L'analyse de `items.csv` montre une complétude variable selon les champs :
*   Titre : 100% complet
*   Auteur : 17,35% manquants
*   Sujets : 14,54% manquants
*   Éditeur : quasi entièrement complet (0,16% manquants)

**Analyse**
Si les titres sont systématiquement présents, une part non négligeable des livres manque d'informations sur les auteurs ou les sujets.
Cela limite le potentiel des modèles *content-based* et justifie :
*   l'usage d'embeddings sémantiques,
*   voire l'enrichissement de métadonnées (cf. section Tooling & Cost Reflection).

### 2.8 Analyse des auteurs

*   12 343 auteurs uniques
*   Moyenne de 2,16 auteurs par livre
*   70,6% des auteurs n'apparaissent que sur un seul livre

La distribution est très fragmentée, avec peu d'auteurs très populaires et une majorité d'auteurs rares.

**Analyse**
Cette structure rend les signaux bruts (comptes d'auteurs) peu robustes.
Elle motive l'utilisation de features normalisées (ratios) et de signaux combinés avec d'autres dimensions (sujets, embeddings).

### 2.9 Analyse des sujets

*   24 356 sujets uniques
*   Moyenne de 4 sujets par livre
*   Maximum observé : 150 sujets pour un même livre
*   14,5% des livres n'ont aucun sujet

Les sujets sont extrêmement variés et faiblement concentrés : même les sujets les plus fréquents ne couvrent qu'une faible part du catalogue.

**Analyse**
Cette forte diversité thématique rend difficile l'exploitation directe des sujets sous forme catégorielle.
Elle suggère :
*   l'intérêt de regrouper les livres par similarité sémantique,
*   l'utilisation d'embeddings ou de clustering latent pour capturer des thèmes globaux,
*   plutôt qu'un encodage naïf des sujets.

### 2.10 Synthèse EDA

En résumé, l'EDA met en évidence :
*   une sparsité extrême,
*   une longue traîne marquée côté utilisateurs et items,
*   un *cold start* structurel, en particulier pour les livres,
*   une forte diversité sémantique des sujets,
*   et une qualité de métadonnées hétérogène.

Ces constats justifient pleinement les choix effectués dans la suite du projet :
*   recours à des modèles hybrides,
*   combinaison de CF, BM25 et embeddings,
*   prise en compte de la temporalité,
*   et ingénierie de features avancées pour dépasser les limites du collaborative filtering pur.

---

## 3. PERFORMANCE DE LA BASELINE

Un système de recommandation de référence est fourni dans le cadre du projet afin de servir de point de comparaison. Ce modèle de base repose sur une approche de filtrage collaboratif classique, utilisant uniquement l'historique des interactions utilisateur–livre, sans exploiter les métadonnées descriptives des ouvrages (titres, auteurs, sujets, etc.).

Ce recommender de référence atteint un score **MAP@10 de 0.15283**, qui constitue notre benchmark principal pour l'ensemble du projet. L'objectif n'est pas seulement d'atteindre ou de dépasser ce score, mais surtout de disposer d'un point de repère stable permettant de comparer différentes approches et de comprendre dans quels cas et pour quelles raisons certains modèles surpassent d'autres.

Dans la suite du projet, nous cherchons donc à égaler puis dépasser cette performance de base en testant plusieurs familles de modèles, incluant des méthodes collaboratives améliorées, des approches *content-based* et *embedding-based*, ainsi que des modèles hybrides combinant plusieurs sources de signal.

---

## 4. MODÈLES DÉVELOPPÉS

### 4.1 Stratégie globale et démarche itérative

Les résultats de l'Exploratory Data Analysis ont mis en évidence plusieurs contraintes majeures : une sparsité extrême de la matrice utilisateur–livre, une longue traîne marquée côté items, ainsi qu'un cold start structurel, en particulier pour les livres peu empruntés. Dans ce contexte, aucun modèle unique ne permet de capter l'ensemble des signaux disponibles.

Nous avons donc adopté une stratégie itérative en plusieurs phases, visant à construire progressivement un système de recommandation capable de combiner des signaux collaboratifs et des signaux sémantiques :
1.  Tester et optimiser plusieurs modèles individuels, afin d'identifier leurs forces et faiblesses respectives.
2.  Combiner les meilleurs modèles collaboratifs via une approche hybride de type stacking.
3.  Enrichir ce modèle hybride avec un modèle *content-based* à base d'embeddings, afin de capter des signaux complémentaires et mieux traiter la longue traîne et le cold start.

Tout au long du projet, nous distinguons clairement :
*   une phase d'**expérimentation**, avec évaluation locale via un split temporel user–time (80/20),
*   et une phase de **production**, où les modèles sélectionnés sont réentraînés sur 100% des données pour générer les soumissions Kaggle.

### 4.2 Phase 1 – Modèles individuels

#### 4.2.1 ALS – Filtrage collaboratif par factorisation matricielle
Le modèle **ALS (Alternating Least Squares)** est utilisé pour apprendre des représentations latentes des utilisateurs et des livres à partir des interactions implicites. Chaque utilisateur et chaque item est projeté dans un espace latent de dimension réduite, et la recommandation repose sur la similarité entre ces vecteurs.

Dans notre projet, ALS est entraîné exclusivement sur `interactions.csv`, sans utiliser aucune métadonnée. Il s'agit donc d'un filtrage collaboratif pur, particulièrement efficace pour les utilisateurs actifs.

Un grid search approfondi a été mené sur :
*   le nombre de facteurs latents,
*   le paramètre de confiance (alpha),
*   la régularisation,
*   le nombre d'itérations.

Les meilleurs résultats locaux ont été obtenus avec :
*   500 facteurs latents,
*   alpha = 80,
*   régularisation = 0.001,
*   20 itérations,

atteignant un **MAP@10 local de 0.18315** avec un split temporel user–time.
Pour la soumission Kaggle, le script `ALS_Submission_Final.py` réentraîne ensuite le modèle sur 100% des interactions, ce qui permet d'exploiter l'intégralité du signal disponible.

**Analyse**
ALS capture efficacement les préférences latentes des utilisateurs fréquents, mais souffre fortement du cold start et de la sparsité. Pris isolément, il ne permet pas de couvrir correctement la longue traîne du catalogue.

#### 4.2.2 BM25 – Filtrage collaboratif item-based (co-occurrences)
Bien que son nom puisse prêter à confusion, le modèle BM25 utilisé dans notre projet est un modèle de filtrage collaboratif *item-based*, et non un modèle *content-based*.

Il repose sur l'implémentation `BM25Recommender` de la librairie `implicit` et est entraîné sur la matrice utilisateur × item construite à partir de `interactions.csv` :
*   lignes : utilisateurs
*   colonnes : livres
*   valeurs : feedback implicite (emprunt)

Le modèle apprend des similarités item–item basées uniquement sur les co-occurrences d'emprunts. Autrement dit, deux livres sont considérés comme similaires s'ils sont fréquemment empruntés par les mêmes utilisateurs.
Les métadonnées présentes dans `items.csv` (titre, auteurs, sujets) ne sont pas utilisées par ce modèle ; elles servent uniquement à dimensionner la matrice. Dans ce contexte, BM25 est donc un **K-nearest neighbors item-based**, pondéré par une formule inspirée de BM25 en recherche d'information.

Les hyperparamètres :
*   **K** contrôle la taille du voisinage,
*   **K1** et **B** contrôlent la pondération de type BM25.

Un grid search a montré que des valeurs autour de :
*   K ≥ 500,
*   K1 ≈ 2.5,
*   B ≈ 0.1–0.2

donnaient les meilleurs résultats, avec un **MAP@10 local proche de 0.193**, faisant de BM25 le meilleur modèle individuel.
Le script `BM25_Submission_Final.py` réentraîne ensuite le modèle sur 100% des interactions pour la soumission Kaggle.

**Analyse**
BM25 est particulièrement robuste face au cold start des items, car il exploite directement les co-emprunts. En revanche, il ne capture pas de préférences latentes complexes et reste limité à des relations locales item-item.

#### 4.2.3 PM-MiniLM – Modèle content-based par embeddings sémantiques
Afin de capter des signaux absents du filtrage collaboratif, nous avons implémenté un modèle *content-based* basé sur des embeddings sémantiques. Les livres sont représentés à l'aide du modèle `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, choisi spécifiquement car une grande partie du catalogue est en langue française.

Les embeddings sont générés à partir des métadonnées textuelles (titres, sujets concaténés). Les profils utilisateurs sont construits par agrégation des embeddings des livres déjà empruntés (moyenne ou pondération temporelle), puis la recommandation repose sur une similarité cosinus.

Le meilleur score local atteint **MAP@10 ≈ 0.150**, inférieur aux modèles CF, mais ce modèle apporte un signal sémantique complémentaire, notamment pour :
*   les livres peu ou jamais empruntés,
*   les utilisateurs avec peu d'historique.

Le script `PM_Submission1.py` applique ensuite ce modèle sur l'ensemble des données pour la soumission.

**Analyse**
Pris seul, ce modèle est moins performant, mais il joue un rôle clé dans la couverture de la longue traîne et dans la diversité des recommandations.

### 4.3 Phase 2 – Modèle hybride BM25 + ALS (Stacking)

Après avoir identifié BM25 et ALS comme les deux meilleurs modèles collaboratifs, nous avons cherché à combiner leurs forces via une approche de **stacking** (learning-to-rank).
Le principe du stacking est de ne plus combiner les modèles avec des pondérations fixes, mais de laisser un modèle supervisé apprendre quand faire confiance à chaque signal.

Concrètement :
1.  BM25 et ALS génèrent chacun une liste de candidats pour chaque utilisateur.
2.  Pour chaque candidat, nous extrayons des features (scores et rangs BM25/ALS).
3.  Un `HistGradientBoostingClassifier` apprend à prédire la probabilité qu'un candidat soit pertinent.

Ce modèle agit comme un juge, capable d'arbitrer entre :
*   la robustesse item-based de BM25,
*   la capacité d'ALS à modéliser des préférences latentes.

Le modèle hybride BM25 + ALS atteint un **MAP@10 local de 0.19726**.
Le script `Stacking_Submission_Final.py` réentraîne ensuite BM25, ALS et le stacker sur 100% des données, produisant une soumission Kaggle avec un MAP@10 de **0.16199**.

### 4.4 Phase 3 – Modèle hybride ultime (CF + Content)

Le modèle hybride ultime représente l’aboutissement de notre démarche. Il repose sur une architecture en deux étapes, inspirée des approches de *learning-to-rank* utilisées dans les systèmes de recommandation à grande échelle.

Dans un premier temps, le modèle génère pour chaque utilisateur une courte liste de candidats plausibles, d’environ une centaine de livres. Cette sélection initiale est produite à partir de deux modèles collaboratifs complémentaires. Le modèle ALS capte des préférences latentes globales en s’appuyant sur les comportements d’utilisateurs similaires, tandis que le modèle BM25, dans sa version item-based, exploite les co-occurrences d’emprunts pour identifier des livres fréquemment empruntés ensemble. Cette phase de sélection permet de réduire fortement l’espace de recherche tout en conservant des candidats pertinents.

Dans un second temps, cette liste de candidats est réordonnée par un modèle supervisé jouant le rôle de “juge”, entraîné via une approche de stacking. Ce modèle apprend à estimer la probabilité qu’un utilisateur emprunte réellement un livre en combinant plusieurs types de signaux. Il utilise à la fois les scores et les rangs fournis par ALS et BM25, la similarité sémantique issue du modèle PM-MiniLM entre le profil de l’utilisateur et le livre candidat, ainsi que des informations comportementales liées aux auteurs et aux sujets. Ces signaux sont enrichis par des features normalisées sous forme de ratios, qui permettent de mesurer l’intensité des préférences, et par une version allégée des embeddings de contenu, limitée aux quatre premières dimensions après réduction PCA.

Les embeddings sémantiques sont générés à partir des titres et des sujets des livres à l’aide de PM-MiniLM, puis compressés par PCA afin de conserver les grands axes thématiques tout en réduisant le bruit et le risque de sur-apprentissage. Cette intégration s’avère particulièrement utile pour améliorer les recommandations concernant les livres peu empruntés et les utilisateurs disposant d’un historique limité, là où les modèles collaboratifs seuls atteignent leurs limites.

Le modèle de stacking, implémenté à l’aide d’un `HistGradientBoostingClassifier`, apprend ainsi quand et comment pondérer chaque signal, plutôt que de combiner les modèles selon des règles fixes. En phase de production, l’ensemble du pipeline est réentraîné sur la totalité des données disponibles, puis utilisé pour classer les candidats et produire les dix recommandations finales pour chaque utilisateur.

Ce modèle hybride ultime atteint un **score MAP@10 de 0.16673** sur Kaggle, qui correspond à notre meilleure performance finale. Il illustre clairement que ce n’est pas la performance d’un modèle pris isolément, mais bien la combinaison intelligente de signaux collaboratifs et content-based, qui permet de capter un maximum d’information et d’améliorer durablement la qualité des recommandations.

---

## 5. GAINS DE PERFORMANCE

Le modèle baseline fourni par les enseignants, basé sur un filtrage collaboratif classique, atteint un MAP@10 de 0.15283. Ce score constitue notre point de référence tout au long du projet.
Notre approche repose sur une progression méthodique et itérative, où chaque modèle est d'abord évalué individuellement, puis combiné afin de maximiser la quantité et la diversité des signaux exploités. Les résultats Kaggle obtenus illustrent clairement cette montée en performance.

### 5.1 Évolution des performances (MAP@10 Kaggle)

![Progression des Modèles](docs/images/model_progression.png)

1.  **Content-Based – PM-MiniLM-L12**
    *   **MAP@10 = 0.10861** (–28.9% vs baseline)
    *   Pris isolément, le modèle content-based est nettement en dessous du baseline. Ce résultat était attendu : notre hypothèse initiale n'était pas d'en faire un modèle autonome performant, mais de l'utiliser comme source de signal sémantique complémentaire, notamment pour la longue traîne et le cold start.

2.  **ALS (CF pur, meilleurs paramètres)**
    *   **MAP@10 = 0.15203** (–0.5% vs baseline)
    *   Malgré de bonnes performances locales, ALS seul ne parvient pas à dépasser le baseline sur Kaggle. Cela confirme les limites du filtrage collaboratif latent pur dans un contexte très sparse.

3.  **BM25 (CF item-based, Grid Search)**
    *   **MAP@10 = 0.16018** (+4.8% vs baseline)
    *   BM25, utilisé comme modèle de filtrage collaboratif item-based fondé sur les co-occurrences d'emprunts, surpasse clairement le baseline. Sa robustesse face au cold start des items et à la longue traîne explique cette amélioration, bien qu'il reste limité à des relations locales item–item.

4.  **Hybrid Stacking – BM25 + ALS**
    *   **MAP@10 = 0.16199** (+6.0% vs baseline)
    *   La combinaison de deux modèles CF complémentaires permet un gain supplémentaire. Le stacking apprend à arbitrer entre la similarité item-based de BM25 et les préférences latentes capturées par ALS, produisant des recommandations plus équilibrées.

5.  **Hybrid Stacking (Ultimate) – BM25 + ALS + PM-MiniLM**
    *   **MAP@10 = 0.16673** (+9.1% vs baseline)
    *   L'intégration du modèle content-based PM-MiniLM dans le stacking confirme notre hypothèse centrale : même si PM-MiniLM est peu performant seul, il apporte un signal sémantique décisif lorsqu'il est combiné aux modèles collaboratifs. Ce modèle constitue notre meilleure performance finale.

### 5.2 Analyse globale

Ces résultats montrent que les gains de performance ne proviennent pas d'un modèle unique, mais bien de la combinaison intelligente de signaux complémentaires :
*   co-occurrences robustes et locales (BM25),
*   préférences latentes globales (ALS),
*   similarités sémantiques profondes issues du contenu (PM-MiniLM).

Couplée à une stratégie rigoureuse d'expérimentation locale (grid search, split temporel) puis de ré-entraînement sur 100% des données pour la soumission Kaggle, cette approche hybride permet de dépasser durablement les limites du filtrage collaboratif classique, tant en performance qu'en capacité de généralisation.

### 5.3 ANALYSE QUALITATIVE

Nous avons audité le modèle sur de vrais utilisateurs pour vérifier son comportement au-delà des simples métriques.

#### ✅ Cas de Succès (Correspondance Sémantique)

**Utilisateur 2757 : L'Expert Juridique**
*   **Historique** : *Droit européen des droits de l'homme*, *Migrationsrecht*, *Constitution fédérale*.
*   **Recommandation** : *Code annoté de droit des migrations*.
*   **Analyse** : Le modèle a correctement identifié une niche très spécifique (Droit des migrations) et a recommandé un ouvrage de référence, démontrant de fortes capacités basées sur le contenu ("Content-Based").

**Utilisateur 6820 : Le Passionné d'Histoire**
*   **Historique** : *La colonisation expliquée à tous*, *Atlas des premières colonisations*.
*   **Recommandation** : *Eurafrique : aux origines coloniales de l'Union européenne*.
*   **Analyse** : Au lieu de suggérer un duplicata générique, le modèle a proposé un livre explorant un angle politique connexe, faisant preuve de sérendipité (découverte inattendue mais pertinente).

#### ❌ Analyse des Échecs (Limitations)

**Utilisateur 6246 : La "Confusion des Genres"**
*   **Historique** : A lu 5 volumes de la saga de SF/Space Opera *Red Rising*.
*   **Recommandation** : *À contre-sens* (Romance Ados / Drame).
*   **Diagnostic** : Probablement un faux positif lié aux métadonnées. Le modèle a matché des mots-clés comme "saga" ou "jeune adulte" sans distinguer le contexte "Science-Fiction", soulignant une limite des fonctionnalités purement TF-IDF/BM25.

**Utilisateur 5671 : La Victime de la "Dirty Data"**
*   **Historique** : Manuels de chimie (*Principes de chimie*).
*   **Recommandation** : *"Numéro de document erroné lors de l'inscription..."*
*   **Diagnostic** : Ceci met en lumière des problèmes de qualité des données. La base de données contient des entrées erronées où des messages d'erreur système ont été enregistrés comme titres de livres. Le modèle, ne trouvant pas de meilleure correspondance, a fait remonter ce bruit.

---

## 6. OUTILS, IA GÉNÉRATIVE ET CONTRAINTES OFFLINE

### 6.1 Stack technique et bibliothèques

Notre système de recommandation a été développé entièrement en Python 3.8+ en utilisant un écosystème standard de bibliothèques open-source en machine learning et data science.

**Bibliothèques principales :**
*   **implicit (0.7.2)**
    *   Implémentation optimisée de l'algorithme ALS (Alternating Least Squares) pour le filtrage collaboratif sur données implicites. Cette bibliothèque utilise des calculs matriciels hautement optimisés via Cython, permettant d'entraîner un modèle à 500 facteurs sur 87 000 interactions en moins de 2 minutes.
*   **scikit-learn (1.3.0)**
    *   Utilisée pour plusieurs composants critiques :
    *   `HistGradientBoostingClassifier` pour le modèle de stacking final
    *   PCA pour la réduction dimensionnelle des embeddings (384 → 32 dimensions)
    *   `GroupShuffleSplit` pour la validation croisée respectant les groupes d'utilisateurs
    *   Métriques d'évaluation personnalisées
*   **sentence-transformers (2.2.2)**
    *   Framework basé sur PyTorch pour générer les embeddings sémantiques des livres. Le modèle `paraphrase-multilingual-MiniLM-L12-v2` produit des vecteurs de 384 dimensions capturant le sens des titres et sujets dans un contexte multilingue.
*   **pandas (2.0.3) & numpy (1.24.3)**
    *   Manipulation de données tabulaires et calculs vectorisés. Essentiels pour gérer 15 291 livres, 7 838 utilisateurs et ~280 000 paires candidates générées.
*   **Flask (2.3.0)**
    *   Framework web léger pour la démonstration interactive du système via une interface utilisateur simple (optionnel, non requis pour la soumission).

**Environnement de développement :**
*   **Jupyter Notebook** : Expérimentation rapide et prototypage des différents modèles
*   **Git/GitHub** : Versionnage du code et collaboration d'équipe
*   **VSCode** : Éditeur principal pour les scripts de production

**Infrastructure de calcul :**
*   **CPU uniquement** : Aucun GPU nécessaire (entraînement ALS + BM25 + stacking < 30 minutes sur un laptop standard)
*   **RAM** : ~8GB recommandés pour charger confortablement les matrices creuses et les embeddings
*   **Stockage** : ~200MB pour les datasets + embeddings + modèles entraînés

### 6.2 Utilisation de l'IA générative

Conformément aux recommandations académiques, nous documentons de manière transparente l'utilisation de Large Language Models (LLMs) comme assistants de développement durant ce projet.

**Outils d'IA générative utilisés :**
*   Gemini 3 pro et Claude (Sonnet 3.5) : Assistance au développement, debugging et documentation

**Contributions spécifiques de l'IA :**
1.  **Architecture et Design Patterns**
    *   Suggestion de l'approche *Generate-then-Rank* (génération de candidats → ré-ranking) comme paradigme scalable
    *   Recommandation de séparer les scripts en modules distincts (embeddings, candidats, stacking)
    *   Explication des compromis entre ALS et SVD pour le filtrage collaboratif implicite
2.  **Debugging et Optimisation**
    *   Identification d'un goulot d'étranglement dans les calculs de similarité cosinus (suggestion d'utiliser `scipy.sparse` au lieu de boucles Python)
    *   Correction d'un bug subtil dans le découpage temporel (utilisateurs avec 1 seule interaction causaient une division par zéro)
    *   Explication de pourquoi la validation croisée standard fuit les données utilisateur (nécessité de `GroupShuffleSplit`)
3.  **Documentation et Clarté du Code**
    *   Génération de docstrings détaillées pour les fonctions principales
    *   Suggestions de noms de variables plus explicites (ex : `user_profile_embedding` au lieu de `up_emb`)
    *   Aide à la rédaction des commentaires inline expliquant les choix algorithmiques
4.  **Compréhension Théorique**
    *   Explications sur l'impact des hyperparamètres BM25 (K1, B) dans le contexte des recommandations
    *   Clarifications sur la différence entre PCA sur embeddings normalisés vs non-normalisés
    *   Tutoriel sur la métrique MAP@10 et pourquoi elle est adaptée aux recommandations top-N

**Limites rencontrées avec l'IA :**
*   **Hallucinations techniques** : L'IA a initialement suggéré des paramètres inexistants pour la bibliothèque implicit (ex : `similarity='cosine'` qui n'existe pas en ALS). Une vérification systématique contre la documentation officielle était nécessaire.
*   **Manque de contexte métier** : L'IA ne connaissait pas les spécificités de notre jeu de données (distribution temporelle des emprunts, saisonnalité académique). Les choix stratégiques (ex : privilégier `author_ratio` vs `publisher_count`) ont été entièrement décidés par l'équipe après analyse exploratoire.
*   **Code non-optimisé** : Les suggestions de code fonctionnent mais ne sont pas toujours les plus efficaces (ex : boucles Python au lieu d'opérations vectorisées avec NumPy).

**Validation et Adaptation Humaine :**
Chaque suggestion d'IA a été :
1.  Testée sur un sous-ensemble de données
2.  Validée contre la documentation officielle des bibliothèques
3.  Adaptée aux contraintes spécifiques de notre projet (taille du dataset, métrique d'évaluation, temps d'exécution)
4.  Comprise par l'équipe avant intégration (pas de code « boîte noire »)

**Bilan**
L'IA générative a accéléré le développement d'environ 50% (estimation subjective), principalement en réduisant le temps de recherche documentaire et de debugging initial. Cependant, elle n'a pas remplacé :
*   La compréhension algorithmique profonde (pourquoi ALS converge, comment fonctionne le gradient boosting)
*   Les décisions de design métier (quelles features inclure, comment gérer le cold start)
*   L'analyse critique des résultats (pourquoi certains modèles échouent sur certains utilisateurs)

### 6.3 Contraintes Offline et Reproductibilité

Le projet respecte strictement la contrainte d'exécution offline : aucune connexion Internet n'est nécessaire une fois les dépendances installées.

**Aucune Dépendance Externe :**
*   Aucun appel à des APIs externes (AWS SageMaker, Google Cloud AI, OpenAI API)
*   Pas de scraping web ou de téléchargement dynamique de données
*   Tous les calculs effectués localement sur du matériel standard

**Stockage Local des Modèles :**
*   Le modèle Sentence-Transformers (`paraphrase-multilingual-MiniLM-L12-v2`) est téléchargé une fois lors de l'installation et mis en cache localement dans le répertoire standard PyTorch
*   Tous les embeddings générés sont sauvegardés au format CSV et réutilisés entre les exécutions
*   Les modèles entraînés (ALS, BM25, classificateur de stacking) peuvent être sérialisés avec pickle ou joblib pour réutilisation immédiate

**Reproductibilité Garantie :**
Le projet inclut un fichier `requirements.txt` avec les versions exactes des dépendances :
```text
implicit==0.7.2
scikit-learn==1.3.0
sentence-transformers==2.2.2
pandas==2.0.3
numpy==1.24.3
scipy==1.11.0
```
L'installation est simple : `pip install -r requirements.txt`

**Coût Économique et Temps de Calcul:**
*   **Coût Total : 0$**. Toutes les bibliothèques sont gratuites et open-source (licences MIT/Apache 2.0). Aucun frais d'API ou de calcul cloud.
*   **Temps de Calcul** :
    *   Génération des embeddings (unique) : ~5 minutes
    *   Entraînement du pipeline complet : ~10 minutes sur CPU standard
    *   Inférence (top-10 pour tous les utilisateurs test) : <2 minutes

**Avantages de l'Approche Offline :**
*   **Stabilité** : Aucune dépendance à la disponibilité de services tiers ou à la connectivité réseau
*   **Transparence** : Tous les calculs sont entièrement auditables et reproductibles localement
*   **Confidentialité** : Aucune donnée utilisateur transmise à des serveurs externes, respectant la confidentialité des lecteurs de bibliothèque
*   **Pédagogie** : Compréhension complète de chaque composant du pipeline sans dépendre de services cloud « boîte noire »

---

## 7. COLLABORATION ET SOURCES

### 7.1 Collaboration d'Équipe

**Membres de l'Équipe :**
Noah Issah, Marcelo Gonçalves, Luka Mihajlovic

**Répartition du Travail :**
Le projet a suivi une approche de développement itérative avec des réunions de synchronisation régulières. Chaque membre a contribué à plusieurs composants tout en maintenant une conscience de l'architecture globale du système à travers une documentation partagée et des révisions de code.

**Workflow de Développement :**
*   **Semaine 1** : Analyse exploratoire des données, implémentations des baselines, recherche sur les approches de recommandation
*   **Semaine 2** : Développement parallèle des composants de filtrage collaboratif (ALS, BM25) et basés sur le contenu (embeddings)
*   **Semaine 3** : Phase d'intégration, pipeline de génération de candidats, feature engineering, entraînement du modèle de stacking
*   **Semaine 4** : Optimisation des hyperparamètres, validation, préparation de la soumission finale, rédaction du rapport

**Outils de Communication :**
*   GitHub : Versionnage, révision de code, suivi des problèmes
*   Discord/Slack : Communication quotidienne, résolution rapide de problèmes
*   Google Docs : Notes partagées sur les expériences, suivi des résultats, rédaction du rapport

**Prise de Décision Collaborative :**
Les décisions architecturales majeures (ex : adoption du paradigme Generate-then-Rank, sélection de 13 features pour le stacking, choix d'author_ratio plutôt que publisher_count) ont été prises collectivement lors de discussions d'équipe appuyées par des preuves expérimentales.

### 7.2 Ressources Externes

**Documentation Technique :**
*   Documentation de la bibliothèque `implicit` : Détails d'implémentation pour les classes ALS et BM25Recommender, stratégies d'optimisation
*   Documentation `scikit-learn` : Hyperparamètres de HistGradientBoostingClassifier, méthodologie de validation GroupShuffleSplit, réduction dimensionnelle PCA
*   Documentation `sentence-transformers` : Critères de sélection de modèles, support multilingue, génération d'embeddings avec MiniLM

**Vidéos Éducatives :**
*   Knowledge Doctor (YouTube) : Fondamentaux du machine learning, concepts de filtrage collaboratif, explications du gradient boosting
*   Divers tutoriels YouTube : Implémentations pratiques de systèmes de recommandation, techniques de factorisation matricielle, stratégies de feature engineering

**Matériel de Cours :**
*   Notes de cours sur les fondamentaux des systèmes de recommandation et le clustering de données
*   Exemples de code d'assignments pour le nettoyage de données et les approches de recommandation de base

### 7.3 Originalité du Code

**Implémentation Originale :**
Tout le code de ce projet a été écrit par l'équipe. Bien que nous ayons consulté la documentation et les exemples des dépôts officiels des bibliothèques (ex : exemples implicit, tutoriels scikit-learn), aucun code n'a été directement copié de sources externes ou d'autres équipes de compétition.

**Inspiration vs Copie :**
*   **Inspiré par** : Patterns généraux de la documentation des bibliothèques (ex : boucle d'entraînement ALS standard)
*   **Adapté** : Pipeline de feature engineering, stratégie de fusion multi-modèles de candidats, architecture de stacking
*   **Entièrement Original** : Calcul de similarité de profil matching, normalisation de features basée sur les ratios, processus de sélection de 13 features

Tous les membres de l'équipe ont revu le code des autres pour assurer compréhension et maintenabilité.

### 7.4 Interactions avec d'Autres Équipes

Nous avons participé à des discussions conceptuelles générales avec d'autres équipes du cours concernant les approches de haut niveau (compromis entre collaboratif et basé sur le contenu) et la méthodologie d'évaluation (vérification du calcul du MAP@10).
Conformément aux politiques d'intégrité académique, aucun code, détail de feature engineering ou architecture de modèle spécifique n'a été partagé entre les équipes. Tous les insights compétitifs ont été dérivés indépendamment par l'expérimentation.

### 7.5 Remerciements

Nous remercions le professeur et les assistants du cours pour avoir fourni le jeu de données et le cadre de la compétition. Reconnaissance spéciale à la communauté open-source maintenant les bibliothèques qui ont rendu ce projet possible (implicit, scikit-learn, sentence-transformers). Les outils d'IA générative (Gemini, Claude) ont fourni une assistance précieuse comme documenté dans la Section 6.2, bien que toutes les décisions finales et implémentations restent notre propre travail.

---

## 8. SCORE KAGGLE ET GUIDE D'EXÉCUTION

### 8.1 Résultats de la Compétition
*   **Nom de l'Équipe** : Moka Express
*   **Score Kaggle Final** : **0,16673** (MAP@10 sur le classement public)
*   **Performance vs Baseline** : +9,1% d'amélioration par rapport au score baseline de 0,15283

### 8.2 Prérequis Système
*   Python 3.8 ou supérieur
*   Gestionnaire de paquets pip
*   Connexion Internet uniquement pour l'installation initiale (téléchargement des modèles pré-entraînés)

### 8.3 Instructions d'Installation

**Étape 1 : Cloner le Dépôt**
```bash
git clone https://github.com/marcelo-fg/Moka_Express
cd Moka_Express
```

**Étape 2 : Installer les Dépendances**
```bash
pip install -r requirements.txt
```
Cela installera toutes les bibliothèques requises avec les versions exactes :
*   `implicit` 0.7.2
*   `scikit-learn` 1.3.0
*   `sentence-transformers` 2.2.2
*   `pandas` 2.0.3
*   `numpy` 1.24.3
*   `scipy` 1.11.0
*   `Flask` 2.3.0 (optionnel, pour la démo web)

### 8.4 Pipeline d'Exécution

Le projet est conçu pour être opérationnel immédiatement après l'installation ("Plug & Play").

**A. Lancement Rapide (Mode Démo)**
Une fois les dépendances installées, l'application est prête à l'emploi car les prédictions du meilleur modèle sont déjà incluses.
```bash
cd frontend
python app.py
# Ouvrez votre navigateur sur http://127.0.0.1:5000/
# Utilisez l'ID '12' ou '42' pour tester.
```

**B. Reproduction des Résultats (Optionnel)**
Si vous souhaitez ré-entraîner l'intégralité du pipeline (Embeddings + Stacking) et régénérer le fichier de prédictions à partir de zéro :
```bash
# Exécution du pipeline complet (Embeddings -> Entraînement -> Prédiction)
python model/final_model.py
```
*Note : Cette opération peut prendre plusieurs minutes car elle recalcule les vecteurs IA et ré-entraîne le classifieur. Le résultat écrasera le fichier `submission_stacking_ultimate.csv`.*

### 8.5 Structure du Projet

Voici l'organisation des dossiers et fichiers principaux du dépôt Git :

*   **`frontend/`**: Contient le code de l'application Web.
    *   `app.py` : Le serveur Flask (Backend) qui charge les données et gère les pages.
*   **`model/`** : Le cœur algorithmique.
    *   `final_model.py` : Script "tout-en-un" pour régénérer le modèle et les prédictions (Embeddings + Stacking).
*   **`data/`** : Les données d'entrée (non suivies par Git pour les gros fichiers, sauf `.gitkeep`).
    *   `items.csv` : Métadonnées des livres.
    *   `interactions.csv` : Historique des utilisateurs.
*   **`submissions/`**: Les fichiers de résultats.
    *   `submission_stacking_ultimate.csv`: Le fichier de prédictions final utilisé par l'application.
*   **`experiments/`**: Laboratoire de recherche (Notebooks, scripts d'essais, archives).
*   **`static/`**: Ressouces Web (Fichiers CSS, Images, Fonds d'écran).
*   **`templates/`**: Fichiers HTML (Pages du site : `home.html`, `index.html`).
*   **`requirements.txt`** : Liste des librairies Python nécessaires pour installer le projet.

---

**Support**
Pour toute aide supplémentaire, consultez la documentation dans `docs/` ou contactez les membres de l'équipe à leur adresse e-mail UNIL.

*Ce guide assure la reproductibilité complète de notre système de recommandation, des données brutes à la soumission Kaggle finale, permettant une vérification indépendante de nos métriques de performance rapportées.*
