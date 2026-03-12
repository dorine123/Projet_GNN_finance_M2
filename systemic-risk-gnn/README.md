# Systemic Risk Analysis with Graph Neural Networks

## Description

Ce projet propose une simulation simple de l'analyse du **risque systémique dans un réseau financier** en utilisant des **Graph Neural Networks (GNN)**.

Les institutions financières sont représentées sous forme de **graphe** :

* les **banques = nœuds**
* les **relations financières = arêtes**

Le projet permet de :

* générer un réseau financier simulé
* analyser le risque systémique avec un modèle GNN
* simuler la faillite d'une banque
* observer la propagation du risque

Une **interface interactive avec des boutons** permet de déclencher ces actions.

---

# Architecture du projet

```
systemic-risk-gnn
│
├── data
│
├── model
│   └── gnn_model.py
│
├── simulation
│   └── contagion.py
│
├── interface
│   └── app.py
│
├── notebook
│   └── systemic_risk_analysis.ipynb
│
├── requirements.txt
│
└── main.py
```

---

# Prérequis

Avant de commencer, assurez-vous d'avoir installé :

* Python 3.9 ou supérieur
* VS Code
* pip

---

# Installation du projet

## 1. Cloner ou créer le projet

Créer un dossier :

```
systemic-risk-gnn
```

Puis ouvrir le dossier dans **VS Code**.

---

## 2. Créer un environnement virtuel

Dans le terminal VS Code :

```
python -m venv venv
```

Activer l'environnement.

```
source venv/Scripts/activate
```

---

# Installation des dépendances

Créer un fichier `requirements.txt`.

```
torch
torch-geometric
networkx
matplotlib
streamlit
pandas
```

Installer les librairies :

```
pip install -r requirements.txt
```

---

# Description des modules

## model/gnn_model.py

Contient l'implémentation du **modèle Graph Neural Network** utilisé pour analyser le réseau financier.

Le modèle utilise des couches **Graph Convolutional Network (GCN)**.

---

## simulation/contagion.py

Ce module :

* génère un réseau financier simulé
* crée les features des banques
* construit la structure du graphe utilisée par le modèle

---

## interface/app.py

Ce fichier contient **l'interface interactive** utilisant **Streamlit**.

Les boutons disponibles permettent de :

* générer un réseau financier
* lancer l'analyse de risque
* simuler la faillite d'une banque

---

# Lancer l'application

Dans le terminal VS Code :

```
streamlit run interface/app.py
```

Une page web s'ouvrira automatiquement dans le navigateur.

---

# Interface utilisateur

L'application propose plusieurs boutons :

## Generate Financial Network

Crée un graphe représentant les relations entre banques.

## Run GNN Risk Analysis

Applique le modèle GNN pour calculer un **score de risque** pour chaque banque.

## Simulate Bank Failure

Simule la faillite d'une banque et affiche les institutions affectées.

---

# Notebook scientifique

Le dossier `notebook` contient un **Jupyter Notebook** permettant de :

* tester le modèle
* analyser les résultats
* visualiser les graphes

Il peut être utilisé pour :

* l'expérimentation
* la démonstration académique
* les analyses approfondies.

---

# Améliorations possibles

Plusieurs extensions peuvent être ajoutées :

* simulation de réseaux financiers plus grands
* ajout de **Graph Attention Networks (GAT)**
* analyse temporelle avec **Temporal GNN**
* visualisation dynamique de la propagation du risque
* intégration de données financières réelles.

---

# Objectif académique

Ce projet est destiné à :

* illustrer l'utilisation des **Graph Neural Networks**
* analyser les **réseaux financiers complexes**
* simuler la **contagion financière**

Il peut servir de **base pour un projet de recherche ou un mémoire en Intelligence Artificielle**.

---

# Auteur

Projet académique – Analyse du risque systémique par Graph Neural Networks.
