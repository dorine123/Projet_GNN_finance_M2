import networkx as nx
import torch
import random
import numpy as np
import time  # Ajouter cet import
from torch_geometric.data import Data

def create_financial_network(seed=None):
    """
    Crée un réseau financier aléatoire avec cycles/boucles
    Si seed est None, un nouveau graphe aléatoire est généré à chaque appel
    """
    # IMPORTANT: Utiliser l'heure comme seed si non spécifiée
    if seed is None:
        seed = int(time.time() * 1000) % 10000  # Seed basée sur l'heure
    
    # Initialiser le générateur aléatoire avec cette seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Types d'institutions
    bank_names = ["Bank_A", "Bank_B", "Bank_C", "Bank_D", "Bank_E", "Bank_F"]
    insurance_names = ["Insurance_G", "Insurance_H"]
    hedgefund_names = ["HedgeFund_I", "HedgeFund_J", "HedgeFund_K"]
    
    # Sélection aléatoire du nombre d'institutions (entre 5 et 10)
    n_banks = random.randint(3, 6)
    n_insurance = random.randint(0, 2)
    n_hedgefunds = random.randint(0, 3)
    
    # Construction de la liste des institutions
    banks = []
    banks.extend(bank_names[:n_banks])
    banks.extend(insurance_names[:n_insurance])
    banks.extend(hedgefund_names[:n_hedgefunds])
    
    # Mélanger l'ordre pour plus de variété
    random.shuffle(banks)
    
    # Création du graphe
    G = nx.Graph()
    G.add_nodes_from(banks)
    
    # Ajout d'arêtes aléatoires avec probabilité variable
    edges = []
    
    # Probabilité de base pour les connexions
    base_prob = 0.4
    
    for i, u in enumerate(banks):
        for j, v in enumerate(banks):
            if i >= j:  # Éviter les doublons
                continue
            
            # Probabilité ajustée selon le type d'institution
            prob = base_prob
            
            # Plus de connexions entre banques
            if "Bank" in u and "Bank" in v:
                prob = 0.6
            # Moins de connexions entre banques et autres types
            elif ("Bank" in u and "HedgeFund" in v) or ("Bank" in v and "HedgeFund" in u):
                prob = 0.3
            
            # Décision aléatoire d'ajouter l'arête
            if random.random() < prob:
                edges.append((u, v))
                G.add_edge(u, v)
    
    # Assurer un minimum de connexions pour éviter les nœuds isolés
    ensure_minimum_connectivity(G, banks)
    
    # Génération des features aléatoires
    n_nodes = len(banks)
    n_features = 5  # Nombre de features financières
    
    # Features avec variations aléatoires
    features = torch.rand(n_nodes, n_features) * 0.5 + 0.3  # Entre 0.3 et 0.8
    
    # Construction de edge_index
    edge_list = []
    for u, v in G.edges():
        u_idx = banks.index(u)
        v_idx = banks.index(v)
        edge_list.append([u_idx, v_idx])
    
    if edge_list:  # S'il y a des arêtes
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    else:
        # Si pas d'arêtes, créer au moins une connexion
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        G.add_edge(banks[0], banks[1])
    
    data = Data(x=features, edge_index=edge_index)
    
    return G, data, banks

def ensure_minimum_connectivity(G, banks):
    """Assure que tous les nœuds sont connectés (pas d'isolés)"""
    # Vérifier les nœuds isolés
    isolated = [node for node in banks if G.degree(node) == 0]
    
    for node in isolated:
        # Connecter à un nœud aléatoire
        other = random.choice([n for n in banks if n != node and G.degree(n) > 0] or banks)
        if other != node:
            G.add_edge(node, other)