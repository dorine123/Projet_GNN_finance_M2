import sys
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from simulation.contagion import create_financial_network  # VOTRE fonction originale

# ============================================================================
# DÉFINITION DU MODÈLE GNN
# ============================================================================

class SysRiskGNN(nn.Module):
    """
    Modèle GNN pour la prédiction du risque systémique
    """
    def __init__(self, input_dim=3, hidden_dim=16, output_dim=1):
        super(SysRiskGNN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        
        # Couches pour la prédiction de détresse
        self.distress_head = nn.Sequential(
            nn.Linear(hidden_dim, 8),
            nn.ReLU(),
            nn.Linear(8, output_dim),
            nn.Sigmoid()
        )
        
        # Couches pour la prédiction du risque systémique
        self.srisk_head = nn.Sequential(
            nn.Linear(hidden_dim, 8),
            nn.ReLU(),
            nn.Linear(8, output_dim)
        )
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        
        x = self.conv3(x, edge_index)
        x = F.relu(x)
        
        distress = self.distress_head(x)
        srisk = self.srisk_head(x)
        
        return distress, srisk


# ============================================================================
# FONCTIONS D'ENTRAÎNEMENT (CORRIGÉES)
# ============================================================================

def set_seed(seed=42):
    """Fixe toutes les seeds pour des résultats reproductibles"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def prepare_data(data):
    """Prépare les données pour le modèle"""
    if hasattr(data, 'x'):
        # Adapter les features à 3 dimensions si nécessaire
        if data.x.shape[1] != 3:
            if data.x.shape[1] > 3:
                data.x = data.x[:, :3]
            else:
                padding = torch.zeros(data.x.shape[0], 3 - data.x.shape[1])
                data.x = torch.cat([data.x, padding], dim=1)
    
    return data

def generate_synthetic_targets(data):
    """
    Génère des cibles synthétiques pour l'entraînement
    CORRECTION: Utilisation de PyTorch au lieu de NumPy
    """
    n_nodes = data.x.shape[0]
    
    # Features (déjà en tenseur PyTorch)
    features = data.x
    
    # Calcul des degrés (nombre de connexions)
    if data.edge_index.numel() > 0:
        degrees = torch.bincount(data.edge_index[0], minlength=n_nodes).float()
    else:
        degrees = torch.ones(n_nodes)
    
    normalized_degrees = degrees / (degrees.max() + 1)
    
    # CORRECTION: mean(dim=1) fonctionne avec PyTorch, pas avec NumPy
    target_distress = 0.3 * features.mean(dim=1) + 0.7 * normalized_degrees
    target_distress = torch.sigmoid(target_distress).unsqueeze(1)
    
    # Risque systémique
    target_srisk = 0.5 * target_distress + 0.5 * torch.rand(n_nodes, 1) * 0.3
    target_srisk = torch.sigmoid(target_srisk)
    
    return target_distress, target_srisk

def train_model(model, data, epochs=200, lr=0.01, verbose=True):
    """
    Entraîne le modèle sur les données
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # Générer des cibles synthétiques
    target_distress, target_srisk = generate_synthetic_targets(data)
    
    # Mode entraînement
    model.train()
    
    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Forward pass
        distress, srisk = model(data)
        
        # Calcul de la perte
        loss_distress = criterion(distress, target_distress)
        loss_srisk = criterion(srisk, target_srisk)
        loss = loss_distress + loss_srisk
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if verbose and (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    
    # Mode évaluation
    model.eval()
    
    return model, losses


# ============================================================================
# APPLICATION STREAMLIT (AVEC VOTRE create_financial_network)
# ============================================================================

# Fixer les seeds
set_seed(42)

st.title("Analyseur de Risque Systémique avec GNN")
st.markdown("---")

# Initialisation du session state
if 'graph' not in st.session_state:
    st.session_state['graph'] = None
if 'banks' not in st.session_state:
    st.session_state['banks'] = None
if 'data' not in st.session_state:
    st.session_state['data'] = None
if 'model' not in st.session_state:
    st.session_state['model'] = None
if 'model_trained' not in st.session_state:
    st.session_state['model_trained'] = False
if 'training_losses' not in st.session_state:
    st.session_state['training_losses'] = None
if 'last_results' not in st.session_state:
    st.session_state['last_results'] = None

st.header("Réseau Financier")

col1, col2 = st.columns([1, 1])

with col1:
    if st.button("🔄 Générer le réseau financier", key="generate_network_btn", use_container_width=True):
        with st.spinner("Génération du réseau..."):
            # UTILISATION DE VOTRE FONCTION ORIGINALE
            G, data, banks = create_financial_network()
            
            # Préparer les données pour le modèle
            data = prepare_data(data)
            
            # Sauvegarder
            st.session_state['graph'] = G
            st.session_state['banks'] = banks
            st.session_state['data'] = data
            st.session_state['model'] = None
            st.session_state['model_trained'] = False
            st.session_state['last_results'] = None
            
            # Statistiques
            st.write(f"**Topologie générée :** {G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes")
            
            # Détection des cycles
            try:
                cycles = list(nx.simple_cycles(G.to_directed()))
                n_cycles = sum(1 for c in cycles if len(c) >= 3)
                st.write(f"**Nombre de cycles :** {n_cycles}")
            except:
                st.write("**Nombre de cycles :** Non calculable")
            
            # Visualisation
            fig, ax = plt.subplots(figsize=(8, 6))
            pos = nx.spring_layout(G, seed=42)
            nx.draw(G, pos, with_labels=True, node_color='lightblue', 
                    node_size=500, font_size=10, font_weight='bold', ax=ax)
            st.pyplot(fig)
            
            st.success(f"Réseau généré avec {len(banks)} institutions")

with col2:
    if st.session_state['banks']:
        st.write("**Institutions disponibles :**")
        cols = st.columns(3)
        for i, bank in enumerate(st.session_state['banks']):
            cols[i % 3].write(f"🏦 {bank}")
    else:
        st.info("Générez d'abord le réseau financier")

st.markdown("---")
st.header("Analyse des Risques")

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    train_btn = st.button("🎓 Entraîner le modèle", key="train_model_btn", use_container_width=True)

with col2:
    analyze_btn = st.button("📊 Analyser les risques", key="analyze_risks_btn", use_container_width=True)

with col3:
    reset_btn = st.button("🔄 Réinitialiser le modèle", key="reset_model_btn", use_container_width=True)

# Entraînement
if train_btn:
    if st.session_state['data'] is None:
        st.error("❌ Veuillez d'abord générer un réseau financier")
    else:
        with st.spinner("Entraînement du modèle en cours..."):
            data = st.session_state['data']
            
            model = SysRiskGNN(input_dim=3, hidden_dim=16)
            model, losses = train_model(model, data, epochs=200, verbose=False)
            
            st.session_state['model'] = model
            st.session_state['model_trained'] = True
            st.session_state['training_losses'] = losses
            
            st.success("✅ Modèle entraîné avec succès!")
            
            # Courbe d'apprentissage
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(losses)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_title("Courbe d'apprentissage")
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

# Réinitialisation
if reset_btn:
    st.session_state['model'] = None
    st.session_state['model_trained'] = False
    st.session_state['training_losses'] = None
    st.session_state['last_results'] = None
    st.success("🔄 Modèle réinitialisé")

# Analyse
if analyze_btn:
    if st.session_state['data'] is None:
        st.error("❌ Veuillez d'abord générer un réseau financier")
    else:
        with st.spinner("Analyse en cours..."):
            data = st.session_state['data']
            banks = st.session_state['banks']
            
            if st.session_state['model'] is None or not st.session_state['model_trained']:
                st.warning("⚠️ Modèle non entraîné. Entraînement automatique...")
                model = SysRiskGNN(input_dim=3, hidden_dim=16)
                model, losses = train_model(model, data, epochs=200, verbose=False)
                st.session_state['model'] = model
                st.session_state['model_trained'] = True
                st.session_state['training_losses'] = losses
            else:
                model = st.session_state['model']
            
            # Prédictions
            model.eval()
            with torch.no_grad():
                distress, srisk = model(data)
            
            # Conversion
            distress_values = distress.detach().cpu().numpy().flatten()
            srisk_values = srisk.detach().cpu().numpy().flatten()
            
            # Ajustement des longueurs
            if len(distress_values) < len(banks):
                distress_values = np.pad(distress_values, (0, len(banks) - len(distress_values)))
                srisk_values = np.pad(srisk_values, (0, len(banks) - len(srisk_values)))
            elif len(distress_values) > len(banks):
                distress_values = distress_values[:len(banks)]
                srisk_values = srisk_values[:len(banks)]
            
            st.session_state['last_results'] = (distress_values, srisk_values)
            
            # DataFrame
            results_df = pd.DataFrame({
                'Banque': banks,
                'Probabilité de détresse': [f"{d:.4f}" for d in distress_values],
                'Score de risque systémique': [f"{s:.4f}" for s in srisk_values]
            })
            
            st.dataframe(results_df, use_container_width=True)
            
            # Visualisation
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            ax1.bar(banks, distress_values, color='skyblue')
            ax1.set_title('Probabilités de détresse par institution')
            ax1.set_xlabel('Institution')
            ax1.set_ylabel('Probabilité')
            ax1.tick_params(axis='x', rotation=45)
            ax1.set_ylim(0, 1)
            
            ax2.bar(banks, srisk_values, color='lightcoral')
            ax2.set_title('Scores de risque systémique par institution')
            ax2.set_xlabel('Institution')
            ax2.set_ylabel('Score')
            ax2.tick_params(axis='x', rotation=45)
            ax2.set_ylim(0, 1)
            
            plt.tight_layout()
            st.pyplot(fig)

st.markdown("---")
st.header("Simulation de Contagion")

col1, col2 = st.columns([2, 1])

with col1:
    bank_letter = st.text_input("🔤 Entrez la lettre de la banque en faillite (A, B, C, ...):", 
                                value="", 
                                placeholder="Ex: A, B, C",
                                key="bank_letter_input")
    
    if st.session_state['banks']:
        selected_bank = st.selectbox("🏦 Ou sélectionnez la banque:", 
                                     st.session_state['banks'],
                                     index=0 if st.session_state['banks'] else None,
                                     key="bank_selectbox")
    else:
        selected_bank = None

with col2:
    st.write("")
    st.write("")
    simulate_btn = st.button("💥 Simuler la faillite", key="simulate_failure_btn", use_container_width=True)

if simulate_btn:
    if st.session_state['graph'] is None:
        st.error("❌ Veuillez d'abord générer le réseau financier")
    else:
        G = st.session_state['graph']
        banks = st.session_state['banks']
        
        # Déterminer la banque
        failed_bank = None
        
        if bank_letter and bank_letter.strip():
            letter = bank_letter.strip().upper()
            potential_banks = [f"Bank_{letter}", f"Bank{letter}", letter]
            
            for potential in potential_banks:
                if potential in banks:
                    failed_bank = potential
                    break
            
            if not failed_bank:
                st.error(f"❌ Aucune banque trouvée pour '{bank_letter}'")
        
        elif selected_bank:
            failed_bank = selected_bank
        elif banks:
            failed_bank = banks[0]
            st.info(f"ℹ️ Utilisation de {failed_bank} par défaut")
        
        if failed_bank and failed_bank in G:
            neighbors = list(G.neighbors(failed_bank))
            
            st.success(f"### 💥 Institution en faillite : **{failed_bank}**")
            
            if neighbors:
                st.warning(f"### ⚠️ Institutions directement affectées ({len(neighbors)})")
                
                cols = st.columns(min(len(neighbors), 4))
                for i, bank in enumerate(neighbors):
                    col_idx = i % 4
                    cols[col_idx].markdown(
                        f"<div style='background-color: #ff9800; padding: 10px; border-radius: 20px; "
                        f"text-align: center; font-weight: bold; color: white; margin: 5px;'>{bank}</div>", 
                        unsafe_allow_html=True
                    )
                
                # Effets secondaires
                cascade_effects = []
                for neighbor in neighbors:
                    second_neighbors = [n for n in G.neighbors(neighbor) 
                                      if n != failed_bank and n not in neighbors]
                    cascade_effects.extend(second_neighbors)
                
                if cascade_effects:
                    unique_effects = list(set(cascade_effects))
                    st.info("### 🔄 Effets de second degré")
                    cols = st.columns(min(len(unique_effects), 4))
                    for i, bank in enumerate(unique_effects):
                        col_idx = i % 4
                        cols[col_idx].markdown(
                            f"<div style='background-color: #ffd700; padding: 8px; border-radius: 15px; "
                            f"text-align: center; font-weight: bold; margin: 5px;'>{bank}</div>", 
                            unsafe_allow_html=True
                        )
                else:
                    st.write("Aucun effet indirect détecté.")
                
                # Visualisation
                fig, ax = plt.subplots(figsize=(10, 8))
                pos = nx.spring_layout(G, seed=42)
                
                node_colors = []
                node_sizes = []
                for node in G.nodes():
                    if node == failed_bank:
                        node_colors.append('red')
                        node_sizes.append(800)
                    elif node in neighbors:
                        node_colors.append('orange')
                        node_sizes.append(600)
                    elif cascade_effects and node in cascade_effects:
                        node_colors.append('yellow')
                        node_sizes.append(500)
                    else:
                        node_colors.append('lightblue')
                        node_sizes.append(400)
                
                nx.draw(G, pos, with_labels=True, node_color=node_colors, 
                       node_size=node_sizes, font_size=9, font_weight='bold',
                       edge_color='gray', width=0.5, ax=ax)
                
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor='red', label='En faillite'),
                    Patch(facecolor='orange', label='Directement affecté'),
                    Patch(facecolor='yellow', label='Indirectement affecté'),
                    Patch(facecolor='lightblue', label='Non affecté')
                ]
                ax.legend(handles=legend_elements, loc='upper right')
                
                st.pyplot(fig)
            else:
                st.info(f"ℹ️ Aucune institution directement affectée")

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 10px;'>
    Analyseur de Risque Systémique avec GNN
</div>
""", unsafe_allow_html=True)