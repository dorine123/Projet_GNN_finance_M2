from simulation.contagion import create_financial_network
from model.gnn_model import SysRiskGNN


G, data, banks = create_financial_network()

model = SysRiskGNN()

distress, srisk = model(data)

print("Distress Probability")
print(distress)

print("Systemic Risk Score")
print(srisk)