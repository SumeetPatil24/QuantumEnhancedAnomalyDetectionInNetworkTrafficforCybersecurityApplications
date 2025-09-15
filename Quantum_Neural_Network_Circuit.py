# -------- Quantum Neural Network Circuit --------
import pennylane as qml
from pennylane import numpy as pnp
import numpy as np
import matplotlib.pyplot as plt

# Number of features/qubits
n_features = X_train_theta.shape[1]
n_qubits = n_features
dev = qml.device("default.qubit", wires=n_qubits)

# Variational layer (RY + entanglement)
def variational_layer(params):
    for i in range(n_qubits):
        qml.RY(params[i], wires=i)
    # Ring entanglement
    for i in range(n_qubits - 1):
        qml.CNOT(wires=[i, i+1])
    qml.CNOT(wires=[n_qubits-1, 0])

# QNode definition
@qml.qnode(dev, interface="autograd")
def qnode(features, params):
    # Encode features into RX rotations
    for i in range(n_qubits):
        qml.RX(features[i], wires=i)
    # Variational layers
    for layer in params:
        variational_layer(layer)
    # Measurement
    return qml.expval(qml.PauliZ(0))

# Initialize parameters
n_layers = 2
init_params = 0.01 * np.random.randn(n_layers, n_qubits)
params = pnp.array(init_params, requires_grad=True)

# Example input feature vector (use first sample from training set)
example_features = X_train_theta[0]

print("QNN defined with", n_qubits, "qubits and", n_layers, "layers")

# ---------- Show circuit diagrams ----------
# ASCII diagram
print("\n--- ASCII Circuit Diagram ---")
print(qml.draw(qnode)(example_features, params))

# Matplotlib diagram
print("\n--- Graphical Circuit Diagram ---")
qml.draw_mpl(qnode)(example_features, params)
plt.show()