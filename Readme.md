# Quantum-Enhanced Anomaly Detection in Network Traffic  
**For Cybersecurity Applications**

---

## 📌 Introduction  

Traditional intrusion detection systems (IDSs) often fail against sophisticated cyberattacks. Machine learning improved detection but struggles with **scalability** and **adaptability**.  

This project leverages **Quantum Machine Learning (QML)** — specifically **Quantum Neural Networks (QNNs)** — to improve intrusion detection on real quantum devices.  

**Key Highlights**  
- Designed an **ultralean QNN** architecture optimized for NISQ devices.  
- Proposed a **one-qubit-per-feature encoding scheme** using single rotation gates.  
- Introduced a **certainty factor metric** to evaluate robustness under quantum noise.  
- Achieved **F1 = 0.86** on real quantum hardware (state-of-the-art).  

---

## 📊 Background  

### Quantum Neural Networks (QNNs)  
- **Qubits vs Bits:** Unlike classical bits, qubits exist in superposition.  
- **State Preparation:** Classical features are encoded into qubits (Bloch sphere).  
- **Training:** Similar to classical NN (feedforward + backprop), but optimizes **rotation parameters** & **entanglement gates**.  

### Dataset — NF-UNSW-NB15  
- **Origin:** Derived from UNSW-NB15, reformatted into NetFlow features.  
- **Size:** 1.6M samples; after balancing → 144,812 samples.  
- **Features:** 8 selected NetFlow features (e.g., protocol, TCP flags, byte counts).  
- **Split:** 85% training / 15% testing.  

---

## 🔬 Methodology  

**High-Level Workflow:**  
1. Encode classical features into qubits.  
2. Train/evaluate multiple QNN architectures.  
3. Introduce **certainty factor (C ∈ [-1,1])** for noise robustness.  
4. Perform **systematic hyperparameter search**.  
5. Test best models under noisy simulations & real IonQ hardware.  

---

## 🏗️ Design Flow  

### A. Data Encoding  
- **One qubit per feature** → avoids entangled states, reduces noise.  
- Features encoded with `Rx(θ)` rotations (θ ∈ [0,π]).  
- Preprocessing: percentile binning for continuous values, categorical mapping for flags/protocols.  

### B. QNN Architectures Evaluated  
1. **TTN (Tree Tensor Network)**  
2. **MERA**  
3. **QCNN**  
4. **Simple stacked Pauli rotations (optimized for NISQ)**  

👉 The “Simple” model (minimal CNOTs) worked best on real hardware.  

### C. Certainty Factor (Novel Metric)  
- **C = 1** → fully confident correct.  
- **C = 0** → random guess.  
- **C = -1** → confidently wrong.  
- Provides insight into **prediction reliability under noise**.  

### D. Learning Infrastructure  
- Framework: **TensorFlow Quantum + Keras**.  
- Loss: hinge loss (labels mapped to ±1).  
- Custom accuracy metrics for ±1 labels.  

### E. Hyperparameter Search  
- Batch sizes: 16, 32  
- Learning rates: 0.1 → 0.001  
- Optimizers: Adam, SGD (momentum 0–0.3, decay 0–0.01)  
- Architectures tested with **1–6 layers** and **entanglement variations (ZZ, XX, YY)**.  

---

## ⚙️ Reproduction Experiments  

We re-implemented key experiments using **PennyLane + PyTorch**.  

1. **Dataset Preparation**  
   - Balanced: 144,812 samples, 8 features.  
   - Train-test split: 85%/15%.  

2. **Quantum NN Circuit**  
   - 8 input qubits + 1 result qubit.  
   - Encoding with `Rx` gates, variational layers with `RY` + ring CNOTs.  
   - Measured on PauliZ(0).  

3. **Classical Baseline**  
   - Feedforward NN (64 → 32 → 1).  
   - BCE loss, Adam optimizer.  
   - Achieved F1 ≈ 0.98.  

4. **Quantum NN Training**  
   - “Simple” XY QNN, hinge loss, Adam optimizer.  
   - Balanced data, RX encoding.  

---

## 📈 Results  

- **Quantum NN (Reproduction):** F1 = 0.78  
- **Quantum NN (Paper, Real Hardware):** F1 = 0.86  
- **Classical NN Baseline:** F1 ≈ 0.98  

**Key Observations:**  
- Quantum hardware still lags behind classical ML.  
- However, **certainty factor distribution** confirms:  
  - Correct predictions cluster near **C=1**.  
  - Errors occur when |C| is small (noisy predictions).  
- The proposed encoding + architecture improved **robustness** on NISQ devices.  

---

## 📷 Visualizations  

(Add these as `images/` in repo)  

- ![Design Flow Diagram](images/design_flow.png)  
- ![Quantum Circuit](images/qnn_circuit.png)  
- ![Learning Curve](images/learning_curve.png)  
- ![Confusion Matrix](images/confusion_matrix.png)  
- ![Certainty Factor KDE](images/certainty_kde.png)  

---

## 📚 References  

- Benedetti et al., *Parameterized quantum circuits as ML models*, QST 2019  
- Cong et al., *Quantum CNNs*, Nature Physics 2019  
- Sarhan et al., *Feature analysis for ML-based IoT intrusion detection*, 2022  
- IonQ documentation: [Harmony](https://ionq.com/quantum-systems/harmony), [Aria](https://ionq.com/quantum-systems/aria)  
- CrowdStrike *2023 Global Threat Report*  
- Verizon *2023 Data Breach Report*  

---

## 🚀 Significance  

- **First** robust quantum intrusion detection on real quantum hardware.  
- Demonstrates **practical viability** of QML for cybersecurity.  
- Opens pathways for **quantum-enhanced anomaly detection** in future networks.  
