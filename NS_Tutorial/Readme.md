# Network Science & Graph Representation Learning Notes

Comprehensive summary of topics discussed — covering **LINE**, **shallow embeddings**, **node2vec (p, q)**, **GCN vs GNN**, **GAT**, **HGNN**, and link-prediction intuition.

---

## 1. LINE Model – Preserving First-Order Proximity

### 🔹 Concept
- **First-order proximity:** directly connected nodes should have **similar embeddings**.
- LINE explicitly models this by maximizing the likelihood of observed edges.

\[
\max_{\Phi} \sum_{(i,j)\in E} w_{ij}\log \sigma(\Phi(i)^\top\Phi(j))
     + \sum_{(i,j')\sim P_n}\log\sigma(-\Phi(i)^\top\Phi(j'))
\]

- \(w_{ij}\): edge weight  
- \(σ(x)\): sigmoid  
- \(P_n\): negative samples

### ✅ Intuition
- Positive edges → nodes pulled together.  
- Negative edges → nodes pushed apart.  
- Thus, **connected nodes end up close** in embedding space.

---

## 2. Limitations of Shallow Embeddings

| Limitation | Description |
|-------------|-------------|
| **Transductive** | Cannot embed unseen nodes. |
| **No parameter sharing** | Each node has its own vector → poor generalization. |
| **Ignores node attributes** | Uses only structure. |
| **Large memory** | \(O(|V|)\) embeddings. |
| **Weak expressiveness** | Captures only local proximity. |
| **No end-to-end learning** | Not optimized for downstream labels. |

**→ Motivation for deep Graph Neural Networks (GCNs, GraphSAGE, GAT).**

---

## 3. Computation Graph in GNNs

A **computation graph** for node *v* includes:
- *v* itself,
- its *k-hop* neighbors,
- and the edges among them.


---

## 4. Node2Vec and Parameters **p**, **q**

### 🔹 Transition Probability

\[
P(c_{i+1}=x|c_i=v,c_{i-1}=t)
= \frac{\alpha_{pq}(t,x) w_{vx}}
{\sum_{z\in N(v)} \alpha_{pq}(t,z) w_{vz}}
\]

where

\[
\alpha_{pq}(t,x) =
\begin{cases}
1/p, & d_{tx}=0\\[4pt]
1, & d_{tx}=1\\[4pt]
1/q, & d_{tx}=2
\end{cases}
\]

### 🔹 Meaning of Parameters
| Parameter | Role | Behavior |
|------------|------|-----------|
| **p** | Return parameter | Controls backtracking → large p = less likely to return |
| **q** | In–Out parameter | Controls exploration → small q = BFS (local); large q = DFS (global) |

### 🧠 Intuition
- \(q<1\): **BFS-like**, captures structural roles.  
- \(q>1\): **DFS-like**, captures community structure.  
- \(p\) balances immediate revisits.

---

## 5. Difference Between GCN and GNN

| Aspect | **GNN** | **GCN** |
|---------|----------|----------|
| **Definition** | General framework for neural nets on graphs | Specific implementation (Kipf & Welling 2017) |
| **Equation** | \(h_v^{(l+1)} = \text{UPDATE}(h_v^{(l)}, \text{AGGREGATE}(\{h_u^{(l)}:u∈N(v)\}))\) | \(H^{(l+1)} = σ(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}H^{(l)}W^{(l)})\) |
| **Aggregation** | Arbitrary (sum, mean, max, attention) | Fixed normalized mean |
| **Scope** | Handles heterogeneous/dynamic graphs | Homogeneous, undirected |
| **Example Models** | GraphSAGE, GAT, HGNN, HAN | Vanilla GCN |

**Summary:**  
> GNN = family; GCN = one member performing spectral-style averaging.

---

## 6. Graph Attention Network (GAT)

### 🔹 Motivation
- In GCN, all neighbors contribute equally.  
- In GAT, neighbors contribute **unequally**, learned via attention weights.

### 🔹 Mechanism
1. **Linear transform:** \(h'_i = W h_i\)  
2. **Compute attention:**  
   \(e_{ij} = \text{LeakyReLU}(a^\top [W h_i || W h_j])\)
3. **Normalize:**  
   \(\alpha_{ij} = \text{softmax}_j(e_{ij})\)
4. **Aggregate:**  
   \(h'_i = σ(\sum_{j∈N(i)} \alpha_{ij} W h_j)\)

### 🔹 Multi-Head Attention
\[
h'_i = \big\Vert_{k=1}^K σ(\sum_{j∈N(i)} α_{ij}^{(k)} W^{(k)} h_j)
\]

### 🔹 Benefits (from slides)
- Learns different **importance values** per neighbor.  
- **Parallelizable** and **sparse** (O(V + E)).  
- **Inductive** — shared weights across edges.  
- Provides **interpretability** via attention scores.

### ✅ Summary Sentence
> **GAT = GCN + learnable attention weights over neighbors.**

---

## 7. HyperGraph Neural Networks (HGNNs)

### 🔹 Motivation
Standard GNN → only pairwise edges.  
HGNN → supports **many-to-many** relationships via **hyperedges**.

### 🔹 From Slides
> “Message passing happens through hyperedges (many-to-many).  
> Each hyperedge aggregates and redistributes information to all its members.  
> Learn latent representations of nodes and hyperedges simultaneously.  
> Capture higher-order dependencies.”

### 🔹 Two-Phase Message Passing

1️⃣ **Node → Hyperedge Aggregation**
\[
h_e^{(t+1)} = σ\!\left(\sum_{v∈e} \frac{H_{ve}}{|e|} W_1 h_v^{(t)}\right)
\]

2️⃣ **Hyperedge → Node Redistribution**
\[
h_v^{(t+1)} = σ\!\left(\sum_{e∋v} \frac{H_{ve}}{\deg(v)} W_2 h_e^{(t+1)}\right)
\]

### 🔹 Example: Seq-HyGAN
1. **Build Hypergraph:**  
   - Nodes = subsequences (k-mers or ESPF groups).  
   - Each full sequence = one hyperedge connecting its subsequences.
2. **Attention:**  
   Weight contributions of subsequences within a hyperedge:
   \[
   α_{ve} = \text{softmax}\big(\text{LeakyReLU}(a^\top [W_h h_v || W_e h_e])\big)
   \]
3. **Aggregate → Classify**:  
   Pool hyperedge and node embeddings → sequence representation.

### 🔹 Key Benefits
| Feature | HGNN | Standard GNN |
|----------|------|--------------|
| Connection | Many-to-many | Pairwise |
| Captures | Higher-order group dependencies | Local neighbor relations |
| Representation | Node + Hyperedge embeddings | Node embeddings only |
| Applications | Teams, documents, sequences, multi-party systems | Simple graphs |

### ✅ Summary
> HGNNs generalize GNNs to **hyperedges**, enabling learning of both node and group-level representations and modeling higher-order dependencies.

---

## 8. Link Prediction – Likelihood of Future Connection

### ❓ Example Question
> *In which graph are nodes i and j more likely to connect in the future?*

- **Left graph:** i and j share many **common neighbors** → high likelihood.  
- **Right graph:** disjoint neighborhoods → low likelihood.

### 🔹 Principle
**Triadic closure:**  
> Nodes with many shared neighbors tend to form new links.

Common-neighbor score:
\[
s(i,j) = |\Gamma(i) ∩ \Gamma(j)|
\]

Other proximity metrics: Jaccard, Adamic-Adar, Preferential Attachment.

✅ **Conclusion:**  
> Nodes i and j are more likely to connect in the **left graph** because they have strong neighborhood overlap.

---

## 9. Summary Table

| Topic | Key Idea | Formula / Concept |
|--------|-----------|------------------|
| **LINE** | Preserve first-order proximity | \(\sum w_{ij}\log σ(Φ_i^T Φ_j)\) |
| **Shallow Embedding Limits** | Fixed vectors, no features, no generalization | — |
| **Computation Graph** | K-hop subgraph for target node | — |
| **Node2Vec (p,q)** | Control BFS/DFS bias in walks | \(α_{pq}(t,x)\) definition |
| **GNN vs GCN** | Framework vs specific model | GCN = mean aggregation |
| **GAT** | Attention-weighted neighbor aggregation | \(α_{ij}\), softmax |
| **HGNN** | Message passing through hyperedges | Node→Hyperedge→Node |
| **Link Prediction** | Common-neighbor / triadic closure | \(s(i,j)=|\Gamma(i)∩\Gamma(j)|\) |

---

## 🧩 References (from slides)
- Kipf & Welling (2017) — **GCN**  
- Veličković et al. (2018) — **GAT**  
- Grover & Leskovec (2016) — **node2vec**  
- Tang et al. (2015) — **LINE**  
- Jure Leskovec, Stanford CS224W Lectures  
- Akbas, *Network Science* slides (2025)

---

## ✅ Final Takeaways
- **Shallow models** (LINE, DeepWalk, node2vec) → easy but limited.  
- **Deep GNNs** (GCN, GAT, GraphSAGE) → inductive, expressive, feature-aware.  
- **Hypergraph models** → capture higher-order group semantics.  
- **p, q in node2vec** → tune local vs global context.  
- **Attention (GAT)** → learn which neighbors matter most.  
- **Computation graphs** → define message flow per target node.  
- **Link prediction** → follows triadic closure and neighborhood similarity.

---

