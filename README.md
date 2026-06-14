# Heterophily-Aware Dynamic Hypergraph for Semi-Supervised Classification (HADHG)

[![KBS](https://img.shields.io/badge/KBS-2025-1a73e8)](https://doi.org/10.1016/j.knosys.2025.114435)
[![Python](https://img.shields.io/badge/Python-3.7%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.0%2B-orange)](https://pytorch.org/)

Official implementation of **Heterophily-Aware Dynamic Hypergraph for Semi-Supervised Classification** published in **Knowledge-Based Systems (KBS), 2025**.

---

> ⭐ **If you find this work useful for your research, please kindly consider citing our paper. Your citation is a great encouragement to our research!** ⭐

```bibtex
@article{ HADHG,
  Author = {Liang, Shaojun and Zheng, Ying and Su, Housheng and Zhang, Lei and Yang, Yi},
  Title = {Heterophily-aware dynamic hypergraph for semi-supervised classification},
  Journal = {KNOWLEDGE-BASED SYSTEMS},
  Year = {2025},
  Volume = {330},
  Number = {A},
  Month = {NOV 25},
  DOI = {10.1016/j.knosys.2025.114435},
  EarlyAccessDate = {SEP 2025},
  Article-Number = {114435},
  ISSN = {0950-7051},
  EISSN = {1872-7409},
  Unique-ID = {WOS:001579144200003}
}
```

> **🌟 We would really appreciate it if you could cite our paper above!**

---

## 🌟 Overview

HADHG (Heterophily-Aware Dynamic Hypergraph) is a novel semi-supervised classification framework that addresses the challenge of **heterophily** in hypergraph-based learning. Unlike traditional hypergraph neural networks that assume homophily (connected nodes share similar labels), HADHG explicitly models and leverages heterophilic relationships through:

- **Dynamic Hypergraph Construction**: Adaptively adjusts hypergraph topology during training
- **Heterophily-Aware Attention**: Self-attention mechanism on hyperedges that captures both label-based and neighbor-based information
- **Label Propagation Enhancement**: Propagates pseudo-labels through the hypergraph structure

### Key Contributions

1. **Heterophily-Aware Modeling**: First hypergraph framework that explicitly addresses heterophily in semi-supervised classification
2. **Dynamic Hyperedge Weighting**: Learns adaptive importance weights for hyperedges via self-attention
3. **Flexible Neighborhood Aggregation**: Combines label-based and neighbor-based hypertensor representations
4. **State-of-the-Art Performance**: Outperforms existing GNN and hypergraph methods on multiple real-world datasets

---

## 📁 Project Structure

```
HADHG/
├── config/                       # Configuration files
│   ├── config.py                 # Config parser
│   ├── config.yaml               # Experiment configuration
│   └── __init__.py
├── datasets/                     # Dataset handling
│   ├── data_helper.py            # Data loading utilities
│   ├── visual_data.py            # Feature & hypergraph construction
│   ├── UoC_pca_9full.mat         # Public UoC dataset (PCA-reduced)
│   └── __init__.py
├── models/                       # Model definitions
│   ├── HADHG.py                  # Main HADHG model
│   ├── layers.py                 # HADHG layers (conv, attention, etc.)
│   └── __init__.py
├── utils/                        # Utility functions
│   ├── hypergraph_utils_torch.py # Hypergraph operations (PyTorch)
│   ├── hypergraph_utils_np.py    # Hypergraph operations (NumPy)
│   ├── confusion.py              # Confusion matrix visualization
│   ├── tsne.py                   # t-SNE visualization
│   ├── detect_embedding.py       # Between-class detection
│   ├── save_item.py              # Results saving
│   └── visualization.py          # Result plotting utilities
├── main.py                       # Experiment launcher
├── train.py                      # Training & evaluation pipeline
├── evaluate_label_propagation_times.py  # Label propagation analysis
├── re_visualization.py           # Result re-visualization
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- PyTorch 1.0+
- Required packages: `numpy`, `scipy`, `scikit-learn`, `pyyaml`, `matplotlib`, `torchmetrics`

### Installation

```bash
git clone https://github.com/yourusername/HADHG.git
cd HADHG
pip install torch numpy scipy scikit-learn pyyaml matplotlib torchmetrics
```

### Configuration

Edit `config/config.yaml` to set:

```yaml
# Dataset selection
on_dataset: UoC_data_ft    # or UAV_data_ft

# Hyperparameters
K_neigs: [10]              # Number of nearest neighbors
n_hid: 64                  # Hidden layer dimension
center_att_hid: 64         # Attention hidden dimension

# Attention options (at least one must be True)
use_self_attention_varW: True    # Hyperedge weight attention
use_self_attention_varH: False   # Hypergraph structure attention
```

### Run Training

```bash
python main.py
```

Or customize parameters programmatically in `main.py`:

```python
# Example: Run on UAV dataset with K=20 and attention dim=128
cfg = reset_config("UAV_data_ft", K=20, center_att_hid=128)
train.process(cfg, "---0th", save_item())
```

---

## 📊 Datasets

Two real-world datasets are used in the paper:

| Dataset       | Description                        | Classes      | Availability |
| ------------- | ---------------------------------- | ------------ | ------------ |
| **UAV** | Rotating machinery fault diagnosis | 8-12 classes | Available upon request — please contact the corresponding author |
| **UoC** | University of California dataset   | 9 classes    | ✅ Publicly included (`datasets/UoC_pca_9full.mat`) |

> **Note**: The UAV dataset is not publicly released. If you need it for research purposes, please contact the corresponding author. The UoC dataset (Gear fault dataset from University of Connecticut) is publicly included in this repository.

---

## 📝 Citation

> ⭐ **If you use HADHG in your research, please kindly cite our paper — your citation is the best encouragement for our continued research!** ⭐

```bibtex
@article{ WOS:001579144200003,
  Author = {Liang, Shaojun and Zheng, Ying and Su, Housheng and Zhang, Lei and Yang, Yi},
  Title = {Heterophily-aware dynamic hypergraph for semi-supervised classification},
  Journal = {KNOWLEDGE-BASED SYSTEMS},
  Year = {2025},
  Volume = {330},
  Number = {A},
  Month = {NOV 25},
  DOI = {10.1016/j.knosys.2025.114435},
  EarlyAccessDate = {SEP 2025},
  Article-Number = {114435},
  ISSN = {0950-7051},
  EISSN = {1872-7409},
  Unique-ID = {WOS:001579144200003}
}
```

**🌟 We would really appreciate it if you could cite our paper above if you use HADHG in your research!**

---

## 📄 License

This project is released for academic research purposes.

---

## 🙏 Acknowledgments

This work builds upon concepts from hypergraph neural networks. We thank the contributors of the original HGNN framework for their foundational work.

---

## 📬 Contact

For questions or collaborations, please refer to the corresponding author of the paper.

---

> ⭐ **If you find HADHG valuable for your work, please cite our KBS 2025 paper. Your citation helps us continue advancing heterophily-aware hypergraph research!** ⭐
