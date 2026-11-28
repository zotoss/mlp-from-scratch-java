# Multi-Layer Perceptron (MLP) from Scratch in Java

A pure Java implementation of a Multi-Layer Perceptron (MLP) neural network built from scratch without external machine learning libraries. Developed as part of the **Computational Intelligence** course at the Department of Computer Science & Engineering, University of Ioannina.

## Features
- **Custom Feedforward & Backpropagation:** Layer-by-layer forward pass and error backpropagation using the hyperbolic tangent ($\tanh$) activation function.
- **Mini-Batch Gradient Descent:** Configurable batch size, learning rate, and early-stopping MSE threshold.
- **Two Network Architectures:**
  - `Mlp2.java`: 2 Hidden Layers (`2 -> 2 -> 1 -> 4`)
  - `Mlp3.java`: 3 Hidden Layers (`2 -> 2 -> 2 -> 2 -> 4`)
- **Synthetic 2D Dataset Generator (`Sdt.java`):** Generates 8,000 non-linearly separable 2D coordinates $(x_1, x_2) \in [-1, 1]^2$ categorized into 4 classes (`C1`–`C4`) based on circular and quadrant decision boundaries, split 50/50 into `train.csv` and `test.csv`.

## Project Structure
```text
├── src/
│   ├── Sdt.java     # Synthetic dataset generator (train.csv, test.csv, point.csv)
│   ├── Mlp2.java    # 2-hidden-layer MLP classifier
│   └── Mlp3.java    # 3-hidden-layer MLP classifier
├── .gitignore
└── README.md
