import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
import os

# Define file paths
data_dir = "/Users/achaysumal/Downloads/resharingofinforegardingthephasetransition (2)"
files = {
    "circle": "phase-circle.txt",
    "moon": "phase-moon.txt",
    "stripe_vertical": "phase-stripe-vertical.txt",
    "stripe_left": "phase-stripeleftward.txt",
    "stripe_right": "phase-striperightward.txt"
}

def read_points(path):
    pts = []
    if not os.path.exists(path):
        print(f"Warning: File not found: {path}")
        return np.array([])
        
    with open(path, 'r') as f:
        # Skip header if it exists
        first_line = f.readline()
        if not first_line.strip().replace('.', '').replace(' ', '').isdigit():
             pass
        else:
             f.seek(0)
             
    with open(path, 'r') as f:
        for line in f:
            s = line.strip().split()
            if len(s) < 2: continue
            try:
                pts.append([float(s[0]), float(s[1])])
            except ValueError:
                continue
    return np.array(pts)

# Load data
X_list = []
y_list = []
label_names = list(files.keys())

print("Loading data...")
for i, (label, filename) in enumerate(files.items()):
    path = os.path.join(data_dir, filename)
    points = read_points(path)
    if len(points) > 0:
        X_list.append(points)
        y_list.append(np.full(len(points), i))
        print(f"Loaded {len(points)} points for {label}")
    else:
        print(f"No points loaded for {label}")

if not X_list:
    print("Error: No data loaded.")
    exit()

X = np.vstack(X_list)
y = np.concatenate(y_list)

# Comparison Parameters
hidden_layer_sizes = [(10,), (50,), (100, 50)]
activations = ['relu', 'tanh', 'logistic']

# Create grid for prediction
print("Generating prediction grid...")
xmin, xmax = 0.0, 2.0
ymin, ymax = 0.0, 1.0
dx = 0.01  # Resolution
xs = np.arange(xmin, xmax + dx, dx)
ys = np.arange(ymin, ymax + dx, dx)
XX, YY = np.meshgrid(xs, ys)
grid_points = np.c_[XX.ravel(), YY.ravel()]

# Setup plot
# Rows = hidden_layer_sizes, Cols = activations
fig, axes = plt.subplots(len(hidden_layer_sizes), len(activations), 
                         figsize=(4 * len(activations), 3.5 * len(hidden_layer_sizes)), 
                         constrained_layout=True)
cmap = plt.get_cmap("tab10")
markers = ['o', 's', '^', 'P', 'X']

print("Starting comparison loop...")
for i, hidden in enumerate(hidden_layer_sizes):
    for j, act in enumerate(activations):
        ax = axes[i, j]
        print(f"Processing: hidden={hidden}, activation={act}")
        
        # Train
        # Increased max_iter to ensure convergence
        mlp = MLPClassifier(hidden_layer_sizes=hidden, activation=act, max_iter=2000, random_state=42)
        mlp.fit(X, y)
        
        # Predict
        Z = mlp.predict(grid_points)
        Z = Z.reshape(XX.shape)
        
        # Plot decision regions
        ax.pcolormesh(XX, YY, Z, cmap=cmap, shading='auto', alpha=0.3, vmin=0, vmax=9)
        
        # Plot training points
        for l_idx, label in enumerate(label_names):
            mask = (y == l_idx)
            ax.scatter(X[mask, 0], X[mask, 1], c=[cmap(l_idx)], label=label if (i==0 and j==0) else "", 
                       edgecolors='k', s=30, marker=markers[l_idx % len(markers)], alpha=0.8)
        
        ax.set_title(f"Hidden={hidden}, Act={act}")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        if i == len(hidden_layer_sizes) - 1:
            ax.set_xlabel("v (t2)")
        if j == 0:
            ax.set_ylabel("v_s (d)")

# Add legend to the figure
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=len(label_names))

output_path = os.path.join(data_dir, "mlp_comparison_grid.png")
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Saved comparison plot to {output_path}")
