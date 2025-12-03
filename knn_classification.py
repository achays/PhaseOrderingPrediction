import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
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
             # First line is likely a header
             pass
        else:
             # First line is data, reset pointer (or handle appropriately if simple seek(0) works)
             # However, the provided file had "v v_s" header. 
             # Let's use a more robust approach: read all lines and try to parse float
             f.seek(0)
             
    with open(path, 'r') as f:
        for line in f:
            s = line.strip().split()
            if len(s) < 2: continue
            try:
                pts.append([float(s[0]), float(s[1])])
            except ValueError:
                continue # Skip header or malformed lines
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
ks = [1, 2, 3, 4]
metrics = ['manhattan', 'chebyshev', 'euclidean']

# Create grid for prediction (do this once)
print("Generating prediction grid...")
xmin, xmax = 0.0, 2.0
ymin, ymax = 0.0, 1.0
dx = 0.01  # Resolution
xs = np.arange(xmin, xmax + dx, dx)
ys = np.arange(ymin, ymax + dx, dx)
XX, YY = np.meshgrid(xs, ys)
grid_points = np.c_[XX.ravel(), YY.ravel()]

# Setup plot
# Transposed: Rows = k values, Cols = metrics
fig, axes = plt.subplots(len(ks), len(metrics), figsize=(4 * len(metrics), 3.5 * len(ks)), constrained_layout=True)
cmap = plt.get_cmap("tab10")
markers = ['o', 's', '^', 'P', 'X']

print("Starting comparison loop...")
for i, k in enumerate(ks):
    for j, metric in enumerate(metrics):
        ax = axes[i, j]
        print(f"Processing: k={k}, metric={metric}")
        
        # Train
        knn = KNeighborsClassifier(n_neighbors=k, weights='distance', metric=metric)
        knn.fit(X, y)
        
        # Predict
        Z = knn.predict(grid_points)
        Z = Z.reshape(XX.shape)
        
        # Plot decision regions
        ax.pcolormesh(XX, YY, Z, cmap=cmap, shading='auto', alpha=0.3, vmin=0, vmax=9)
        
        # Plot training points
        for l_idx, label in enumerate(label_names):
            mask = (y == l_idx)
            ax.scatter(X[mask, 0], X[mask, 1], c=[cmap(l_idx)], label=label if (i==0 and j==0) else "", 
                       edgecolors='k', s=30, marker=markers[l_idx % len(markers)], alpha=0.8)
        
        ax.set_title(f"k={k}, {metric}")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        if i == len(ks) - 1:
            ax.set_xlabel("v (t2)")
        if j == 0:
            ax.set_ylabel("v_s (d)")

# Add legend to the figure
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=len(label_names))

output_path = os.path.join(data_dir, "knn_comparison_grid.png")
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Saved comparison plot to {output_path}") 
