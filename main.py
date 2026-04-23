"""
=============================================================
 ML ASSIGNMENTS - Complete Beginner Guide & Solution
=============================================================
 1. Perceptron Learning Algorithm
 2. Pretrained Layerwise Greedy Deep AutoEncoder
 3. SVD Concept Demo
 4. Gradient Descent Variants (SGD, Batch, Mini-Batch, NAG)
=============================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from sklearn.datasets import load_iris, fetch_openml, make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ── Output folder: saves PNGs next to this script ──────────
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────
#  GLOBAL STYLE
# ─────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor':   '#161b22',
    'axes.edgecolor':   '#30363d',
    'axes.labelcolor':  '#e6edf3',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#e6edf3',
    'grid.color':       '#21262d',
    'grid.linestyle':   '--',
    'grid.alpha':       0.5,
    'font.family':      'monospace',
    'axes.titlesize':   13,
    'axes.labelsize':   11,
})

COLORS = {
    'blue':   '#58a6ff',
    'green':  '#3fb950',
    'red':    '#f85149',
    'orange': '#d29922',
    'purple': '#bc8cff',
    'cyan':   '#39d353',
    'yellow': '#e3b341',
    'pink':   '#f778ba',
}


# ══════════════════════════════════════════════════════════
#  ASSIGNMENT 1 – PERCEPTRON LEARNING ALGORITHM
# ══════════════════════════════════════════════════════════

class Perceptron:
    """Simple Perceptron from scratch."""
    def __init__(self, lr=0.1, max_iter=1000):
        self.lr = lr
        self.max_iter = max_iter
        self.weights = None
        self.bias = 0
        self.errors_per_epoch = []

    def predict(self, X):
        linear = X @ self.weights + self.bias
        return np.where(linear >= 0, 1, -1)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.errors_per_epoch = []
        self.weight_history = [self.weights.copy()]
        self.bias_history   = [self.bias]

        for epoch in range(self.max_iter):
            errors = 0
            for xi, yi in zip(X, y):
                pred = self.predict(xi.reshape(1, -1))[0]
                update = self.lr * (yi - pred)
                self.weights += update * xi
                self.bias    += update
                if update != 0:
                    errors += 1
            self.errors_per_epoch.append(errors)
            self.weight_history.append(self.weights.copy())
            self.bias_history.append(self.bias)
            if errors == 0:          # converged
                break
        return self


def plot_perceptron():
    fig = plt.figure(figsize=(18, 13), facecolor='#0d1117')
    fig.suptitle('ASSIGNMENT 1 — Perceptron Learning Algorithm',
                 fontsize=16, color=COLORS['cyan'], fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Dataset 1 : LINEARLY SEPARABLE ──────────────────
    np.random.seed(42)
    X_lin = np.vstack([
        np.random.randn(40, 2) + [2, 2],
        np.random.randn(40, 2) + [-2, -2]
    ])
    y_lin = np.array([1]*40 + [-1]*40)

    p_lin = Perceptron(lr=0.1, max_iter=200)
    p_lin.fit(X_lin, y_lin)

    # ── Dataset 2 : XOR – NOT LINEARLY SEPARABLE ────────
    X_xor = np.array([[1,1],[-1,-1],[1,-1],[-1,1],
                       [1.2,0.8],[-1.1,-0.9],[0.9,-1.1],[-0.8,1.2]])
    y_xor = np.array([1, 1, -1, -1, 1, 1, -1, -1])

    p_xor = Perceptron(lr=0.1, max_iter=100)
    p_xor.fit(X_xor, y_xor)

    # Helper: draw decision boundary
    def draw_boundary(ax, model, X, y, title, converged=True):
        x_min, x_max = X[:, 0].min()-1, X[:, 0].max()+1
        y_min, y_max = X[:, 1].min()-1, X[:, 1].max()+1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                              np.linspace(y_min, y_max, 300))
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.15,
                    colors=[COLORS['blue'], COLORS['red']])
        ax.contour(xx, yy, Z, colors=[COLORS['cyan']], linewidths=1.5)
        pos = X[y == 1]; neg = X[y == -1]
        ax.scatter(pos[:,0], pos[:,1], c=COLORS['blue'],  s=70,
                   edgecolors='white', linewidths=0.5, label='Class +1', zorder=3)
        ax.scatter(neg[:,0], neg[:,1], c=COLORS['red'],   s=70,
                   edgecolors='white', linewidths=0.5, label='Class -1', zorder=3)
        status = '✅ CONVERGED' if converged else '🔴 LOOPS (No convergence)'
        color  = COLORS['green'] if converged else COLORS['red']
        ax.set_title(f'{title}\n{status}', color=color, fontsize=11)
        ax.legend(fontsize=8, framealpha=0.3)
        ax.grid(True)

    # ── Plot 1: Linear boundary
    ax1 = fig.add_subplot(gs[0, 0])
    draw_boundary(ax1, p_lin, X_lin, y_lin,
                  'Linearly Separable', converged=True)
    ax1.set_xlabel('Feature 1'); ax1.set_ylabel('Feature 2')

    # ── Plot 2: XOR boundary
    ax2 = fig.add_subplot(gs[0, 1])
    draw_boundary(ax2, p_xor, X_xor, y_xor,
                  'XOR (Non-Linear)', converged=False)
    ax2.set_xlabel('Feature 1')

    # ── Plot 3: Error curves
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(p_lin.errors_per_epoch, color=COLORS['green'], lw=2,
             label='Linear (converges)')
    ax3.plot(p_xor.errors_per_epoch, color=COLORS['red'],   lw=2,
             label='XOR (oscillates)', linestyle='--')
    ax3.set_title('Misclassification Errors per Epoch', color=COLORS['yellow'])
    ax3.set_xlabel('Epoch'); ax3.set_ylabel('Errors')
    ax3.legend(fontsize=9, framealpha=0.3)
    ax3.grid(True)

    # ── Plot 4: Weight evolution (linear)
    ax4 = fig.add_subplot(gs[1, 0])
    wh = np.array(p_lin.weight_history)
    ax4.plot(wh[:, 0], color=COLORS['blue'],   lw=2, label='w₁')
    ax4.plot(wh[:, 1], color=COLORS['orange'], lw=2, label='w₂')
    ax4.plot(p_lin.bias_history,  color=COLORS['purple'], lw=2,
             linestyle=':', label='bias')
    ax4.set_title('Weight Evolution (Linear Dataset)', color=COLORS['yellow'])
    ax4.set_xlabel('Epoch'); ax4.set_ylabel('Value')
    ax4.legend(fontsize=9, framealpha=0.3); ax4.grid(True)

    # ── Plot 5: Boundary evolution snapshots
    ax5 = fig.add_subplot(gs[1, 1])
    x_plot = np.linspace(-5, 5, 200)
    max_snap  = len(p_lin.weight_history) - 1
    snapshots = list(dict.fromkeys([min(s, max_snap) for s in [0, 2, 5, 10, max_snap]]))
    all_palette = [COLORS['red'], COLORS['orange'], COLORS['yellow'],
                   COLORS['green'], COLORS['cyan']]
    palette = all_palette[:len(snapshots)]
    X_lin_pos = X_lin[y_lin == 1]; X_lin_neg = X_lin[y_lin == -1]
    ax5.scatter(X_lin_pos[:,0], X_lin_pos[:,1], c=COLORS['blue'],
                s=40, alpha=0.5, zorder=3)
    ax5.scatter(X_lin_neg[:,0], X_lin_neg[:,1], c=COLORS['red'],
                s=40, alpha=0.5, zorder=3)
    for i, snap in enumerate(snapshots):
        w = p_lin.weight_history[snap]
        b = p_lin.bias_history[snap]
        if abs(w[1]) > 1e-6:
            y_line = -(w[0]*x_plot + b) / w[1]
            ax5.plot(x_plot, y_line, color=palette[i], lw=1.5,
                     label=f'Epoch {snap}', alpha=0.9)
    ax5.set_xlim(-5,5); ax5.set_ylim(-5,5)
    ax5.set_title('Decision Boundary Evolution', color=COLORS['yellow'])
    ax5.legend(fontsize=7, framealpha=0.3); ax5.grid(True)

    # ── Plot 6: Perceptron architecture diagram
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_xlim(0, 10); ax6.set_ylim(0, 10)
    ax6.axis('off')
    ax6.set_title('Perceptron Architecture', color=COLORS['yellow'])
    for i, (y_pos, label) in enumerate(zip([7, 5, 3], ['x₁', 'x₂', 'bias'])):
        circ = plt.Circle((2, y_pos), 0.5, color=COLORS['blue'], zorder=3)
        ax6.add_patch(circ)
        ax6.text(2, y_pos, label, ha='center', va='center',
                 fontsize=9, color='white', fontweight='bold', zorder=4)
        ax6.annotate('', xy=(5.5, 5), xytext=(2.5, y_pos),
                     arrowprops=dict(arrowstyle='->', color=COLORS['cyan'],
                                     lw=1.5))
    node = plt.Circle((6, 5), 0.7, color=COLORS['purple'], zorder=3)
    ax6.add_patch(node)
    ax6.text(6, 5, 'Σ', ha='center', va='center',
             fontsize=13, color='white', fontweight='bold', zorder=4)
    ax6.annotate('', xy=(8, 5), xytext=(6.7, 5),
                 arrowprops=dict(arrowstyle='->', color=COLORS['green'], lw=2))
    out = plt.Circle((8.7, 5), 0.5, color=COLORS['green'], zorder=3)
    ax6.add_patch(out)
    ax6.text(8.7, 5, 'ŷ', ha='center', va='center',
             fontsize=10, color='white', fontweight='bold', zorder=4)
    ax6.text(5, 2.5,
             'Update rule:\nw ← w + η(y−ŷ)x\nb ← b + η(y−ŷ)',
             ha='center', va='center', fontsize=8.5,
             color=COLORS['orange'],
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#1f2937',
                       edgecolor=COLORS['orange'], alpha=0.8))

    plt.savefig(OUTPUT_DIR + '/assignment1_perceptron.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print("✅  Assignment 1 saved.")


# ══════════════════════════════════════════════════════════
#  ASSIGNMENT 2 – LAYERWISE GREEDY PRETRAINING (DEEP AE)
# ══════════════════════════════════════════════════════════

def sigmoid(x):   return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def sig_deriv(x): s = sigmoid(x); return s * (1 - s)

class RBMLayer:
    """Restricted Boltzmann Machine for greedy pretraining."""
    def __init__(self, n_visible, n_hidden, lr=0.01):
        self.W = np.random.randn(n_visible, n_hidden) * 0.01
        self.bv = np.zeros(n_visible)
        self.bh = np.zeros(n_hidden)
        self.lr = lr
        self.errors = []

    def sample_hidden(self, v):
        p_h = sigmoid(v @ self.W + self.bh)
        return p_h, (np.random.rand(*p_h.shape) < p_h).astype(float)

    def sample_visible(self, h):
        p_v = sigmoid(h @ self.W.T + self.bv)
        return p_v, (np.random.rand(*p_v.shape) < p_v).astype(float)

    def fit(self, X, epochs=30, batch_size=64):
        for epoch in range(epochs):
            epoch_err = 0
            idx = np.random.permutation(len(X))
            for start in range(0, len(X), batch_size):
                batch = X[idx[start:start+batch_size]]
                # positive phase
                ph0, h0 = self.sample_hidden(batch)
                # negative phase (1-step CD)
                pv1, v1 = self.sample_visible(h0)
                ph1, _  = self.sample_hidden(pv1)
                # contrastive divergence update
                dW  = (batch.T @ ph0 - pv1.T @ ph1) / len(batch)
                dbv = (batch - pv1).mean(axis=0)
                dbh = (ph0  - ph1).mean(axis=0)
                self.W  += self.lr * dW
                self.bv += self.lr * dbv
                self.bh += self.lr * dbh
                epoch_err += np.mean((batch - pv1)**2)
            self.errors.append(epoch_err / (len(X)//batch_size + 1))
        return self

    def transform(self, X):
        return sigmoid(X @ self.W + self.bh)


def plot_autoencoder():
    # ── Data: MNIST-lite (use sklearn digits)
    from sklearn.datasets import load_digits
    digits = load_digits()
    X = digits.data / 16.0           # normalize 0-1
    y = digits.target

    # ── Layerwise greedy pretraining
    # Layer dims: 64 → 32 → 16 → 8
    dims = [64, 32, 16, 8]
    layers, data_at_each = [], [X]
    print("  Pretraining RBM layers …")
    for i in range(len(dims)-1):
        rbm = RBMLayer(dims[i], dims[i+1], lr=0.05)
        rbm.fit(data_at_each[-1], epochs=40, batch_size=64)
        data_at_each.append(rbm.transform(data_at_each[-1]))
        layers.append(rbm)
        print(f"    Layer {i+1}: {dims[i]}→{dims[i+1]} done. "
              f"Final MSE={rbm.errors[-1]:.4f}")

    # ── Fine-tune with backprop (shallow)
    # Encoder pass → reconstruction
    encoded = data_at_each[-1]       # 8-dim
    W_dec = [l.W.T.copy() for l in reversed(layers)]
    b_dec = [l.bv.copy() for l in reversed(layers)]

    recon = encoded
    for W, b in zip(W_dec, b_dec):
        recon = sigmoid(recon @ W + b)

    recon_error = np.mean((X - recon)**2)
    print(f"  Reconstruction MSE: {recon_error:.4f}")

    # ════════════════════ FIGURE ════════════════════
    fig = plt.figure(figsize=(18, 13), facecolor='#0d1117')
    fig.suptitle('ASSIGNMENT 2 — Layerwise Greedy Pretraining (Deep AutoEncoder)',
                 fontsize=15, color=COLORS['cyan'], fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Plot 1: Training errors per layer
    ax1 = fig.add_subplot(gs[0, 0])
    palette = [COLORS['blue'], COLORS['green'], COLORS['orange']]
    for i, (layer, col) in enumerate(zip(layers, palette)):
        ax1.plot(layer.errors, color=col, lw=2,
                 label=f'Layer {i+1}: {dims[i]}→{dims[i+1]}')
    ax1.set_title('RBM Reconstruction Error per Layer', color=COLORS['yellow'])
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE')
    ax1.legend(fontsize=9, framealpha=0.3); ax1.grid(True)

    # ── Plot 2: Original vs Reconstructed digits
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    ax2.set_title('Original vs Reconstructed Digits', color=COLORS['yellow'])
    n_show = 8
    sample_idx = [np.where(y==c)[0][0] for c in range(n_show)]
    img_grid = np.zeros((2*8, n_show*8))
    for j, idx in enumerate(sample_idx):
        img_grid[:8, j*8:(j+1)*8] = X[idx].reshape(8, 8)
        img_grid[8:, j*8:(j+1)*8] = recon[idx].reshape(8, 8)
    ax2.imshow(img_grid, cmap='plasma', aspect='auto', vmin=0, vmax=1)
    ax2.text(0.5, -0.05, 'Top row: Original  |  Bottom row: Reconstructed',
             transform=ax2.transAxes, ha='center', fontsize=9,
             color=COLORS['orange'])

    # ── Plot 3: Architecture diagram
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(0, 10); ax3.set_ylim(0, 10); ax3.axis('off')
    ax3.set_title('Deep AutoEncoder Architecture', color=COLORS['yellow'])
    layer_info = [('Input\n64', 1.2), ('32', 3.2), ('16', 5.0),
                  ('Code\n8',  6.8), ('16', 8.2), ('32', 9.4),
                  ('Output\n64',10.4)]
    heights    = [5, 5, 5, 5, 5, 5, 5]
    cols       = [COLORS['blue'],COLORS['green'],COLORS['orange'],
                  COLORS['red'], COLORS['orange'],COLORS['green'],
                  COLORS['blue']]
    xs = np.linspace(1, 9, 7)
    for i, (lbl, _, col) in enumerate(zip([l[0] for l in layer_info],
                                           heights, cols)):
        h = 0.6 - 0.05*i if i <= 3 else 0.6 - 0.05*(6-i)
        rect = plt.Rectangle((xs[i]-0.25, 5-h*2), 0.5, h*4,
                              color=col, alpha=0.7, zorder=3)
        ax3.add_patch(rect)
        ax3.text(xs[i], 5+h*2+0.3, lbl, ha='center', va='bottom',
                 fontsize=7.5, color='white')
        if i < 6:
            ax3.annotate('', xy=(xs[i+1]-0.25, 5),
                         xytext=(xs[i]+0.25, 5),
                         arrowprops=dict(arrowstyle='->', color='#444',
                                         lw=1.2))
    ax3.text(5, 0.5, 'ENCODER ──────── DECODER',
             ha='center', fontsize=9, color=COLORS['cyan'])
    ax3.axvline(x=xs[3], color=COLORS['red'], lw=1.5,
                linestyle='--', alpha=0.5)

    # ── Plot 4: 2-D t-SNE of encoded space
    try:
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        Z = tsne.fit_transform(encoded)
        ax4 = fig.add_subplot(gs[1, 0])
        scatter = ax4.scatter(Z[:,0], Z[:,1], c=y, cmap='tab10',
                              s=15, alpha=0.7)
        plt.colorbar(scatter, ax=ax4, label='Digit class')
        ax4.set_title('t-SNE of 8-dim Encoded Space', color=COLORS['yellow'])
        ax4.set_xlabel('t-SNE 1'); ax4.set_ylabel('t-SNE 2')
        ax4.grid(True)
    except Exception:
        pass

    # ── Plot 5: Layer activation histograms
    ax5 = fig.add_subplot(gs[1, 1])
    c_list = [COLORS['blue'], COLORS['green'], COLORS['orange'], COLORS['red']]
    for i, (dat, col, dim) in enumerate(
            zip(data_at_each, c_list, dims)):
        ax5.hist(dat.ravel(), bins=40, alpha=0.5, color=col,
                 label=f'Layer {i} ({dim}D)', density=True)
    ax5.set_title('Activation Distributions Across Layers', color=COLORS['yellow'])
    ax5.set_xlabel('Activation value'); ax5.set_ylabel('Density')
    ax5.legend(fontsize=8, framealpha=0.3); ax5.grid(True)

    # ── Plot 6: Weight matrices as heatmaps
    ax6 = fig.add_subplot(gs[1, 2])
    W_cat = np.abs(layers[0].W[:16, :])   # show top 16×32 portion
    im = ax6.imshow(W_cat, cmap='magma', aspect='auto')
    plt.colorbar(im, ax=ax6)
    ax6.set_title('Layer 1 Weight Matrix |W| (first 16 rows)', color=COLORS['yellow'])
    ax6.set_xlabel('Hidden units'); ax6.set_ylabel('Visible units')

    plt.savefig(OUTPUT_DIR + '/assignment2_autoencoder.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print("✅  Assignment 2 saved.")


# ══════════════════════════════════════════════════════════
#  ASSIGNMENT 3 – SVD
# ══════════════════════════════════════════════════════════

def plot_svd():
    from sklearn.datasets import load_digits
    digits = load_digits()
    X = digits.data             # shape (1797, 64)
    y = digits.target

    # Full SVD via numpy
    U, S, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)

    # Reconstruct at k components
    ks     = [1, 5, 10, 20, 40, 64]
    errors = []
    for k in ks:
        X_rec = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
        errors.append(np.mean((X - X.mean(axis=0) - X_rec)**2))

    # ════════════════════ FIGURE ════════════════════
    fig = plt.figure(figsize=(18, 13), facecolor='#0d1117')
    fig.suptitle('ASSIGNMENT 3 — Singular Value Decomposition (SVD)',
                 fontsize=15, color=COLORS['cyan'], fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Plot 1: Singular values spectrum
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.bar(range(1, 21), S[:20], color=COLORS['blue'], alpha=0.8)
    ax1.plot(range(1, 21), S[:20], 'o-', color=COLORS['orange'],
             markersize=4, lw=1.5)
    ax1.set_title('Singular Values (Top 20)', color=COLORS['yellow'])
    ax1.set_xlabel('Component index'); ax1.set_ylabel('Singular value')
    ax1.grid(True)

    # ── Plot 2: Explained variance
    ax2 = fig.add_subplot(gs[0, 1])
    var_ratio   = (S**2) / np.sum(S**2)
    cum_var     = np.cumsum(var_ratio)
    ax2.plot(cum_var * 100, color=COLORS['green'], lw=2)
    ax2.axhline(90, color=COLORS['red'], linestyle='--',
                label='90% threshold')
    ax2.axhline(95, color=COLORS['orange'], linestyle='--',
                label='95% threshold')
    ax2.fill_between(range(len(cum_var)), cum_var*100,
                     alpha=0.15, color=COLORS['green'])
    ax2.set_title('Cumulative Explained Variance', color=COLORS['yellow'])
    ax2.set_xlabel('Number of components')
    ax2.set_ylabel('Variance explained (%)')
    ax2.legend(fontsize=9, framealpha=0.3); ax2.grid(True)

    # ── Plot 3: Reconstruction error vs k
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(ks, errors, 'o-', color=COLORS['purple'], lw=2, markersize=8)
    for k, e in zip(ks, errors):
        ax3.annotate(f'k={k}\n{e:.1f}', (k, e),
                     textcoords='offset points', xytext=(5, 5),
                     fontsize=7.5, color=COLORS['orange'])
    ax3.set_title('Reconstruction MSE vs k Components', color=COLORS['yellow'])
    ax3.set_xlabel('k (components)'); ax3.set_ylabel('MSE')
    ax3.grid(True)

    # ── Plot 4: Image reconstruction at various k
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.axis('off')
    ax4.set_title('Image Reconstruction at Different k', color=COLORS['yellow'])
    X_centered = X - X.mean(axis=0)
    sample = 0       # first digit
    show_ks = [1, 5, 10, 20, 64]
    n_show  = len(show_ks)
    comp_grid = np.zeros((8, n_show*9))
    for j, k in enumerate(show_ks):
        rec = (U[sample:sample+1, :k] @ np.diag(S[:k]) @ Vt[:k, :]
               + X.mean(axis=0))
        img = rec.reshape(8, 8)
        comp_grid[:, j*9:j*9+8] = img
    ax4.imshow(comp_grid, cmap='plasma', aspect='auto')
    for j, k in enumerate(show_ks):
        ax4.text(j*9+4, 8.5, f'k={k}', ha='center', fontsize=8,
                 color=COLORS['orange'])
    ax4.text(0.5, -0.08, f'Original digit: {y[sample]}',
             transform=ax4.transAxes, ha='center', fontsize=9,
             color=COLORS['cyan'])

    # ── Plot 5: 2-D SVD projection coloured by class
    ax5 = fig.add_subplot(gs[1, 1])
    proj = U[:, :2] * S[:2]
    sc = ax5.scatter(proj[:,0], proj[:,1], c=y, cmap='tab10', s=12, alpha=0.7)
    plt.colorbar(sc, ax=ax5, label='Digit')
    ax5.set_title('SVD 2-D Projection (U·Σ)', color=COLORS['yellow'])
    ax5.set_xlabel('SVD dim 1'); ax5.set_ylabel('SVD dim 2')
    ax5.grid(True)

    # ── Plot 6: SVD heatmap (Vt top components = "eigenvectors")
    ax6 = fig.add_subplot(gs[1, 2])
    grid = np.zeros((3*9, 4*9))
    for i in range(min(12, Vt.shape[0])):
        r, c = divmod(i, 4)
        grid[r*9:r*9+8, c*9:c*9+8] = Vt[i].reshape(8, 8)
    im = ax6.imshow(grid, cmap='RdBu', aspect='auto')
    plt.colorbar(im, ax=ax6)
    ax6.set_title('Top 12 Right Singular Vectors Vᵀ\n(Basis Images)',
                  color=COLORS['yellow'])
    ax6.axis('off')

    plt.savefig(OUTPUT_DIR + '/assignment3_svd.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print("✅  Assignment 3 saved.")


# ══════════════════════════════════════════════════════════
#  ASSIGNMENT 4 – GRADIENT DESCENT VARIANTS
# ══════════════════════════════════════════════════════════

def quadratic(w, X, y):
    """Simple linear regression MSE loss."""
    preds = X @ w
    err   = preds - y
    loss  = np.mean(err**2) / 2
    grad  = X.T @ err / len(y)
    return loss, grad

def run_gd_variant(variant, X, y, w0, lr=0.01, epochs=200,
                    batch_size=32, mu=0.9):
    """Run one gradient descent variant; return loss history and w path."""
    w      = w0.copy()
    losses = []
    ws     = [w.copy()]
    vel    = np.zeros_like(w)   # for NAG / momentum

    n = len(X)
    for epoch in range(epochs):
        if variant == 'BGD':                          # Batch GD
            loss, g = quadratic(w, X, y)
            w -= lr * g

        elif variant == 'SGD':                        # Stochastic GD
            idx  = np.random.randint(0, n)
            loss, g = quadratic(w, X[[idx]], y[[idx]])
            w -= lr * g
            # compute true loss for logging
            loss, _ = quadratic(w, X, y)

        elif variant == 'MBGD':                       # Mini-batch GD
            idx  = np.random.choice(n, batch_size, replace=False)
            loss, g = quadratic(w, X[idx], y[idx])
            w -= lr * g
            loss, _ = quadratic(w, X, y)

        elif variant == 'NAG':                        # Nesterov AG
            w_look = w - mu * vel
            loss, g = quadratic(w_look, X, y)
            vel  = mu * vel + lr * g
            w   -= vel

        losses.append(loss)
        ws.append(w.copy())

    return np.array(losses), np.array(ws)


def plot_gradient_descent():
    np.random.seed(0)
    n, d = 300, 2
    X_raw = np.random.randn(n, d)
    X     = np.hstack([X_raw, np.ones((n, 1))])   # add bias col
    w_true= np.array([2.0, -1.5, 0.5])
    y     = X @ w_true + np.random.randn(n)*0.3

    # Scale features
    scaler = StandardScaler()
    X[:, :2] = scaler.fit_transform(X[:, :2])

    w0      = np.zeros(3)
    variants = ['BGD', 'SGD', 'MBGD', 'NAG']
    labels   = ['Batch GD', 'SGD', 'Mini-Batch GD', 'NAG']
    colors   = [COLORS['blue'], COLORS['red'], COLORS['green'], COLORS['purple']]

    results = {}
    for v in variants:
        lr = 0.05 if v in ('BGD','NAG') else 0.02
        results[v] = run_gd_variant(v, X, y, w0, lr=lr,
                                    epochs=300, batch_size=32)

    # ════════════════════ FIGURE ════════════════════
    fig = plt.figure(figsize=(18, 14), facecolor='#0d1117')
    fig.suptitle('ASSIGNMENT 4 — Gradient Descent Variants',
                 fontsize=15, color=COLORS['cyan'], fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.35)

    # ── Plot 1: Loss curves all variants
    ax1 = fig.add_subplot(gs[0, 0])
    for v, lbl, col in zip(variants, labels, colors):
        losses, _ = results[v]
        ax1.plot(losses, color=col, lw=2, label=lbl, alpha=0.9)
    ax1.set_title('Loss Convergence – All Variants', color=COLORS['yellow'])
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE Loss')
    ax1.legend(fontsize=9, framealpha=0.3); ax1.grid(True)
    ax1.set_ylim(0, losses.max()*2)

    # ── Plot 2: Log-scale loss
    ax2 = fig.add_subplot(gs[0, 1])
    for v, lbl, col in zip(variants, labels, colors):
        losses, _ = results[v]
        ax2.semilogy(losses, color=col, lw=2, label=lbl, alpha=0.9)
    ax2.set_title('Loss Convergence (Log Scale)', color=COLORS['yellow'])
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('log(MSE)')
    ax2.legend(fontsize=9, framealpha=0.3); ax2.grid(True)

    # ── Plot 3: 2-D loss landscape + paths (w0 vs w1)
    ax3 = fig.add_subplot(gs[0, 2])
    w0_grid = np.linspace(-1, 3.5, 100)
    w1_grid = np.linspace(-3, 1.5, 100)
    WW0, WW1 = np.meshgrid(w0_grid, w1_grid)
    Z = np.array([[quadratic(np.array([a, b, 0.5]), X, y)[0]
                   for a in w0_grid] for b in w1_grid])
    ax3.contourf(WW0, WW1, Z, levels=30, cmap='plasma', alpha=0.6)
    ax3.contour(WW0,  WW1, Z, levels=15, colors='white', alpha=0.15, lw=0.5)
    for v, lbl, col in zip(variants, labels, colors):
        _, ws = results[v]
        ax3.plot(ws[:,0], ws[:,1], color=col, lw=1.5,
                 label=lbl, alpha=0.85)
        ax3.plot(ws[0,0], ws[0,1], 'o', color=col, markersize=5)
    ax3.plot(w_true[0], w_true[1], '*', color='white', markersize=15,
             label='True w*', zorder=5)
    ax3.set_title('Loss Landscape & Optimization Paths\n(w₀ vs w₁)',
                  color=COLORS['yellow'])
    ax3.set_xlabel('w₀'); ax3.set_ylabel('w₁')
    ax3.legend(fontsize=7.5, framealpha=0.3); ax3.grid(True)

    # ── Plot 4: Final weight comparison bar chart
    ax4 = fig.add_subplot(gs[1, 0])
    x_tick  = np.arange(3)
    bar_w   = 0.15
    names   = ['w₀', 'w₁', 'bias']
    for i, (v, lbl, col) in enumerate(zip(variants, labels, colors)):
        final_w = results[v][1][-1]
        ax4.bar(x_tick + i*bar_w, final_w, bar_w,
                label=lbl, color=col, alpha=0.85)
    ax4.bar(x_tick + 4*bar_w, w_true, bar_w, label='True w',
            color=COLORS['cyan'], alpha=0.85)
    ax4.set_xticks(x_tick + 2*bar_w); ax4.set_xticklabels(names)
    ax4.set_title('Final Weights vs True Weights', color=COLORS['yellow'])
    ax4.set_ylabel('Weight value')
    ax4.axhline(0, color='white', lw=0.5)
    ax4.legend(fontsize=8, framealpha=0.3); ax4.grid(True, axis='y')

    # ── Plot 5: Noise / variance of loss updates (SGD vs BGD)
    ax5 = fig.add_subplot(gs[1, 1])
    window = 10
    for v, lbl, col in zip(['BGD','SGD','MBGD','NAG'], labels, colors):
        losses = results[v][0]
        running_var = [np.var(losses[max(0,i-window):i+1])
                       for i in range(len(losses))]
        ax5.plot(running_var, color=col, lw=1.8, label=lbl, alpha=0.9)
    ax5.set_title('Running Variance of Loss\n(Noise in Update Steps)',
                  color=COLORS['yellow'])
    ax5.set_xlabel('Epoch'); ax5.set_ylabel('Var(loss)')
    ax5.legend(fontsize=9, framealpha=0.3); ax5.grid(True)

    # ── Plot 6: Conceptual illustration (arrows)
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_xlim(0, 10); ax6.set_ylim(0, 10); ax6.axis('off')
    ax6.set_title('Conceptual Comparison', color=COLORS['yellow'])
    info = [
        ('Batch GD',       COLORS['blue'],
         'Uses ALL data per step.\nSlow per epoch, smooth curve.'),
        ('SGD',            COLORS['red'],
         'Uses 1 sample per step.\nFast but very noisy.'),
        ('Mini-Batch GD',  COLORS['green'],
         'Uses batch of samples.\nBalance of speed & stability.'),
        ('NAG',            COLORS['purple'],
         'Lookahead momentum.\nFaster, overshoots less.'),
    ]
    for i, (name, col, desc) in enumerate(info):
        y_pos = 8.5 - i*2.1
        circ  = plt.Circle((1, y_pos), 0.4, color=col, alpha=0.8)
        ax6.add_patch(circ)
        ax6.text(1, y_pos, str(i+1), ha='center', va='center',
                 color='white', fontsize=10, fontweight='bold')
        ax6.text(1.7, y_pos+0.2, name, fontsize=10,
                 color=col, fontweight='bold')
        ax6.text(1.7, y_pos-0.3, desc, fontsize=7.5,
                 color='#aaa', va='top')

    plt.savefig(OUTPUT_DIR + '/assignment4_gradient_descent.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print("✅  Assignment 4 saved.")


# ══════════════════════════════════════════════════════════
#  SUMMARY / COVER PAGE
# ══════════════════════════════════════════════════════════

def plot_cover():
    fig = plt.figure(figsize=(14, 9), facecolor='#0d1117')
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14); ax.set_ylim(0, 9); ax.axis('off')

    # background grid
    for x in np.arange(0, 14, 0.7):
        ax.axvline(x, color='#21262d', lw=0.5)
    for y in np.arange(0, 9, 0.7):
        ax.axhline(y, color='#21262d', lw=0.5)

    ax.text(7, 8, 'ML ASSIGNMENTS — COMPLETE SOLUTION',
            ha='center', va='top', fontsize=20, fontweight='bold',
            color=COLORS['cyan'])
    ax.text(7, 7.3, 'Dataset: sklearn.datasets (built-in) | Language: Python 3',
            ha='center', va='top', fontsize=12, color='#8b949e')

    cards = [
        ('01', 'Perceptron\nLearning Algorithm',
         '• Linearly separable → converges\n• XOR (non-linear) → loops\n• Weight evolution & boundary',
         COLORS['blue'],   2.2, 5.5),
        ('02', 'Layerwise Greedy\nDeep AutoEncoder',
         '• RBM pretraining layer by layer\n• 64→32→16→8→16→32→64\n• t-SNE of latent space',
         COLORS['green'],  5.2, 5.5),
        ('03', 'SVD Concept\nDemo',
         '• Singular value spectrum\n• Image reconstruction vs k\n• Basis images (Vᵀ)',
         COLORS['orange'],  8.2, 5.5),
        ('04', 'Gradient Descent\nVariants',
         '• BGD / SGD / Mini-Batch / NAG\n• Loss landscape paths\n• Noise & variance analysis',
         COLORS['purple'], 11.2, 5.5),
    ]
    for num, title, desc, col, cx, cy in cards:
        from matplotlib.patches import FancyBboxPatch
        rect = FancyBboxPatch((cx-2, cy-3.2), 3.8, 3.8,
                                   boxstyle='round,pad=0.1',
                                   linewidth=2, edgecolor=col,
                                   facecolor='#161b22')
        ax.add_patch(rect)
        ax.text(cx+0.1, cy+0.4, num, fontsize=32, color=col,
                alpha=0.25, fontweight='bold')
        ax.text(cx+0.1, cy+0.3, title, fontsize=11,
                color=col, fontweight='bold', va='top')
        ax.text(cx+0.1, cy-0.5, desc, fontsize=8.5,
                color='#aaa', va='top')

    ax.text(7, 0.4,
            'Dataset: sklearn digits (8×8 images, 1797 samples, 10 classes)',
            ha='center', fontsize=10, color='#8b949e')

    plt.savefig(OUTPUT_DIR + '/assignment0_cover.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print("✅  Cover page saved.")


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("\n" + "="*55)
    print(" RUNNING ALL ML ASSIGNMENTS")
    print("="*55)
    plot_cover()
    plot_perceptron()
    plot_autoencoder()
    plot_svd()
    plot_gradient_descent()
    print("\n🎉  All 4 assignments complete!  Output PNGs saved to outputs/")