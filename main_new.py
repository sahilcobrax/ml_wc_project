import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN, KMeans
import matplotlib.pyplot as plt

# --- 1. Realistic Radio Channel Data Generator ---
def generate_complex_channel_data(n_clusters=4, noise_ratio=0.20):
    all_X, all_powers, all_true_labels = [], [], []
    centers = [[15, 5, 2], [-10, 20, 5], [5, -15, 3], [18, 8, 2.5]]
    scales = [0.4, 2.2, 1.1, 0.7] 
    
    for i in range(min(n_clusters, len(centers))):
        n_mpcs = np.random.randint(30, 60)
        cov = np.diag([scales[i]**2, (scales[i]*3)**2, (scales[i]/2)**2])
        angle = np.random.uniform(0, np.pi)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0,0,1]])
        cov = rot @ cov @ rot.T
        
        cluster_data = np.random.multivariate_normal(centers[i], cov, n_mpcs)
        dist_from_center = np.linalg.norm(cluster_data - centers[i], axis=1)
        p_db = -60 - (12 * dist_from_center) + np.random.normal(0, 2, n_mpcs)
        p_lin = 10**(p_db/10)
        
        all_X.append(cluster_data); all_powers.append(p_lin); all_true_labels.append(np.ones(n_mpcs) * i)

    n_noise = int(len(np.concatenate(all_X)) * noise_ratio)
    noise_x = np.random.uniform(-30, 30, (n_noise, 3))
    noise_p = 10**((np.random.uniform(-110, -90, n_noise))/10)
    
    X = np.vstack(all_X + [noise_x])
    powers = np.concatenate(all_powers + [noise_p])
    true_labels = np.concatenate(all_true_labels + [np.ones(n_noise) * -1])
    
    return X, true_labels, powers

# --- 2. Metric: F-measure ---
def calculate_f_measure(true_labels, pred_labels):
    mask = true_labels != -1 # Ignore background noise for ground truth pairs
    t, p = true_labels[mask], pred_labels[mask]
    if len(t) < 2: return 0
    # Pairwise comparison logic
    tp_pairs = np.sum((t[:, None] == t[None, :]) & (p[:, None] == p[None, :]) & (~np.eye(len(t), dtype=bool)))
    total_true = np.sum((t[:, None] == t[None, :]) & (~np.eye(len(t), dtype=bool)))
    total_pred = np.sum((p[:, None] == p[None, :]) & (~np.eye(len(t), dtype=bool)))
    prec = tp_pairs / total_pred if total_pred > 0 else 0
    rec = tp_pairs / total_true if total_true > 0 else 0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

# --- 3. MP-NN-RMS implementation ---
def run_mp_nn_rms(X, powers, K):
    y = X.copy().astype(float)
    nbrs = NearestNeighbors(n_neighbors=K).fit(X)
    for _ in range(50):
        _, indices = nbrs.kneighbors(y)
        y_next = np.zeros_like(y)
        for m in range(len(X)):
            w = powers[indices[m]]
            y_next[m] = np.sum(w[:, None] * y[indices[m]], axis=0) / np.sum(w)
        if np.mean(np.linalg.norm(y_next - y, axis=1)) < 1e-4: break
        y = y_next
    # Use small epsilon for final grouping
    return DBSCAN(eps=0.5, min_samples=1).fit_predict(y)

# --- 4. Robustness Simulation ---
k_values = [4, 8, 12, 16, 20, 24, 30]
n_trials = 20
results = {k: [] for k in k_values}

print("Running robustness simulation for varying K...")
for k in k_values:
    for trial in range(n_trials):
        X, true_labels, powers = generate_complex_channel_data()
        pred = run_mp_nn_rms(X, powers, k)
        f = calculate_f_measure(true_labels, pred)
        results[k].append(f)

# --- 5. Graphing ---
means = [np.mean(results[k]) for k in k_values]
stds = [np.std(results[k]) for k in k_values]

plt.figure(figsize=(10, 6))
plt.errorbar(k_values, means, yerr=stds, fmt='-o', color='red', capsize=5, linewidth=2, label='MP-NN-RMS')
plt.axhline(y=0.75, color='blue', linestyle='--', label='DBSCAN Baseline (avg)')
plt.title("Algorithm Robustness to Parameter K", fontsize=14)
plt.xlabel("Number of Neighbors (K)", fontsize=12)
plt.ylabel("Mean F-measure", fontsize=12)
plt.ylim([0, 1.1])
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()