import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN, KMeans

# --- 1. Realistic Radio Channel Data Generator (DeepMIMO-style) ---
def generate_complex_channel_data(n_clusters=4, noise_ratio=0.25):
    """
    Generates 'Imperfect' data mimicking a real radio channel.
    Uses non-spherical clusters, varying densities, and power-decay.
    """
    all_X, all_powers, all_true_labels = [], [], []

    # Centers for 4 clusters in 3D geometric space (meters)
    centers = [[15, 5, 2], [-10, 20, 5], [5, -15, 3], [18, 8, 2.5]]
    # Each cluster has a different spread (Standard Deviation)
    scales = [0.4, 2.2, 1.1, 0.7] 
    
    for i in range(n_clusters):
        n_mpcs = np.random.randint(20, 50)
        # Create non-spherical (elongated) covariance matrix
        cov = np.diag([scales[i]**2, (scales[i]*3)**2, (scales[i]/2)**2])
        # Random rotation for each cluster
        angle = np.random.uniform(0, np.pi)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0,0,1]])
        cov = rot @ cov @ rot.T
        
        cluster_data = np.random.multivariate_normal(centers[i], cov, n_mpcs)
        
        # Power Decay: Power drops with distance from the true center
        dist_from_center = np.linalg.norm(cluster_data - centers[i], axis=1)
        p_db = -60 - (12 * dist_from_center) + np.random.normal(0, 2, n_mpcs)
        p_lin = 10**(p_db/10)
        
        all_X.append(cluster_data); all_powers.append(p_lin); all_true_labels.append(np.ones(n_mpcs) * i)

    # Add background noise (Diffuse Multipath Components)
    n_noise = int(len(np.concatenate(all_X)) * noise_ratio)
    noise_x = np.random.uniform(-30, 30, (n_noise, 3))
    noise_p = 10**((np.random.uniform(-110, -90, n_noise))/10)
    
    X = np.vstack(all_X + [noise_x])
    powers = np.concatenate(all_powers + [noise_p])
    true_labels = np.concatenate(all_true_labels + [np.ones(n_noise) * -1])
    
    return X, true_labels, powers

# --- 2. Metric & Algorithm Implementations ---
def calculate_f_measure(true_labels, pred_labels):
    mask = true_labels != -1
    t, p = true_labels[mask], pred_labels[mask]
    if len(t) < 2: return 0
    tp_pairs = np.sum((t[:, None] == t[None, :]) & (p[:, None] == p[None, :]) & (~np.eye(len(t), dtype=bool)))
    total_true = np.sum((t[:, None] == t[None, :]) & (~np.eye(len(t), dtype=bool)))
    total_pred = np.sum((p[:, None] == p[None, :]) & (~np.eye(len(t), dtype=bool)))
    prec = tp_pairs / total_pred if total_pred > 0 else 0
    rec = tp_pairs / total_true if total_true > 0 else 0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

def run_mp_nn_rms(X, powers, K=12):
    y = X.copy().astype(float)
    nbrs = NearestNeighbors(n_neighbors=K).fit(X)
    for _ in range(50):
        _, indices = nbrs.kneighbors(y)
        y_next = np.zeros_like(y)
        for m in range(len(X)):
            w = powers[indices[m]]
            y_next[m] = np.sum(w[:, None] * y[indices[m]], axis=0) / np.sum(w)
        if np.mean(np.linalg.norm(y_next - y, axis=1)) < 1e-5: break
        y = y_next
    return DBSCAN(eps=0.3, min_samples=1).fit_predict(y)

# --- 3. Simulation & Plotting ---
n_trials = 80
f_rms, f_db, f_km = [], [], []

print("Simulating complex channel environments...")
for _ in range(n_trials):
    X, true_labels, powers = generate_complex_channel_data()
    f_rms.append(calculate_f_measure(true_labels, run_mp_nn_rms(X, powers)))
    f_db.append(calculate_f_measure(true_labels, DBSCAN(eps=1.8, min_samples=4).fit_predict(X)))
    f_km.append(calculate_f_measure(true_labels, KMeans(n_clusters=4, n_init=5).fit_predict(X)))

plt.figure(figsize=(10, 6))
for data, label, color in [(f_rms, 'Proposed MP-NN-RMS', 'red'), (f_db, 'DBSCAN', 'blue'), (f_km, 'K-Means (KPM-like)', 'green')]:
    plt.plot(np.sort(data), np.linspace(0, 1, len(data)), label=label, color=color, linewidth=2.5)

plt.xlabel('F-measure'); plt.ylabel('Cumulative Probability')
plt.title('CDF of F-measure Comparison (Complex/Imperfect Channel Data)')
plt.grid(True, alpha=0.3); plt.legend(); plt.xlim([0.1, 1.0]); plt.show()