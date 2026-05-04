import numpy as np
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

# --- 1. Realistic Radio Channel Data Generator (From First Script) ---
def generate_complex_channel_data(n_clusters=4, noise_ratio=0.25):
    """
    Generates 'Imperfect' data mimicking a real radio channel.
    Uses non-spherical clusters, varying densities, and power-decay.
    """
    all_X, all_powers, all_true_labels = [], [], []
    # Real-world centers (meters)
    centers = [[15, 5, 2], [-10, 20, 5], [5, -15, 3], [18, 8, 2.5]]
    scales = [0.4, 2.2, 1.1, 0.7] 
    
    for i in range(min(n_clusters, len(centers))):
        n_mpcs = np.random.randint(30, 60)
        # Create non-spherical (elongated) covariance
        cov = np.diag([scales[i]**2, (scales[i]*3)**2, (scales[i]/2)**2])
        angle = np.random.uniform(0, np.pi)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0,0,1]])
        cov = rot @ cov @ rot.T
        
        cluster_data = np.random.multivariate_normal(centers[i], cov, n_mpcs)
        # Power Decay: Points further from the true center are weaker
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
    return X, powers

# --- 2. Corrected MP-NN-RMS Algorithm (From Second Script) ---
def mp_nn_rms_corrected(tau, phi, theta, powers, K, d_min=1e-3, max_iter=100):
    c0 = 3e8
    N = len(tau)
    
    # Transform to Geometric Space
    dist = c0 * tau
    X = np.zeros((N, 3))
    X[:, 0] = dist * np.sin(theta) * np.cos(phi)
    X[:, 1] = dist * np.sin(theta) * np.sin(phi)
    X[:, 2] = dist * np.cos(theta)
    
    y = X.copy().astype(float)
    nbrs = NearestNeighbors(n_neighbors=K, metric='euclidean').fit(X)
    
    # Iterative Shifting
    for iteration in range(max_iter):
        y_next = np.zeros_like(y)
        _, indices = nbrs.kneighbors(y)
        total_shift = 0
        for m in range(N):
            idx = indices[m]
            weights = powers[idx]
            numerator = np.sum(weights[:, np.newaxis] * y[idx], axis=0)
            denominator = np.sum(weights)
            y_next[m] = numerator / denominator
            total_shift += np.linalg.norm(y_next[m] - y[m])
        
        y = y_next
        if (total_shift / N) < d_min: break

    # Labeling based on converged centroids
    centroids = []
    labels = np.zeros(N, dtype=int)
    for m in range(N):
        is_new = True
        for i, c in enumerate(centroids):
            if np.linalg.norm(y[m] - c) < 0.1: # Merging distance
                labels[m] = i
                is_new = False
                break
        if is_new:
            labels[m] = len(centroids); centroids.append(y[m])
            
    return labels, np.array(centroids), X, y

# --- 3. Main Simulation ---
np.random.seed(42)

# Generate Realistic Data
X_raw, powers_lin = generate_complex_channel_data()

# Convert Cartesian X to Spherical [tau, phi, theta] for algorithm input
c0 = 3e8
dist = np.linalg.norm(X_raw, axis=1)
tau_sim = dist / c0
theta_sim = np.arccos(np.clip(X_raw[:, 2] / (dist + 1e-9), -1, 1))
phi_sim = np.arctan2(X_raw[:, 1], X_raw[:, 0])

# Run Algorithm
K_val = 15
labels, centers, X_before, Y_after = mp_nn_rms_corrected(tau_sim, phi_sim, theta_sim, powers_lin, K=K_val)

# --- 4. Visualization: Before vs After ---
fig = plt.figure(figsize=(16, 7))
s_size = (powers_lin / powers_lin.max()) * 250 + 10 # Scale bubble size by power

# Plot 1: Before (Raw Realistic Data)
ax1 = fig.add_subplot(121, projection='3d')
ax1.scatter(X_before[:,0], X_before[:,1], X_before[:,2], c='gray', alpha=0.4, s=s_size)
ax1.set_title("BEFORE: Realistic Channel Data\n(Elongated Clusters & Diffuse Noise)")
ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)"); ax1.set_zlabel("Z (m)")

# Plot 2: After (Clustered Results)
ax2 = fig.add_subplot(122, projection='3d')
scatter = ax2.scatter(Y_after[:,0], Y_after[:,1], Y_after[:,2], c=labels, cmap='tab20', s=s_size)
ax2.set_title(f"AFTER: Converged Centroids\n(Identified {len(centers)} Clusters)")
ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)"); ax2.set_zlabel("Z (m)")

plt.tight_layout()
plt.show()

print(f"Algorithm finished. Found {len(centers)} clusters in the noisy environment.")