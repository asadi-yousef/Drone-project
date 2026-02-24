import cv2
import numpy as np
import matplotlib.pyplot as plt
from motion_tracker_twoImages import estimate_pose, load_k_matrix


def run_simulation(video_path, k_matrix):
    cap = cv2.VideoCapture(video_path)
    R_global = np.eye(3)
    t_global = np.zeros((3, 1))
    path = []
    buffer = []

    while True:
        ret, frame = cap.read()
        if not ret: break
        buffer.append(frame)

        if len(buffer) > 5:
            prev = buffer.pop(0)
            R_rel, t_rel = estimate_pose(prev, frame, k_matrix)

            if R_rel is not None:
                if np.linalg.norm(t_rel) > 0.0001:
                    # Apply motion to global state
                    t_global = t_global + R_global @ (t_rel * 0.05)
                    R_global = R_rel @ R_global

                    # Path mapping: [X, Z, Y]
                    # We keep raw Y here and flip it in the plot for control
                    path.append([t_global[0, 0], t_global[2, 0], t_global[1, 0]])

        cv2.imshow('Syncing Logic...', cv2.resize(frame, (480, 800)))
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    return np.array(path)


def plot_final(path):
    def smooth(data):
        if len(data) < 5: return data
        return np.convolve(data, np.ones(5) / 5, mode='same')

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    xs = smooth(path[:, 0])
    ys = smooth(path[:, 1])
    zs = smooth(path[:, 2])

    # --- THE FIX: We plot -ys to flip the vertical orientation ---
    ax.plot(xs, zs, -ys, label='SIFT (Estimated)', color='blue', linewidth=2)

    # Aspect Ratio Logic
    max_range = np.ptp(path, axis=0).max() / 2.0
    mid = path.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[2] - max_range, mid[2] + max_range)
    ax.set_zlim(-mid[1] - max_range, -mid[1] + max_range)

    ax.set_xlabel('X (Left/Right)')
    ax.set_ylabel('Z (Forward/Back)')
    ax.set_zlabel('Y (Up/Down)')
    plt.title("Corrected Drone Path (Right-side Up)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    K = load_k_matrix(None)
    res_path = run_simulation("aruco_v.mp4", K)
    if len(res_path) > 0:
        plot_final(res_path)