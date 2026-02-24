import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os


# --- Feature Matching Function ---
def find_matches(img1, img2):
    """
    Finds SIFT keypoints and descriptors in two images and matches them.
    Uses FLANN matcher for high speed and Lowe's ratio test for quality.
    """
    sift = cv2.SIFT_create(nfeatures=2000)
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)
    # Ratio test to keep only strong matches
    good_matches = [m for m, n in matches if m.distance < 0.7 * n.distance]
    return kp1, kp2, good_matches


# --- ArUco Pose Estimation Function ---
def get_aruco_pose(frame, k_matrix, marker_size=0.025):
    """
    Detects ArUco markers (4x4 dictionary) and calculates the 3D translation (tvec).
    k_matrix is the camera intrinsic matrix provided by the user.
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    corners, ids, _ = detector.detectMarkers(frame)

    if ids is not None:
        # Define 3D corner coordinates of the physical marker
        obj_points = np.array([[-marker_size / 2, marker_size / 2, 0],
                               [marker_size / 2, marker_size / 2, 0],
                               [marker_size / 2, -marker_size / 2, 0],
                               [-marker_size / 2, -marker_size / 2, 0]], dtype=np.float32)

        # Calculate pose using the user-defined K matrix
        _, rvec, tvec = cv2.solvePnP(obj_points, corners[0], k_matrix, None)
        return tvec
    return None


class DualTracker:
    """
    Class to store and update the 3D paths for both SIFT (estimated)
    and ArUco (Ground Truth).
    """

    def __init__(self):
        self.R_global = np.eye(3)
        self.t_global = np.zeros((3, 1))
        self.path_sift = []
        self.path_aruco = []

    def update_sift(self, R_rel, t_rel):
        # Normalize motion and ignore stationary noise
        norm_t = np.linalg.norm(t_rel)
        if norm_t < 0.0001:
            return

        # Update global orientation and position
        # 0.05 is a local scale factor for SIFT motion
        self.t_global = self.t_global + self.R_global @ (t_rel * 0.05)
        self.R_global = R_rel @ self.R_global

        # Append to path (Swapping Y/Z for correct 3D visualization)
        self.path_sift.append([self.t_global[0, 0], self.t_global[2, 0], -self.t_global[1, 0]])

    def update_aruco(self, tvec):
        if tvec is not None:
            # Append ArUco ground truth position
            self.path_aruco.append([tvec[0, 0], tvec[2, 0], -tvec[1, 0]])


def main(video_path, k_matrix):
    cap = cv2.VideoCapture(video_path)
    tracker = DualTracker()
    frames_buffer = []

    while True:
        ret, frame = cap.read()
        if not ret: break

        # Buffer used to compare current frame with a frame from 5 steps ago (increases stability)
        frames_buffer.append(frame)
        if len(frames_buffer) > 5:
            prev_frame = frames_buffer.pop(0)

            # 1. Calculate SIFT Visual Odometry
            kp1, kp2, matches = find_matches(prev_frame, frame)
            if len(matches) > 15:
                pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
                pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

                # Use k_matrix passed from the terminal
                E, _ = cv2.findEssentialMat(pts1, pts2, k_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.0)
                if E is not None and E.shape == (3, 3):
                    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, k_matrix)
                    tracker.update_sift(R, t)

        # 2. Calculate ArUco Position (Ground Truth)
        t_aruco = get_aruco_pose(frame, k_matrix)
        if t_aruco is not None:
            tracker.update_aruco(t_aruco)

        cv2.imshow('Tracking Preview...', cv2.resize(frame, (480, 850)))
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

    if len(tracker.path_sift) > 1 or len(tracker.path_aruco) > 1:
        plot_comparison(tracker.path_sift, tracker.path_aruco)
    else:
        print("No data collected. Check the video file and camera parameters.")


def plot_comparison(sift_path, aruco_path):
    sift_path = np.array(sift_path)
    aruco_path = np.array(aruco_path)

    def smooth(data, window=5):
        if len(data) < window: return data
        return np.convolve(data, np.ones(window) / window, mode='same')

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    if len(sift_path) > 1:
        xs = smooth(sift_path[:, 0])
        ys = smooth(sift_path[:, 1])
        zs = smooth(sift_path[:, 2])
        ax.plot(xs, zs, -ys, label='SIFT (Estimated)', color='blue', linewidth=2)

    if len(aruco_path) > 1:
        ax.plot(aruco_path[:, 0], aruco_path[:, 2], -aruco_path[:, 1],
                label='ArUco (Ground Truth)', color='red', linestyle='--', linewidth=2)
        ax.scatter(aruco_path[0, 0], aruco_path[0, 2], -aruco_path[0, 1], color='red', s=50)

    ax.set_xlabel('X (Left/Right)')
    ax.set_ylabel('Z (Forward/Back)')
    ax.set_zlabel('Y (Up/Down)')
    ax.set_title("Motion Path Comparison: Visual Odometry vs Ground Truth")
    ax.legend()

    # Maintain equal aspect ratio for 3D plot
    all_data = np.vstack([sift_path, aruco_path]) if len(aruco_path) > 0 else sift_path
    max_range = np.ptp(all_data, axis=0).max() / 2.0
    mid = all_data.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[2] - max_range, mid[2] + max_range)
    ax.set_zlim(-mid[1] - max_range, -mid[1] + max_range)

    plt.show()


if __name__ == "__main__":
    print("--- Drone Motion Project: Camera Configuration ---")
    f_input = input("Enter Focal Length [Press Enter for iPhone 13 default: 1525.0]: ")
    cx_input = input("Enter Principal Point Cx [Press Enter for default: 540]: ")
    cy_input = input("Enter Principal Point Cy [Press Enter for default: 960]: ")

    # Set default values if input is empty
    f = float(f_input) if f_input.strip() else 1525.0
    cx = float(cx_input) if cx_input.strip() else 540.0
    cy = float(cy_input) if cy_input.strip() else 960.0

    # Create the camera matrix K
    k_matrix = np.array([[f, 0, cx],
                         [0, f, cy],
                         [0, 0, 1]], dtype=np.float32)


    # 1. Ask the user for the video file name or path
    v_input = input("Enter video file name (e.g., aruco_v.mp4) [Press Enter for default]: ")
    video_filename = v_input.strip() if v_input.strip() else 'aruco_v.mp4'

    # 2. Execute the tracker using the provided path
    if os.path.exists(video_filename):
        main(video_filename, k_matrix)
    else:
        print(f"Error: Could not find '{video_filename}'. Check the file path.")