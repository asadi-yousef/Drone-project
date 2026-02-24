import cv2
import numpy as np
import sys
import os

def load_k_matrix(k_path):
    if k_path and os.path.exists(k_path):
        try:
            return np.loadtxt(k_path).astype(np.float32)
        except:
            pass
    return np.array([[1525.0, 0, 540], [0, 1525.0, 960], [0, 0, 1]], dtype=np.float32)

def estimate_pose(img1, img2, k_matrix):
    if isinstance(img1, str): img1 = cv2.imread(img1)
    if isinstance(img2, str): img2 = cv2.imread(img2)
    if img1 is None or img2 is None: return None, None

    sift = cv2.SIFT_create(nfeatures=2000)
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.7 * n.distance]

    if len(good) > 15:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
        E, _ = cv2.findEssentialMat(pts1, pts2, k_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        if E is not None and E.shape == (3, 3):
            _, R, t, _ = cv2.recoverPose(E, pts1, pts2, k_matrix)
            return R, t
    return None, None

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python motion_tracker_twoImages.py <img1> <img2> [K.txt]")
        sys.exit(1)
    K = load_k_matrix(sys.argv[3] if len(sys.argv) > 3 else None)
    R, t = estimate_pose(sys.argv[1], sys.argv[2], K)
    if R is not None:
        print(f"R:\n{R}\nt:\n{t}")