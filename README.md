===========================================================
DRONE MOTION ESTIMATION PROJECT: VISUAL ODOMETRY
===========================================================

1. PROJECT OVERVIEW
-------------------
This project implements a robust Visual Odometry pipeline 
to estimate the relative motion between two camera frames. 
The system utilizes SIFT features and Epipolar Geometry 
to recover the rotation matrix (R) and translation 
vector (t) between images.

2. REQUIREMENTS
---------------
* Python 3.x
* OpenCV (pip install opencv-python)
* NumPy (pip install numpy)

3. HOW TO RUN
-------------
The script is executed via the command line (CLI):

A) Basic Execution (Default K):
   python motion_tracker_twoImages.py img1.jpg img2.jpg

B) With Calibration Matrix:
   python motion_tracker_twoImages.py img1.jpg img2.jpg K.txt

4. INPUT & OUTPUT
-----------------
* Inputs: Two image files and an optional K matrix file.
* Outputs: 
    - Rotation Matrix (R): 3x3 orientation change.
    - Translation Vector (t): 3x1 direction of movement.

5. IMPLEMENTATION & ROBUSTNESS
------------------------------
* Feature Extraction: SIFT (2000 features) for scale 
  and rotation invariance.
* Matching: FLANN-based matching with Lowe's Ratio 
  Test (0.7) for high-quality correspondences.
* Outlier Rejection: RANSAC algorithm used during 
  Essential Matrix estimation to handle noisy data.
* Drone Optimized: Handles varied environments 
  (Lab/Outdoor) and high-speed motion.

6. EXPERIMENTAL RESULTS
-----------------------
The logic was verified by comparing the estimated path 
against ArUco marker ground-truth data. The SIFT-based 
estimation successfully reconstructed the 3D trajectory 
with high correlation to the physical drone movement.

===========================================================