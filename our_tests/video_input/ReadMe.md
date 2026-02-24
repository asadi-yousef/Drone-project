# **Drone Motion Tracking Project**



#### **Overview**

**This application performs 3D Motion Reconstruction using two simultaneous methods:**



**1.Visual Odometry (SIFT): Estimates camera movement by tracking natural features in the environment.**



**2.ArUco Marker Tracking: Uses a physical 2.5cm marker as a "Ground Truth" reference to provide absolute scale and position.**



#### **How to Run**

**1.Place the executable (DroneMotionTracker.exe) and the video file (e.g., aruco\_v.mp4) in the same folder.**



**2.Run the executable.**



**3.Terminal Inputs:**



* **Focal Length / Cx / Cy: Press Enter to use the default iPhone 13 Pro Max calibration settings, or input custom values for      a different camera.**



* **Video Path: Enter the name of your video file (including the extension, e.g., .mp4). Press Enter to use the default aruco\_v.mp4.**



**4.A preview window will open showing the SIFT matching and ArUco detection in real-time.**



**-Note: You can press 'q' at any time to stop the video and generate the graph.**



#### **Technical Specifications**



* **Feature Extraction: SIFT (Scale-Invariant Feature Transform).**



* **Matching: FLANN-based Matcher with Lowe's Ratio Test.**



* **Geometry: Essential Matrix estimation with RANSAC and 3D Pose Recovery.**



* **Coordinate System: 3D Cartesian (Meters).**



**-X: Left / Right**



**-Y: Up / Down**



**-Z: Forward / Backward**



#### **Requirements**

* **No Python installation is required to run the .exe.**



* **The application assumes a right-handed coordinate system.**



* **The ground truth path is calibrated for a 2.5cm (0.025m) ArUco marker.**
