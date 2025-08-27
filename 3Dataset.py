import pykinect2
from pykinect2 import PyKinectV2
from pykinect2 import PyKinectRuntime
import cv2
import numpy as np
from collections import deque
import time
import os
import pickle


class KalmanFilter:
    def __init__(self):
        # State [x, y, z, vx, vy, vz]
        self.state = np.zeros(6)

        # Initial uncertainty - higher for velocity
        self.P = np.eye(6)
        self.P[0:3, 0:3] *= 1.0  # position uncertainty
        self.P[3:6, 3:6] *= 10.0  # velocity uncertainty

        # Process noise - adjusted to be more responsive
        self.Q = np.eye(6)
        self.Q[0:3, 0:3] *= 0.01  # position noise
        self.Q[3:6, 3:6] *= 0.5  # velocity noise

        # Measurement noise (position uncertainty from Kinect)
        self.R = np.eye(3) * 0.05  # Slightly higher to account for Kinect noise

        # Initialized flag
        self.initialized = False

        # Last update time
        self.last_time = None

        # Minimum time step to avoid division by zero
        self.min_dt = 0.001

    def reset(self):
        """Reset the filter state for a new trajectory"""
        self.state = np.zeros(6)
        self.P = np.eye(6)
        self.P[0:3, 0:3] *= 1.0  # position uncertainty
        self.P[3:6, 3:6] *= 10.0  # velocity uncertainty
        self.initialized = False
        self.last_time = None

    def init(self, position):
        """Initialize the filter with a position measurement"""
        self.state[0:3] = position
        self.state[3:6] = [0, 0, 0]  # Initial velocity
        self.initialized = True
        self.last_time = time.time()

    def predict(self):
        """Predict the next state"""
        if not self.initialized:
            return None

        # Get time since last update
        current_time = time.time()
        dt = max(current_time - self.last_time, self.min_dt)
        self.last_time = current_time

        # State transition matrix
        F = np.eye(6)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        # Add gravity to velocity in z-direction
        # Note: This depends on your coordinate system - adjust if needed
        g = 9.81  # gravitational acceleration in m/s^2
        self.state[5] -= g * dt  # Apply gravity to z-velocity

        # Predict next state
        self.state = F @ self.state

        # Update covariance
        self.P = F @ self.P @ F.T + self.Q * dt  # Scale Q by dt

        return self.state[0:3]  # Return predicted position

    def update(self, position):
        """Update the filter with a new measurement"""
        # Initialize if needed
        if not self.initialized:
            self.init(position)
            return self.state[0:3]

        # Before updating, predict the current state
        current_time = time.time()
        dt = max(current_time - self.last_time, self.min_dt)

        # Only predict if enough time has passed
        if dt > self.min_dt:
            self.predict()

        # Measurement matrix (we only measure position)
        H = np.zeros((3, 6))
        H[0, 0] = 1
        H[1, 1] = 1
        H[2, 2] = 1

        # Convert position to numpy array
        z = np.array(position)

        # Calculate Kalman gain
        y = z - H @ self.state  # Measurement residual
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)

        # Update state
        self.state = self.state + K @ y

        # Update covariance
        self.P = (np.eye(6) - K @ H) @ self.P

        return self.state[0:3]  # Return filtered position

    def get_velocity(self):
        """Get the current velocity estimate"""
        if not self.initialized:
            return (0, 0, 0)

        return tuple(self.state[3:6])


class BallTracker:
    def __init__(self, buffer_size=30):
        # Updated HSV color range for the ball
        self.lower_range = np.array([14, 31, 177])
        self.upper_range = np.array([29, 222, 255])

        # Buffer to store past positions
        self.pts = deque(maxlen=buffer_size)

        # Kalman filter for tracking
        self.kf = KalmanFilter()

    def reset(self):
        """Reset the tracker for a new trajectory"""
        self.pts.clear()
        self.kf.reset()

    def detect_ball(self, color_frame):
        # Blur the frame to reduce noise
        blurred = cv2.GaussianBlur(color_frame, (11, 11), 0)

        # Convert to HSV color space
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Create a mask for the specified color range
        mask = cv2.inRange(hsv, self.lower_range, self.upper_range)

        # Apply morphological operations to remove noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours in the mask
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Initialize variables
        center = None
        x, y = 0, 0
        radius = 0

        # Only proceed if at least one contour was found
        if len(contours) > 0:
            # Find the largest contour
            c = max(contours, key=cv2.contourArea)

            # Get the minimum enclosing circle
            ((x, y), radius) = cv2.minEnclosingCircle(c)

            # Calculate the centroid
            M = cv2.moments(c)
            if M["m00"] > 0:
                center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

            # Only consider valid detections
            if radius > 5 and radius < 50:
                # Add to trail
                if center:
                    self.pts.appendleft(center)

        return (int(x), int(y)), int(radius), center, mask

    def draw_tracking(self, frame):
        # Draw the ball trail
        for i in range(1, len(self.pts)):
            if self.pts[i - 1] is None or self.pts[i] is None:
                continue
            thickness = int(np.sqrt(64 / float(i + 1)) * 2.5)
            cv2.line(frame, self.pts[i - 1], self.pts[i], (0, 0, 255), thickness)

        return frame


class KinectBallTracker:
    def __init__(self):
        # Initialize Kinect
        self.kinect = PyKinectRuntime.PyKinectRuntime(PyKinectV2.FrameSourceTypes_Color |
                                                      PyKinectV2.FrameSourceTypes_Depth)

        # Initialize ball tracker
        self.ball_tracker = BallTracker()

        # Create dataset directory if it doesn't exist
        self.dataset_dir = "ball_trajectories"
        os.makedirs(self.dataset_dir, exist_ok=True)

        # Get the next trajectory number
        self.trajectory_count = self._get_next_trajectory_number()

        # Recording state
        self.is_recording = False
        self.current_trajectory = {
            'timestamps': [],
            'raw_positions': [],
            'filtered_positions': [],
            'velocities': []
        }
        self.start_time = 0

        # Detection tracking
        self.frames_without_detection = 0
        self.max_frames_without_detection = 30  # Stop recording after this many frames without detection

    def _get_next_trajectory_number(self):
        """Get the next available trajectory number"""
        trajectory_files = [f for f in os.listdir(self.dataset_dir)
                            if f.startswith("trajectory_") and f.endswith(".pkl")]

        if not trajectory_files:
            return 1

        # Extract numbers from filenames
        numbers = [int(f.split("_")[1].split(".")[0]) for f in trajectory_files]
        return max(numbers) + 1 if numbers else 1

    def map_color_to_depth_space(self, color_x, color_y, depth_img):
        # Normalize the color coordinates to 0-1 range
        norm_x = color_x / float(self.kinect.color_frame_desc.Width)
        norm_y = color_y / float(self.kinect.color_frame_desc.Height)

        # Map to depth space (approximate mapping)
        depth_x = int(norm_x * self.kinect.depth_frame_desc.Width)
        depth_y = int(norm_y * self.kinect.depth_frame_desc.Height)

        # Add some search to find a valid depth point nearby
        search_radius = 20
        for dy in range(max(0, depth_y - search_radius),
                        min(self.kinect.depth_frame_desc.Height, depth_y + search_radius)):
            for dx in range(max(0, depth_x - search_radius),
                            min(self.kinect.depth_frame_desc.Width, depth_x + search_radius)):
                depth_value = depth_img[dy, dx]
                if depth_value > 0:  # Valid depth
                    return (dx, dy, depth_value)

        return None

    def get_3d_position(self, color_pos, depth_img):
        if color_pos is None:
            return None

        # Map to depth space
        mapped_point = self.map_color_to_depth_space(color_pos[0], color_pos[1], depth_img)

        if mapped_point is None:
            return None

        depth_x, depth_y, depth_value = mapped_point

        # Create a depth point for 3D mapping
        depth_point = PyKinectV2._DepthSpacePoint()
        depth_point.x = float(depth_x)
        depth_point.y = float(depth_y)

        try:
            # Convert to camera space (3D)
            camera_point = self.kinect._mapper.MapDepthPointToCameraSpace(depth_point, depth_value)
            if camera_point is not None:
                return (camera_point.x, camera_point.y, camera_point.z)
        except Exception as e:
            print(f"Error mapping to camera space: {e}")

        return None

    def save_trajectory(self):
        """Save the current trajectory to a file"""
        if len(self.current_trajectory['raw_positions']) < 10:
            print("Trajectory too short, discarding...")
            return

        # Save to file
        filename = os.path.join(self.dataset_dir, f"trajectory_{self.trajectory_count}.pkl")
        with open(filename, 'wb') as f:
            pickle.dump(self.current_trajectory, f)

        print(f"\nTrajectory {self.trajectory_count} saved with {len(self.current_trajectory['raw_positions'])} points")
        print(f"Saved to: {filename}")

        # Increment counter for next trajectory
        self.trajectory_count += 1

        # Reset for next trajectory
        self.current_trajectory = {
            'timestamps': [],
            'raw_positions': [],
            'filtered_positions': [],
            'velocities': []
        }
        self.ball_tracker.reset()

    def run(self):
        cv2.namedWindow('Color Stream')
        print("Press 'q' to save current trajectory and prepare for next throw")
        print("Press ESC to exit the program")

        while True:
            if self.kinect.has_new_color_frame() and self.kinect.has_new_depth_frame():
                # Get color frame
                color_frame = self.kinect.get_last_color_frame()
                color_img = color_frame.reshape((self.kinect.color_frame_desc.Height,
                                                 self.kinect.color_frame_desc.Width, 4))
                # Changed color conversion - just use RGB instead of BGR
                color_img = cv2.cvtColor(color_img, cv2.COLOR_BGRA2BGR)

                # Get depth frame
                depth_frame = self.kinect.get_last_depth_frame()
                depth_img = depth_frame.reshape((self.kinect.depth_frame_desc.Height,
                                                 self.kinect.depth_frame_desc.Width))

                # Detect ball in color image
                (x, y), radius, center, mask = self.ball_tracker.detect_ball(color_img)

                # If ball was detected with sufficient radius
                if center is not None and radius > 5:
                    # Draw circle around ball
                    cv2.circle(color_img, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                    cv2.circle(color_img, center, 5, (0, 0, 255), -1)

                    # Get 3D position
                    pos_3d = self.get_3d_position(center, depth_img)

                    if pos_3d is not None:
                        # Start recording if not already
                        if not self.is_recording:
                            self.is_recording = True
                            self.start_time = time.time()
                            print("\nBall detected - Started recording new trajectory")

                        # Reset no-detection counter
                        self.frames_without_detection = 0

                        # Get timestamp relative to start
                        timestamp = time.time() - self.start_time

                        # Update Kalman filter with new measurement
                        filtered_pos = self.ball_tracker.kf.update(pos_3d)

                        # Get velocity from Kalman filter
                        velocity = self.ball_tracker.kf.get_velocity()

                        # Store data for this frame
                        self.current_trajectory['timestamps'].append(timestamp)
                        self.current_trajectory['raw_positions'].append(pos_3d)
                        self.current_trajectory['filtered_positions'].append(tuple(filtered_pos))
                        self.current_trajectory['velocities'].append(velocity)


                        points_count = len(self.current_trajectory['raw_positions'])

                else:
                    # No ball detected
                    if self.is_recording:
                        self.frames_without_detection += 1

                        # If no detection for too long, stop recording
                        if self.frames_without_detection > self.max_frames_without_detection:
                            self.is_recording = False
                            print("Ball lost - Stopping recording")
                            self.save_trajectory()

                    # If no detection, just predict if initialized
                    if self.ball_tracker.kf.initialized:
                        filtered_pos = self.ball_tracker.kf.predict()
                        if filtered_pos is not None:
                            velocity = self.ball_tracker.kf.get_velocity()
                            cv2.putText(color_img,
                                        f"Predicted: X={filtered_pos[0]:.2f}, Y={filtered_pos[1]:.2f}, Z={filtered_pos[2]:.2f} m",
                                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                            cv2.putText(color_img,
                                        f"Velocity: X={velocity[0]:.2f}, Y={velocity[1]:.2f}, Z={velocity[2]:.2f} m/s",
                                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

                # Draw tracking trail
                display_img = self.ball_tracker.draw_tracking(color_img.copy())

                # Show recording status
                if self.is_recording:
                    cv2.putText(display_img, "RECORDING", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.putText(display_img, "Ready for next throw", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 255, 255), 2)

                # Add instructions
                cv2.putText(display_img, "Press 'q' to save and reset", (display_img.shape[1] - 300, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # Show the images
                cv2.imshow('Color Stream', cv2.resize(display_img, (960, 540)))
                cv2.imshow('Mask', cv2.resize(mask, (320, 180)))

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC to exit
                # Save current trajectory if recording
                if self.is_recording:
                    self.save_trajectory()
                break
            elif key == ord('q'):  # 'q' to save current trajectory and reset
                if self.is_recording:
                    self.is_recording = False
                    self.save_trajectory()
                else:
                    print("Ready for next throw")

        # Display final statistics
        print("\n--- Dataset Collection Summary ---")
        print(f"Total trajectories collected: {self.trajectory_count - 1}")
        print(f"Dataset location: {os.path.abspath(self.dataset_dir)}")

        cv2.destroyAllWindows()


if __name__ == "__main__":
    tracker = KinectBallTracker()
    tracker.run()