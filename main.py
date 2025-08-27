import pykinect2
from pykinect2 import PyKinectV2
from pykinect2 import PyKinectRuntime
import cv2
import numpy as np
from collections import deque
import time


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

        # Store all 3D positions for counting
        self.all_positions_3d = []
        self.all_filtered_positions = []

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

    def run(self):
        cv2.namedWindow('Color Stream')

        # Counter for positions
        raw_position_count = 0
        filtered_position_count = 0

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
                        # Increment raw counter and store position
                        raw_position_count += 1
                        self.all_positions_3d.append(pos_3d)

                        # Update Kalman filter with new measurement
                        filtered_pos = self.ball_tracker.kf.update(pos_3d)
                        filtered_position_count += 1
                        self.all_filtered_positions.append(filtered_pos)

                        # Get velocity from Kalman filter
                        velocity = self.ball_tracker.kf.get_velocity()

                        # Print the position to console
                        print(f"Raw {raw_position_count}: {pos_3d[0]:.2f}, {pos_3d[1]:.2f}, {pos_3d[2]:.2f} m   |   ",
                              end="")
                        print(
                            f"Filtered {filtered_position_count}: {filtered_pos[0]:.2f}, {filtered_pos[1]:.2f}, {filtered_pos[2]:.2f} m   |   ",
                            end="")
                        print(f"Velocity: {velocity[0]:.2f}, {velocity[1]:.2f}, {velocity[2]:.2f} m/s")

                        # Show 3D position and count on display
                        cv2.putText(color_img, f"Raw: X={pos_3d[0]:.2f}, Y={pos_3d[1]:.2f}, Z={pos_3d[2]:.2f} m",
                                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        cv2.putText(color_img,
                                    f"Filtered: X={filtered_pos[0]:.2f}, Y={filtered_pos[1]:.2f}, Z={filtered_pos[2]:.2f} m",
                                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        cv2.putText(color_img,
                                    f"Velocity: X={velocity[0]:.2f}, Y={velocity[1]:.2f}, Z={velocity[2]:.2f} m/s",
                                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                        cv2.putText(color_img, f"Total raw positions: {raw_position_count}",
                                    (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                else:
                    # If no detection, just predict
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

                # Show the images
                cv2.imshow('Color Stream', cv2.resize(display_img, (960, 540)))
                cv2.imshow('Mask', cv2.resize(mask, (320, 180)))

            # ESC to exit
            if cv2.waitKey(1) & 0xFF == 27:
                break

        # Display final count
        print("\n--- Final Results ---")
        print(f"Total raw 3D positions captured: {raw_position_count}")
        print(f"Total filtered positions: {filtered_position_count}")

        cv2.destroyAllWindows()


if __name__ == "__main__":
    tracker = KinectBallTracker()
    tracker.run()