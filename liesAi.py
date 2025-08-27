import pykinect2
from pykinect2 import PyKinectV2
from pykinect2 import PyKinectRuntime
import cv2
import numpy as np
from collections import deque
import time
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.metrics import MeanAbsoluteError
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import threading  # For asynchronous prediction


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
        self.state[0:3] = position
        self.state[3:6] = [0, 0, 0]  # Initial velocity
        self.initialized = True
        self.last_time = time.time()

    def predict(self):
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
        g = 9.81  # gravitational acceleration in m/s^2
        self.state[5] -= g * dt  # Apply gravity to z-velocity

        # Predict next state
        self.state = F @ self.state

        # Update covariance
        self.P = F @ self.P @ F.T + self.Q * dt  # Scale Q by dt

        return self.state[0:3]  # Return predicted position

    def update(self, position):
        # Initialize if needed
        if not self.initialized:
            self.init(position)
            return self.state[0:3]

        # Before updating, predict the current state
        current_time = time.time()
        dt = max(current_time - self.last_time, self.min_dt)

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
        if not self.initialized:
            return (0, 0, 0)

        return tuple(self.state[3:6])


class BallTracker:
    def __init__(self, buffer_size=30):
        # Updated HSV colour range for the ball
        self.lower_range = np.array([14, 31, 177])
        self.upper_range = np.array([29, 222, 255])

        # Buffer to store past positions
        self.pts = deque(maxlen=buffer_size)

        # Kalman filter for tracking
        self.kf = KalmanFilter()

    def detect_ball(self, color_frame):
        # Blur the frame to reduce noise
        blurred = cv2.GaussianBlur(color_frame, (11, 11), 0)

        # Convert to HSV colour space
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Create a mask for the specified colour range
        mask = cv2.inRange(hsv, self.lower_range, self.upper_range)

        # Apply morphological operations to remove noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours in the mask
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Initialise variables
        center = None
        x, y = 0, 0
        radius = 0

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


class BallPredictor:
    def __init__(self):
        # Initialise Kinect
        self.kinect = PyKinectRuntime.PyKinectRuntime(PyKinectV2.FrameSourceTypes_Color |
                                                      PyKinectV2.FrameSourceTypes_Depth)

        # Initialise ball tracker
        self.ball_tracker = BallTracker()

        # Set correct paths to model and data files
        model_path = 'trajectory_prediction_model/final_model_v2_better.h5'
        data_path = 'trajectory_prediction_model/trajectory_data_processed_v2.pkl'

        # Load the trained model
        try:
            self.model = load_model(model_path, compile=False)
            self.model.compile(
                optimizer='adam',
                loss=MeanSquaredError(),
                metrics=[MeanAbsoluteError()]
            )
        except Exception as e:
            print(f"Error loading model from {model_path}: {e}")
            self.model = None

        # Load normalisation parameters
        try:
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
                self.norm_params = data['norm_params']
                self.input_length = data['input_length']  # Should be 10
                self.pred_length = data['pred_length']  # Should be 7
        except Exception as e:
            print(f"Error loading processing parameters from {data_path}: {e}")
            self.norm_params = None
            self.input_length = 10
            self.pred_length = 7

        # Create results directory
        self.results_dir = "prediction_results"
        os.makedirs(self.results_dir, exist_ok=True)

        # Initialise session counter
        self.session_id = self._get_next_session_id()

        # Buffers for collecting data
        self.position_buffer = []
        self.velocity_buffer = []
        self.position_history = []  # Full history for plotting
        self.raw_position_history = []  # Store raw positions for comparison with KF

        # Timer for prediction
        self.prediction_start_time = None
        self.prediction_end_time = None
        self.prediction_duration = None

        # Prediction results and asynchronous thread management
        self.prediction = None
        self.final_prediction = None  # Store the prediction for plotting
        self.has_made_prediction = False
        self.prediction_thread = None

    def _get_next_session_id(self):
        """Get the next available session ID"""
        existing_sessions = [f for f in os.listdir(self.results_dir)
                             if f.startswith("session_") and f.endswith(".png")]
        if not existing_sessions:
            return 1
        nums = [int(f.split("_")[1].split(".")[0]) for f in existing_sessions]
        return max(nums) + 1 if nums else 1

    def map_color_to_depth_space(self, color_x, color_y, depth_img):
        norm_x = color_x / float(self.kinect.color_frame_desc.Width)
        norm_y = color_y / float(self.kinect.color_frame_desc.Height)

        depth_x = int(norm_x * self.kinect.depth_frame_desc.Width)
        depth_y = int(norm_y * self.kinect.depth_frame_desc.Height)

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

        mapped_point = self.map_color_to_depth_space(color_pos[0], color_pos[1], depth_img)
        if mapped_point is None:
            return None

        depth_x, depth_y, depth_value = mapped_point
        depth_point = PyKinectV2._DepthSpacePoint()
        depth_point.x = float(depth_x)
        depth_point.y = float(depth_y)

        try:
            camera_point = self.kinect._mapper.MapDepthPointToCameraSpace(depth_point, depth_value)
            if camera_point is not None:
                return (camera_point.x, camera_point.y, camera_point.z)
        except Exception as e:
            print(f"Error mapping to camera space: {e}")

        return None

    def normalize_data(self, positions, velocities):
        if self.norm_params is None:
            return positions, velocities

        positions_norm = np.array(positions)
        velocities_norm = np.array(velocities)

        positions_norm = (positions_norm - self.norm_params['pos_min']) / self.norm_params['pos_range']
        velocities_norm = (velocities_norm - self.norm_params['vel_min']) / self.norm_params['vel_range']

        return positions_norm, velocities_norm

    def denormalize_positions(self, normalized_positions):
        if self.norm_params is None:
            return normalized_positions

        return normalized_positions * self.norm_params['pos_range'] + self.norm_params['pos_min']

    def make_prediction(self):
        """Use the RNN model to predict the future trajectory"""
        if self.model is None or len(self.position_buffer) < self.input_length:
            return None

        # Start timer for prediction
        self.prediction_start_time = time.time()

        positions = self.position_buffer[-self.input_length:]
        velocities = self.velocity_buffer[-self.input_length:]

        norm_positions, norm_velocities = self.normalize_data(positions, velocities)
        features = np.hstack((norm_positions, norm_velocities))
        model_input = np.expand_dims(features, axis=0)

        try:
            prediction = self.model.predict(model_input, verbose=0)[0]
            prediction = prediction.reshape(self.pred_length, 3)
            prediction = self.denormalize_positions(prediction)
            self.final_prediction = prediction.copy()

            # End timer for prediction
            self.prediction_end_time = time.time()
            self.prediction_duration = self.prediction_end_time - self.prediction_start_time
            print(f"Prediction generated with shape {prediction.shape}")
            print(f"Prediction time: {self.prediction_duration:.4f} seconds")

            return prediction
        except Exception as e:
            # End timer even if there's an error
            self.prediction_end_time = time.time()
            self.prediction_duration = self.prediction_end_time - self.prediction_start_time
            print(f"Error making prediction: {e}")
            print(f"Failed prediction attempt took {self.prediction_duration:.4f} seconds")
            return None

    def run_prediction_thread(self):
        """Run prediction in a separate thread."""
        prediction = self.make_prediction()
        if prediction is not None:
            self.has_made_prediction = True
            self.final_prediction = np.array(prediction.copy())
            print(f"Prediction thread completed after {len(self.position_buffer)} points")

    def generate_plot(self):
        """Generate a plot comparing actual trajectory with prediction"""
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')

        if len(self.position_history) > 0:
            positions = np.array(self.position_history)
            if len(positions) >= self.input_length:
                input_positions = positions[:self.input_length]
                ax.plot(input_positions[:, 0], input_positions[:, 1], input_positions[:, 2],
                        'g-o', linewidth=2, markersize=6, label='Input for Prediction')

                actual_positions = positions[self.input_length:]
                if len(actual_positions) > 0:
                    ax.plot(actual_positions[:, 0], actual_positions[:, 1], actual_positions[:, 2],
                            'b-o', linewidth=2, markersize=6, label='Actual Trajectory')
            else:
                ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                        'g-o', linewidth=2, markersize=6, label='Input for Prediction')

        if self.final_prediction is not None:
            try:
                pred_x = self.final_prediction[:, 0]
                pred_y = self.final_prediction[:, 1]
                pred_z = self.final_prediction[:, 2]

                ax.plot(pred_x, pred_y, pred_z,
                        color='red', linestyle='--', marker='o', linewidth=3, markersize=8,
                        label='Predicted Trajectory')

                ax.text(pred_x[0], pred_y[0], pred_z[0],
                        "Prediction Start", color='red', fontsize=10)
            except Exception as e:
                print(f"Error plotting prediction: {e}")
                print(
                    f"Prediction shape: {self.final_prediction.shape if hasattr(self.final_prediction, 'shape') else 'no shape'}")

        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_zlabel('Z (meters)')
        ax.set_title(f'Ball Trajectory Prediction - Session {self.session_id}')
        ax.legend(loc='upper right')
        ax.grid(True)

        if len(self.position_history) > 0:
            positions = np.array(self.position_history)
            x_vals = positions[:, 0]
            y_vals = positions[:, 1]
            z_vals = positions[:, 2]

            if self.final_prediction is not None:
                x_vals = np.append(x_vals, self.final_prediction[:, 0])
                y_vals = np.append(y_vals, self.final_prediction[:, 1])
                z_vals = np.append(z_vals, self.final_prediction[:, 2])

            x_min, x_max = np.min(x_vals), np.max(x_vals)
            y_min, y_max = np.min(y_vals), np.max(y_vals)
            z_min, z_max = np.min(z_vals), np.max(z_vals)

            margin = 0.2
            ax.set_xlim(x_min - margin, x_max + margin)
            ax.set_ylim(y_min - margin, y_max + margin)
            ax.set_zlim(z_min - margin, z_max + margin)

        ax.view_init(elev=30, azim=45)
        plt.tight_layout()
        filename = os.path.join(self.results_dir, f"session_{self.session_id}.png")
        plt.savefig(filename, dpi=300)
        print(f"Plot saved to {filename}")

        ax.view_init(elev=0, azim=0)
        plt.savefig(os.path.join(self.results_dir, f"session_{self.session_id}_side.png"), dpi=300)

        # Generate Kalman filter comparison plot
        self.generate_kalman_comparison_plot()

        return filename

    def generate_kalman_comparison_plot(self):
        """Generate a plot comparing raw positions with Kalman filtered positions"""
        if len(self.raw_position_history) == 0 or len(self.position_history) == 0:
            print("Not enough data to generate Kalman filter comparison plot")
            return

        # Make sure we have matching data points
        min_len = min(len(self.raw_position_history), len(self.position_history))
        raw_positions = np.array(self.raw_position_history[:min_len])
        filtered_positions = np.array(self.position_history[:min_len])

        # Create figure with 3 subplots (x, y, z)
        fig, axs = plt.subplots(3, 1, figsize=(12, 15), sharex=True)

        # Time axis (assuming constant time steps)
        time_axis = np.arange(min_len)

        # Plot X coordinate
        axs[0].plot(time_axis, raw_positions[:, 0], 'r-', label='Raw X Position')
        axs[0].plot(time_axis, filtered_positions[:, 0], 'b-', label='Kalman Filtered X Position')
        axs[0].set_ylabel('X Position (meters)')
        axs[0].set_title('X Coordinate: Raw vs Kalman Filtered')
        axs[0].grid(True)
        axs[0].legend()

        # Plot Y coordinate
        axs[1].plot(time_axis, raw_positions[:, 1], 'r-', label='Raw Y Position')
        axs[1].plot(time_axis, filtered_positions[:, 1], 'b-', label='Kalman Filtered Y Position')
        axs[1].set_ylabel('Y Position (meters)')
        axs[1].set_title('Y Coordinate: Raw vs Kalman Filtered')
        axs[1].grid(True)
        axs[1].legend()

        # Plot Z coordinate
        axs[2].plot(time_axis, raw_positions[:, 2], 'r-', label='Raw Z Position')
        axs[2].plot(time_axis, filtered_positions[:, 2], 'b-', label='Kalman Filtered Z Position')
        axs[2].set_ylabel('Z Position (meters)')
        axs[2].set_xlabel('Frame Number')
        axs[2].set_title('Z Coordinate: Raw vs Kalman Filtered')
        axs[2].grid(True)
        axs[2].legend()

        plt.tight_layout()
        filename = os.path.join(self.results_dir, f"session_{self.session_id}_kalman_comparison.png")
        plt.savefig(filename, dpi=300)
        print(f"Kalman filter comparison plot saved to {filename}")

        # Also generate a 3D plot comparing raw vs filtered positions
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')

        ax.plot(raw_positions[:, 0], raw_positions[:, 1], raw_positions[:, 2],
                'r-o', linewidth=1, markersize=4, label='Raw Positions')
        ax.plot(filtered_positions[:, 0], filtered_positions[:, 1], filtered_positions[:, 2],
                'b-o', linewidth=1, markersize=4, label='Kalman Filtered Positions')

        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_zlabel('Z (meters)')
        ax.set_title(f'3D Comparison of Raw vs Kalman Filtered Positions - Session {self.session_id}')
        ax.legend(loc='upper right')
        ax.grid(True)

        plt.tight_layout()
        filename = os.path.join(self.results_dir, f"session_{self.session_id}_3d_kalman_comparison.png")
        plt.savefig(filename, dpi=300)
        print(f"3D Kalman filter comparison plot saved to {filename}")

    def run(self):
        """Main loop for tracking and prediction"""
        cv2.namedWindow('Ball Tracking')
        print("Starting ball tracking...")
        print("Press ESC to exit and generate visualisation")

        while True:
            if self.kinect.has_new_color_frame() and self.kinect.has_new_depth_frame():
                color_frame = self.kinect.get_last_color_frame()
                color_img = color_frame.reshape((self.kinect.color_frame_desc.Height,
                                                 self.kinect.color_frame_desc.Width, 4))
                color_img = cv2.cvtColor(color_img, cv2.COLOR_BGRA2BGR)

                depth_frame = self.kinect.get_last_depth_frame()
                depth_img = depth_frame.reshape((self.kinect.depth_frame_desc.Height,
                                                 self.kinect.depth_frame_desc.Width))

                (x, y), radius, center, mask = self.ball_tracker.detect_ball(color_img)

                if center is not None and radius > 5:
                    pos_3d = self.get_3d_position(center, depth_img)
                    if pos_3d is not None:
                        # Store raw position for comparison
                        self.raw_position_history.append(pos_3d)

                        # Apply Kalman filter
                        filtered_pos = self.ball_tracker.kf.update(pos_3d)
                        velocity = self.ball_tracker.kf.get_velocity()

                        self.position_buffer.append(filtered_pos)
                        self.velocity_buffer.append(velocity)
                        self.position_history.append(filtered_pos)

                        cv2.circle(color_img, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                        cv2.circle(color_img, center, 5, (0, 0, 255), -1)

                        cv2.putText(color_img, f"Positions: {len(self.position_buffer)}/{self.input_length} needed",
                                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                        # Start asynchronous prediction when enough data is available
                        if len(self.position_buffer) >= self.input_length and not self.has_made_prediction:
                            if self.prediction_thread is None or not self.prediction_thread.is_alive():
                                self.prediction_thread = threading.Thread(target=self.run_prediction_thread)
                                self.prediction_thread.start()
                            cv2.putText(color_img, "PREDICTION IN PROGRESS!",
                                        (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                display_img = self.ball_tracker.draw_tracking(color_img.copy())

                if self.has_made_prediction:
                    status = "PREDICTION COMPLETE - Press ESC to view results"
                    cv2.putText(display_img, status, (20, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                    # Display prediction time if available
                    if self.prediction_duration is not None:
                        time_info = f"Prediction Time: {self.prediction_duration:.4f} seconds"
                        cv2.putText(display_img, time_info, (20, 130),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                else:
                    if len(self.position_buffer) < self.input_length:
                        status = f"COLLECTING DATA ({len(self.position_buffer)}/{self.input_length})"
                    else:
                        status = "READY FOR PREDICTION"
                    cv2.putText(display_img, status, (20, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.imshow('Ball Tracking', cv2.resize(display_img, (960, 540)))
                cv2.imshow('Ball Mask', cv2.resize(mask, (320, 180)))

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC to exit
                break

        plot_path = self.generate_plot()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    predictor = BallPredictor()
    predictor.run()