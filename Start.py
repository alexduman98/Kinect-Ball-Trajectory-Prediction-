import pykinect2
from pykinect2 import PyKinectV2
from pykinect2 import PyKinectRuntime
import cv2
import numpy as np
import ctypes

# Global variables to store click coordinates
clicked_point = None


# Mouse callback function
def mouse_callback(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)


def kinect_mapping_test():
    global clicked_point

    # Initialize Kinect
    print("Initializing Kinect...")
    kinect = PyKinectRuntime.PyKinectRuntime(PyKinectV2.FrameSourceTypes_Color |
                                             PyKinectV2.FrameSourceTypes_Depth)

    print("Kinect initialized. Starting video streams...")
    print("Click on a point in the color image to see its corresponding point in the depth image.")
    print("Press ESC to exit")

    # Create windows and set mouse callback
    cv2.namedWindow('Kinect Color Stream')
    cv2.setMouseCallback('Kinect Color Stream', mouse_callback)

    # Main loop
    while True:
        # Check if new frames are available
        if kinect.has_new_color_frame() and kinect.has_new_depth_frame():
            # Get color frame
            color_frame = kinect.get_last_color_frame()
            color_img = color_frame.reshape((kinect.color_frame_desc.Height,
                                             kinect.color_frame_desc.Width, 4))
            color_img = cv2.cvtColor(color_img, cv2.COLOR_RGBA2BGR)

            # Get depth frame
            depth_frame = kinect.get_last_depth_frame()
            depth_img = depth_frame.reshape((kinect.depth_frame_desc.Height,
                                             kinect.depth_frame_desc.Width))

            # Create a colormap for depth visualization
            depth_colormap = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX)
            depth_colormap = np.uint8(depth_colormap)
            depth_colormap = cv2.applyColorMap(depth_colormap, cv2.COLORMAP_JET)

            # Resize images for better visualization
            color_display = cv2.resize(color_img, (960, 540))
            depth_display = cv2.resize(depth_colormap, (512, 424))

            # If a point was clicked
            if clicked_point is not None:
                # Scale back to original resolution
                color_x = int(clicked_point[0] * kinect.color_frame_desc.Width / 960)
                color_y = int(clicked_point[1] * kinect.color_frame_desc.Height / 540)

                try:
                    # Draw circles at the clicked points in color image
                    cv2.circle(color_display, clicked_point, 10, (0, 255, 0), 2)

                    # Try direct mapping using new approach
                    # 1. Create a dummy array for color points
                    color_points_type = PyKinectV2._ColorSpacePoint * 1
                    color_points = color_points_type()
                    color_points[0].x = float(color_x)
                    color_points[0].y = float(color_y)

                    # 2. Create an output array for depth points
                    depth_points_type = PyKinectV2._DepthSpacePoint * 1
                    depth_points = depth_points_type()

                    # Manual coordinate mapping:
                    # Use a simpler approach that doesn't require the exact SDK function call
                    # Normalize the color coordinates to 0-1 range
                    norm_x = color_x / float(kinect.color_frame_desc.Width)
                    norm_y = color_y / float(kinect.color_frame_desc.Height)

                    # Map to depth space (approximate mapping)
                    depth_x = int(norm_x * kinect.depth_frame_desc.Width)
                    depth_y = int(norm_y * kinect.depth_frame_desc.Height)

                    # Add some search to find a valid depth point nearby
                    search_radius = 20
                    found = False

                    for dy in range(max(0, depth_y - search_radius),
                                    min(kinect.depth_frame_desc.Height, depth_y + search_radius)):
                        for dx in range(max(0, depth_x - search_radius),
                                        min(kinect.depth_frame_desc.Width, depth_x + search_radius)):
                            depth_value = depth_img[dy, dx]
                            if depth_value > 0:  # Valid depth
                                depth_x = dx
                                depth_y = dy
                                found = True
                                break
                        if found:
                            break

                    if found:
                        # Get depth value
                        depth_value = depth_img[depth_y, depth_x]

                        # Calculate position in depth display
                        depth_display_x = int(depth_x * 512 / kinect.depth_frame_desc.Width)
                        depth_display_y = int(depth_y * 424 / kinect.depth_frame_desc.Height)

                        # Draw circle on depth image
                        cv2.circle(depth_display, (depth_display_x, depth_display_y), 10, (0, 255, 0), 2)

                        # Show depth value
                        depth_text = f"Depth: {depth_value} mm"
                        cv2.putText(color_display, depth_text, (clicked_point[0] + 15, clicked_point[1]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        cv2.putText(depth_display, depth_text, (depth_display_x + 15, depth_display_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                        # Create a depth point for 3D mapping
                        depth_point = PyKinectV2._DepthSpacePoint()
                        depth_point.x = float(depth_x)
                        depth_point.y = float(depth_y)

                        # Now get 3D position using the depth point
                        try:
                            camera_point = kinect._mapper.MapDepthPointToCameraSpace(depth_point, depth_value)
                            if camera_point is not None:
                                # Show 3D position (in meters)
                                pos_text = f"3D Position: X={camera_point.x:.2f}, Y={camera_point.y:.2f}, Z={camera_point.z:.2f} m"
                                cv2.putText(color_display, pos_text, (clicked_point[0], clicked_point[1] - 20),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        except Exception as e:
                            print(f"Error mapping to camera space: {e}")
                    else:
                        cv2.putText(color_display, "No valid depth found nearby",
                                    (clicked_point[0], clicked_point[1] - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                except Exception as e:
                    print(f"Mapping error: {e}")
                    cv2.putText(color_display, f"Mapping error: {str(e)}", (clicked_point[0], clicked_point[1] - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # Display frames
            cv2.imshow('Kinect Color Stream', color_display)
            cv2.imshow('Kinect Depth Stream', depth_display)

        # Break on ESC key
        if cv2.waitKey(1) & 0xFF == 27:
            break

    # Close all windows
    cv2.destroyAllWindows()
    print("Test completed.")


if __name__ == "__main__":
    kinect_mapping_test()