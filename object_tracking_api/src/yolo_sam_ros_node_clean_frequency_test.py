import time
import math
import rclpy
from rclpy.node import Node
import cv2
from nanosam.utils.predictor import Predictor
from override_nanosam_tracker import CustomTracker #Custom NanoSAM class that exposes iou_score
import PIL
import numpy as np
import torch
import pyrealsense2 as rs
import requests
from std_msgs.msg import Int32MultiArray
import nvtx

MODEL_DIRECTORY_PATH = 'object_tracking_api/models'

class SAMTrackerROSNode(Node):
    def __init__(self):
        super().__init__('yolo_sam_ros_node')
        # --- inference engines
        self.predictor = Predictor(
            image_encoder_engine=f"{MODEL_DIRECTORY_PATH}/resnet18_image_encoder_512.engine",
            mask_decoder_engine=f"{MODEL_DIRECTORY_PATH}/mobile_sam_mask_decoder_32.engine")
        self.tracker = CustomTracker(self.predictor)
        # --- RealSense camera
        self.init_realsense()

        # --- first frame & key‑points
        frame,_ = self.run_camera_stream()
        kpts     = self.request_new_keypoints(frame)
        self.tracker.init(self.cv2_to_pil(frame), box=kpts)
        self.get_logger().info(f"Keypoints@t0: {kpts}")

        # --- ROS pub & timer
        self.msg = Int32MultiArray()
        self.mask_keypoints_pub = self.create_publisher(Int32MultiArray, '/sam_mask_keypoints', 10)
        self.frame_counter = 0
        self.timer = self.create_timer(1.0/30.0, self.sam_tracker_callback)

        self.last_point = None
        self.laxt_xyz = None

    def init_realsense(self):
        context = rs.context()
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        devices = context.query_devices()
        for i, device in enumerate(devices):
            print(f"Device {i}: {device.get_info(rs.camera_info.name)} - Serial Number: {device.get_info(rs.camera_info.serial_number)}")
        camera_serial_number = "241122073327"
        print(f"Using camera with serial number: {camera_serial_number}")
        for device in devices:
            if device.get_info(rs.camera_info.serial_number) == camera_serial_number:
                self.config.enable_device(camera_serial_number)
                break
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

        try:
            self.pipeline.start(self.config)
        except Exception as e:
            print(f"Failed to start pipeline: {e}")
            return
        # self.pipeline.start(self.config)
        profile = self.pipeline.get_active_profile()
        self.depth_stream = profile.get_stream(rs.stream.depth)
        self.depth_intrinsics = self.depth_stream.as_video_stream_profile().get_intrinsics()

        self.align = rs.align(rs.stream.color)

    def run_camera_stream(self):
        try:
            frames = self.pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            if not color_frame or not depth_frame:
                return None, None
            color_image = np.asanyarray(color_frame.get_data())
            return color_image, depth_frame
        except Exception as e:
            print(f"Error reading from RealSense: {e}")
            return None, None

    def cv2_to_pil(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return PIL.Image.fromarray(image)

    # def overlay_mask_prob(self, image, mask_tensor, alpha=0.5):
    #     logits = mask_tensor.squeeze().detach().cpu()
    #     prob_mask = torch.sigmoid(logits)
    #     prob_mask = prob_mask.numpy()
    #     prob_mask = cv2.resize(prob_mask, (image.shape[1], image.shape[0]))
    #     heatmap = cv2.applyColorMap((prob_mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    #     overlayed = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    #     return overlayed

    def overlay_mask_on_image(self, image, mask_tensor, alpha=0.5):
        if isinstance(mask_tensor, torch.Tensor):
            mask = mask_tensor.squeeze().detach().cpu().numpy()
        else:
            mask = np.squeeze(mask_tensor)
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        mask = (mask > 0.5).astype(np.uint8) * 255
        mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
        color_mask = np.zeros_like(image)
        color_mask[:, :, 2] = mask_resized
        overlayed = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
        return overlayed
    
    def request_new_keypoints(self, image_np):
        # image_np: RGB image from RealSense stream
        _, jpeg = cv2.imencode('.jpg', image_np)
        try:
            if image_np is None:
                self.get_logger().warn("Image is None before sending to OWL-ViT")
                return None

            if not isinstance(image_np, np.ndarray):
                self.get_logger().warn(f"Image is not ndarray: {type(image_np)}")
                return None
            if image_np.shape != (480, 640, 3):
                self.get_logger().warn(f"Unexpected image shape: {image_np.shape}")
            response = requests.post(
                "http://localhost:5005/detect",
                files={"image": ("frame.jpg", jpeg.tobytes(), "image/jpeg")},
                data={"prompt": "Warped, Vibrating or Stationary Football"},
                timeout=10)
            result = response.json()
            if result.get("success"):
                return result["corners"]
            else:
                self.get_logger().warn(f"OWL-ViT detection failed: {result.get('message')}")
        except Exception as e:
            self.get_logger().error(f"Failed to contact OWL-ViT server: {e}")
        return None
    
    
    def extract_keypoints_topic(self, binary_mask):
        # Find contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []

        # Use the largest contour (in case of noise)
        largest_contour = max(contours, key=cv2.contourArea)
        contour_points = [tuple(pt[0]) for pt in largest_contour]  # [(x1, y1), (x2, y2), ...]

        # Compute centroid
        M = cv2.moments(binary_mask)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            centroid = (cx, cy)
        else:
            centroid = None

        return centroid, contour_points

    
    def mask_tensor_to_binary_mask(self, mask_tensor: torch.Tensor, threshold: float = 0.6) -> np.ndarray:
        if mask_tensor.dim() == 4:
            mask_tensor = mask_tensor.squeeze(0).squeeze(0)  # (1, 1, H, W) → (H, W)
        elif mask_tensor.dim() == 3:
            mask_tensor = mask_tensor.squeeze(0)  # (1, H, W) → (H, W)

        # Convert logits to probabilities
        prob_mask = torch.sigmoid(mask_tensor)

        # Apply threshold to get binary mask
        binary_mask = (prob_mask > threshold).cpu().numpy().astype(np.uint8)

        return binary_mask

    # ----------------------------- main callback -----------------------------
    @nvtx.annotate("SAM Tracker Callback", color="green")
    def sam_tracker_callback(self):
        color_frame, depth_frame = self.run_camera_stream()
        frame_pil = self.cv2_to_pil(color_frame)

        with nvtx.annotate("Tracker Update", color="red"):
            mask, iou_score, iou, point = self.tracker.update(frame_pil)

            with nvtx.annotate("3D Point Computation", color="orange"):
                if point is None:
                    point = self.last_point
                else:
                    self.last_point = point
                point_x, point_y = point
                depth_value = depth_frame.get_distance(point_x, point_y)
                if depth_value > 0 and not math.isnan(depth_value):
                    X, Y, Z = rs.rs2_deproject_pixel_to_point(self.depth_intrinsics, [point_x, point_y], depth_value)
                    self.last_xyz = (X, Y, Z)
                else:
                    X, Y, Z = self.last_xyz

            if mask is None:
                with nvtx.annotate("Reinitialize on Failure", color="yellow"):
                    corners = self.request_new_keypoints(color_frame)
                    mask = self.tracker.init(frame_pil, box=corners)

            with nvtx.annotate("Binary Mask Conversion", color="teal"):
                binary_mask = self.mask_tensor_to_binary_mask(mask, threshold=0.5)

            with nvtx.annotate("Extract Keypoints", color="brown"):
                centroid, contour_points = self.extract_keypoints_topic(binary_mask)

            with nvtx.annotate("Publish ROS2 Message", color="pink"):
                if mask is not None and centroid:
                    flat_coords = [int(centroid[0]), int(centroid[1])] + [int(coord) for pt in contour_points for coord in pt]
                    self.msg.data = flat_coords
                    self.mask_keypoints_pub.publish(self.msg)
        # end_time = time.time()
        # duration_ms = (end_time - start_time) * 1000
        # # self.msg.data = [0, 0]
        # # self.mask_keypoints_pub.publish(self.msg)
        # self.get_logger().info(f"Frame {self.frame_counter} took {duration_ms:.2f} ms")
        # self.frame_counter += 1
        result = self.overlay_mask_on_image(color_frame, mask, alpha=0.75) if mask is not None else color_frame
        cv2.imshow("Mask Overlay", result)
        key = cv2.waitKey(1)
        if key == ord('q'):
            self.pipeline.stop()
            cv2.destroyAllWindows()

def main(args=None):
    rclpy.init(args=args)
    node = SAMTrackerROSNode()
    try:
        rclpy.spin(node=node)
    except KeyboardInterrupt:
        print("Keyboard interrupt caught")
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
if __name__ == '__main__':
    main()