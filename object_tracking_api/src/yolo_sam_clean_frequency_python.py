import time
import math
import cv2
from nanosam.utils.predictor import Predictor
from override_nanosam_tracker import CustomTracker
import PIL
import numpy as np
import torch
import pyrealsense2 as rs
import requests

MODEL_DIRECTORY_PATH = 'object_tracking_api/models'

class SAMTracker:
    def __init__(self):
        # Initialize predictor and tracker
        self.predictor = Predictor(
            image_encoder_engine=f"{MODEL_DIRECTORY_PATH}/resnet18_image_encoder_inf_opt.engine",
            mask_decoder_engine=f"{MODEL_DIRECTORY_PATH}/mobile_sam_mask_decoder.engine"
        )
        self.tracker = CustomTracker(self.predictor)
        self.t0_keypoints = None
        self.last_point = None
        self.frame_counter = 0
        print("SAMTracker initialized. Waiting for camera...")
        self.init_realsense()
        frame, _ = self.run_camera_stream()
        self.t0_keypoints = self.request_new_keypoints(frame)
        print(f"Keypoints at t=0: {self.t0_keypoints}")
        frame_pil = self.cv2_to_pil(frame)
        self.tracker.init(frame_pil, box=self.t0_keypoints)

    def init_realsense(self):
        context = rs.context()
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        devices = context.query_devices()
        # Select your camera serial
        camera_serial_number = "241122073327"
        for device in devices:
            if device.get_info(rs.camera_info.serial_number) == camera_serial_number:
                self.config.enable_device(camera_serial_number)
                break
        # Enable color and depth streams
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        try:
            self.pipeline.start(self.config)
        except Exception as e:
            print(f"Failed to start pipeline: {e}")
            return
        profile = self.pipeline.get_active_profile()
        self.depth_stream = profile.get_stream(rs.stream.depth)
        self.depth_intrinsics = self.depth_stream.as_video_stream_profile().get_intrinsics()
        self.align = rs.align(rs.stream.color)

    def run_camera_stream(self):
        try:
            frames = self.pipeline.wait_for_frames()
            aligned = self.align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                return None, None
            color_image = np.asanyarray(color_frame.get_data())
            return color_image, depth_frame
        except Exception as e:
            print(f"Error reading from RealSense: {e}")
            return None, None

    def cv2_to_pil(self, image):
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return PIL.Image.fromarray(img_rgb)

    def request_new_keypoints(self, image_np):
        _, jpeg = cv2.imencode('.jpg', image_np)
        try:
            response = requests.post(
                "http://localhost:5005/detect",
                files={"image": ("frame.jpg", jpeg.tobytes(), "image/jpeg")},
                data={"prompt": "Warped, Vibrating or Spherical Football"},
                timeout=10
            )
            result = response.json()
            if result.get("success"):
                return result["corners"]
            else:
                print(f"OWL-ViT detection failed: {result.get('message')}")
        except Exception as e:
            print(f"Failed to contact OWL-ViT server: {e}")
        return None

    def extract_keypoints_topic(self, binary_mask):
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, []
        largest = max(contours, key=cv2.contourArea)
        pts = [tuple(pt[0]) for pt in largest]
        M = cv2.moments(binary_mask)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            centroid = (cx, cy)
        else:
            centroid = None
        return centroid, pts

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

    def overlay_mask_prob(self, image, mask_tensor, alpha=0.5):
        logits = mask_tensor.squeeze().detach().cpu()
        prob_mask = torch.sigmoid(logits)
        prob_mask = prob_mask.numpy()
        prob_mask = cv2.resize(prob_mask, (image.shape[1], image.shape[0]))
        heatmap = cv2.applyColorMap((prob_mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlayed = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        return overlayed
    
    def sam_tracker_callback(self):
        color_frame, depth_frame = self.run_camera_stream()
        if color_frame is None or depth_frame is None:
            return
        frame_pil = self.cv2_to_pil(color_frame)
        if self.tracker.token is not None:
            mask, iou_score, iou, point = self.tracker.update(frame_pil)
            if point is None:
                point = self.last_point
            else:
                self.last_point = point
            if point:
                x, y = point
                depth = depth_frame.get_distance(x, y)
                if depth > 0 and not math.isnan(depth):
                    X, Y, Z = rs.rs2_deproject_pixel_to_point(self.depth_intrinsics, [x, y], depth)
                    self.last_xyz = (X, Y, Z)
                else:
                    X, Y, Z = getattr(self, 'last_xyz', (None, None, None))
            if mask is None:
                corners = self.request_new_keypoints(color_frame)
                mask = self.tracker.init(frame_pil, box=corners)
            binary_mask = self.mask_tensor_to_binary_mask(mask, threshold=0.5)
            centroid, contour_pts = self.extract_keypoints_topic(binary_mask)
            if mask is not None and centroid:
                flat = [int(centroid[0]), int(centroid[1])] + [int(c) for pt in contour_pts for c in pt]
        self.frame_counter += 1


def main():
    tracker = SAMTracker()
    try:
        while True:
            start = time.time()
            tracker.sam_tracker_callback()
            duration = (time.time() - start) * 1000
            # print(f"Frame {tracker.frame_counter} took {duration:.2f} ms")
            sleep_time = max(0, 1.0/30.0 - (time.time() - start))
            time.sleep(sleep_time)
    except KeyboardInterrupt:
        print("Interrupted by user, exiting.")

if __name__ == '__main__':
    main()
