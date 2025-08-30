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

MODEL_DIRECTORY_PATH = 'object_tracking_api/models'

class SAMTrackerROSNode(Node):
    def __init__(self):
        super().__init__('yolo_sam_ros_node')

        # # This is for object tracking when a video stream is fed
        # # self.cap = cv2.VideoCapture(0)  # Change index if needed
        # self.cap = cv2.VideoCapture(4)
        # # fps = self.cap.get(cv2.CAP_PROP_FPS)  # Get frame rate
        # # skip_frames = int(fps * 3)
        # # self.cap.set(cv2.CAP_PROP_POS_FRAMES, skip_frames)
        # if not self.cap.isOpened():
        #     # self.get_logger().error("Failed to open camera.")
        #     return

        # self.predictor = Predictor(image_encoder_engine=f"{MODEL_DIRECTORY_PATH}/resnet18_image_encoder_inf_opt.engine", 
        #                            mask_decoder_engine=f"{MODEL_DIRECTORY_PATH}/mobile_sam_mask_decoder.engine")
        self.predictor = Predictor(
            image_encoder_engine=f"{MODEL_DIRECTORY_PATH}/resnet18_image_encoder_512.engine",
            mask_decoder_engine=f"{MODEL_DIRECTORY_PATH}/mobile_sam_mask_decoder_32.engine")
        
        self.tracker = CustomTracker(self.predictor)
        self.t0_keypoints = None
        self.timer = self.create_timer(1.0 / 30.0, self.sam_tracker_callback) 
        self.frame_counter = 0
        #Directory used when saving mask overlayed frames during video stream
        # self.output_dir = "/home/hector/shravan/ros2_soccer_ws/src/object_tracking_api/object_tracking_api/src/output_frames"
        self.iter_points_dict = {}
        self.iter = 0
        self.last_point = None
        self.points = []
        self.last_xyz = (0, 0, 0)
        self.iter_time_for_owl = {}
        self.iter_time_for_entire_callback = {}
        self.iter_iou_scores = {}
        self.get_logger().info("SAMTrackerNode initialized. Waiting for camera...")
        self.init_realsense()
        frame, _ = self.run_camera_stream()
        self.t0_keypoints = self.request_new_keypoints(frame)
        self.get_logger().info(f"Keypoints at t=0: {self.t0_keypoints}")
        self.sam_tracker_init(frame, self.t0_keypoints)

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
            if not color_frame:
                return None
            if not depth_frame:
                return None
            color_image = np.asanyarray(color_frame.get_data())
            return color_image, depth_frame
        except Exception as e:
            print(f"Error reading from RealSense: {e}")
            return None
    
    # def run_video_stream(self):
    #     ret, frame = self.cap.read()
    #     if not ret:
    #         print(f"Stopped reading at frame {self.frame_counter}")
    #         return None
    #     return frame

    #Used when we were using YOLO for bounding box of object 
    # def read_keypoints_from_txt(self, file_name):
    #     keypoints = []
    #     with open(file_name, 'r') as f:
    #         lines = f.readlines()
    #         for line in lines:
    #             keypoints.append(ast.literal_eval(line))
    #     # centroid_coordinates = self.compute_centroid(keypoints[0])
    #     return keypoints


    # def init_prompt(self, frame):
    #     """
    #     Run YOLO on the given frame, extract bounding boxes,
    #     and return 4 keypoints per box: (top-left, top-right, bottom-right, bottom-left)
    #     """
    #     results = self.model(frame, verbose=False)[0]

    #     keypoints = []

    #     for box in results.boxes.xyxy.cpu().numpy():
    #         x1, y1, x2, y2 = box.astype(int)
    #         corners = [
    #             [x1, y1],  # top-left
    #             [x2, y1],  # top-right
    #             [x2, y2],  # bottom-right
    #             [x1, y2],  # bottom-left
    #         ]
    #         keypoints.append(corners)
    #         cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    #     cv2.imshow("YOLO Init Detection", frame)
    #     cv2.waitKey(1)
    #     return keypoints
    
    def cv2_to_pil(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return PIL.Image.fromarray(image)

    def compute_centroid(self, corners):
        xs = [pt[0] for pt in corners]
        ys = [pt[1] for pt in corners]
        cx = int(sum(xs) / 4)
        cy = int(sum(ys) / 4)
        return (cx, cy)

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

    def overlay_mask_prob(self, image, mask_tensor, alpha=0.5):
        logits = mask_tensor.squeeze().detach().cpu()
        prob_mask = torch.sigmoid(logits)
        prob_mask = prob_mask.numpy()
        prob_mask = cv2.resize(prob_mask, (image.shape[1], image.shape[0]))
        heatmap = cv2.applyColorMap((prob_mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlayed = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        return overlayed
    

    def sam_tracker_init(self, frame, keypoints):
        # frame, _ = self.run_camera_stream()
        frame_pil = self.cv2_to_pil(frame)

        # centroid_x, centroid_y = centroid_coord
        # #For RS recorded video
        # centroid_y = centroid_y * (1024/640)
        # centroid_x = centroid_x * (1024/480)

        # #For iPhone recorded video
        # centroid_y = centroid_y * (1024/1080)
        # centroid_x = centroid_x * (1024/1920)
        mask = self.tracker.init(frame_pil, box=keypoints)
        result = self.overlay_mask_on_image(frame, mask, alpha=0.5)
        cv2.imshow("Mask Overlay", result)
        key = cv2.waitKey(1)
        if key == ord('q'):
            cv2.destroyAllWindows()

    def request_new_keypoints(self, image_np):
        # image_np: RGB image from RealSense stream
        _, jpeg = cv2.imencode('.jpg', image_np)
        try:
            response = requests.post(
                "http://localhost:5005/detect",
                files={"image": ("frame.jpg", jpeg.tobytes(), "image/jpeg")},
                data={"prompt": "Warped, Vibrating or Spherical Football"},
                timeout=10)
            result = response.json()
            if result.get("success"):
                return result["corners"]
            else:
                self.get_logger().warn(f"OWL-ViT detection failed: {result.get('message')}")
        except Exception as e:
            self.get_logger().error(f"Failed to contact OWL-ViT server: {e}")
        return None
    
    def sam_tracker_callback(self):
        time_before_callback = time.time()
        color_frame, depth_frame = self.run_camera_stream()
        # self.frame_counter += 1

        # if color_frame is None:
        #     return

        frame_pil = self.cv2_to_pil(color_frame)
        if self.tracker.token is not None:
            mask, iou_score, iou, point = self.tracker.update(frame_pil)
            with open("mask.txt", "w") as f:
                f.write(str(mask))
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
                time_before = time.time()
                #scaling down resolution of image to see if inference time improves, does improve by about 0.5 seconds for each half reduction
                # scale  = 0.5                          
                # color_frame_small = cv2.resize(
                #                                 color_frame,
                #                                 None,                             
                #                                 fx=scale,
                #                                 fy=scale,
                #                                 interpolation=cv2.INTER_AREA
                #                             )
                # print(color_frame_small, type(color_frame_small), type(color_frame))
                corners = self.request_new_keypoints(color_frame)
                time_after = time.time()
                self.sam_tracker_init(color_frame, corners)
                self.iter_time_for_owl[self.iter] = time_after - time_before
            # self.iter_points_dict[self.iter] = (X, Y, Z)
            time_after_callback = time.time()
            self.iter_time_for_entire_callback[self.iter] = time_after_callback - time_before_callback
            self.iter_iou_scores[self.iter] = (iou_score, iou)
            self.iter += 1
            result = self.overlay_mask_prob(color_frame, mask, alpha=0.75) if mask is not None else color_frame
            # # Optional saving (comment for speed)
            # filename = os.path.join(self.output_dir, f"frame_{self.frame_counter:04d}.png")
            # cv2.imwrite(filename, result)
            cv2.imshow("Mask Overlay", result)
            key = cv2.waitKey(1)
            if key == ord('q'):
                self.pipeline.stop()
                cv2.destroyAllWindows()
                print("Points", self.iter_points_dict)
                print("OWL Time", self.iter_time_for_owl)
                print("Total Time", self.iter_time_for_entire_callback)


def main(args=None):
    rclpy.init(args=args)
    node = SAMTrackerROSNode()
    # try:
    #     while True:
    #         node.frame_callback()
    # except:
    #     pass
    # finally:
    #     print(node.iter_points_dict)
    try:
        rclpy.spin(node=node)
    except KeyboardInterrupt:
        print("Keyboard interrupt caught")
    finally:
        print("OWL Time", node.iter_time_for_owl)
        print("Total Time", node.iter_time_for_entire_callback)
        print("IoU Scores", node.iter_iou_scores)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
if __name__ == '__main__':
    main()







