import torch
import numpy as np
from nanosam.utils.tracker import Tracker, down_to_64, upscale_mask, mask_to_centroid
import nvtx

class CustomTracker(Tracker):
    def bbox2points(self, box):
        """
        Accepts box as a (1, 4) or (4,) shape array/list -> [x1, y1, x2, y2]
        Returns center point + label.
        """
        if isinstance(box, np.ndarray):
            box = box.flatten()
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return np.array([[center_x, center_y]]), np.array([1])

    def predict_mask(self, points=None, point_labels=None, box=None, mask_input=None):
        if box is not None:
            points, point_labels = self.bbox2points(box)

        mask_high, iou_pred, mask_raw = self.predictor.predict(points, point_labels, mask_input=mask_input)
        idx = int(iou_pred.argmax())
        iou_pred = iou_pred.cpu().squeeze().numpy()
        best_iou = float(iou_pred[idx])
        mask_raw = mask_raw[:, idx:idx+1, :, :]
        mask_high = mask_high[:, idx:idx+1, :, :]

        return mask_high, mask_raw, down_to_64(mask_raw), best_iou

    # @torch.no_grad()
    # def init(self, image, point=None, box=None):
    #     self.set_image(image)

    #     if point is not None:
    #         mask_high, mask_raw, mask_low, iou_score = self.predict_mask(np.array([point]), np.array([1]))
    #         if iou_score < 0.5:
    #             print(f"[WARN] Low IOU {iou_score:.3f}, skipping initialization.")
    #             return None

    #     self.token = self.fit_token(self.predictor.features, mask_low)
    #     self.init_token = self.token

    #     return mask_high
    
    
    @torch.no_grad()
    @nvtx.annotate("Tracker Init", color="green")
    def init(self, image, point=None, box=None):
        with nvtx.annotate("Set Image", color="purple"):
            self.set_image(image)

        if point is not None:
            with nvtx.annotate("Predict Mask from Point", color="blue"):
                mask_high, mask_raw, mask_low, iou_score = self.predict_mask(
                    np.array([point]), np.array([1])
                )
            if iou_score < 0.5:
                print(f"[WARN] Low IOU {iou_score:.3f}, skipping initialization.")
                return None

        elif box is not None:
            with nvtx.annotate("Convert Box Format", color="orange"):
                x_coords = [pt[0] for pt in box]
                y_coords = [pt[1] for pt in box]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                box_xyxy = np.array([[x_min, y_min, x_max, y_max]])
            with nvtx.annotate("Predict Mask from Box", color="teal"):
                mask_high, mask_raw, mask_low, iou_score = self.predict_mask(box=box_xyxy)
            if iou_score < 0.5:
                print(f"[WARN] Low IOU {iou_score:.3f}, skipping initialization.")
                return None

        else:
            raise ValueError("Must provide either point or box for initialization.")

        with nvtx.annotate("Fit Token from Mask", color="red"):
            self.token = self.fit_token(self.predictor.features, mask_low)
            self.init_token = self.token

        return mask_high



    @torch.no_grad()
    @nvtx.annotate("Tracker Update", color="red")  # High-level block
    def update(self, image):
        with nvtx.annotate("Set Image", color="purple"):
            self.set_image(image)

        with nvtx.annotate("Apply Token", color="blue"):
            mask_token = self.apply_token(self.predictor.features, self.token)

        with nvtx.annotate("Upscale Mask", color="orange"):
            mask_token_up = upscale_mask(mask_token, (image.height, image.width))

        with nvtx.annotate("Mask Validity Check", color="cyan"):
            if torch.count_nonzero(mask_token_up > 0.0) > 1:

                with nvtx.annotate("Prepare Points", color="brown"):
                    points = np.array([mask_to_centroid(mask_token_up)])
                    point_labels = np.array([1])

                with nvtx.annotate("Predict Mask", color="green"):
                    mask_high, mask_raw, mask_low, iou_score = self.predict_mask(
                        points, point_labels, mask_input=mask_token
                    )

                with nvtx.annotate("Compute IoU", color="magenta"):
                    a = mask_token > 0
                    b = mask_raw > 0
                    inter = torch.count_nonzero(a & b)
                    union = torch.count_nonzero(a | b)
                    iou = float(inter) / (1e-3 + float(union))

                with nvtx.annotate("Token Update / Reject", color="red"):
                    if iou > 0.1 and iou_score > 0.5:
                        self.token = 0.8 * self.token + 0.2 * self.fit_token(self.predictor.features, mask_low)
                        self.result = mask_token_up, points[0]
                        return mask_high, iou_score, iou, (int(points[0, 0]), int(points[0, 1]))
                    elif iou <= 0.1:
                        print("IoU < 0.1")
                        return None, iou_score, iou, None
                    else:
                        print("IoU score < 0.5")
                        return None, iou_score, iou, None
            else:
                print("No Mask")
                return None, None, None, None