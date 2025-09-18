# Real-Time Robotic Object State Estimator Using SAM2 and OWL-ViT

This project, developed at the USC Dynamic Robots and Control Laboratory (DRCL), delivers a real-time, robust object state estimator packaged as a ROS2 node. It targets resource-constrained platforms such as the NVIDIA Jetson Orin Nano, enabling efficient, high-frequency vision-based tracking for downstream robotics control.

## Project Overview

The object state estimator leverages large foundation vision models integrated into a modular tracking pipeline. The system performs prompt-based segmentation with SAM2 (NanoSAM) alongside zero-shot object detection fallbacks using OWL-ViT and optimized NanoOWL for performance.

Applications include object tracking for platforms like Unitree Go1 and Hector humanoid robots, validated in simulation and powered by ROS2.

## Features

- Real-time object tracking at 20 Hz on NVIDIA Jetson Orin Nano
- Modular ROS2 Humble Hawksbill node for easy integration
- Prompted segmentation using SAM2 mask decoder for efficient tracking
- YOLO-based object initialization at the start of tracking sequences
- Robust failure recovery with OWL-ViT / NanoOWL zero-shot detectors
- Optimized pipeline using TensorRT, ONNX, and CUDA acceleration
- Profiling-driven performance improvements including encoder distillation
- Support for mask post-processing enhancements like Kalman filtering

## Architecture and Workflow

1. **Initialization:** YOLO generates the initial bounding box and keypoints on the first frame.
2. **Prompted Tracking:** SAM2 uses previous frame centroids as prompts for fast mask inference.
3. **Failure Recovery:** NanoOWL re-detects objects when mask tracking fails, reinitializing SAM2 prompts.
4. **Performance Optimizations:** Models converted to ONNX and optimized by TensorRT running in JetPack MAXN Super Mode.

## Technology Stack

- **Vision Models:** SAM2, YOLO, OWL-ViT, NanoOWL, MobileSAM, FastSAM
- **Frameworks & Libraries:** PyTorch, ROS2 Humble Hawksbill, TensorRT 8.6, CUDA 12.x, cuDNN 8.9, ONNX
- **Hardware:** NVIDIA Jetson Orin Nano
- **Tools:** NVIDIA Nsight Compute, Isaac Lab Simulator, Roboflow, Git

## Setup and Usage

_Detailed setup instructions will be added here, covering:_

- Environment setup on NVIDIA Jetson Orin Nano with JetPack and CUDA
- Installation of ROS2 Humble Hawksbill and necessary libraries
- Procedures for model conversion to ONNX and TensorRT optimization
- Running the ROS2 object tracking node with example launch files
- Integration guide for feeding tracking output into robotic control policies

## Open-Source Contribution

- Distillation of 512 by 512 student image encoder model from 1024 by 1024 ResNet-18 teacher model
- Complete refactoring of Predictor and Tracker classes to accommodate change of encoder - inputs and feature patch sizes
- Distillation performed using ImageNet and custom task-specific datasets
- Deployment and validation of student encoder with 40% speedup in ROS2 pipeline
- Next steps: Raise PR in relation with the following issue: https://github.com/NVIDIA-AI-IOT/nanosam/issues/10

## Current Status and Future Work

- Stable object state estimator running at 20 Hz, validated in Isaac Lab simulation
- Ongoing mask post-processing improvements with Kalman filtering and convex hull refinements
- Development of generic and customizable configurations for multiple object classes and robotic platforms
- Converting repository into plug-and-play object tracking/state estimation API

## Artefacts

[![Mask - Robot Stationary](https://img.youtube.com/vi/fFkZ2naRGJ8/0.jpg)](https://youtu.be/fFkZ2naRGJ8)

[![Mask - Robot Vibrating](https://img.youtube.com/vi/WnunVNLH1w0/0.jpg)](https://youtu.be/WnunVNLH1w0)

[![Mask - Robot Stationary Relative Motion](https://img.youtube.com/vi/goW2KfnafCg/0.jpg)](https://youtu.be/goW2KfnafCg)

[![Mask - Robot Vibrating Relative Motion](https://img.youtube.com/vi/aQXdQLLGyAU/0.jpg)](https://youtu.be/aQXdQLLGyAU)

- The videos above (in order) represent the mask tracking across 4 scenarios with 2 variables - robot vibration and relative motion between ball and robot. The combinations:
  - Robot stationary, no relative motion
  - Robot vibrating, no relative motion
  - Robot stationary, ball in motion
  - Robot vibrating, ball in motion
- Every frame that is dropped (lighter in video) means NanoOWL is being called to perform open-vocabulary detection that re-initialises the prompt for NanoSAM and it starts tracking it again
- The highest dropped frames occurs in the last scenario evidently due to very highly dynamic motions along with vibrations and hence, the next steps will be to improve this robustness as well

## References

- Meta Segment Anything Model 2 (SAM2) and NanoSAM prompted instance segmentation
- OWL-ViT and NanoOWL zero-shot object detection
- NVIDIA JetPack, TensorRT, and Jetson platform optimization guides
- Isaac Lab Robot Simulation Environment

## Contact

Shravan Shenoy  
Dynamic Robots and Control Laboratory (DRCL)  
University of Southern California  
Email: shravan.shenoy111@gmail.com
