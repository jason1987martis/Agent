# Language-to-Action Robot Models

This repo provides two lightweight Python models that map natural language to robot actions using pretrained backbones:
- **LA (Language-Action)**: text-only policy using a pretrained language encoder.
- **VLA (Vision-Language-Action)**: multimodal policy that fuses a pretrained CLIP vision and text encoder.

## Quickstart
1) Install dependencies (CUDA-enabled PyTorch recommended):
   ```bash
   pip install -r requirements.txt
   ```
2) Run the demo, which downloads pretrained weights on first use:
   ```bash
   python file_change_agent.py
   ```

## How it works
- LA uses `sentence-transformers/all-MiniLM-L6-v2` to embed the instruction and an MLP head to regress actions (default 7-DoF pose + gripper scalar).
- VLA uses `openai/clip-vit-base-patch32` for images and text, concatenates the embeddings, and regresses actions with an MLP head.
- Encoders default to frozen; unfreeze during fine-tuning to adapt to your robot data.

## Next steps
- Fine-tune the action heads (and optionally encoders) on your trajectory dataset.
- Swap in different pretrained backbones via constructor args if you need higher fidelity.
- Extend the action heads with discrete branches for gripper state or safety constraints.

## Webots usage (ABB IRB 4600/40, 6-DOF arm)
- Create a Webots controller (Python) and install deps in that controller env: `pip install -r requirements.txt`.
- Map model outputs to your robot: with 6 joints + gripper (`action_dim=7`), use the first 6 values for joint targets and the last for gripper open/close (scale/clamp to your limits).
- Minimal controller sketch:
  ```python
  from controller import Robot
  from PIL import Image
  import numpy as np
  from file_change_agent import VisionLanguageActionModel

  robot = Robot(); TIME_STEP = 32
  JOINTS = ["joint1","joint2","joint3","joint4","joint5","joint6"]
  motors = [robot.getDevice(j) for j in JOINTS]
  gripper = robot.getDevice("gripper")
  cam = robot.getDevice("camera"); cam.enable(TIME_STEP)
  model = VisionLanguageActionModel(action_dim=7)  # use LanguageActionModel for text-only
  instruction = "Pick up the red block and place it on the blue block."

  while robot.step(TIME_STEP) != -1:
      frame = Image.fromarray(np.uint8(cam.getImageArray()))
      actions = model.predict([frame], [instruction]).actions[0].tolist()
      joints, grip = actions[:6], actions[6]
      for m, tgt in zip(motors, joints): m.setPosition(float(tgt))
      gripper.setPosition(float(grip))
  ```
- Blocks in the scene: insert solids or boxes in the Webots world (e.g., `Box` PROTO) with distinct colors. Place them on a `RectangleArena` or table. Example snippet in `.wbt`:
  ```
  DEF RED_BLOCK Solid { translation 0.4 0.0 0.8  children [ Shape { appearance PBRAppearance { baseColor 1 0 0 } geometry Box { size 0.05 0.05 0.05 } } ] }
  DEF BLUE_BLOCK Solid { translation 0.6 0.0 0.8 children [ Shape { appearance PBRAppearance { baseColor 0 0 1 } geometry Box { size 0.05 0.05 0.05 } } ] }
  ```
- Camera alignment: ensure the arm-mounted or external camera sees the blocks; adjust camera orientation/pose and image resolution to what CLIP expects (224x224 is fine; processor will resize).
- Safety: clamp joint targets to IRB 4600/40 limits; consider velocity control or intermediate waypoints for smoother motion; start with CPU inference, then switch to `device="cuda"` if available.
