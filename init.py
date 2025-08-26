import cv2
import mediapipe as mp
import os
import argparse


def process_img(img, face_detection):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    output = face_detection.process(img_rgb)

    H, W, _ = img.shape

    if output.detections:  
        for detection in output.detections:
            location_data = detection.location_data
            bounding_box = location_data.relative_bounding_box
            x1, y1, w, h = (
                bounding_box.xmin,
                bounding_box.ymin,
                bounding_box.width,
                bounding_box.height,
            )

            x1, y1, w, h = int(x1 * W), int(y1 * H), int(w * W), int(h * H)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x1 + w), min(H, y1 + h)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 2, 2), 1)

            img[y1:y2, x1:x2, :] = cv2.blur(img[y1:y2, x1:x2, :], (25, 25))

    return img


output_dir = "./output"
os.makedirs(output_dir, exist_ok=True)

parser = argparse.ArgumentParser()

# # Image Mode
# parser.add_argument("--mode", default="image")
# parser.add_argument("--filePath", default="man.jpg")

#Video Mode
parser.add_argument("--mode", default="video")
parser.add_argument("--filePath", default="video.mp4")


##Webcam Mode
# parser.add_argument("--mode", default="webcam")
# parser.add_argument("--filePath", default=None)

args = parser.parse_args()


mp_face_detection = mp.solutions.face_detection

with mp_face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.5
) as face_detection:
    if args.mode == "image":
        img = cv2.imread(args.filePath)
        if img is None:
            raise FileNotFoundError(f"Image not found: {args.filePath}")

        img = process_img(img, face_detection)
        cv2.imwrite(os.path.join(output_dir, "output_image.jpeg"), img)

    elif args.mode == "video":
        cap = cv2.VideoCapture(args.filePath)
        ret, frame = cap.read()

        if not ret:
            raise FileNotFoundError(
                f"Video not found or cannot be opened: {args.filePath}"
            )

        # Match resolution and FPS of input video
        frame_h, frame_w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS)

        output_video = cv2.VideoWriter(
            os.path.join(output_dir, "output_video.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps, 
            (frame_w, frame_h),
        )

        while ret:
            frame = process_img(frame, face_detection)
            output_video.write(frame)
            ret, frame = cap.read()

        cap.release()
        output_video.release()

    elif args.mode == "webcam":
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()

        if not ret:
            raise RuntimeError("Cannot access webcam")

        while ret:
            frame = process_img(frame, face_detection)
            cv2.imshow("Webcam", frame)
            cv2.waitKey(25) 

            ret, frame = cap.read()
        cap.release()
