import os
import cv2
import numpy as np

YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"
DATASET_DIR = "dataset"
COSINE_THRESHOLD = 0.363

detector = cv2.FaceDetectorYN.create(
    YUNET_MODEL, "", (320, 320), 0.8, 0.3, 5000
)
recognizer = cv2.FaceRecognizerSF.create(SFACE_MODEL, "")


def collect_data(max_samples=50):
    """Captures aligned face samples via webcam and saves them to dataset/<name>/."""
    person_name = input("Enter the person's name to register: ").strip()
    if not person_name:
        print("Name cannot be empty.")
        return

    save_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0
    print(f"Recording {max_samples} samples for '{person_name}'. Look at the camera...")

    while count < max_samples:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break

        h, w, _ = frame.shape
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame)

        if faces is not None:
            for face in faces:
                aligned_face = recognizer.alignCrop(frame, face)

                file_path = os.path.join(save_dir, f"{count}.jpg")
                cv2.imwrite(file_path, aligned_face)
                count += 1

                x, y, box_w, box_h = map(int, face[:4])
                cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Recording: {count}/{max_samples}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                if count >= max_samples:
                    break

        cv2.imshow("Recording Training Data", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} aligned face images to '{save_dir}'.\n")


def load_embeddings():
    """Loads saved face images and builds normalized SFace embeddings per person."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    known = {}

    for person_name in os.listdir(DATASET_DIR):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        embeddings = []
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            face_112 = cv2.resize(img, (112, 112))
            feature = recognizer.feature(face_112)
            embeddings.append(feature)

        if embeddings:
            mean_emb = np.mean(embeddings, axis=0)
            mean_emb = mean_emb / np.linalg.norm(mean_emb)
            known[person_name] = mean_emb
            print(f"Loaded {len(embeddings)} samples for '{person_name}'")

    return known


def run_recognition(known_embeddings):
    """Runs live webcam face recognition against loaded embeddings."""
    cap = cv2.VideoCapture(0)
    print("\nStarting recognition... Press 'n' to register a new person, or 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame)

        if faces is not None:
            for face in faces:
                aligned_face = recognizer.alignCrop(frame, face)
                live_feature = recognizer.feature(aligned_face)

                best_name = "Unknown"
                best_score = 0.0

                for name, saved_feature in known_embeddings.items():
                    score = recognizer.match(
                        saved_feature, live_feature, cv2.FaceRecognizerSF_FR_COSINE
                    )
                    if score > best_score:
                        best_score = score
                        if score >= COSINE_THRESHOLD:
                            best_name = name

                x, y, box_w, box_h = map(int, face[:4])
                color = (0, 255, 0) if best_name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), color, 2)
                cv2.putText(
                    frame,
                    f"{best_name} ({best_score:.2f})",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

        cv2.imshow("Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("n"):
            cap.release()
            cv2.destroyAllWindows()
            collect_data()
            known_embeddings = load_embeddings()
            cap = cv2.VideoCapture(0)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    known_embeddings = load_embeddings()

    while not known_embeddings:
        print("No valid face images found in 'dataset/'. Starting data recording...")
        collect_data()
        known_embeddings = load_embeddings()

    run_recognition(known_embeddings)