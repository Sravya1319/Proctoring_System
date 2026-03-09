import cv2 
import numpy as np
import mtcnn
from architecture import *
from train_v3 import normalize, l2_normalizer
from scipy.spatial.distance import cosine
from tensorflow.keras.models import load_model
import pickle
from ultralytics import YOLO  # Ensure this import is correct for your YOLO setup
import os
import mediapipe as mp
import numpy as np
import speech_recognition as sr
import threading
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat



confidence_t=0.99
recognition_t=0.3
required_size = (160,160)

def get_face(img, box):
    x1, y1, width, height = box
    x1, y1 = abs(x1), abs(y1)
    x2, y2 = x1 + width, y1 + height
    face = img[y1:y2, x1:x2]
    return face, (x1, y1), (x2, y2)

def get_encode(face_encoder, face, size):
    face = normalize(face)
    face = cv2.resize(face, size)
    encode = face_encoder.predict(np.expand_dims(face, axis=0))[0]
    return encode


def load_pickle(path):
    with open(path, 'rb') as f:
        encoding_dict = pickle.load(f)
    return encoding_dict



def detect_electronic_device(img):

    results = model(img)[0]
    
    return results

def audio_detection(audio_threshold=3):
    global malpractice_counter
    r = sr.Recognizer()
    
    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source)
        
        while True:
            try:
                audio = r.listen(source, timeout=1, phrase_time_limit=5)
                try:
                    text = r.recognize_google(audio)
                    print(f"Detected speech: {text}")
                    malpractice_counter += 1
                except sr.UnknownValueError:
                    print("Speech not understood")
                except sr.RequestError:
                    print("Could not request results")
            except sr.WaitTimeoutError:
                print("No speech detected")
                malpractice_counter = 0
            
            time.sleep(1)


# Mediapipe Face Landmarker configuration using Tasks API
base_options = python.BaseOptions(
    model_asset_path='proctoring_system/face_landmarker.task'
)
face_landmarker_options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    running_mode=vision.RunningMode.IMAGE,  # For per-frame processing
)
face_landmarker = vision.FaceLandmarker.create_from_options(face_landmarker_options)

def detect(img, face_detector, encoder, encoding_dict, results, threshold, malpractice_counter=0, malpractice_frames=0):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    face_results = face_detector.detect_faces(img_rgb)
    
    # Detect electronic devices
    device_results = detect_electronic_device(img)
    highlight_labels = ["cell phone", "laptop", "remote", "keyboard", "book", "backpack"]

    messages = []
    device_detected = False
    unauthorized_person = True
    head_pose_malpractice = False

    # Face detection and recognition
    for res in face_results:
        if res['confidence'] < confidence_t:
            continue
        face, pt_1, pt_2 = get_face(img_rgb, res['box'])
        encode = get_encode(encoder, face, required_size)
        encode = l2_normalizer.transform(encode.reshape(1, -1))[0]
        name = 'unknown'

        distance = float("inf")
        for db_name, db_encode in encoding_dict.items():
            dist = cosine(db_encode, encode)
            if dist < recognition_t and dist < distance:
                name = db_name
                distance = dist

        if name == 'unknown':
            cv2.rectangle(img, pt_1, pt_2, (0, 0, 255), 2)
            cv2.putText(img, name, pt_1, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 1)
            messages.append("Unauthorized person attempting to write the exam")
        else:
            cv2.rectangle(img, pt_1, pt_2, (0, 255, 0), 2)
            cv2.putText(img, name + f'__{distance:.2f}', (pt_1[0], pt_1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 200, 200), 2)
            unauthorized_person = False

    # Head pose estimation using Mediapipe Face Landmarker
    mp_image = Image(image_format=ImageFormat.SRGB, data=img_rgb)
    face_landmarker_result = face_landmarker.detect(mp_image)
    img_h, img_w, _ = img.shape

    # Debug logging for Mediapipe detection
    num_faces = len(face_landmarker_result.face_landmarks) if face_landmarker_result.face_landmarks else 0
    print(f"[DEBUG] Mediapipe face_landmarker detected {num_faces} face(s)")

    if face_landmarker_result.face_landmarks:
        for face_landmarks in face_landmarker_result.face_landmarks:
            face_2d = []
            face_3d = []
            for idx, lm in enumerate(face_landmarks):
                if idx == 33 or idx == 263 or idx == 1 or idx == 61 or idx == 291 or idx == 199:
                    x, y = int(lm.x * img_w), int(lm.y * img_h)
                    face_2d.append([x, y])
                    face_3d.append([x, y, lm.z])
                    
                    if idx == 1:  # Nose landmark
                        nose_2d = (x, y)
                        nose_3d = (x, y, lm.z * 3000)

            face_2d = np.array(face_2d, dtype=np.float64)
            face_3d = np.array(face_3d, dtype=np.float64)

            focal_length = 1 * img_w
            cam_matrix = np.array([[focal_length, 0, img_h/2],
                                   [0, focal_length, img_w/2],
                                   [0, 0, 1]])
            dist_matrix = np.zeros((4, 1), dtype=np.float64)

            success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
            rmat, _ = cv2.Rodrigues(rot_vec)
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

            x = angles[0] * 360
            y = angles[1] * 360
            z = angles[2] * 360
            print(f"[DEBUG] Head pose angles: x={x:.2f}, y={y:.2f}, z={z:.2f}")

            if y < -10:
                text = "Looking Left"
                head_pose_malpractice = True
            elif y > 10:
                text = "Looking Right"
                head_pose_malpractice = True
            elif x < -10:
                text = "Looking Down"
                head_pose_malpractice = True
            elif x > 10:
                text = "Looking Up"
                head_pose_malpractice = True
            else:
                text = "Forward"
            print(f"[DEBUG] Head pose classification: {text}")

            # Project nose point
            nose_3d_projection, jacobian = cv2.projectPoints(nose_3d, rot_vec, trans_vec, cam_matrix, dist_matrix)
            p1 = (int(nose_2d[0]), int(nose_2d[1]))
            p2 = (int(nose_2d[0] + y * 10), int(nose_2d[1] - x * 10))
            
            # Draw nose line
            cv2.line(img, p1, p2, (255, 0, 0), 3)

            # Display head pose information
            messages.append(f"Person is {text}")
            cv2.putText(img, f"x: {x:.2f}", (500, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(img, f"y: {y:.2f}", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(img, f"z: {z:.2f}", (500, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Device detection
    if not unauthorized_person and device_results is not None:
        for result in device_results.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = result
            
            if score > threshold:
                class_name = device_results.names[int(class_id)].lower()
                if class_name in highlight_labels:
                    device_detected = True
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 4)
                    cv2.putText(img, class_name.upper(), (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)

    # Malpractice logic
    if device_detected or head_pose_malpractice or malpractice_counter >= 3:
        malpractice_counter += 1
        messages.append(f"Potential malpractice detected (Frame {malpractice_counter}/5)")
        if malpractice_counter >= 5:
            messages.append("Malpractice decision: Yes")
            if device_detected:
                messages.append("Reason: Unauthorized device detected")
            if head_pose_malpractice:
                messages.append("Reason: Suspicious head movement")
            if malpractice_counter >= 3:
                messages.append("Reason: Continuous speech or noise detected")
                malpractice_counter = 0 #once the malpractice detected, we are reseting the counter. you can modify this if you dont want it.
    else:
        malpractice_counter = 0
        messages.append("Malpractice decision: No")

    # Debug logging for messages to overlay
    if messages:
        print(f"[DEBUG] Overlay messages this frame: {messages}")

    # Display messages (top-left corner for better visibility)
    for i, message in enumerate(messages):
        cv2.putText(
            img,
            message,
            (10, 30 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

    return img, malpractice_counter



if __name__ == "__main__":
    required_shape = (160,160)
    face_encoder = InceptionResNetV2()
    path_m = "proctoring_system/facenet_keras_weights.h5"
    face_encoder.load_weights(path_m)
    encodings_path = 'proctoring_system/encodings/encodings.pkl'
    face_detector = mtcnn.MTCNN()
    encoding_dict = load_pickle(encodings_path)
    model_path = os.path.join('.', 'proctoring_system', 'runs', 'detect', 'train', 'weights', 'last.pt')
    model = YOLO("proctoring_system/yolo-Weights/yolov8n.pt")  # Load your custom model if you want to improve the accuracy
    
    threshold = 0.2  # Set your desired threshold
    
    cap = cv2.VideoCapture(0)

    # Start audio detection thread
    audio_thread = threading.Thread(target=audio_detection)
    audio_thread.daemon = True
    audio_thread.start()
    
    malpractice_counter = 0

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            print("CAM NOT OPENED") 
            break
        
        frame_output, malpractice_counter = detect(frame, face_detector, face_encoder, encoding_dict, None, threshold, malpractice_counter)

        cv2.imshow('Exam Monitoring', frame_output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()