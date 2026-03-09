from architecture import *
import os
import cv2
import mtcnn
import pickle
import numpy as np
from sklearn.preprocessing import Normalizer
from tensorflow.keras.models import load_model



###### Paths and Variables #########
face_data = 'Faces/'
required_shape = (160, 160)
face_encoder = InceptionResNetV2()
path = "C:\\projects\major project 1\\proctoring_system\\facenet_keras_weights.h5"
face_encoder.load_weights(path)
face_detector = mtcnn.MTCNN()
encodes = []
encoding_dict = dict()
l2_normalizer = Normalizer('l2')
###################################


def normalize(img):
    mean, std = img.mean(), img.std()
    return (img - mean) / std


def capture_images(name, save_path, num_images=20):
    cap = cv2.VideoCapture(0)  # Open webcam

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return False

    print(f"Capturing images for {name}. Please move your face slightly up, down, left, and right.")
    os.makedirs(save_path, exist_ok=True)
    count = 0

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture image. Exiting.")
            break

        img_RGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        faces = face_detector.detect_faces(img_RGB)      # Detect faces

        # Annotate the frame with instructions and counter
        annotated_frame = frame.copy()
        cv2.putText(annotated_frame, f"Capturing images for {name}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, "Move your face: left, right, up, down", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(annotated_frame, f"Captured: {count}/{num_images}", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Show the frame in a window
        cv2.imshow("Capture Images", annotated_frame)

        # Save the full frame if a face is detected
        if faces:  # Ensure at least one face is detected
            save_file = os.path.join(save_path, f"{name}_{count}.jpg")
            cv2.imwrite(save_file, frame)  # Save the full frame
            print(f"Captured {count + 1}/{num_images}")
            count += 1

        # Break on pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("User exited.")
            break

    cap.release()
    cv2.destroyAllWindows()
    return True



def encode_faces(face_data_path):
    for face_name in os.listdir(face_data_path):
        person_dir = os.path.join(face_data_path, face_name)
        encodes = []

        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            img_BGR = cv2.imread(image_path)
            img_RGB = cv2.cvtColor(img_BGR, cv2.COLOR_BGR2RGB)

            x = face_detector.detect_faces(img_RGB)
            if not x:
                continue

            x1, y1, width, height = x[0]['box']
            x1, y1 = abs(x1), abs(y1)
            x2, y2 = x1 + width, y1 + height
            face = img_RGB[y1:y2, x1:x2]

            if face.size == 0:
                continue

            face = normalize(face)
            face = cv2.resize(face, required_shape)
            face_d = np.expand_dims(face, axis=0)
            encode = face_encoder.predict(face_d)[0]
            encodes.append(encode)

        if encodes:
            encode = np.sum(encodes, axis=0)
            encode = l2_normalizer.transform(np.expand_dims(encode, axis=0))[0]
            encoding_dict[face_name] = encode

    return encoding_dict

# Main Script
if __name__ == "__main__":
    # Step 1: Get user input for the name
    person_name = input("Enter the name of the person to train: ").strip()
    person_folder = os.path.join(face_data, person_name)

    # Step 2: Capture images for the new person
    if capture_images(person_name, person_folder):
        print("Images captured successfully.")
    else:
        print("Failed to capture images.")
        exit()

    # Step 3: Encode faces for all folders
    print("Encoding all faces...")
    encoding_dict = encode_faces(face_data)

    # Step 4: Save the encodings
    encoding_path = 'encodings/encodings.pkl'
    os.makedirs(os.path.dirname(encoding_path), exist_ok=True)
    with open(encoding_path, 'wb') as file:
        pickle.dump(encoding_dict, file)

    print("Encodings saved successfully at", encoding_path)
