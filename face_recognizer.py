import face_recognition_models
import face_recognition
import json
import cv2
import os

def load_people_data(json_path):
    """Load people data from a JSON file."""
    with open(json_path, 'r') as file:
        return json.load(file)["people"]

def load_image(image_path):
    print(f"Attempting to load: {image_path}")
    """Load an image from a given path, if it exists."""
    if os.path.exists(image_path):
        try:
            return face_recognition.load_image_file(image_path)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
    else:
        print(f"Error: File {image_path} not found.")
    return None

def encode_image(image, name, image_path):
    """Encode an image and return its face encoding if a face is detected."""
    face_locations = face_recognition.face_locations(image)
    if face_locations:
        return face_recognition.face_encodings(image, face_locations)[0]
    else:
        print(f"Warning: No face found in {image_path} for {name}")
    return None

def get_face_encodings_for_person(person):
    """Compute encodings for all images of a person."""
    person_encodings = []
    for image_path in person["image_paths"]:
        image = load_image(image_path)
        if image is not None:
            encoding = encode_image(image, person['name'], image_path)
            if encoding is not None and len(encoding) > 0:
                person_encodings.append(encoding)
    return person_encodings

def get_face_encodings(people):
    """Compute face encodings for each person in the dataset."""
    encodings = []
    for person in people:
        person_encodings = get_face_encodings_for_person(person)
        encodings.append({
            "name": person["name"],
            "encodings": person_encodings
        })
    return encodings

def get_face_locations_and_encodings(face_image):
    """Detect face locations and compute face encodings in the given frame."""
    rgb_face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_face_image)
    if face_locations:
        return face_recognition.face_encodings(rgb_face_image, face_locations)
    return []

def compare_face_encodings(known_face_encodings, face_encoding):
    """Compare the detected face encoding with known encodings."""
    matches = []
    for person in known_face_encodings:
        match_results = face_recognition.compare_faces(person["encodings"], face_encoding, tolerance=0.5)
        matches.append(any(match_results))
    return matches

def recognize_faces(known_face_encodings, face_image):
    """Recognize faces by comparing the detected encodings with known encodings."""
    face_encodings = get_face_locations_and_encodings(face_image)
    matches = []
    for encoding in face_encodings:
        matches.append(compare_face_encodings(known_face_encodings, encoding))
    return matches
