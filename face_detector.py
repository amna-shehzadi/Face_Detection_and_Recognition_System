import cv2

def load_face_detector():
    """Load the Haar Cascade face detector."""
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_faces(face_cascade, gray_frame):
    """Detect faces in the grayscale frame."""
    return face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=4)
