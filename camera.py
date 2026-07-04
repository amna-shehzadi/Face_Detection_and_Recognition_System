import cv2

def open_camera(camera_index=0):
    """Open the camera and return the video capture object."""
    return cv2.VideoCapture(0)

def read_frame(video_capture):
    """Read a frame from the video capture object."""
    ret, frame = video_capture.read()
    if not ret:
        return None
    return frame

def release_camera(video_capture):
    """Release the camera resource."""
    video_capture.release()
    cv2.destroyAllWindows()
