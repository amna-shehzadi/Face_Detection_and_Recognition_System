import cv2

def draw_label(frame, text, x, y, color):
    """Draw a label on the frame."""
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
