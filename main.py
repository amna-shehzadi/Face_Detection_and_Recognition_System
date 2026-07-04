import cv2
from face_detector import load_face_detector, detect_faces
from face_recognizer import load_people_data, get_face_encodings, recognize_faces
from camera import open_camera, read_frame, release_camera
from utils import draw_label

def main():
    face_cascade = load_face_detector()

    people = load_people_data("./people.json")
    known_face_encodings = get_face_encodings(people)

    video_capture = open_camera(0)

    try:
        while True:
            try:
                frame = read_frame(video_capture)
                if frame is None:
                    break

                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                faces = detect_faces(face_cascade, gray_frame)

                for (x, y, w, h) in faces:
                    face_image = frame[y:y+h, x:x+w]

                    matches = recognize_faces(known_face_encodings, face_image)

                    if matches:
                        for match in matches:
                            if True in match:
                                person_index = match.index(True)
                                draw_label(frame, f"Match: {people[person_index]['name']}", x, y-10, (0, 255, 0))
                            else:
                                draw_label(frame, "Unknown", x, y-10, (0, 0, 255))
                    else:
                        draw_label(frame, "No Face Detected", x, y-10, (255, 0, 0))

                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

                cv2.imshow('Face Detection and Recognition', frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            except KeyboardInterrupt:
                print("\nProgram interrupted during frame processing. Exiting safely...")
                break

    except KeyboardInterrupt:
        print("\nProgram interrupted by user. Exiting safely...")
    finally:
        try:
            release_camera(video_capture)
        except KeyboardInterrupt:
            print("\nCamera release interrupted. Exiting forcefully...")
        finally:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
