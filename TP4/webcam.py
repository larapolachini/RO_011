import cv2

def capture_and_save_face(output_path="picture.png", target_size=(48,48)):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open webcam")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Show the frame
        cv2.imshow("Webcam - Press SPACE to capture, Q to quit", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # SPACE pressed
            if len(faces) > 0:
                x, y, w, h = faces[0]
                face_img = frame[y:y+h, x:x+w]
                
                # Resize to target size
                face_resized = cv2.resize(face_img, target_size)
                
                cv2.imwrite(output_path, face_resized)
                print(f"Picture saved as {output_path}")
            else:
                print("No face detected!")
        elif key == ord('q'):  # Q pressed
            break

    cap.release()
    cv2.destroyAllWindows()

# Example usage
capture_and_save_face()
