import cv2
from ultralytics import YOLO
import math
import threading
from PIL import Image
from google import genai
import speech_recognition as sr
import asyncio
import edge_tts
from io import BytesIO
import asyncio
import edge_tts
import pygame
import os
import logging
logging.basicConfig(level=logging.INFO)

from datetime import datetime
center_objects = []
count_question = 0
vision_api = os.getenv("gemini_api_key(vision)")
client = genai.Client(api_key=vision_api)
model_yolo = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)
annotated_frame = None

def question_record():
    global count_question
    count_question += 1


def save_coversation(question,asnwer):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_to_file(timestamp,question,asnwer)

def write_to_file(timestamp, question, answer):
    with open("coversationxyzz.txt","a",encoding="utf-8") as f:
        f.write("========================================\n")
        f.write(f"Timestamp - {timestamp}\n")
        f.write(f"Question - {question}\n")
        f.write(f"Question #{count_question}: {question}\n")
        f.write(f"Ans - {answer}")
        f.write("========================================\n")

def listen():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        r.adjust_for_ambient_noise(source)
        audio = r.listen(source)
        try:
            text = r.recognize_google(audio)
            return text.lower().strip()
        except sr.UnknownValueError:
            print("Could not understand.")
            return ""
        except sr.RequestError:
            print("Speech recognition error.")
            return ""


pygame.mixer.init()

def speak_text(text):
    try:
        async def _speak():
            communicate = edge_tts.Communicate(
                text,
                voice="hi-IN-SwaraNeural",
                rate="+10%"
            )

            audio_stream = b""

            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_stream += chunk["data"]

            audio_file = BytesIO(audio_stream)

            pygame.mixer.music.load(audio_file)
            pygame.mixer.music.play()
    except Exception as e:
        logging.exception(f"an error in tts_client") 

    asyncio.run(_speak())

def yolo_loop():
    global annotated_frame, center_objects
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model_yolo(frame, verbose=False)
        frame_height, frame_width = frame.shape[:2]
        screen_center_x = frame_width / 2
        screen_center_y = frame_height / 2
        MAX_DISTANCE = 200

        center_objects = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            object_center_x = (x1 + x2) / 2
            object_center_y = (y1 + y2) / 2
            distance = math.sqrt((object_center_x - screen_center_x)**2 +
                                 (object_center_y - screen_center_y)**2)
            if distance < MAX_DISTANCE:
                class_id = int(box.cls[0])
                name = model_yolo.names[class_id]
                conf = float(box.conf[0])
                area = (x2 - x1) * (y2 - y1)
                score = area / (distance + 1)
                center_objects.append({
                    "name": name,
                    "conf": conf,
                    "score": score,
                    "box": (int(x1), int(y1), int(x2), int(y2))
                })

        temp_frame = frame.copy()
        for obj in center_objects:
            x1, y1, x2, y2 = obj["box"]
            cv2.rectangle(temp_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(temp_frame, f"{obj['name']} ({obj['conf']:.0%})",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        annotated_frame = temp_frame
        cv2.imshow("Vision AI", annotated_frame)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

thread = threading.Thread(target=yolo_loop, daemon=True)
thread.start()

while True:
    question = listen()
    print("you:",question)
    if not question:
        continue
     
    if "exit" in question:
        speak_text('goodbye')
        break
    
    if annotated_frame is None:
        print("Camera not ready yet...")
        continue
    cv2.imwrite("gemini_input.jpg", annotated_frame)
    
    img = Image.fromarray(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))

    logging.info("answer program started")
    response =  client.models.generate_content( #here
                model='gemini-2.5-flash',
                contents=[
                    f"""You are an AI assistant with access to a live camera image. Keep the answers direct and short.
    - If the user's question is about the camera view, describe what you see.
    - If the question is NOT about the camera, ignore the image and answer normally.

    User question: "{question}" """,
                    img
                ]
            )
    question_record()
    print("ai:",response.text)
    save_coversation(question,response.text)
    speak_text(response.text)
            


