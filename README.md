# Vision-Ai
an real time ai which can see live things and answer your question

Pure Vision AI


Real-time vision assistant - YOLOv8 object detection + Gemini 2.5 Flash vision analysis + Hindi voice responses.

Features
Live webcam object detection (YOLOv8, 30+ FPS)

Voice questions answered about camera view (Gemini)

Hindi speech output + conversation logging

Smart center-screen object filtering

Production threading + error handling

Setup

#bash
pip install ultralytics opencv-python pillow google-generativeai speechrecognition edge-tts pygame
export GEMINI_API_KEY="your_key"
python vision_ai.py


Demo
Ask: "What's on my desk?" → AI sees + speaks Hindi answer instantly.

Tech
text
YOLOv8 + OpenCV + Gemini 2.5 Flash + Edge-TTS Hindi
Threading + Asyncio + 200+ lines production code
Files
vision_ai.py - Full application

coversationxyzz.txt - Auto Q&A log

requirements.txt - Dependencies

Built by 7th grader in 9 months - Production-ready multimodal AI.

SatyamInnovates | MIT License

