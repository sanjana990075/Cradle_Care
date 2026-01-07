import os
import threading
import time
from datetime import datetime, timedelta
import cv2
import numpy as np
import librosa
import tensorflow as tf
from ultralytics import YOLO
import requests

os.environ['CUDA_VISIBLE_DEVICES'] = '-1' 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# --- MODELS AND CONFIG ---
YOLO_MODEL = YOLO('./toddler-emotion/best.pt') 
CRY_CNN_MODEL = tf.keras.models.load_model('./toddler-emotion/cry_classification_model.h5')
YOLO_CRY_CLASS_ID = 0 

GLOBAL_RECIPIENT_NAME = "Parent/Guardian"
GLOBAL_RECIPIENT_EMAIL = "rsanjana9900@gmail.com"

# Audio parameters
AUDIO_SAMPLE_RATE = 22050
AUDIO_CHUNK_SIZE = 22050 
N_MFCC = 20
MAX_MFCC_LENGTH = 299 

# --- SHARED STATE ---
LAST_ALERT_TIME = datetime.min
ALERT_COOLDOWN = timedelta(minutes=5)
ALERT_LOCK = threading.Lock()
GLOBAL_CRY_DETECTED = False

GLOBAL_AUDIO_CRY_PROB = 0.0
GLOBAL_VIDEO_CRY_CONFIDENCE = 0.0
GLOBAL_STATUS_MESSAGE = "SYSTEM ONLINE"

MAILGUN_DOMAIN = "mg.sanjayj.dev"
MAILGUN_API_KEY = "d1fb7f21f7f5956f289138fac2fd48a4-ba8a60cd-f211380f"	
# --- UTILITIES ---

def send_alert_email(reason):
    current_time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # 1. Define the HTML content for a rich, professional alert
    html_content = f"""
    <html>
        <body style="font-family: sans-serif; max-width: 600px; margin: auto; border: 1px solid #ddd; padding: 20px;">
            <div style="background-color: #ffcccc; color: #cc0000; padding: 15px; border-radius: 5px; text-align: center;">
                <h2 style="margin: 0;">🚨 CRITICAL INFANT MONITOR ALERT 🚨</h2>
            </div>
            <p>Dear {GLOBAL_RECIPIENT_NAME},</p>
            <p style="font-size: 16px;">The multi-modal monitoring system has detected sustained signs of distress.</p>
            <p style="font-size: 18px; font-weight: bold; color: #333;">
                Reason for Alert: {reason}
            </p>
            <hr style="border: none; border-top: 1px solid #eee;">
            <p style="font-size: 14px; color: #777;">
                Alert Triggered At: {current_time_str}<br>
                Next possible alert will be in 5 minutes if the condition persists.
            </p>
            <p style="font-size: 12px; margin-top: 20px;">System Administrator: Sanjay J.</p>
        </body>
    </html>
    """
    
    # 2. Call the Mailgun API
    try:
        response = requests.post(
            f"https://api.mailgun.net/v3/{MAILGUN_DOMAIN}/messages",
            auth=("api", MAILGUN_API_KEY),
            data={"from": f"Infant Monitor System <postmaster@{MAILGUN_DOMAIN}>",
                  "to": GLOBAL_RECIPIENT_EMAIL,
                  "subject": "EMERGENCY: Sustained Infant Distress Detected",
                  "text": f"ALERT: {reason} - Check the monitor immediately!", # Plain text fallback
                  "html": html_content})

        # 3. Check response status
        if response.status_code == 200:
            print(f"\n[EMAIL SENT SUCCESSFULLY] Mailgun Status 200: {response.json().get('message')}")
            return True
        else:
            print(f"\n[EMAIL FAILED] Mailgun Status {response.status_code}: {response.text}")
            return False

    except requests.exceptions.RequestException as e:
        print(f"\n[EMAIL ERROR] Network or Connection Failure: {e}")
        return False
    



def get_max_crying_confidence(results):
    if not results or not results[0].boxes:
        return 0.0
    boxes = results[0].boxes
    crying_boxes = boxes[boxes.cls == YOLO_CRY_CLASS_ID]
    if len(crying_boxes) > 0:
        return crying_boxes.conf.cpu().numpy().max()
    return 0.0

def extract_mfcc(audio_data, sr=AUDIO_SAMPLE_RATE, n_mfcc=N_MFCC, max_length=MAX_MFCC_LENGTH):
    mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=n_mfcc)
    if mfccs.shape[1] < max_length:
        mfccs = np.pad(mfccs, ((0, 0), (0, max_length - mfccs.shape[1])), mode='constant')
    else:
        mfccs = mfccs[:, :max_length]
    return mfccs.reshape((1, n_mfcc, max_length, 1))

def record_audio_chunk():
    return np.random.randn(AUDIO_CHUNK_SIZE).astype(np.float32) 

# --- SENSOR THREADS ---
def audio_sensor_thread():
    global GLOBAL_CRY_DETECTED, GLOBAL_AUDIO_CRY_PROB
    CRY_DURATION_THRESHOLD = 10 
    cry_count = 0
    
    while True:
        audio_chunk = record_audio_chunk() 
        mfcc_feature = extract_mfcc(audio_chunk)
        
        prob = CRY_CNN_MODEL.predict(mfcc_feature, verbose=0)[0][0]
        GLOBAL_AUDIO_CRY_PROB = prob
        
        if prob > 0.80: 
            cry_count += 1
        else:
            cry_count = 0 
            
        if cry_count >= CRY_DURATION_THRESHOLD:
            GLOBAL_CRY_DETECTED = True
            cry_count = 0 
            
        time.sleep(1)

def decision_engine_thread():
    global LAST_ALERT_TIME, GLOBAL_CRY_DETECTED, GLOBAL_STATUS_MESSAGE
    
    while True:
        if GLOBAL_CRY_DETECTED:
            with ALERT_LOCK:
                if datetime.now() - LAST_ALERT_TIME > ALERT_COOLDOWN:
                    if send_alert_email("Crying threshold exceeded (Video/Audio fusion)."):
                        LAST_ALERT_TIME = datetime.now()
                        GLOBAL_STATUS_MESSAGE = "ALERT SENT. COOLDOWN ACTIVE."
                else:
                    GLOBAL_STATUS_MESSAGE = "CRY DETECTED. ON COOLDOWN."
                        
                GLOBAL_CRY_DETECTED = False 
                
        time.sleep(1)

# --- MAIN EXECUTION (VIDEO + DISPLAY) ---
if __name__ == "__main__":
    
    # Threads: Audio, Decision Engine (Video detection runs in the main thread)
    t_audio = threading.Thread(target=audio_sensor_thread, daemon=True)
    t_decision = threading.Thread(target=decision_engine_thread, daemon=True)
    
    t_audio.start()
    t_decision.start()
    
    cap = cv2.VideoCapture(0) 
    if not cap.isOpened():
        print("Fatal: Main webcam access failed.")
        exit()
        
    print("\n--- Multi-Modal Infant Monitor System Started ---")
    
    # Video confidence history for the 10-second rolling average
    video_confidence_history = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break

            # 1. YOLO Prediction (Produces a frame with boxes/labels)
            results = YOLO_MODEL.predict(frame, verbose=False, stream=False, imgsz=320)
            annotated_frame = results[0].plot()
            
            # 2. Update Video Confidence for the Decision Engine
            current_confidence = get_max_crying_confidence(results)
            GLOBAL_VIDEO_CRY_CONFIDENCE = current_confidence 
            
            # 3. Rolling Average Logic
            video_confidence_history.append(current_confidence)
            if len(video_confidence_history) > 10: 
                video_confidence_history.pop(0)

            # Check video condition: 80% confidence over 10s (if enough data)
            if len(video_confidence_history) >= 10 and np.mean(video_confidence_history) >= 0.80:
                GLOBAL_CRY_DETECTED = True

            # 4. Display Status Overlays on the Frame
            cv2.putText(annotated_frame, f"Video Conf: {GLOBAL_VIDEO_CRY_CONFIDENCE:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Audio Prob: {GLOBAL_AUDIO_CRY_PROB:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(annotated_frame, f"STATUS: {GLOBAL_STATUS_MESSAGE}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # 5. Display the annotated frame
            cv2.imshow("Real-Time Monitor", annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        pass
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nSystem shut down.")