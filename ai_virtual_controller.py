import cv2
import mediapipe as mp
import numpy as np
import math
import pyautogui

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# -------------------------
# Volume Control Setup
# -------------------------
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(
    IAudioEndpointVolume._iid_,
    CLSCTX_ALL,
    None
)

volume = cast(interface, POINTER(IAudioEndpointVolume))

volRange = volume.GetVolumeRange()
minVol = volRange[0]
maxVol = volRange[1]

# -------------------------
# Mediapipe Setup
# -------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Screen size
screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)

scroll_speed = 15   # smooth scroll speed

while True:

    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            lm = hand_landmarks.landmark
            h, w, _ = img.shape

            # Thumb
            x1, y1 = int(lm[4].x*w), int(lm[4].y*h)

            # Index
            x2, y2 = int(lm[8].x*w), int(lm[8].y*h)

            # Middle
            x3, y3 = int(lm[12].x*w), int(lm[12].y*h)

            # Ring
            x4, y4 = int(lm[16].x*w), int(lm[16].y*h)

            # Pinky
            x5, y5 = int(lm[20].x*w), int(lm[20].y*h)

            # Draw points
            cv2.circle(img,(x1,y1),8,(255,0,255),-1)
            cv2.circle(img,(x2,y2),8,(255,0,255),-1)

            # Distance thumb-index
            length = math.hypot(x2-x1,y2-y1)

            # -------------------
            # Mouse Movement
            # -------------------
            mouse_x = np.interp(x2,[0,w],[0,screen_w])
            mouse_y = np.interp(y2,[0,h],[0,screen_h])

            pyautogui.moveTo(mouse_x,mouse_y)

            # -------------------
            # Mouse Click
            # -------------------
            if length < 40:
                pyautogui.click()

            # -------------------
            # Volume Control
            # -------------------
            vol = np.interp(length,[30,200],[minVol,maxVol])
            volume.SetMasterVolumeLevel(vol,None)

            volPer = np.interp(length,[30,200],[0,100])

            cv2.putText(img,
                        f'Volume {int(volPer)}%',
                        (20,50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2)

            # -------------------
            # Smooth Scroll
            # -------------------
            if y3 < y2 - 20:
                pyautogui.scroll(scroll_speed)

            elif y3 > y2 + 20:
                pyautogui.scroll(-scroll_speed)

            # -------------------
            # Slide Control
            # -------------------
            if y3 < y2 and y4 < y2:
                pyautogui.press('right')  # next slide

            if y3 < y2 and y4 < y2 and y5 < y2:
                pyautogui.press('left')   # previous slide

            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("AI Gesture Controller", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()