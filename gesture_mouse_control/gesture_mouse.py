import cv2
import mediapipe as mp
import pyautogui
import time
import math

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

screen_width, screen_height = pyautogui.size()
cap = cv2.VideoCapture(0)

def fingers_up(hand_landmarks):
    tips_ids = [4, 8, 12, 16, 20]
    fingers = []

    # Thumb (right hand)
    if hand_landmarks.landmark[tips_ids[0]].x < hand_landmarks.landmark[tips_ids[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for id in range(1, 5):
        if hand_landmarks.landmark[tips_ids[id]].y < hand_landmarks.landmark[tips_ids[id] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

def distance(point1, point2):
    return math.hypot(point2.x - point1.x, point2.y - point1.y)

last_screenshot_time = 0
screenshot_cooldown = 3

left_click_cooldown = 0.5
right_click_cooldown = 0.5
last_left_click_time = 0
last_right_click_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            fingers = fingers_up(hand_landmarks)

            # Move mouse cursor with index finger tip
            x = hand_landmarks.landmark[8].x
            y = hand_landmarks.landmark[8].y
            mouse_x = int(x * screen_width)
            mouse_y = int(y * screen_height)
            pyautogui.moveTo(mouse_x, mouse_y)

            current_time = time.time()

            # Screenshot on peace sign (index=1, middle=1, others=0)
            if fingers == [0, 1, 1, 0, 0]:
                if current_time - last_screenshot_time > screenshot_cooldown:
                    screenshot = pyautogui.screenshot()
                    screenshot.save(f"screenshot_{int(current_time)}.png")
                    print("Screenshot taken!")
                    last_screenshot_time = current_time

            # Left click: thumb and index finger tips close
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]
            dist_thumb_index = distance(thumb_tip, index_tip)

            if dist_thumb_index < 0.03 and (current_time - last_left_click_time > left_click_cooldown):
                pyautogui.click(button='left')
                print("Left Click")
                last_left_click_time = current_time

            # Right click: thumb and middle finger tips close
            middle_tip = hand_landmarks.landmark[12]
            dist_thumb_middle = distance(thumb_tip, middle_tip)

            if dist_thumb_middle < 0.03 and (current_time - last_right_click_time > right_click_cooldown):
                pyautogui.click(button='right')
                print("Right Click")
                last_right_click_time = current_time

    cv2.imshow("Gesture Mouse and Click", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
