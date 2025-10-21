#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import mediapipe as mp
import os

# =========================================
# 🧩 Mediapipe 초기화 (얼굴 감지)
# =========================================
mp_face = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# 얼굴 감지 설정
face_detector = mp_face.FaceDetection(min_detection_confidence=0.5)

# =========================================
# 📸 카메라 연결
# =========================================
VIDEO_PATH = "face.mp4"

# 비디오 파일 존재 여부 확인
if not os.path.exists(VIDEO_PATH):
    print(f"[ERROR] {VIDEO_PATH} 파일을 찾을 수 없습니다. 경로를 확인하세요.")
    exit()

cap = cv2.VideoCapture(VIDEO_PATH)  # 동영상 파일 사용 시 

if not cap.isOpened():
    print(f"[ERROR] {VIDEO_PATH} 비디오 파일을 열 수 없습니다.")
    exit()

print("📷 얼굴 감지 스트림 시작 — ESC를 눌러 종료합니다.")

# ----------------- 영상 프레임 처리 -----------------
while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("[ERROR] 프레임을 읽지 못했습니다. 비디오 파일이 손상되었을 수 있습니다.")
        break

    # 좌우 반전 (셀카 뷰)
    image = cv2.flip(image, 1)

    # BGR → RGB 변환
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 얼굴 감지 수행
    result = face_detector.process(image_rgb)

    # 얼굴 랜드마크 표시
    if result.detections:
        for detection in result.detections:
            mp_drawing.draw_detection(image, detection)

    # 얼굴 감지 결과 출력
    cv2.imshow('😀 MediaPipe Face Detector', image)

    # ESC 키로 종료
    if cv2.waitKey(5) & 0xFF == 27:
        print("👋 종료합니다.")
        break

# =========================================
# 🔚 종료 처리
# =========================================
cap.release()
cv2.destroyAllWindows()
print("[DONE] 정상 종료")
