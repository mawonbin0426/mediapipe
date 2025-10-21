# face_youtube.py
import cv2, mediapipe as mp
from yt_dlp import YoutubeDL

def get_stream_url(youtube_url: str) -> str:
    ydl_opts = {
        "quiet": True,
        # mp4 우선, 안 되면 best
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best"
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        # 재생 가능한 URL 고르기
        if "url" in info:
            return info["url"]
        if "requested_formats" in info and info["requested_formats"]:
            return info["requested_formats"][0]["url"]  # video url
        if "entries" in info and info["entries"]:
            return info["entries"][0]["url"]
        raise RuntimeError("스트림 URL을 찾을 수 없습니다.")

def main(youtube_url: str):
    # MediaPipe Face
    mp_face = mp.solutions.face_detection
    mp_draw = mp.solutions.drawing_utils
    detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

    stream_url = get_stream_url(youtube_url)
    # FFmpeg 백엔드로 여는 편이 성공률이 높습니다.
    cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("[ERROR] 스트림을 열 수 없습니다.")
        return

    print("📺 YouTube 얼굴 감지 시작 — ESC 종료")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("⚠️ 프레임 읽기 실패. 스트림이 끝났거나 일시 중지되었습니다.")
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = detector.process(rgb)
        if res and res.detections:
            for d in res.detections:
                mp_draw.draw_detection(frame, d)
        cv2.imshow("MediaPipe Face Detection (YouTube)", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 여기에 유튜브 URL 넣으세요
    main("https://youtu.be/Bujl5HcSK2U?si=g_aWbapxdCOHnF-u")
