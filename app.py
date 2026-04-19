from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import mediapipe as mp
import vlc
import time
import speech_recognition as sr
import threading
from queue import Queue
import yt_dlp as youtube_dl

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
# Function to get YouTube video stream URL
def get_youtube_stream_url(url):
    try:
        ydl_opts = {
            'format': 'best',
            'quiet': True,
        }
        with youtube_dl.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(url, download=False)
            video_url = info_dict.get("url", None)
            if not video_url:
                raise ValueError("Failed to extract video URL")
            return video_url
    except Exception as e:
        print(f"Error extracting YouTube stream URL: {e}")
        return None

@app.route('/start-control', methods=['POST'])
def start_control():
    data = request.json
    youtube_url = data.get('url')
    if not youtube_url:
        return jsonify({'success': False, 'message': 'No URL provided'})

    # Get the YouTube video stream URL
    video_stream_url = get_youtube_stream_url(youtube_url)
    if not video_stream_url:
        return jsonify({'success': False, 'message': 'Failed to get video stream URL'})

    # VLC setup
    try:
        media_player = vlc.MediaPlayer(video_stream_url)
    except Exception as e:
        print(f"Error initializing VLC media player: {e}")
        return jsonify({'success': False, 'message': 'Failed to initialize VLC media player'})

    # MediaPipe setup
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.8)

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return jsonify({'success': False, 'message': 'Failed to open webcam'})

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cooldown = 1
    last_action_time = 0
    previous_volume = media_player.audio_get_volume()
    last_action_text_time = 0  # Time when the last action text was shown
    action_text = ""  # Store the action text

    # Voice recognition setup
    recognizer = sr.Recognizer()
    voice_command_queue = Queue()

    def recognize_speech():
        while True:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source)
                try:
                    print("Listening for voice command...")
                    audio = recognizer.listen(source, timeout=5, phrase_time_limit=3)
                    voice_command = recognizer.recognize_google(audio).lower()
                    print("Recognized command:", voice_command)
                    voice_command_queue.put(voice_command)
                except sr.WaitTimeoutError:
                    print("Listening timed out while waiting for phrase to start")
                except (sr.UnknownValueError, sr.RequestError) as e:
                    print(f"Speech recognition error: {e}")

    # Webcam and media player initialization in parallel
    def initialize_media():
        media_player.play()
        while not media_player.is_playing():
            time.sleep(0.1)
        print("Media player started")

    # Run voice recognition in a separate thread
    threading.Thread(target=recognize_speech, daemon=True).start()

    # Initialize media player and webcam simultaneously
    threading.Thread(target=initialize_media, daemon=True).start()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)
        
        # Define the rectangular box coordinates
        box_top_left = (100, 100)
        box_bottom_right = (540, 380)
        
        # Draw the rectangular box on the frame
        cv2.rectangle(frame, box_top_left, box_bottom_right, (0, 255, 0), 2)
        
        # Voice command handling
        if not voice_command_queue.empty():
            voice_command = voice_command_queue.get()
            if "increase speed" in voice_command:
                current_rate = media_player.get_rate()
                new_rate = min(current_rate + 0.25, 4.0)  # VLC supports up to 4x speed
                media_player.set_rate(new_rate)
                action_text = f"Speed Increased to {new_rate}x"
            elif "decrease speed" in voice_command:
                current_rate = media_player.get_rate()
                new_rate = max(current_rate - 0.25, 0.25)  # VLC supports down to 0.25x speed
                media_player.set_rate(new_rate)
                action_text = f"Speed Decreased to {new_rate}x"
            elif "rewind" in voice_command:
                media_player.set_time(media_player.get_time() - 5000)
                action_text = "Rewind 5 Seconds"
            elif "replay" in voice_command:
                media_player.set_time(0)
                action_text = "Replayed Video"
            elif "full screen" in voice_command:
                media_player.toggle_fullscreen()
                action_text = "Fullscreen Toggled"
            elif "normal screen" in voice_command:
                media_player.toggle_fullscreen()
                action_text = "Exited Fullscreen"
        
        # Hand gesture detection
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Check if the hand is within the rectangular box
                hand_in_box = all(
                    box_top_left[0] <= int(landmark.x * frame.shape[1]) <= box_bottom_right[0] and
                    box_top_left[1] <= int(landmark.y * frame.shape[0]) <= box_bottom_right[1]
                    for landmark in hand_landmarks.landmark
                )
                
                if hand_in_box:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    fingers = []
                    tip_ids = [4, 8, 12, 16, 20]

                    # Thumb
                    if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0] - 1].x:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                    # Other fingers
                    for i in range(1, 5):
                        if hand_landmarks.landmark[tip_ids[i]].y < hand_landmarks.landmark[tip_ids[i] - 2].y:
                            fingers.append(1)
                        else:
                            fingers.append(0)

                    total_fingers = fingers.count(1)
                    fist_gesture = all(f == 0 for f in fingers[1:5])

                    print(f"Fingers: {fingers}, Total Fingers: {total_fingers}, Fist Gesture: {fist_gesture}")

                    if time.time() - last_action_time > cooldown:
                        if fist_gesture:
                            media_player.set_time(media_player.get_time() + 5000)
                            action_text = "Skipped 5 Seconds Forward"

                        elif total_fingers == 1:
                            if media_player.audio_get_mute():
                                media_player.audio_set_mute(False)
                                media_player.audio_set_volume(previous_volume)
                                action_text = "Unmuted"
                            else:
                                previous_volume = media_player.audio_get_volume()
                                media_player.audio_set_mute(True)
                                action_text = "Muted"

                        elif total_fingers == 2:
                            volume = media_player.audio_get_volume()
                            media_player.audio_set_volume(min(volume + 10, 100))
                            action_text = "Volume Up"

                        elif total_fingers == 3:
                            volume = media_player.audio_get_volume()
                            media_player.audio_set_volume(max(volume - 10, 0))
                            action_text = "Volume Down"

                        elif total_fingers == 5:
                            if media_player.is_playing():
                                media_player.pause()
                                action_text = "Paused"
                            else:
                                media_player.play()
                                action_text = "Playing"

                        last_action_time = time.time()
                        last_action_text_time = time.time()

                    if time.time() - last_action_text_time < 2:
                        cv2.putText(frame, action_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("MediaPipe Gesture and Voice Control", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    return jsonify({'success': True, 'message': 'Control started successfully'})

if __name__ == '__main__':
    app.run(debug=True)