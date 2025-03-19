import cv2
from data_loader import load_video_data

#path to the video
test_video_dir = './test'

#load the video
video_data, frame_rate = load_video_data(test_video_dir, max_frames=float('inf'))
print(frame_rate)
#display the video
if video_data:
    frames = video_data[0]
    #calculate delay for natural speed
    delay = int(1000/frame_rate)
    for frame in frames:
        cv2.imshow('Frame', frame)
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()