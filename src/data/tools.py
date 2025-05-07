def normalize(frame):
    """normalize the input frame to [0,1] range"""
    return (frame - frame.min() / frame.max() - frame.min() + 1e-8)

def diff(video_data):

    ###########################
    #
    #   Input np video array 
    #   output np video array of differences between consecutive frames
    # 
    ###########################
    print(f"Original video shape: {video_data.shape}")  # (T, H, W)
    video_data = video_data.astype(np.float32)
    # Set all values above a certain threshold to 0

    # Apply Gaussian blur before differencing
    print("Applying Gaussian blur and frame differencing...")
    video_data_blurred = np.array([
        cv2.GaussianBlur(frame, (3, 3), 0) for frame in video_data
    ])

    # Frame differencing

    diff_data = np.abs(video_data[1:] - video_data[:-1])

    # Optional: absolute difference
    # diff_data = np.abs(diff_data)

    # Normalize to [-1, 1]
    max_val = np.max(np.abs(diff_data))
    if max_val > 0:
        diff_data = diff_data / max_val

    print(f"Diff video shape: {diff_data.shape}")
    print(f"Diff min/max: {diff_data.min():.3f} / {diff_data.max():.3f}")
    return diff_data