def normalize(frame):
    """normalize the input frame to [0,1] range"""
    return (frame - frame.min() / frame.max() - frame.min() + 1e-8)

