from screeninfo import get_monitors


def get_primary_screen_resolution():
    """
    Detects primary screen resolution.

    Returns:
        (width, height) in pixels
    """
    monitor = get_monitors()[0]
    return monitor.width, monitor.height
