"""
Action Overlay Utility for RL Video Rendering

Overlays action indicators on video frames to visualize agent decisions.
Supports multiple visual styles (arrows, text, icons) for different action types.
"""

import cv2
import numpy as np
import logging
from typing import Dict, Any, Optional, Tuple
from training.config_loader import get_environment_config

logger = logging.getLogger(__name__)


class ActionOverlay:
    """Draws action indicators on video frames."""

    # Visual style constants
    ARROW_COLOR = (0, 255, 0)  # Green arrows (BGR format)
    TEXT_COLOR = (255, 255, 255)  # White text
    BG_COLOR = (0, 0, 0)  # Black background for text
    ICON_COLOR = (255, 165, 0)  # Orange for special icons

    # Positioning constants
    BOTTOM_MARGIN = 40
    SIDE_MARGIN = 20

    # Arrow style constants
    ARROW_LENGTH = 50
    ARROW_THICKNESS = 5
    ARROW_TIP_LENGTH = 0.3

    # Text style constants
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.8
    FONT_THICKNESS = 2
    TEXT_PADDING = 10

    def __init__(self, env_id: str):
        """
        Initialize action overlay for a specific environment.

        Args:
            env_id: Environment ID (e.g., 'CartPole-v1')
        """
        self.env_id = env_id
        self.env_config = get_environment_config(env_id)
        self.action_metadata = self._load_action_metadata()

        # Determine overlay style based on environment category
        self.category = self.env_config.get('category', 'unknown') if self.env_config else 'unknown'

        logger.info(f"ActionOverlay initialized for {env_id}, category: {self.category}")

    def _load_action_metadata(self) -> Dict[int, Dict[str, str]]:
        """Load action metadata from environment config."""
        if not self.env_config or 'action_space' not in self.env_config:
            logger.warning(f"No action space config found for {self.env_id}")
            return {}

        action_space = self.env_config['action_space']
        actions = action_space.get('actions', [])

        metadata = {}
        for action_def in actions:
            action_id = action_def.get('id')
            if action_id is not None:
                metadata[action_id] = {
                    'name': action_def.get('name', f'Action {action_id}'),
                    'description': action_def.get('description', ''),
                    'short_name': self._extract_short_name(action_def.get('name', f'Action {action_id}'))
                }

        logger.info(f"Loaded {len(metadata)} action definitions for {self.env_id}")
        return metadata

    def _extract_short_name(self, full_name: str) -> str:
        """Extract a short version of action name for compact display."""
        # Remove common prefixes
        short = full_name.replace('Push cart to the ', '')
        short = short.replace('Move ', '')
        short = short.replace('Fire ', '')
        short = short.replace(' engine', '')
        short = short.replace(' orientation', '')

        # Capitalize first letter
        return short[:1].upper() + short[1:] if short else full_name

    def draw_action_overlay(self, frame: np.ndarray, action: int, opacity: float = 0.9) -> np.ndarray:
        """
        Draw action indicator overlay on frame.

        Args:
            frame: RGB frame array (H, W, 3)
            action: Action ID taken by agent
            opacity: Opacity of overlay (0.0 to 1.0)

        Returns:
            Frame with action overlay drawn
        """
        if frame is None or not isinstance(frame, np.ndarray):
            logger.warning("Invalid frame provided to draw_action_overlay")
            return frame

        # Get action metadata
        action_info = self.action_metadata.get(action)
        if not action_info:
            logger.debug(f"No metadata found for action {action} in {self.env_id}")
            # Draw generic action indicator
            return self._draw_generic_action(frame, action, opacity)

        # Determine visualization style based on action type
        action_name = action_info['name'].lower()

        # Directional actions (arrows)
        if any(direction in action_name for direction in ['left', 'right', 'up', 'down', 'north', 'south', 'east', 'west']):
            return self._draw_directional_action(frame, action, action_info, opacity)

        # Engine/thrust actions (text with icon)
        elif any(keyword in action_name for keyword in ['fire', 'engine', 'thrust', 'main']):
            return self._draw_engine_action(frame, action, action_info, opacity)

        # Special actions (text label)
        elif any(keyword in action_name for keyword in ['pickup', 'dropoff', 'pick', 'drop', 'nothing', 'noop', 'wait']):
            return self._draw_text_action(frame, action, action_info, opacity)

        # Default: text label
        else:
            return self._draw_text_action(frame, action, action_info, opacity)

    def _draw_directional_action(self, frame: np.ndarray, action: int,
                                 action_info: Dict[str, str], opacity: float) -> np.ndarray:
        """Draw directional arrow indicator."""
        action_name = action_info['name'].lower()
        short_name = action_info['short_name']

        height, width = frame.shape[:2]

        # Determine arrow direction
        if 'left' in action_name or 'west' in action_name:
            # Left arrow
            start_x = width // 2 + 30
            end_x = width // 2 - 30
            center_y = height - self.BOTTOM_MARGIN
            arrow_start = (start_x, center_y)
            arrow_end = (end_x, center_y)
            text_x = width // 2 - 20

        elif 'right' in action_name or 'east' in action_name:
            # Right arrow
            start_x = width // 2 - 30
            end_x = width // 2 + 30
            center_y = height - self.BOTTOM_MARGIN
            arrow_start = (start_x, center_y)
            arrow_end = (end_x, center_y)
            text_x = width // 2 + 40

        elif 'up' in action_name or 'north' in action_name:
            # Up arrow
            center_x = width // 2
            start_y = height - self.BOTTOM_MARGIN + 20
            end_y = height - self.BOTTOM_MARGIN - 40
            arrow_start = (center_x, start_y)
            arrow_end = (center_x, end_y)
            text_x = center_x - 30

        elif 'down' in action_name or 'south' in action_name:
            # Down arrow
            center_x = width // 2
            start_y = height - self.BOTTOM_MARGIN - 40
            end_y = height - self.BOTTOM_MARGIN + 20
            arrow_start = (center_x, start_y)
            arrow_end = (center_x, end_y)
            text_x = center_x - 30
        else:
            # Fallback to text
            return self._draw_text_action(frame, action, action_info, opacity)

        # Create overlay layer
        overlay = frame.copy()

        # Draw arrow
        cv2.arrowedLine(overlay, arrow_start, arrow_end,
                       self.ARROW_COLOR, self.ARROW_THICKNESS,
                       tipLength=self.ARROW_TIP_LENGTH)

        # Draw text label below arrow
        text_y = height - self.BOTTOM_MARGIN + 30
        self._draw_text_with_background(overlay, short_name,
                                       (text_x, text_y),
                                       scale=0.6)

        # Blend overlay with original frame
        frame = cv2.addWeighted(frame, 1 - opacity, overlay, opacity, 0)

        return frame

    def _draw_engine_action(self, frame: np.ndarray, action: int,
                           action_info: Dict[str, str], opacity: float) -> np.ndarray:
        """Draw engine/thrust action with icon and text."""
        height, width = frame.shape[:2]
        short_name = action_info['short_name']

        # Create overlay layer
        overlay = frame.copy()

        # Position at bottom center
        center_x = width // 2
        text_y = height - self.BOTTOM_MARGIN

        # Draw flame-like icon for engine actions
        if 'main' in action_info['name'].lower():
            # Main engine - upward flame
            flame_points = np.array([
                [center_x, text_y - 40],
                [center_x - 15, text_y - 10],
                [center_x - 10, text_y - 25],
                [center_x - 5, text_y - 10],
                [center_x, text_y - 30],
                [center_x + 5, text_y - 10],
                [center_x + 10, text_y - 25],
                [center_x + 15, text_y - 10],
            ], np.int32)
            cv2.fillPoly(overlay, [flame_points], self.ICON_COLOR)

        # Draw text
        text_x = center_x - len(short_name) * 8
        self._draw_text_with_background(overlay, short_name,
                                       (text_x, text_y + 20),
                                       scale=0.6)

        # Blend overlay
        frame = cv2.addWeighted(frame, 1 - opacity, overlay, opacity, 0)

        return frame

    def _draw_text_action(self, frame: np.ndarray, action: int,
                         action_info: Dict[str, str], opacity: float) -> np.ndarray:
        """Draw text label for action."""
        height, width = frame.shape[:2]
        short_name = action_info['short_name']

        # Create overlay layer
        overlay = frame.copy()

        # Position at bottom center
        center_x = width // 2
        text_y = height - self.BOTTOM_MARGIN
        text_x = center_x - len(short_name) * 8

        # Draw text with background
        self._draw_text_with_background(overlay, short_name,
                                       (text_x, text_y))

        # Blend overlay
        frame = cv2.addWeighted(frame, 1 - opacity, overlay, opacity, 0)

        return frame

    def _draw_generic_action(self, frame: np.ndarray, action: int, opacity: float) -> np.ndarray:
        """Draw generic action indicator when no metadata available."""
        height, width = frame.shape[:2]

        # Create overlay layer
        overlay = frame.copy()

        # Position at bottom center
        text = f"Action {action}"
        text_x = width // 2 - len(text) * 8
        text_y = height - self.BOTTOM_MARGIN

        # Draw text with background
        self._draw_text_with_background(overlay, text, (text_x, text_y))

        # Blend overlay
        frame = cv2.addWeighted(frame, 1 - opacity, overlay, opacity, 0)

        return frame

    def _draw_text_with_background(self, frame: np.ndarray, text: str,
                                   position: Tuple[int, int], scale: float = 0.8):
        """Draw text with semi-transparent background."""
        x, y = position

        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            text, self.FONT, scale, self.FONT_THICKNESS
        )

        # Draw background rectangle
        bg_x1 = x - self.TEXT_PADDING
        bg_y1 = y - text_height - self.TEXT_PADDING
        bg_x2 = x + text_width + self.TEXT_PADDING
        bg_y2 = y + baseline + self.TEXT_PADDING

        cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2),
                     self.BG_COLOR, -1)

        # Draw text
        cv2.putText(frame, text, (x, y), self.FONT, scale,
                   self.TEXT_COLOR, self.FONT_THICKNESS, cv2.LINE_AA)


# Cache for action overlay instances
_overlay_cache = {}


def get_action_overlay(env_id: str) -> ActionOverlay:
    """
    Get or create ActionOverlay instance for environment.

    Args:
        env_id: Environment ID

    Returns:
        ActionOverlay instance
    """
    if env_id not in _overlay_cache:
        _overlay_cache[env_id] = ActionOverlay(env_id)

    return _overlay_cache[env_id]


def draw_action_on_frame(frame: np.ndarray, action: int, env_id: str,
                         opacity: float = 0.9) -> np.ndarray:
    """
    Convenience function to draw action overlay on frame.

    Args:
        frame: RGB frame array (H, W, 3)
        action: Action ID
        env_id: Environment ID
        opacity: Overlay opacity (0.0 to 1.0)

    Returns:
        Frame with action overlay
    """
    try:
        overlay = get_action_overlay(env_id)
        return overlay.draw_action_overlay(frame, action, opacity)
    except Exception as e:
        logger.error(f"Error drawing action overlay: {e}")
        return frame
