import gymnasium as gym
import os
import imageio.v3 as iio
import time

# --- Stable Baselines3 Imports ---
# Make sure to install dependencies first:
# pip install gymnasium stable-baselines3[extra] imageio[ffmpeg]
from stable_baselines3 import PPO
from gymnasium.wrappers import RecordVideo

# --- Configuration ---
ENV_ID = "HalfCheetah-v5"  # MuJoCo environment with continuous action space
TOTAL_TRAINING_TIMESTEPS = 30_000  # PPO trains based on timesteps, not episodes
VIDEO_FOLDER = "videos"
GIF_FILENAME = f"{ENV_ID}_PPO_preview.gif"
MODEL_PATH = f"./ppo_trained_{ENV_ID}.zip"
NUM_EVAL_EPISODES = 1  # Only one good preview episode


def train_agent():
    """Trains a PPO agent on the specified environment."""
    print(f"--- Starting PPO Training on {ENV_ID} for {TOTAL_TRAINING_TIMESTEPS} timesteps ---")

    # 1. Create environment
    train_env = gym.make(ENV_ID)

    # 2. Initialize and train the PPO model
    model = PPO("MlpPolicy", train_env, verbose=0, seed=42)
    model.learn(total_timesteps=TOTAL_TRAINING_TIMESTEPS)
    train_env.close()

    print("--- Training complete and model saved. ---")
    return model

def record_video(model):
    """Evaluates the trained agent and records a video."""
    print("--- Starting video recording for evaluation ---")
    os.makedirs(VIDEO_FOLDER, exist_ok=True)

    # Set SDL to use dummy video driver (prevents window from opening)
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    
    eval_env = gym.make(ENV_ID, render_mode="rgb_array")

    record_env = RecordVideo(
        eval_env,
        video_folder=VIDEO_FOLDER,
        episode_trigger=lambda x: x == 0,
        name_prefix=f"trained_agent_{ENV_ID}",
        disable_logger=True,  # Suppress warnings
    )

    episode_count = 0
    obs, info = record_env.reset(seed=42)
    
    # Add a step counter to prevent infinite loops
    max_steps_per_episode = 1000
    step_count = 0
    
    while episode_count < NUM_EVAL_EPISODES:
        action, _ = model.predict(obs, deterministic=True)
        # ✅ Keep action as array for continuous action spaces (Box)
        # No need to convert to int - the action is already in the correct format
        obs, reward, terminated, truncated, info = record_env.step(action)
        
        step_count += 1

        if terminated or truncated or step_count >= max_steps_per_episode:
            print(f"Episode {episode_count + 1} completed in {step_count} steps")
            episode_count += 1
            step_count = 0
            if episode_count < NUM_EVAL_EPISODES:
                obs, info = record_env.reset()

    record_env.close()
    eval_env.close()

    video_files = sorted([
        f for f in os.listdir(VIDEO_FOLDER)
        if f.startswith(f"trained_agent_{ENV_ID}") and f.endswith(".mp4")
    ])

    if video_files:
        video_path = os.path.join(VIDEO_FOLDER, video_files[0])
        print(f"Video successfully recorded to: {video_path}")
        return video_path
    else:
        print("Error: Could not find recorded video file.")
        return None


def convert_mp4_to_gif(video_path, gif_path):
    """Converts the recorded MP4 file to a GIF."""
    if video_path is None:
        return

    print(f"--- Converting MP4 to GIF: {gif_path} ---")
    try:
        # Read all frames
        frames = iio.imread(video_path, index=None)
        # Save as GIF
        iio.imwrite(
            gif_path,
            frames,
            duration=100,  # 25 FPS
            loop=0,
            quality=100,
        )
        print(f"✅ Success! GIF saved to: {gif_path}")
    except Exception as e:
        print(f"Error during GIF conversion: {e}")
        print("Make sure you installed 'imageio[ffmpeg]'.")


if __name__ == "__main__":
    start_time = time.time()
    trained_model = train_agent()
    print(f"Training completed in {time.time() - start_time:.2f} seconds.")

    video_file = record_video(trained_model)
    if video_file:
        convert_mp4_to_gif(video_file, GIF_FILENAME)