"""
run.py - single entry point for the Emotion-Aware ISL Translator project.

Usage:
    python run.py
"""

import os
import sys
import subprocess

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")


def run(script, *args):
    subprocess.run([sys.executable, os.path.join(SRC, script), *args], cwd=SRC)


def main():
    while True:
        print("""
==========================================================
 Emotion-Aware ISL Translator
==========================================================
 1) Run live translator (camera)
 2) Run manual demo (no camera needed)
 3) Collect real gesture samples (webcam)
 4) Collect real emotion samples (webcam)
 5) Retrain gesture model
 6) Retrain emotion model
 7) Download / verify pretrained MediaPipe models
 0) Exit
""")
        choice = input("Choose an option: ").strip()
        if choice == "1":
            run("translator.py")
        elif choice == "2":
            run("translator.py", "--demo")
        elif choice == "3":
            run("collect_gesture_data.py")
        elif choice == "4":
            run("collect_emotion_data.py")
        elif choice == "5":
            run("train_gesture_model.py")
        elif choice == "6":
            run("train_emotion_model.py")
        elif choice == "7":
            run("download_models.py")
        elif choice == "0":
            break
        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()
