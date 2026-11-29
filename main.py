"""
main.py — AI Interview Assistant Entry Point
============================================
Usage:
    python main.py                  # uses config.yaml next to this file
    python main.py --config PATH    # custom config path

Requires:
    - Mumla app connected to Mumble server at 127.0.0.1:64738
    - ~/assistant/genesis_llm.py and ~/assistant/friday_tts.py (from Genesis)
    - faster-whisper, pymumble_py3 installed
"""

import os
import sys


def _setup_wsl_audio():
    """Auto-set PULSE_SERVER for WSL audio — same fix as Genesis."""
    if "PULSE_SERVER" in os.environ:
        return
    wslg_socket = "/mnt/wslg/runtime-dir/pulse/native"
    if os.path.exists(wslg_socket):
        os.environ["PULSE_SERVER"] = f"unix:{wslg_socket}"
        try:
            import subprocess
            subprocess.run(
                ["pactl", "suspend-sink", "1", "0"],
                env={**os.environ, "PULSE_SERVER": f"unix:{wslg_socket}"},
                capture_output=True, timeout=3
            )
        except Exception:
            pass


_setup_wsl_audio()

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from neo_assistant import NeoAssistant


def main():
    import argparse
    parser = argparse.ArgumentParser(description="AI Interview Assistant")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (default: config.yaml next to main.py)",
    )
    args = parser.parse_args()

    config_path = (
        os.path.abspath(args.config)
        if args.config
        else os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    )

    if not os.path.exists(config_path):
        print(f"ERROR: Config not found: {config_path}")
        sys.exit(1)

    assistant = NeoAssistant(config_path)
    assistant.run()


if __name__ == "__main__":
    main()
